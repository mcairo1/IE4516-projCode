"""
control_charts.py
Phase I (Oct+Nov) → establish limits
Phase II (Dec+Jan) → monitor against those limits

Charts:
  1. p chart        — daily fraction nonconforming
  2. IMR chart      — individual + moving range on daily ghost fraction
  3. EWMA chart     — exponentially weighted moving average
  4. CUSUM chart    — cumulative sum, detects sustained drift
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend — saves files, no popups
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (OUTPUT_DIR, PHASE1_MONTHS, PHASE2_MONTHS,
                    SIGMA, EWMA_LAMBDA, CUSUM_K, CUSUM_H)
from data_cleaning import load_all_data, make_daily

# ── Shared style ──────────────────────────────────────────────────────────────
CLR_P1     = 'steelblue'
CLR_P2     = 'darkorange'
CLR_CL     = 'black'
CLR_LIMIT  = 'red'
CLR_WARN   = 'goldenrod'
CLR_OOC    = 'red'

def _save(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {path}")

def _mark_ooc(ax, x, y, ucl, lcl=None):
    """Scatter red circles on out-of-control points."""
    y   = np.array(y)
    ucl = np.array(ucl) if hasattr(ucl, '__len__') else np.full(len(y), ucl)
    ooc = y > ucl
    if lcl is not None:
        lcl = np.array(lcl) if hasattr(lcl, '__len__') else np.full(len(y), lcl)
        ooc = ooc | (y < lcl)
    if ooc.any():
        ax.scatter(np.array(x)[ooc], y[ooc],
                   color=CLR_OOC, s=60, zorder=5, label='Out of control')

def _phase_divider(ax, split_x, ymin, ymax):
    ax.axvline(split_x, color='purple', linestyle=':', linewidth=1.5, alpha=0.7)
    ax.text(split_x + 0.3, ymax * 0.97, 'Phase II →',
            color='purple', fontsize=8, va='top')
    ax.text(split_x - 0.3, ymax * 0.97, '← Phase I',
            color='purple', fontsize=8, va='top', ha='right')

# ═══════════════════════════════════════════════════════════════════════════════
# 1. p CHART
# ═══════════════════════════════════════════════════════════════════════════════
def p_chart(daily: pd.DataFrame):
    """
    Variable-width p chart for daily fraction nonconforming.
    Phase I limits established from Oct+Nov, applied to Dec+Jan.
    """
    print("\n── p chart ──")

    daily = daily[daily['n_rides'] >= 500].copy().reset_index(drop=True)
    daily = daily[daily['date'] >= pd.Timestamp('2025-10-01')].reset_index(drop=True)
    p1 = daily[daily['month'].isin(PHASE1_MONTHS)].copy().reset_index(drop=True)
    p2 = daily[daily['month'].isin(PHASE2_MONTHS)].copy().reset_index(drop=True)

    # Phase I center line
    p_bar = p1['n_nonconform'].sum() / p1['n_rides'].sum()
    print(f"  Phase I p̄  = {p_bar:.4f}  ({p_bar*100:.2f}%)")

    # Variable-width limits per day
    def limits(df):
        se = np.sqrt(p_bar * (1 - p_bar) / df['n_rides'])
        df = df.copy()
        df['ucl'] = p_bar + SIGMA * se
        df['lcl'] = (p_bar - SIGMA * se).clip(lower=0)
        return df

    p1 = limits(p1)
    p2 = limits(p2)

    split = len(p1)
    x1 = np.arange(split)
    x2 = np.arange(split, split + len(p2))

    # OOC flags
    p1['ooc'] = (p1['p_nonconform'] > p1['ucl']) | (p1['p_nonconform'] < p1['lcl'])
    p2['ooc'] = (p2['p_nonconform'] > p2['ucl']) | (p2['p_nonconform'] < p2['lcl'])
    print(f"  Phase I  OOC: {p1['ooc'].sum()} / {len(p1)} days")
    print(f"  Phase II OOC: {p2['ooc'].sum()} / {len(p2)} days")

    fig, ax = plt.subplots(figsize=(18, 6))

    # Shade weekends
    for df, x in [(p1, x1), (p2, x2)]:
        for i, row in df.iterrows():
            xi = x[i] if df is p1 else x[i - split]
            if row['is_weekend']:
                ax.axvspan(xi - 0.5, xi + 0.5, color='lavender', alpha=0.5, zorder=0)

    # Variable UCL/LCL as step lines
    ax.step(x1, p1['ucl'], where='mid', color=CLR_LIMIT, linewidth=1.0,
            linestyle='--', alpha=0.7, label='UCL/LCL (variable)')
    ax.step(x1, p1['lcl'], where='mid', color=CLR_LIMIT, linewidth=1.0,
            linestyle='--', alpha=0.7)
    ax.step(x2, p2['ucl'], where='mid', color=CLR_LIMIT, linewidth=1.0,
            linestyle='--', alpha=0.7)
    ax.step(x2, p2['lcl'], where='mid', color=CLR_LIMIT, linewidth=1.0,
            linestyle='--', alpha=0.7)

    # Data lines
    ax.plot(x1, p1['p_nonconform'], 'o-', color=CLR_P1, markersize=4,
            linewidth=1.2, label='Phase I (Oct–Nov)', zorder=3)
    ax.plot(x2, p2['p_nonconform'], 's-', color=CLR_P2, markersize=4,
            linewidth=1.2, label='Phase II (Dec–Jan)', zorder=3)

    # CL
    ax.axhline(p_bar, color=CLR_CL, linewidth=1.8, linestyle='-',
               label=f'CL = {p_bar:.4f}', zorder=2)

    # OOC points — plot once each to avoid duplicate legend entries
    ooc1_x = x1[p1['ooc'].values]
    ooc1_y = p1.loc[p1['ooc'], 'p_nonconform'].values
    ooc2_x = x2[p2['ooc'].values]
    ooc2_y = p2.loc[p2['ooc'], 'p_nonconform'].values
    all_ooc_x = np.concatenate([ooc1_x, ooc2_x])
    all_ooc_y = np.concatenate([ooc1_y, ooc2_y])
    if len(all_ooc_x):
        ax.scatter(all_ooc_x, all_ooc_y, color=CLR_OOC, s=70,
                   zorder=6, label=f'OOC ({len(all_ooc_x)} points)')

    # Phase divider
    ax.axvline(split - 0.5, color='purple', linestyle=':', linewidth=1.5, alpha=0.8)
    ymax = max(p1['p_nonconform'].max(), p2['p_nonconform'].max()) * 1.12
    ax.text(split - 1, ymax * 0.98, '← Phase I', color='purple',
            fontsize=8, ha='right', va='top')
    ax.text(split,     ymax * 0.98, 'Phase II →', color='purple',
            fontsize=8, ha='left',  va='top')

    # Weekend annotation (legend only)
    weekend_patch = mpatches.Patch(facecolor='lavender', edgecolor='gray', alpha=0.8, label='Weekend')

    ax.set_title('p Chart — Daily Fraction Nonconforming (Ghost + Short Rides)',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Day index')
    ax.set_ylabel('Fraction nonconforming')
    ax.set_ylim(bottom=0, top=ymax)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + [weekend_patch], labels + ['Weekend'],
              fontsize=8, loc='upper right', ncol=2)
    ax.grid(True, alpha=0.3)

    _save(fig, 'p_chart.png')
    plt.show()
    return p_bar, p1['ucl'].mean(), p1['lcl'].mean()


# ═══════════════════════════════════════════════════════════════════════════════
# 2. IMR CHART (Individuals + Moving Range)
# ═══════════════════════════════════════════════════════════════════════════════
def imr_chart(daily: pd.DataFrame):
    """
    IMR chart on daily ghost fraction.
    Each day = one individual observation.
    """
    print("\n── IMR chart ──")

    daily = daily[daily['n_rides'] >= 500].copy().reset_index(drop=True)
    p1 = daily[daily['month'].isin(PHASE1_MONTHS)].reset_index(drop=True)
    p2 = daily[daily['month'].isin(PHASE2_MONTHS)].reset_index(drop=True)

    x = p1['p_ghost'].values
    MR = np.abs(np.diff(x))

    x_bar  = x.mean()
    MR_bar = MR.mean()
    d2     = 1.128   # control chart constant for n=2

    # I chart limits
    I_UCL = x_bar + SIGMA * MR_bar / d2
    I_LCL = max(x_bar - SIGMA * MR_bar / d2, 0)

    # MR chart limits
    D4    = 3.267    # control chart constant for n=2
    MR_UCL = D4 * MR_bar

    print(f"  x̄ = {x_bar:.4f} | MR̄ = {MR_bar:.4f}")
    print(f"  I chart  — UCL: {I_UCL:.4f}  LCL: {I_LCL:.4f}")
    print(f"  MR chart — UCL: {MR_UCL:.4f}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8), sharex=False)
    split = len(p1)

    # Build full x-axis combining both phases
    all_p  = pd.concat([p1, p2])['p_ghost'].values
    all_MR = np.abs(np.diff(all_p))
    x_all  = list(range(len(all_p)))
    x_mr   = list(range(1, len(all_MR) + 1))

    colors = [CLR_P1] * len(p1) + [CLR_P2] * len(p2)

    # I chart
    ax1.plot(x_all, all_p, 'o-', color='gray', markersize=3, linewidth=0.8, zorder=2)
    ax1.scatter(x_all, all_p, c=colors, s=20, zorder=3)
    ax1.axhline(x_bar,  color=CLR_CL,    linewidth=1.5, linestyle='-',  label=f'CL = {x_bar:.4f}')
    ax1.axhline(I_UCL,  color=CLR_LIMIT, linewidth=1.2, linestyle='--', label=f'UCL = {I_UCL:.4f}')
    ax1.axhline(I_LCL,  color=CLR_LIMIT, linewidth=1.2, linestyle='--', label=f'LCL = {I_LCL:.4f}')
    _mark_ooc(ax1, x_all, all_p, I_UCL, I_LCL)
    _phase_divider(ax1, split - 0.5, 0, max(all_p) * 1.1)
    ax1.set_title('IMR Chart — Daily Ghost Ride Fraction', fontsize=12, fontweight='bold')
    ax1.set_ylabel('p (ghost fraction)')
    ax1.legend(fontsize=8)
    ax1.set_ylim(bottom=0)
    ax1.grid(True, alpha=0.3)

    # MR chart
    mr_colors = colors[1:]
    ax2.plot(x_mr, all_MR, 'o-', color='gray', markersize=3, linewidth=0.8, zorder=2)
    ax2.scatter(x_mr, all_MR, c=mr_colors, s=20, zorder=3)
    ax2.axhline(MR_bar, color=CLR_CL,    linewidth=1.5, linestyle='-',  label=f'CL = {MR_bar:.4f}')
    ax2.axhline(MR_UCL, color=CLR_LIMIT, linewidth=1.2, linestyle='--', label=f'UCL = {MR_UCL:.4f}')
    _mark_ooc(ax2, x_mr, all_MR, MR_UCL)
    _phase_divider(ax2, split - 0.5, 0, max(all_MR) * 1.1)
    ax2.set_title('Moving Range', fontsize=11)
    ax2.set_ylabel('|MRᵢ|')
    ax2.set_xlabel('Day index')
    ax2.legend(fontsize=8)
    ax2.set_ylim(bottom=0)
    ax2.grid(True, alpha=0.3)

    p1_patch = mpatches.Patch(color=CLR_P1, label='Phase I (Oct–Nov)')
    p2_patch = mpatches.Patch(color=CLR_P2, label='Phase II (Dec–Jan)')
    fig.legend(handles=[p1_patch, p2_patch], loc='upper center',
               ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.01))

    plt.tight_layout()
    _save(fig, 'imr_chart.png')
    plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
# 3. EWMA CHART
# ═══════════════════════════════════════════════════════════════════════════════
def ewma_chart_stratified(daily: pd.DataFrame):
    """Separate EWMA charts for weekdays vs weekends."""
    print("\n── EWMA chart (stratified) ──")

    daily = daily[daily['n_rides'] >= 500].copy().reset_index(drop=True)
    daily = daily[daily['date'] >= pd.Timestamp('2025-10-01')].reset_index(drop=True)
    lam   = EWMA_LAMBDA

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=False)

    for ax, (label, subset) in zip(axes, [
        ('Weekdays', daily[~daily['is_weekend']]),
        ('Weekends', daily[ daily['is_weekend']])
    ]):
        subset = subset.copy().reset_index(drop=True)
        p1 = subset[subset['month'].isin(PHASE1_MONTHS)].reset_index(drop=True)
        p2 = subset[subset['month'].isin(PHASE2_MONTHS)].reset_index(drop=True)

        p_bar   = p1['n_nonconform'].sum() / p1['n_rides'].sum()
        n_avg   = p1['n_rides'].mean()
        sigma_p = np.sqrt(p_bar * (1 - p_bar) / n_avg)
        sigma_z = sigma_p * np.sqrt(lam / (2 - lam))
        ucl_ss  = p_bar + SIGMA * sigma_z
        lcl_ss  = max(p_bar - SIGMA * sigma_z, 0)

        all_s  = pd.concat([p1, p2]).reset_index(drop=True)
        p_vals = all_s['p_nonconform'].values
        split  = len(p1)

        z    = np.zeros(len(p_vals))
        z[0] = p_bar
        for i in range(1, len(p_vals)):
            z[i] = lam * p_vals[i] + (1 - lam) * z[i - 1]

        ooc_p1 = ((z[:split] > ucl_ss) | (z[:split] < lcl_ss)).sum()
        ooc_p2 = ((z[split:] > ucl_ss) | (z[split:] < lcl_ss)).sum()
        print(f"  {label} — p̄={p_bar:.4f} UCL={ucl_ss:.4f} LCL={lcl_ss:.4f} | P1 OOC:{ooc_p1}/{split} P2 OOC:{ooc_p2}/{len(p2)}")

        x = list(range(len(p_vals)))
        ax.plot(x, p_vals, 'o', color='lightgray', markersize=4, label='Daily p (raw)', zorder=2)
        ax.plot(x[:split], z[:split], '-', color=CLR_P1, linewidth=2, label='EWMA Phase I')
        ax.plot(x[split:], z[split:], '-', color=CLR_P2, linewidth=2, label='EWMA Phase II')
        ax.axhline(ucl_ss, color=CLR_LIMIT, linewidth=1.5, linestyle='--', label=f'UCL = {ucl_ss:.4f}')
        ax.axhline(lcl_ss, color=CLR_LIMIT, linewidth=1.5, linestyle='--', label=f'LCL = {lcl_ss:.4f}')
        ax.axhline(p_bar,  color=CLR_CL,    linewidth=1.8, linestyle='-',  label=f'CL = {p_bar:.4f}')
        _mark_ooc(ax, x, z,
                  np.full(len(z), ucl_ss),
                  np.full(len(z), lcl_ss))
        ax.axvline(split - 0.5, color='purple', linestyle=':', linewidth=1.5, alpha=0.8)
        ax.set_title(f'EWMA — {label}  (λ={lam}, p̄={p_bar:.4f})', fontsize=12, fontweight='bold')
        ax.set_ylabel('EWMA')
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8, loc='upper right', ncol=2)
        ax.grid(True, alpha=0.3)

    axes[1].set_xlabel('Day index (within stratum)')
    plt.tight_layout()
    _save(fig, 'ewma_chart_stratified.png')


def ewma_chart(daily: pd.DataFrame):
    print("\n── EWMA chart (combined, theoretical limits) ──")

    daily = daily[daily['n_rides'] >= 500].copy().reset_index(drop=True)
    daily = daily[daily['date'] >= pd.Timestamp('2025-10-01')].reset_index(drop=True)
    p1 = daily[daily['month'].isin(PHASE1_MONTHS)]
    p2 = daily[daily['month'].isin(PHASE2_MONTHS)]

    p_bar   = p1['n_nonconform'].sum() / p1['n_rides'].sum()
    lam     = EWMA_LAMBDA
    n_avg   = p1['n_rides'].mean()
    sigma_p = np.sqrt(p_bar * (1 - p_bar) / n_avg)

    all_daily = pd.concat([p1, p2]).reset_index(drop=True)
    p_vals    = all_daily['p_nonconform'].values

    # Compute EWMA for Phase I only first, to estimate observed variation
    z_p1    = np.zeros(len(p1))
    z_p1[0] = p_bar
    for i in range(1, len(p1)):
        z_p1[i] = lam * p1['p_nonconform'].values[i] + (1 - lam) * z_p1[i-1]

    # Use observed Phase I EWMA std to set limits (captures real process variation)
    sigma_z_obs = z_p1.std()
    ucl_ss = p_bar + SIGMA * sigma_z_obs
    lcl_ss = max(p_bar - SIGMA * sigma_z_obs, 0)

    # Theoretical steady-state (for reference only)
    sigma_z_theory = sigma_p * np.sqrt(lam / (2 - lam))

    # Compute EWMA for full series
    z    = np.zeros(len(p_vals))
    z[0] = p_bar
    for i in range(1, len(p_vals)):
        z[i] = lam * p_vals[i] + (1 - lam) * z[i - 1]

    ucl = np.full(len(p_vals), ucl_ss)
    lcl = np.full(len(p_vals), lcl_ss)

    split   = len(p1)
    ooc_p1  = ((z[:split] > ucl[:split]) | (z[:split] < lcl[:split])).sum()
    ooc_p2  = ((z[split:] > ucl[split:]) | (z[split:] < lcl[split:])).sum()
    print(f"  λ={lam} | p̄={p_bar:.4f}")
    print(f"  σ_z theoretical={sigma_z_theory:.5f}  σ_z observed={sigma_z_obs:.5f}")
    print(f"  Limits (observed) UCL={ucl_ss:.4f}  LCL={lcl_ss:.4f}")
    print(f"  Phase I OOC : {ooc_p1} / {split}")
    print(f"  Phase II OOC: {ooc_p2} / {len(p_vals)-split}")

    fig, ax = plt.subplots(figsize=(16, 5))
    x = list(range(len(p_vals)))

    ax.plot(x, p_vals, 'o', color='lightgray', markersize=3,
            label='Daily p (raw)', zorder=2)
    ax.plot(x[:split], z[:split], '-', color=CLR_P1, linewidth=2,
            label='EWMA Phase I')
    ax.plot(x[split:], z[split:], '-', color=CLR_P2, linewidth=2,
            label='EWMA Phase II')
    ax.axhline(ucl_ss, color=CLR_LIMIT, linewidth=1.5, linestyle='--',
               label=f'UCL = {ucl_ss:.4f}')
    ax.axhline(lcl_ss, color=CLR_LIMIT, linewidth=1.5, linestyle='--',
               label=f'LCL = {lcl_ss:.4f}')
    ax.axhline(p_bar,  color=CLR_CL,    linewidth=1.8, linestyle='-',
               label=f'CL = {p_bar:.4f}')

    _mark_ooc(ax, x, z, ucl, lcl)
    _phase_divider(ax, split - 0.5, 0, max(p_vals) * 1.1)

    ax.set_title(f'EWMA Chart — Daily Fraction Nonconforming  (λ={lam})',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Day index')
    ax.set_ylabel('EWMA (fraction nonconforming)')
    ax.legend(fontsize=8, loc='upper right', ncol=2)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)

    _save(fig, 'ewma_chart.png')


def cusum_chart(daily: pd.DataFrame):
    print("\n── CUSUM chart ──")

    daily = daily[daily['n_rides'] >= 500].copy().reset_index(drop=True)
    daily = daily[daily['date'] >= pd.Timestamp('2025-10-01')].reset_index(drop=True)
    p1 = daily[daily['month'].isin(PHASE1_MONTHS)]
    p2 = daily[daily['month'].isin(PHASE2_MONTHS)]

    p_bar   = p1['n_nonconform'].sum() / p1['n_rides'].sum()
    n_avg   = p1['n_rides'].mean()
    sigma_p = np.sqrt(p_bar * (1 - p_bar) / n_avg)
    K       = CUSUM_K * sigma_p   # allowance in original units
    H       = CUSUM_H * sigma_p   # decision interval in original units

    all_daily = pd.concat([p1, p2]).reset_index(drop=True)
    p_vals    = all_daily['p_nonconform'].values

    # Tabular CUSUM with reset after signal
    C_plus  = np.zeros(len(p_vals))
    C_minus = np.zeros(len(p_vals))
    for i in range(1, len(p_vals)):
        C_plus[i]  = max(0, C_plus[i-1]  + (p_vals[i] - p_bar) - K)
        C_minus[i] = max(0, C_minus[i-1] - (p_vals[i] - p_bar) - K)
        # Reset to 0 after signal (standard tabular CUSUM practice)
        if C_plus[i]  > H: C_plus[i]  = 0
        if C_minus[i] > H: C_minus[i] = 0

    split    = len(p1)
    sig_up   = (C_plus  > H).sum()
    sig_down = (C_minus > H).sum()
    print(f"  p̄={p_bar:.4f} | σ_p={sigma_p:.5f} | K={K:.5f} | H={H:.5f}")
    print(f"  Upward signals   (C+): {sig_up}")
    print(f"  Downward signals (C-): {sig_down}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    x = list(range(len(p_vals)))

    for ax, C, label, title in [
        (ax1, C_plus,  'C⁺', 'C⁺ (upward CUSUM) — detects increase in nonconformance'),
        (ax2, C_minus, 'C⁻', 'C⁻ (downward CUSUM) — detects decrease in nonconformance'),
    ]:
        ax.plot(x[:split], C[:split], color=CLR_P1, linewidth=1.5,
                label=f'{label} Phase I')
        ax.plot(x[split:], C[split:], color=CLR_P2, linewidth=1.5,
                label=f'{label} Phase II')
        ax.axhline(H, color=CLR_LIMIT, linewidth=1.5, linestyle='--',
                   label=f'H = {H:.5f}')
        ax.axhline(0, color=CLR_CL,    linewidth=1.0)
        _mark_ooc(ax, x, C, H)
        _phase_divider(ax, split - 0.5, 0, max(C.max(), H) * 1.2)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_ylabel(label)
        ax.legend(fontsize=8)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)

    ax2.set_xlabel('Day index')
    plt.tight_layout()
    _save(fig, 'cusum_chart.png')


# ═══════════════════════════════════════════════════════════════════════════════
# Run all charts
# ═══════════════════════════════════════════════════════════════════════════════
def _remove_show():
    """Monkey-patch plt.show to no-op under Agg."""
    plt.show = lambda: None

def p_chart_stratified(daily: pd.DataFrame):
    """
    Separate p charts for weekdays vs weekends.
    Justifies why a single p chart shows so many OOC points.
    """
    print("\n── p chart (stratified: weekday vs weekend) ──")

    daily = daily[daily['n_rides'] >= 500].copy().reset_index(drop=True)
    daily = daily[daily['date'] >= pd.Timestamp('2025-10-01')].reset_index(drop=True)

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=False)

    for ax, (label, subset) in zip(axes, [
        ('Weekdays', daily[~daily['is_weekend']]),
        ('Weekends', daily[ daily['is_weekend']])
    ]):
        subset = subset.copy().reset_index(drop=True)
        p1 = subset[subset['month'].isin(PHASE1_MONTHS)].copy().reset_index(drop=True)
        p2 = subset[subset['month'].isin(PHASE2_MONTHS)].copy().reset_index(drop=True)

        p_bar = p1['n_nonconform'].sum() / p1['n_rides'].sum()

        def lims(df):
            se = np.sqrt(p_bar * (1 - p_bar) / df['n_rides'])
            df = df.copy()
            df['ucl'] = p_bar + SIGMA * se
            df['lcl'] = (p_bar - SIGMA * se).clip(lower=0)
            return df

        p1 = lims(p1); p2 = lims(p2)
        split = len(p1)
        x1 = np.arange(split)
        x2 = np.arange(split, split + len(p2))

        p1['ooc'] = (p1['p_nonconform'] > p1['ucl']) | (p1['p_nonconform'] < p1['lcl'])
        p2['ooc'] = (p2['p_nonconform'] > p2['ucl']) | (p2['p_nonconform'] < p2['lcl'])
        print(f"  {label} — p̄={p_bar:.4f} | P1 OOC: {p1['ooc'].sum()}/{len(p1)} | P2 OOC: {p2['ooc'].sum()}/{len(p2)}")

        ax.step(x1, p1['ucl'], where='mid', color=CLR_LIMIT, linewidth=1.0, linestyle='--', alpha=0.7)
        ax.step(x1, p1['lcl'], where='mid', color=CLR_LIMIT, linewidth=1.0, linestyle='--', alpha=0.7)
        ax.step(x2, p2['ucl'], where='mid', color=CLR_LIMIT, linewidth=1.0, linestyle='--', alpha=0.7, label='UCL/LCL')
        ax.step(x2, p2['lcl'], where='mid', color=CLR_LIMIT, linewidth=1.0, linestyle='--', alpha=0.7)
        ax.plot(x1, p1['p_nonconform'], 'o-', color=CLR_P1, markersize=4, linewidth=1.2, label='Phase I (Oct–Nov)')
        ax.plot(x2, p2['p_nonconform'], 's-', color=CLR_P2, markersize=4, linewidth=1.2, label='Phase II (Dec–Jan)')
        ax.axhline(p_bar, color=CLR_CL, linewidth=1.8, label=f'CL = {p_bar:.4f}')
        ax.axvline(split - 0.5, color='purple', linestyle=':', linewidth=1.5, alpha=0.8)

        ooc_x = np.concatenate([x1[p1['ooc'].values], x2[p2['ooc'].values]])
        ooc_y = np.concatenate([p1.loc[p1['ooc'],'p_nonconform'].values,
                                 p2.loc[p2['ooc'],'p_nonconform'].values])
        if len(ooc_x):
            ax.scatter(ooc_x, ooc_y, color=CLR_OOC, s=70, zorder=6,
                       label=f'OOC ({len(ooc_x)} pts)')

        ax.set_title(f'p Chart — {label}  (p̄ = {p_bar:.4f})', fontsize=12, fontweight='bold')
        ax.set_ylabel('Fraction nonconforming')
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8, loc='upper right', ncol=2)
        ax.grid(True, alpha=0.3)

    axes[1].set_xlabel('Day index (within stratum)')
    plt.tight_layout()
    _save(fig, 'p_chart_stratified.png')


if __name__ == '__main__':
    _remove_show()
    print("Loading data...")
    df    = load_all_data(verbose=False)
    daily = make_daily(df)

    print(f"  {len(daily)} days loaded ({daily['date'].min().date()} → {daily['date'].max().date()})")

    p_chart(daily)
    p_chart_stratified(daily)
    ewma_chart(daily)
    ewma_chart_stratified(daily)
    imr_chart(daily)
    cusum_chart(daily)

    print("\nAll charts saved to output/")