"""
threshold_sensitivity.py
Recomputes ghost ride flags using alternative thresholds:
  - Duration > 280 min (99.9th percentile) AND speed < 3 mph
  - Duration > 90 min AND speed < 3 mph (for comparison)
  - Original: Duration > 60 min AND speed < 3 mph

Produces:
  - Console summary of counts under each threshold
  - I-MR chart under 280 min threshold
  - p chart under 280 min threshold
  - Side-by-side comparison of all three thresholds

Run: python src/threshold_sensitivity.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OUTPUT_DIR, PHASE1_MONTHS, PHASE2_MONTHS, SIGMA
from data_cleaning import load_all_data

print("Loading data...")
df = load_all_data(verbose=False)

CLR_P1    = 'steelblue'
CLR_P2    = 'darkorange'
CLR_CL    = 'black'
CLR_LIMIT = 'red'
CLR_OOC   = 'red'

def save(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")

def mark_ooc(ax, x, y, ucl, lcl=None):
    y   = np.array(y)
    ucl = np.array(ucl) if hasattr(ucl,'__len__') else np.full(len(y), ucl)
    ooc = y > ucl
    if lcl is not None:
        lcl = np.array(lcl) if hasattr(lcl,'__len__') else np.full(len(y), lcl)
        ooc = ooc | (y < lcl)
    if ooc.any():
        ax.scatter(np.array(x)[ooc], y[ooc], color=CLR_OOC, s=60, zorder=5)

# ── Define thresholds ─────────────────────────────────────────────────────────
thresholds = {
    'Original (60 min)':    {'dur': 60,  'spd': 3},
    'Alternative (90 min)': {'dur': 90,  'spd': 3},
    'Conservative (280 min)': {'dur': 280, 'spd': 3},
}

# ── Console summary ───────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"  GHOST RIDE COUNTS BY THRESHOLD")
print(f"{'='*65}")
print(f"  {'Threshold':<25} {'Count':>8} {'% total':>8} {'Casual':>8} {'Member':>8}")
print(f"  {'-'*57}")

for label, t in thresholds.items():
    flag = (df['duration_min'] > t['dur']) & (df['speed_mph'] < t['spd'])
    n    = flag.sum()
    cas  = (flag & (df['member_casual'] == 'casual')).sum()
    mem  = (flag & (df['member_casual'] == 'member')).sum()
    print(f"  {label:<25} {n:>8,} {n/len(df)*100:>7.3f}% {cas:>8,} {mem:>8,}")

# ── Build daily aggregates for each threshold ─────────────────────────────────
def make_daily_threshold(df, dur_thresh, spd_thresh):
    d = df.copy()
    d['is_ghost_t'] = (d['duration_min'] > dur_thresh) & (d['speed_mph'] < spd_thresh)
    daily = d.groupby('date').agg(
        n_rides  = ('ride_id',     'count'),
        n_ghost  = ('is_ghost_t',  'sum'),
        is_weekend = ('is_weekend','first'),
        month    = ('month',       'first'),
    ).reset_index()
    daily['p_ghost'] = daily['n_ghost'] / daily['n_rides']
    daily['date']    = pd.to_datetime(daily['date'])
    daily = daily[daily['n_rides'] >= 500]
    daily = daily[daily['date'] >= pd.Timestamp('2025-10-01')]
    return daily.reset_index(drop=True)

# ── Figure 1: Threshold comparison — daily ghost fraction over time ───────────
print("\nGenerating threshold comparison plot...")

fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)
fig.suptitle('Ghost Ride Fraction by Duration Threshold (speed < 3 mph)\n'
             'Sensitivity Analysis — Phase I: Oct–Nov | Phase II: Dec–Jan',
             fontsize=12, fontweight='bold')

for ax, (label, t) in zip(axes, thresholds.items()):
    daily = make_daily_threshold(df, t['dur'], t['spd'])
    p1 = daily[daily['month'].isin(PHASE1_MONTHS)].reset_index(drop=True)
    p2 = daily[daily['month'].isin(PHASE2_MONTHS)].reset_index(drop=True)
    p_bar = p1['p_ghost'].mean()
    split = len(p1)
    x1 = np.arange(split)
    x2 = np.arange(split, split + len(p2))
    x_all = np.arange(len(p1) + len(p2))
    all_p = pd.concat([p1, p2])['p_ghost'].values
    colors = [CLR_P1]*len(p1) + [CLR_P2]*len(p2)

    ax.scatter(x_all, all_p, c=colors, s=20, zorder=3)
    ax.plot(x_all, all_p, color='gray', linewidth=0.7, zorder=2)
    ax.axhline(p_bar, color=CLR_CL, linewidth=1.5,
               label=f'CL = {p_bar:.4f}')
    ax.axvline(split-0.5, color='purple', linestyle=':', linewidth=1.5, alpha=0.8)
    ax.set_title(f'{label}  —  p̄ = {p_bar:.4f}  |  '
                 f'n ghost = {int(daily["n_ghost"].sum()):,}',
                 fontsize=10, fontweight='500')
    ax.set_ylabel('Daily ghost fraction')
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel('Day index')
p1_patch = mpatches.Patch(color=CLR_P1, label='Phase I (Oct–Nov)')
p2_patch = mpatches.Patch(color=CLR_P2, label='Phase II (Dec–Jan)')
fig.legend(handles=[p1_patch, p2_patch], loc='upper right',
           ncol=2, fontsize=9)
plt.tight_layout()
save(fig, 'threshold_comparison.png')

# ── Figure 2: I-MR chart — 280 min threshold ─────────────────────────────────
print("Generating I-MR chart (280 min threshold)...")

daily_280 = make_daily_threshold(df, 280, 3)
p1_280 = daily_280[daily_280['month'].isin(PHASE1_MONTHS)].reset_index(drop=True)
p2_280 = daily_280[daily_280['month'].isin(PHASE2_MONTHS)].reset_index(drop=True)

x_vals = p1_280['p_ghost'].values
MR     = np.abs(np.diff(x_vals))
x_bar  = x_vals.mean()
MR_bar = MR.mean()
d2     = 1.128
D4     = 3.267
I_UCL  = x_bar + SIGMA * MR_bar / d2
I_LCL  = max(x_bar - SIGMA * MR_bar / d2, 0)
MR_UCL = D4 * MR_bar

print(f"\n  === I-MR CHART (280 min threshold) ===")
print(f"  CL = {x_bar:.5f}  UCL = {I_UCL:.5f}  LCL = {I_LCL:.5f}")
print(f"  MR CL = {MR_bar:.5f}  MR UCL = {MR_UCL:.5f}")

all_p  = pd.concat([p1_280, p2_280])['p_ghost'].values
all_MR = np.abs(np.diff(all_p))
x_all  = list(range(len(all_p)))
x_mr   = list(range(1, len(all_MR)+1))
colors = [CLR_P1]*len(p1_280) + [CLR_P2]*len(p2_280)
split  = len(p1_280)

ooc_i  = ((all_p > I_UCL) | (all_p < I_LCL)).sum()
ooc_mr = (all_MR > MR_UCL).sum()
print(f"  I chart OOC:  {ooc_i}")
print(f"  MR chart OOC: {ooc_mr}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8), sharex=False)
fig.suptitle('I-MR Chart — Daily Ghost Ride Fraction (Duration > 280 min, Speed < 3 mph)\n'
             'Phase I: October–November 2025  |  Phase II: December 2025–January 2026',
             fontsize=11, fontweight='bold')

ax1.plot(x_all, all_p, 'o-', color='gray', markersize=3, linewidth=0.8, zorder=2)
ax1.scatter(x_all, all_p, c=colors, s=20, zorder=3)
ax1.axhline(x_bar,  color=CLR_CL,    linewidth=1.5, label=f'CL = {x_bar:.5f}')
ax1.axhline(I_UCL,  color=CLR_LIMIT, linewidth=1.2, linestyle='--',
            label=f'UCL = {I_UCL:.5f}')
ax1.axhline(I_LCL,  color=CLR_LIMIT, linewidth=1.2, linestyle='--',
            label=f'LCL = {I_LCL:.5f}')
ax1.axvline(split-0.5, color='purple', linestyle=':', linewidth=1.5, alpha=0.8)
mark_ooc(ax1, x_all, all_p, I_UCL, I_LCL)
ax1.set_title(f'Individuals Chart  (OOC: {ooc_i} points)', fontsize=11)
ax1.set_ylabel('p (ghost fraction)')
ax1.set_ylim(bottom=0)
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)

ax2.plot(x_mr, all_MR, 'o-', color='gray', markersize=3, linewidth=0.8, zorder=2)
ax2.scatter(x_mr, all_MR, c=colors[1:], s=20, zorder=3)
ax2.axhline(MR_bar, color=CLR_CL,    linewidth=1.5, label=f'CL = {MR_bar:.5f}')
ax2.axhline(MR_UCL, color=CLR_LIMIT, linewidth=1.2, linestyle='--',
            label=f'UCL = {MR_UCL:.5f}')
ax2.axvline(split-0.5, color='purple', linestyle=':', linewidth=1.5, alpha=0.8)
mark_ooc(ax2, x_mr, all_MR, MR_UCL)
ax2.set_title(f'Moving Range Chart  (OOC: {ooc_mr} points)', fontsize=11)
ax2.set_ylabel('|MRᵢ|')
ax2.set_xlabel('Day index')
ax2.set_ylim(bottom=0)
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

p1_patch = mpatches.Patch(color=CLR_P1, label='Phase I (Oct–Nov)')
p2_patch = mpatches.Patch(color=CLR_P2, label='Phase II (Dec–Jan)')
fig.legend(handles=[p1_patch, p2_patch], loc='upper center',
           ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.01))
plt.tight_layout()
save(fig, 'imr_280min_threshold.png')

# ── Figure 3: p chart — 280 min threshold ────────────────────────────────────
print("Generating p chart (280 min threshold)...")

p_bar_p = p1_280['n_ghost'].sum() / p1_280['n_rides'].sum()

for df_ in [p1_280, p2_280]:
    se = np.sqrt(p_bar_p * (1 - p_bar_p) / df_['n_rides'])
    df_['ucl'] = p_bar_p + SIGMA * se
    df_['lcl'] = (p_bar_p - SIGMA * se).clip(lower=0)
    df_['ooc'] = (df_['p_ghost'] > df_['ucl']) | (df_['p_ghost'] < df_['lcl'])

split = len(p1_280)
x1 = np.arange(split)
x2 = np.arange(split, split + len(p2_280))
ooc_p1 = p1_280['ooc'].sum()
ooc_p2 = p2_280['ooc'].sum()

print(f"\n  === p CHART (280 min threshold) ===")
print(f"  p̄ = {p_bar_p:.5f}")
print(f"  Phase I OOC:  {ooc_p1} / {len(p1_280)}")
print(f"  Phase II OOC: {ooc_p2} / {len(p2_280)}")

fig, ax = plt.subplots(figsize=(16, 5))
fig.suptitle('p Chart — Daily Ghost Ride Fraction (Duration > 280 min, Speed < 3 mph)\n'
             'Phase I: October–November 2025  |  Phase II: December 2025–January 2026',
             fontsize=11, fontweight='bold')

ax.step(x1, p1_280['ucl'], where='mid', color=CLR_LIMIT,
        linewidth=0.9, linestyle='--', alpha=0.7, label='UCL/LCL (variable)')
ax.step(x1, p1_280['lcl'], where='mid', color=CLR_LIMIT,
        linewidth=0.9, linestyle='--', alpha=0.7)
ax.step(x2, p2_280['ucl'], where='mid', color=CLR_LIMIT,
        linewidth=0.9, linestyle='--', alpha=0.7)
ax.step(x2, p2_280['lcl'], where='mid', color=CLR_LIMIT,
        linewidth=0.9, linestyle='--', alpha=0.7)
ax.plot(x1, p1_280['p_ghost'], 'o-', color=CLR_P1, markersize=4,
        linewidth=1.2, label='Phase I (Oct–Nov)')
ax.plot(x2, p2_280['p_ghost'], 's-', color=CLR_P2, markersize=4,
        linewidth=1.2, label='Phase II (Dec–Jan)')
ax.axhline(p_bar_p, color=CLR_CL, linewidth=1.8,
           label=f'CL = {p_bar_p:.5f}')
ax.axvline(split-0.5, color='purple', linestyle=':', linewidth=1.5, alpha=0.8)

ooc_x = np.concatenate([x1[p1_280['ooc'].values], x2[p2_280['ooc'].values]])
ooc_y = np.concatenate([p1_280.loc[p1_280['ooc'],'p_ghost'].values,
                         p2_280.loc[p2_280['ooc'],'p_ghost'].values])
if len(ooc_x):
    ax.scatter(ooc_x, ooc_y, color=CLR_OOC, s=60, zorder=6,
               label=f'OOC ({len(ooc_x)} points)')

ax.set_xlabel('Day index')
ax.set_ylabel('Ghost ride fraction')
ax.set_ylim(bottom=0)
ax.legend(fontsize=8, ncol=2)
ax.grid(True, alpha=0.3)
save(fig, 'p_chart_280min_threshold.png')

# ── Figure 4: I-MR chart — 90 min threshold ──────────────────────────────────
print("Generating I-MR chart (90 min threshold)...")

daily_90 = make_daily_threshold(df, 90, 3)
p1_90 = daily_90[daily_90['month'].isin(PHASE1_MONTHS)].reset_index(drop=True)
p2_90 = daily_90[daily_90['month'].isin(PHASE2_MONTHS)].reset_index(drop=True)

x_vals90 = p1_90['p_ghost'].values
MR90     = np.abs(np.diff(x_vals90))
x_bar90  = x_vals90.mean()
MR_bar90 = MR90.mean()
I_UCL90  = x_bar90 + SIGMA * MR_bar90 / d2
I_LCL90  = max(x_bar90 - SIGMA * MR_bar90 / d2, 0)
MR_UCL90 = D4 * MR_bar90

all_p90  = pd.concat([p1_90, p2_90])['p_ghost'].values
all_MR90 = np.abs(np.diff(all_p90))
x_all90  = list(range(len(all_p90)))
x_mr90   = list(range(1, len(all_MR90)+1))
colors90 = [CLR_P1]*len(p1_90) + [CLR_P2]*len(p2_90)
split90  = len(p1_90)

ooc_i90  = ((all_p90 > I_UCL90) | (all_p90 < I_LCL90)).sum()
ooc_mr90 = (all_MR90 > MR_UCL90).sum()

print(f"\n  === I-MR CHART (90 min threshold) ===")
print(f"  CL = {x_bar90:.5f}  UCL = {I_UCL90:.5f}  LCL = {I_LCL90:.5f}")
print(f"  MR CL = {MR_bar90:.5f}  MR UCL = {MR_UCL90:.5f}")
print(f"  I chart OOC:  {ooc_i90}")
print(f"  MR chart OOC: {ooc_mr90}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8), sharex=False)
fig.suptitle('I-MR Chart — Daily Ghost Ride Fraction (Duration > 90 min, Speed < 3 mph)\n'
             'Phase I: October–November 2025  |  Phase II: December 2025–January 2026',
             fontsize=11, fontweight='bold')

ax1.plot(x_all90, all_p90, 'o-', color='gray', markersize=3, linewidth=0.8, zorder=2)
ax1.scatter(x_all90, all_p90, c=colors90, s=20, zorder=3)
ax1.axhline(x_bar90,  color=CLR_CL,    linewidth=1.5, label=f'CL = {x_bar90:.5f}')
ax1.axhline(I_UCL90,  color=CLR_LIMIT, linewidth=1.2, linestyle='--',
            label=f'UCL = {I_UCL90:.5f}')
ax1.axhline(I_LCL90,  color=CLR_LIMIT, linewidth=1.2, linestyle='--',
            label=f'LCL = {I_LCL90:.5f}')
ax1.axvline(split90-0.5, color='purple', linestyle=':', linewidth=1.5, alpha=0.8)
mark_ooc(ax1, x_all90, all_p90, I_UCL90, I_LCL90)
ax1.set_title(f'Individuals Chart  (OOC: {ooc_i90} points)', fontsize=11)
ax1.set_ylabel('p (ghost fraction)')
ax1.set_ylim(bottom=0)
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)

ax2.plot(x_mr90, all_MR90, 'o-', color='gray', markersize=3, linewidth=0.8, zorder=2)
ax2.scatter(x_mr90, all_MR90, c=colors90[1:], s=20, zorder=3)
ax2.axhline(MR_bar90, color=CLR_CL,    linewidth=1.5, label=f'CL = {MR_bar90:.5f}')
ax2.axhline(MR_UCL90, color=CLR_LIMIT, linewidth=1.2, linestyle='--',
            label=f'UCL = {MR_UCL90:.5f}')
ax2.axvline(split90-0.5, color='purple', linestyle=':', linewidth=1.5, alpha=0.8)
mark_ooc(ax2, x_mr90, all_MR90, MR_UCL90)
ax2.set_title(f'Moving Range Chart  (OOC: {ooc_mr90} points)', fontsize=11)
ax2.set_ylabel('|MRᵢ|')
ax2.set_xlabel('Day index')
ax2.set_ylim(bottom=0)
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

p1_patch = mpatches.Patch(color=CLR_P1, label='Phase I (Oct–Nov)')
p2_patch = mpatches.Patch(color=CLR_P2, label='Phase II (Dec–Jan)')
fig.legend(handles=[p1_patch, p2_patch], loc='upper center',
           ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.01))
plt.tight_layout()
save(fig, 'imr_90min_threshold.png')

# ── Figure 5: p chart — 90 min threshold ─────────────────────────────────────
print("Generating p chart (90 min threshold)...")

p_bar_90 = p1_90['n_ghost'].sum() / p1_90['n_rides'].sum()

for df_ in [p1_90, p2_90]:
    se = np.sqrt(p_bar_90 * (1 - p_bar_90) / df_['n_rides'])
    df_['ucl'] = p_bar_90 + SIGMA * se
    df_['lcl'] = (p_bar_90 - SIGMA * se).clip(lower=0)
    df_['ooc'] = (df_['p_ghost'] > df_['ucl']) | (df_['p_ghost'] < df_['lcl'])

ooc_p1_90 = p1_90['ooc'].sum()
ooc_p2_90 = p2_90['ooc'].sum()
split90p   = len(p1_90)
x1_90 = np.arange(split90p)
x2_90 = np.arange(split90p, split90p + len(p2_90))

print(f"\n  === p CHART (90 min threshold) ===")
print(f"  p̄ = {p_bar_90:.5f}")
print(f"  Phase I OOC:  {ooc_p1_90} / {len(p1_90)}")
print(f"  Phase II OOC: {ooc_p2_90} / {len(p2_90)}")

fig, ax = plt.subplots(figsize=(16, 5))
fig.suptitle('p Chart — Daily Ghost Ride Fraction (Duration > 90 min, Speed < 3 mph)\n'
             'Phase I: October–November 2025  |  Phase II: December 2025–January 2026',
             fontsize=11, fontweight='bold')

ax.step(x1_90, p1_90['ucl'], where='mid', color=CLR_LIMIT,
        linewidth=0.9, linestyle='--', alpha=0.7, label='UCL/LCL (variable)')
ax.step(x1_90, p1_90['lcl'], where='mid', color=CLR_LIMIT,
        linewidth=0.9, linestyle='--', alpha=0.7)
ax.step(x2_90, p2_90['ucl'], where='mid', color=CLR_LIMIT,
        linewidth=0.9, linestyle='--', alpha=0.7)
ax.step(x2_90, p2_90['lcl'], where='mid', color=CLR_LIMIT,
        linewidth=0.9, linestyle='--', alpha=0.7)
ax.plot(x1_90, p1_90['p_ghost'], 'o-', color=CLR_P1, markersize=4,
        linewidth=1.2, label='Phase I (Oct–Nov)')
ax.plot(x2_90, p2_90['p_ghost'], 's-', color=CLR_P2, markersize=4,
        linewidth=1.2, label='Phase II (Dec–Jan)')
ax.axhline(p_bar_90, color=CLR_CL, linewidth=1.8,
           label=f'CL = {p_bar_90:.5f}')
ax.axvline(split90p-0.5, color='purple', linestyle=':', linewidth=1.5, alpha=0.8)

ooc_x90 = np.concatenate([x1_90[p1_90['ooc'].values], x2_90[p2_90['ooc'].values]])
ooc_y90 = np.concatenate([p1_90.loc[p1_90['ooc'],'p_ghost'].values,
                           p2_90.loc[p2_90['ooc'],'p_ghost'].values])
if len(ooc_x90):
    ax.scatter(ooc_x90, ooc_y90, color=CLR_OOC, s=60, zorder=6,
               label=f'OOC ({len(ooc_x90)} points)')

ax.set_xlabel('Day index')
ax.set_ylabel('Ghost ride fraction')
ax.set_ylim(bottom=0)
ax.legend(fontsize=8, ncol=2)
ax.grid(True, alpha=0.3)
save(fig, 'p_chart_90min_threshold.png')

# ── Final summary ─────────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  CHART OOC SUMMARY")
print(f"{'='*55}")
print(f"  {'Threshold':<25} {'I-MR OOC':>10} {'p OOC':>10}")
print(f"  {'-'*45}")
print(f"  {'90 min':<25} {ooc_i90:>10} {ooc_p1_90+ooc_p2_90:>10}")
print(f"  {'280 min':<25} {ooc_i:>10} {ooc_p1+ooc_p2:>10}")
print(f"\nAll figures saved to output/")