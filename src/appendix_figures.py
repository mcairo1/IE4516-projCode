"""
appendix_figures.py
Generates all figures for the IE 4516 final report.

Figure 3:  p chart  — daily fraction nonconforming (abnormal rides)
Figure 4:  p chart  — daily ghost ride fraction
Figure 5:  I-MR     — daily count of abnormal rides
Figure 6:  I-MR     — daily count of ghost rides
Figure 7a: ANOVA main effects        — abnormal rides
Figure 7b: ANOVA interaction effects — abnormal rides
Figure 7c: ANOVA summary table       — abnormal rides
Figure 8a: ANOVA main effects        — ghost rides
Figure 8b: ANOVA interaction effects — ghost rides
Figure 8c: ANOVA summary table       — ghost rides
Figure 9:  Process capability (Cp / Cpk) on ride duration

Run from the project root:
    python src/appendix_figures.py
"""

import os, sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_cleaning import load_all_data, make_daily
from config import (
    OUTPUT_DIR, PHASE1_MONTHS, PHASE2_MONTHS,
    LSL_DURATION, USL_DURATION, SIGMA
)

# ── global style ───────────────────────────────────────────────────────────────
matplotlib.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         9,
    "axes.titlesize":    10,
    "axes.titleweight":  "bold",
    "axes.labelsize":    9,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "figure.dpi":        180,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
    "grid.linewidth":    0.6,
})

C_CL  = "#222222"
C_UCL = "#d62728"
C_LCL = "#1f77b4"
C_UWL = "#ff7f0e"
C_LWL = "#aec7e8"
C_P1  = "#1f77b4"
C_P2  = "#2ca02c"
C_OOC = "#d62728"

LINE_W   = 1.2
LIMIT_LW = 1.4

ALL_MONTHS = PHASE1_MONTHS + PHASE2_MONTHS


# ── helper ─────────────────────────────────────────────────────────────────────
def _save(fig, fname):
    path = os.path.join(OUTPUT_DIR, fname)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    print(f"  Saved -> {path}")
    plt.close(fig)


def _week_ticks(d, dates):
    """Return every-other-Monday tick positions and labels."""
    week_ticks  = [i for i, dt in enumerate(dates) if dt.dayofweek == 0]
    week_labels = [dates[i].strftime("%b %d") for i in week_ticks]
    return week_ticks[::2], week_labels[::2]


def _month_lines(ax, d, x):
    """Draw faint month boundary lines and labels."""
    for mo in ALL_MONTHS:
        idx = x[d["month"] == mo]
        if len(idx):
            ax.axvline(idx[0] - 0.5, color="gray", lw=0.5, alpha=0.3)
            ax.text(idx[len(idx) // 2], ax.get_ylim()[0],
                    mo.replace(" 2025", "").replace(" 2026", ""),
                    ha="center", fontsize=7.5, color="gray", alpha=0.7,
                    va="bottom")


# ═══════════════════════════════════════════════════════════════════════════════
# GENERIC p CHART — reused for both Figure 3 and Figure 4
# ═══════════════════════════════════════════════════════════════════════════════

def _p_chart(
    daily: pd.DataFrame,
    n_col: str,          # column with daily count of this nonconformity type
    n_total_col: str,    # column with daily total rides
    title: str,
    ylabel: str,
    fname: str,
    y_cap: float = None, # optional y-axis cap
    point_color_oc: str = C_P1,
    point_color_p2: str = C_P2,
):
    d = daily.copy()
    d["_p"] = d[n_col] / d[n_total_col]
    d["_n"] = d[n_total_col]

    # process average from all data
    p_bar = d[n_col].sum() / d[n_total_col].sum()

    # variable-width limits
    se       = np.sqrt(p_bar * (1 - p_bar) / d["_n"].values)
    d["UCL"] = p_bar + SIGMA * se
    d["LCL"] = np.maximum(0, p_bar - SIGMA * se)
    d["UWL"] = p_bar + 2 * se
    d["LWL"] = np.maximum(0, p_bar - 2 * se)
    d["OOC"] = (d["_p"] > d["UCL"]) | (d["_p"] < d["LCL"])
    d["phase"] = d["month"].apply(lambda m: "I" if m in PHASE1_MONTHS else "II")

    x     = np.arange(len(d))
    p1x   = x[d["phase"] == "I"]
    p2x   = x[d["phase"] == "II"]
    dates = pd.to_datetime(d["date"].values)

    fig, ax = plt.subplots(figsize=(16, 5.5))

    ax.axvspan(p1x[0] - 0.5, p1x[-1] + 0.5, alpha=0.05, color=C_P1, zorder=0)
    ax.axvspan(p2x[0] - 0.5, p2x[-1] + 0.5, alpha=0.05, color=C_P2, zorder=0)

    ax.plot(x, d["UCL"].values, color=C_UCL, lw=LIMIT_LW, ls="--",
            label=f"UCL / LCL  ({SIGMA}σ, from process data)")
    ax.plot(x, d["LCL"].values, color=C_LCL, lw=LIMIT_LW, ls="--")
    ax.plot(x, d["UWL"].values, color=C_UWL, lw=0.9, ls=":",
            label="Warning limits  (2σ)")
    ax.plot(x, d["LWL"].values, color=C_LWL, lw=0.9, ls=":")
    ax.axhline(p_bar, color=C_CL, lw=LINE_W,
               label=f"p̄ = {p_bar:.4f}")

    # phase divider
    div = p1x[-1] + 0.5
    ax.axvline(div, color="gray", lw=1.0, alpha=0.5)

    # determine y cap
    cap = y_cap if y_cap else d["_p"].quantile(0.99) * 1.15
    ax.set_ylim(0, cap)

    ax.text(div + 0.5, cap * 0.97,
            "Phase II ->", fontsize=8, color="gray", va="top")

    # in-control points
    for ph, col, lbl in [("I",  point_color_oc, "Phase I  (Oct-Nov 2025)"),
                          ("II", point_color_p2, "Phase II (Dec 2025-Jan 2026)")]:
        mask = (d["phase"] == ph).values & ~d["OOC"].values
        ax.scatter(x[mask], d["_p"].values[mask],
                   color=col, s=28, zorder=4, label=lbl, linewidths=0)

    # OOC points — clip above cap with triangle marker
    ooc        = d["OOC"].values
    ooc_vis    = ooc & (d["_p"].values <= cap * 0.98)
    ooc_clip   = ooc & (d["_p"].values >  cap * 0.98)
    ooc_n      = ooc.sum()
    ax.scatter(x[ooc_vis], d["_p"].values[ooc_vis],
               color=C_OOC, s=36, zorder=5,
               label=f"Out of control  (n = {ooc_n})",
               linewidths=0.6, edgecolors="darkred")
    if ooc_clip.any():
        ax.scatter(x[ooc_clip], np.full(ooc_clip.sum(), cap * 0.96),
                   color=C_OOC, s=55, zorder=5, marker="^",
                   linewidths=0.6, edgecolors="darkred")

    ax.plot(x, d["_p"].values, color="gray", lw=0.4, zorder=2, alpha=0.5)

    # x-axis ticks
    wt, wl = _week_ticks(d, dates)
    ax.set_xticks(wt)
    ax.set_xticklabels(wl, rotation=35, ha="right", fontsize=7.5)
    _month_lines(ax, d, x)

    ax.set_xlabel("Date  (each point = one calendar day, nᵢ varies)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.85, ncol=2)

    info = (
        f"p̄  =  {p_bar:.4f}\n"
        f"n̄  =  {int(d['_n'].mean()):,} rides/day\n"
        f"OOC =  {ooc_n} of {len(d)} days"
    )
    ax.text(0.01, 0.97, info, transform=ax.transAxes, fontsize=7.5, va="top",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="gray", alpha=0.85))

    fig.tight_layout()
    _save(fig, fname)

    return p_bar, ooc_n


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — p chart: duration-speed nonconformities
# ═══════════════════════════════════════════════════════════════════════════════

def plot_fig3(daily: pd.DataFrame):
    # need daily count of duration-speed nonconformities specifically
    # make_daily puts total nonconforming in n_nonconform which includes ghosts
    # we need n_ghost separately — make_daily already has n_ghost
    # duration-speed only = n_nonconform - n_ghost
    d = daily.copy()
    d["n_durspeed"] = d["n_nonconform"] - d["n_ghost"]
    _p_chart(
        d,
        n_col       = "n_durspeed",
        n_total_col = "n_rides",
        title       = (
            "Figure 3: p Chart — Daily Fraction Nonconforming (Duration-Speed Type)\n"
            "Rides exceeding 90 min and below 3 mph  |  "
            "Bluebikes October 2025 – January 2026\n"
            "Variable-width control limits derived from process data"
        ),
        ylabel = "Fraction nonconforming  (duration-speed)",
        fname  = "fig3_p_chart_durspeed.png",
        y_cap  = 0.06,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — p chart: ghost rides (no end station)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_fig4(daily: pd.DataFrame):
    _p_chart(
        daily,
        n_col       = "n_ghost",
        n_total_col = "n_rides",
        title       = (
            "Figure 4: p Chart — Daily Ghost Ride Fraction (No End Station Recorded)\n"
            "Bluebikes October 2025 – January 2026\n"
            "Variable-width control limits derived from process data"
        ),
        ylabel         = "Ghost ride fraction",
        fname          = "fig4_p_chart_ghost.png",
        y_cap          = 0.06,
        point_color_oc = "#9467bd",
        point_color_p2 = "#e377c2",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# GENERIC ANOVA — reused for both nonconformity types
# ═══════════════════════════════════════════════════════════════════════════════

def _build_anova_df(df: pd.DataFrame, response_col: str) -> pd.DataFrame:
    a = df.copy()

    a["Membership"] = (
        a["member_casual"].astype(str).str.strip().str.lower()
         .map({"member": "Member", "casual": "Casual"})
    )
    if "rideable_type" in a.columns:
        a["BikeType"] = (
            a["rideable_type"].astype(str).str.strip().str.lower()
             .map({"electric_bike": "Electric", "classic_bike": "Classic",
                   "docked_bike": "Classic"})
        )
    else:
        a["BikeType"] = "Classic"

    a["DayType"] = np.where(a["is_weekend"], "Weekend", "Weekday")
    a["y"]       = a[response_col].astype(float)

    return a.dropna(subset=["Membership", "BikeType", "DayType", "y"])


def _compute_anova_table(a: pd.DataFrame) -> pd.DataFrame:
    y     = a["y"].values
    grand = y.mean()
    N     = len(y)

    def ss_main(col):
        return sum(len(g) * (g.mean() - grand) ** 2
                   for _, g in a.groupby(col)["y"])

    def df_main(col):
        return a[col].nunique() - 1

    def ss_inter(c1, c2):
        cell    = a.groupby([c1, c2])["y"].agg(["mean", "count"])
        ss_cell = sum(r["count"] * (r["mean"] - grand) ** 2
                      for _, r in cell.iterrows())
        return ss_cell - ss_main(c1) - ss_main(c2)

    terms = {
        "Membership (A)": (ss_main("Membership"), df_main("Membership")),
        "Bike type (B)":  (ss_main("BikeType"),   df_main("BikeType")),
        "Day type (C)":   (ss_main("DayType"),     df_main("DayType")),
        "A x B":          (ss_inter("Membership", "BikeType"),
                           df_main("Membership") * df_main("BikeType")),
        "A x C":          (ss_inter("Membership", "DayType"),
                           df_main("Membership") * df_main("DayType")),
        "B x C":          (ss_inter("BikeType",   "DayType"),
                           df_main("BikeType")   * df_main("DayType")),
    }

    ss_total = float(((y - grand) ** 2).sum())
    ss_model = sum(v[0] for v in terms.values())
    df_model = sum(v[1] for v in terms.values())
    ss_error = ss_total - ss_model
    df_error = N - df_model - 1
    ms_error = ss_error / df_error

    rows = []
    for src, (ss, df) in terms.items():
        ss = max(ss, 0.0)   # clamp numerical artifacts to zero
        ms = ss / df
        F  = ms / ms_error
        p  = 1 - stats.f.cdf(F, df, df_error)
        rows.append({"Source": src, "SS": ss, "df": df,
                     "MS": ms, "F": F, "p-value": p})

    rows.append({"Source": "Error", "SS": ss_error, "df": df_error,
                 "MS": ms_error, "F": np.nan, "p-value": np.nan})
    rows.append({"Source": "Total", "SS": ss_total, "df": N - 1,
                 "MS": np.nan, "F": np.nan, "p-value": np.nan})

    return pd.DataFrame(rows)


def _plot_anova(df: pd.DataFrame, response_col: str, fig_prefix: str, type_label: str):
    a     = _build_anova_df(df, response_col)
    table = _compute_anova_table(a)
    grand = a["y"].mean()

    palette = {
        "Member": "#1f77b4", "Casual":   "#ff7f0e",
        "Classic": "#2ca02c", "Electric": "#d62728",
        "Weekday": "#9467bd", "Weekend":  "#8c564b",
    }
    markers = {
        "Member": "o", "Casual": "s",
        "Classic": "o", "Electric": "s",
        "Weekday": "o", "Weekend": "s",
    }

    # ── main effects ──────────────────────────────────────────────────────────
    fig_a, axes = plt.subplots(1, 3, figsize=(13, 4.8),
                               sharey=False, constrained_layout=True)
    factors = [
        ("Membership", "Membership",   ["Member",  "Casual"]),
        ("BikeType",   "Bike type",    ["Classic", "Electric"]),
        ("DayType",    "Day type",     ["Weekday", "Weekend"]),
    ]
    main_colors = ["#1f77b4", "#d62728", "#2ca02c"]

    for ax, (col, lbl, order), color in zip(axes, factors, main_colors):
        grp   = a.groupby(col)["y"]
        means = grp.mean().reindex(order) * 100
        ses   = grp.sem().reindex(order)  * 100

        ax.axhline(grand * 100, color="gray", lw=1.0, ls="--", alpha=0.7,
                   label=f"Grand mean  ({grand*100:.3f}%)")
        ax.errorbar(order, means.values, yerr=ses.values * 1.96,
                    fmt="o-", color=color, markersize=8,
                    capsize=5, capthick=1.3, linewidth=1.8, zorder=3)

        for i, (m, _) in enumerate(zip(means.values, ses.values)):
            ax.annotate(f"{m:.3f}%", (i, m),
                        textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=7.5)

        ax.set_xlabel(lbl)
        ax.set_ylabel("Mean nonconforming (%)" if ax is axes[0] else "")
        ax.set_title(f"Main effect: {lbl}")
        ax.legend(fontsize=7, framealpha=0.8)

    fig_a.suptitle(
        f"Figure {fig_prefix}a: ANOVA Main Effects — {type_label}\n"
        "Bluebikes October 2025 – January 2026  (error bars = 95% CI)",
        fontsize=9
    )
    _save(fig_a, f"fig{fig_prefix}a_anova_main_{response_col}.png")

    # ── interaction effects ───────────────────────────────────────────────────
    interactions = [
        ("Membership", "BikeType", "Membership", "Bike type"),
        ("Membership", "DayType",  "Membership", "Day type"),
        ("BikeType",   "DayType",  "Bike type",  "Day type"),
    ]

    fig_b, axes2 = plt.subplots(1, 3, figsize=(14, 4.8),
                                 sharey=False, constrained_layout=True)

    for ax, (c1, c2, l1, l2) in zip(axes2, interactions):
        cell        = a.groupby([c1, c2])["y"].mean().reset_index()
        cell["pct"] = cell["y"] * 100
        x_vals      = sorted(a[c2].unique())
        x_pos       = {v: i for i, v in enumerate(x_vals)}

        for level in sorted(a[c1].unique()):
            sub       = cell[cell[c1] == level].copy()
            sub["xp"] = sub[c2].map(x_pos)
            sub       = sub.sort_values("xp")
            ax.plot(sub["xp"].values, sub["pct"].values,
                    marker=markers.get(level, "o"),
                    color=palette.get(level, "gray"),
                    label=f"{l1}: {level}",
                    linewidth=1.8, markersize=7)
            for _, row in sub.iterrows():
                ax.annotate(f"{row['pct']:.3f}%",
                            (row["xp"], row["pct"]),
                            textcoords="offset points", xytext=(0, 8),
                            ha="center", fontsize=7)

        ax.axhline(grand * 100, color="gray", lw=1.0, ls="--", alpha=0.6,
                   label="Grand mean")
        ax.set_xticks(list(x_pos.values()))
        ax.set_xticklabels(x_vals)
        ax.set_xlabel(l2)
        ax.set_ylabel("Mean nonconforming (%)" if ax is axes2[0] else "")
        ax.set_title(f"{l1} x {l2}")
        ax.legend(fontsize=7.5, framealpha=0.85)

    fig_b.suptitle(
        f"Figure {fig_prefix}b: ANOVA Interaction Effects — {type_label}\n"
        "Bluebikes October 2025 – January 2026  "
        "(non-parallel lines = interaction present)",
        fontsize=9
    )
    _save(fig_b, f"fig{fig_prefix}b_anova_interaction_{response_col}.png")

    # ── ANOVA table ───────────────────────────────────────────────────────────
    fig_c, ax_t = plt.subplots(figsize=(10, 3.8))
    ax_t.axis("off")

    col_labels = ["Source", "SS", "df", "MS", "F", "p-value"]
    rows_fmt   = []
    for _, row in table.iterrows():
        ss = f"{row['SS']:.6f}" if not np.isnan(row["SS"])    else "-"
        df = f"{int(row['df'])}"
        ms = f"{row['MS']:.6f}"  if not np.isnan(row["MS"])   else "-"
        fv = f"{row['F']:.3f}"   if not np.isnan(row["F"])    else "-"
        pv = ("< 0.001"
              if (not np.isnan(row.get("p-value", np.nan)) and row["p-value"] < 0.001)
              else f"{row['p-value']:.4f}" if not np.isnan(row.get("p-value", np.nan))
              else "-")
        rows_fmt.append([row["Source"], ss, df, ms, fv, pv])

    tbl = ax_t.table(cellText=rows_fmt, colLabels=col_labels,
                     loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1.0, 1.65)

    for j in range(len(col_labels)):
        tbl[(0, j)].set_facecolor("#2c3e50")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")

    n_rows = len(table)
    for j in range(len(col_labels)):
        tbl[(n_rows - 1, j)].set_facecolor("#f0f0f0")
        tbl[(n_rows - 2, j)].set_facecolor("#f5f5f5")

    sig_sources = {"Membership (A)", "Bike type (B)", "Day type (C)",
                   "A x B", "A x C", "B x C"}
    for i, (_, row) in enumerate(table.iterrows(), start=1):
        if (row["Source"] in sig_sources
                and not np.isnan(row.get("p-value", np.nan))
                and row["p-value"] < 0.05):
            for j in range(len(col_labels)):
                tbl[(i, j)].set_facecolor("#eaf4fb")

    ax_t.set_title(
        f"Figure {fig_prefix}c: ANOVA Summary Table — {type_label}\n"
        "Factors: Membership (A), Bike Type (B), Day Type (C)  |  "
        "Blue rows: significant at alpha = 0.05",
        fontsize=9, pad=14
    )
    fig_c.tight_layout()
    _save(fig_c, f"fig{fig_prefix}c_anova_table_{response_col}.png")

    print(f"\n-- ANOVA Table: {type_label} --")
    print(table.to_string(index=False,
                          float_format=lambda v: f"{v:.6f}"
                          if not np.isnan(v) else "-"))


# ═══════════════════════════════════════════════════════════════════════════════
# GENERIC I-MR CHART — daily COUNT of nonconformities
# ═══════════════════════════════════════════════════════════════════════════════

def _imr_chart(
    daily: pd.DataFrame,
    count_col: str,      # column holding the daily COUNT (not fraction)
    fig_num: str,
    title_type: str,     # e.g. "Abnormal Rides" or "Ghost Rides"
    fname: str,
    dot_color: str = "#1f77b4",
    mr_color:  str = "#9467bd",
):
    d      = daily.copy()
    y      = d[count_col].values.astype(float)
    x      = np.arange(len(d))
    dates  = pd.to_datetime(d["date"].values)

    # estimates from full dataset (n > 30, use sample stdev)
    xbar    = y.mean()
    sigma   = y.std(ddof=1)
    mr_full = np.concatenate([[np.nan], np.abs(np.diff(y))])
    mr_bar  = np.nanmean(mr_full)
    D4      = 3.267

    ucl_i  = xbar + SIGMA * sigma
    lcl_i  = max(0.0, xbar - SIGMA * sigma)
    uwl_i  = xbar + 2 * sigma
    lwl_i  = max(0.0, xbar - 2 * sigma)
    ucl_mr = D4 * mr_bar

    ooc_i  = (y > ucl_i) | (y < lcl_i)
    ooc_mr = mr_full > ucl_mr

    fig, (ax_i, ax_mr) = plt.subplots(
        2, 1, figsize=(16, 8),
        gridspec_kw={"height_ratios": [3, 2]},
        sharex=True
    )
    fig.subplots_adjust(hspace=0.08)

    # ── Individuals panel ──────────────────────────────────────────────────────
    ax_i.axhline(ucl_i, color=C_UCL, lw=LIMIT_LW, ls="--",
                 label=f"UCL = {ucl_i:.1f}")
    ax_i.axhline(lcl_i, color=C_LCL, lw=LIMIT_LW, ls="--",
                 label=f"LCL = {lcl_i:.1f}")
    ax_i.axhline(uwl_i, color=C_UWL, lw=0.9, ls=":",
                 label="Warning limits  (2s)")
    ax_i.axhline(lwl_i, color=C_LWL, lw=0.9, ls=":")
    ax_i.axhline(xbar,  color=C_CL,  lw=LINE_W,
                 label=f"Mean = {xbar:.1f}")

    in_ctrl = ~ooc_i
    ax_i.scatter(x[in_ctrl], y[in_ctrl], color=dot_color, s=26,
                 zorder=4, label="Daily count", linewidths=0)
    ax_i.scatter(x[ooc_i],   y[ooc_i],   color=C_OOC,    s=36,
                 zorder=5, label=f"Out of control  (n = {ooc_i.sum()})",
                 edgecolors="darkred", linewidths=0.6)
    ax_i.plot(x, y, color="gray", lw=0.4, alpha=0.5, zorder=2)
    ax_i.set_ylim(bottom=0)
    ax_i.set_ylabel(f"Daily count of {title_type.lower()}")
    ax_i.set_title(
        f"Figure {fig_num}: I-MR Chart — Daily Count of {title_type}\n"
        "Bluebikes October 2025 – January 2026  |  "
        "sigma estimated from sample standard deviation  (n = 124 days)"
    )
    ax_i.legend(fontsize=7.5, loc="upper right", framealpha=0.85, ncol=2)

    info = (
        f"Mean  =  {xbar:.1f}\n"
        f"s      =  {sigma:.1f}\n"
        f"UCL  =  {ucl_i:.1f}\n"
        f"LCL  =  {lcl_i:.1f}"
    )
    ax_i.text(0.01, 0.97, info, transform=ax_i.transAxes, fontsize=7.5,
              va="top",
              bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="gray",
                        alpha=0.85))

    # month lines on individuals panel
    for mo in ALL_MONTHS:
        idx = x[d["month"] == mo]
        if len(idx):
            ax_i.axvline(idx[0] - 0.5, color="gray", lw=0.5, alpha=0.3)

    # ── Moving Range panel ─────────────────────────────────────────────────────
    ax_mr.axhline(ucl_mr, color=C_UCL, lw=LIMIT_LW, ls="--",
                  label=f"UCL_MR = {ucl_mr:.1f}  (D4 x MR-bar, D4 = 3.267)")
    ax_mr.axhline(mr_bar, color=C_CL,  lw=LINE_W,
                  label=f"MR-bar = {mr_bar:.1f}")
    ax_mr.axhline(0,      color=C_LCL, lw=LIMIT_LW, ls="--",
                  label="LCL_MR = 0")

    mr_ok  = ~ooc_mr & ~np.isnan(mr_full)
    mr_bad =  ooc_mr & ~np.isnan(mr_full)
    ax_mr.scatter(x[mr_ok],  mr_full[mr_ok],  color=mr_color, s=22,
                  zorder=4, label="Moving range", linewidths=0)
    ax_mr.scatter(x[mr_bad], mr_full[mr_bad], color=C_OOC,    s=32,
                  zorder=5, label=f"OOC  (n = {mr_bad.sum()})",
                  edgecolors="darkred", linewidths=0.6)
    ax_mr.plot(x, mr_full, color="gray", lw=0.4, alpha=0.5, zorder=2)
    ax_mr.set_ylim(bottom=0, top=ucl_mr * 2.2)
    ax_mr.set_ylabel("Moving range  (MRi)")
    ax_mr.legend(fontsize=7.5, loc="upper right", framealpha=0.85)

    for mo in ALL_MONTHS:
        idx = x[d["month"] == mo]
        if len(idx):
            ax_mr.axvline(idx[0] - 0.5, color="gray", lw=0.5, alpha=0.3)

    # shared x-axis
    wt, wl = _week_ticks(d, dates)
    ax_mr.set_xticks(wt)
    ax_mr.set_xticklabels(wl, rotation=35, ha="right", fontsize=7.5)
    ax_mr.set_xlabel("Date  (each point = one calendar day)")

    # month labels at bottom
    for mo in ALL_MONTHS:
        idx = x[d["month"] == mo]
        if len(idx):
            ax_mr.text(idx[len(idx) // 2], 0,
                       mo.replace(" 2025", "").replace(" 2026", ""),
                       ha="center", fontsize=7.5, color="gray",
                       alpha=0.7, va="bottom")

    fig.tight_layout()
    _save(fig, fname)

    return xbar, sigma, ooc_i.sum(), mr_bad.sum()


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — I-MR: daily count of abnormal rides
# ═══════════════════════════════════════════════════════════════════════════════

def plot_fig5(daily: pd.DataFrame):
    d = daily.copy()
    d["n_durspeed"] = d["n_nonconform"] - d["n_ghost"]
    _imr_chart(
        d,
        count_col  = "n_durspeed",
        fig_num    = "5",
        title_type = "Abnormal Rides (90 min + 3 mph)",
        fname      = "fig5_imr_abnormal.png",
        dot_color  = "#1f77b4",
        mr_color   = "#9467bd",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 6 — I-MR: daily count of ghost rides
# ═══════════════════════════════════════════════════════════════════════════════

def plot_fig6(daily: pd.DataFrame):
    _imr_chart(
        daily,
        count_col  = "n_ghost",
        fig_num    = "6",
        title_type = "Ghost Rides (No End Station)",
        fname      = "fig6_imr_ghost.png",
        dot_color  = "#e377c2",
        mr_color   = "#8c564b",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURES 7 and 8 — ANOVA for each nonconformity type
# ═══════════════════════════════════════════════════════════════════════════════

def plot_fig7(df: pd.DataFrame):
    """ANOVA on abnormal rides (duration-speed) only."""
    d = df.copy()
    d["is_durspeed"] = d["is_ghost"].eq(False) & d["nonconforming"]
    _plot_anova(d, "is_durspeed", "7",
                "Abnormal Rides (90 min + 3 mph)")


def plot_fig8(df: pd.DataFrame):
    """ANOVA on ghost rides only."""
    _plot_anova(df, "is_ghost", "8",
                "Ghost Rides (No End Station)")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 9 — Process capability on daily nonconformity counts
# LSL = 0 per day (zero nonconformities is ideal)
# USL = 5 per month = 5/30 = 0.167 per day
# ═══════════════════════════════════════════════════════════════════════════════

def plot_fig9(daily: pd.DataFrame):
    LSL = 0.0
    USL = 5 / 30

    daily = daily.copy()
    daily["n_durspeed"] = daily["n_nonconform"] - daily["n_ghost"]

    specs = [
        ("n_durspeed", "Abnormal Rides (90 min + 3 mph)", "#1f77b4"),
        ("n_ghost",    "Ghost Rides (No End Station)",    "#e377c2"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

    for ax, (col, label, color) in zip(axes, specs):
        y     = daily[col].values.astype(float)
        mu    = y.mean()
        sigma = y.std(ddof=1)

        Cp  = (USL - LSL) / (6 * sigma)
        Cpu = max((USL - mu)  / (3 * sigma), 0)
        Cpl = max((mu  - LSL) / (3 * sigma), 0)
        Cpk = min(Cpu, Cpl)

        x_hi = max(np.percentile(y, 99) * 1.1, USL * 3)
        xv   = np.linspace(0, x_hi, 800)
        yv   = stats.norm.pdf(xv, mu, sigma)

        ax.fill_between(xv, yv, where=(xv < LSL),
                        color="#d62728", alpha=0.22, label="Below LSL")
        ax.fill_between(xv, yv, where=(xv > USL),
                        color="#ff7f0e", alpha=0.22, label="Above USL")
        ax.fill_between(xv, yv, where=((xv >= LSL) & (xv <= USL)),
                        color="#2ca02c", alpha=0.18, label="In spec")
        ax.plot(xv, yv, color="#222222", lw=1.4)

        ax.axvline(LSL, color="#d62728", lw=1.6, ls="--",
                   label=f"LSL = 0 rides/day")
        ax.axvline(USL, color="#ff7f0e", lw=1.6, ls="--",
                   label=f"USL = {USL:.3f} rides/day  (5/month)")
        ax.axvline(mu,  color=color, lw=1.6,
                   label=f"Mean = {mu:.1f} rides/day")

        ax.set_xlabel("Daily nonconformity count")
        ax.set_ylabel("Probability density")
        ax.set_title(label)
        ax.legend(fontsize=7.5, framealpha=0.85)

        cap_txt = (
            f"n      =  {len(y)} days\n"
            f"Mean =  {mu:.1f}\n"
            f"s       =  {sigma:.1f}\n"
            f"Cp   =  {Cp:.4f}\n"
            f"Cpk =  {Cpk:.4f}\n"
            f"Cpu =  {Cpu:.4f}\n"
            f"Cpl  =  {Cpl:.4f}"
        )
        ax.text(0.97, 0.97, cap_txt, transform=ax.transAxes, fontsize=8,
                va="top", ha="right",
                bbox=dict(boxstyle="round,pad=0.5", fc="white",
                          ec="gray", alpha=0.9))

        print(f"\n-- Capability: {label} --")
        print(f"   Mean={mu:.2f}  s={sigma:.2f}  "
              f"Cp={Cp:.4f}  Cpk={Cpk:.4f}  "
              f"Cpu={Cpu:.4f}  Cpl={Cpl:.4f}")

    fig.suptitle(
        "Figure 9: Process Capability Analysis -- Daily Nonconformity Count\n"
        "Bluebikes October 2025 - January 2026  |  "
        "LSL = 0 rides/day,  USL = 5 rides/month (0.167/day)",
        fontsize=9
    )
    _save(fig, "fig9_capability.png")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Loading data ...")
    df    = load_all_data(verbose=True)
    daily = make_daily(df)

    print("\nFigure 3 -- p chart (abnormal rides) ...")
    plot_fig3(daily)

    print("Figure 4 -- p chart (ghost rides) ...")
    plot_fig4(daily)

    print("Figure 5 -- I-MR (abnormal ride count) ...")
    plot_fig5(daily)

    print("Figure 6 -- I-MR (ghost ride count) ...")
    plot_fig6(daily)

    print("Figures 7a/7b/7c -- ANOVA (abnormal rides) ...")
    plot_fig7(df)

    print("Figures 8a/8b/8c -- ANOVA (ghost rides) ...")
    plot_fig8(df)

    print("Figure 9 -- Capability ...")
    plot_fig9(daily)

    print("\nAll figures saved to:", OUTPUT_DIR)