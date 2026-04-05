"""
verify_numbers.py
Verifies specific numbers cited in the report.
Run: python src/verify_numbers.py
"""

import pandas as pd
import numpy as np
import zipfile, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import FILES
from data_cleaning import load_all_data

print("Loading data...")
df = load_all_data(verbose=False)

print("\n========== KEY NUMBERS FOR REPORT ==========")

# Mean ride duration
mean_dur = df['duration_min'].mean()
median_dur = df['duration_min'].median()
print(f"\nMean ride duration:   {mean_dur:.2f} min  ({mean_dur:.0f}:{int((mean_dur % 1)*60):02d})")
print(f"Median ride duration: {median_dur:.2f} min ({median_dur:.0f}:{int((median_dur % 1)*60):02d})")

# UCL/LCL from process (3-sigma on individual ride duration)
mu    = df['duration_min'].mean()
sigma = df['duration_min'].std()
ucl   = mu + 3 * sigma
lcl   = max(mu - 3 * sigma, 0)
print(f"\nIndividual ride duration (if using IMR-style):")
print(f"  μ = {mu:.2f} min, σ = {sigma:.2f} min")
print(f"  UCL (μ+3σ) = {ucl:.2f} min")
print(f"  LCL (μ-3σ) = {lcl:.2f} min  (floored at 0)")

# Rides exceeding 24 hours (1440 min)
over_24hr = df[df['duration_min'] >= 1439]
print(f"\nRides >= 23:59 (max fee rides): {len(over_24hr):,}")
print(f"Rides >= 1440 min (full 24hr+): {(df['duration_min'] >= 1440).sum():,}")

# Rides at exactly max duration
max_dur = df['duration_min'].max()
print(f"Max duration in data: {max_dur:.2f} min ({max_dur/60:.1f} hrs)")
at_max = df[df['duration_min'] >= max_dur - 1]
print(f"Rides within 1 min of max: {len(at_max):,}")

# Ghost rides
n_ghost = df['is_ghost'].sum()
n_total = len(df)
print(f"\nGhost rides (>60 min AND <3 mph): {n_ghost:,} ({n_ghost/n_total*100:.2f}%)")

# Short rides
n_short = df['is_short'].sum()
print(f"Short rides (<2 min):             {n_short:,} ({n_short/n_total*100:.2f}%)")

# Member vs casual
members = df[df['member_casual'] == 'member']
casuals = df[df['member_casual'] == 'casual']
print(f"\nMember rides:  {len(members):,} ({len(members)/n_total*100:.1f}%)")
print(f"Casual rides:  {len(casuals):,} ({len(casuals)/n_total*100:.1f}%)")

# Ghost by membership
m_ghost = members['is_ghost'].sum()
c_ghost = casuals['is_ghost'].sum()
print(f"\nMember ghost rides: {m_ghost:,} ({m_ghost/len(members)*100:.2f}%)")
print(f"Casual ghost rides: {c_ghost:,} ({c_ghost/len(casuals)*100:.2f}%)")

# Financial impact
RATE_AFTER_30 = 0.25   # per minute after 30 min
BASE_FARE     = 2.95
MAX_FEE       = 1200.0

print(f"\n========== FINANCIAL IMPACT — DETAILED BREAKDOWN ==========")

def calc_charges(rides):
    r = rides.copy()
    r['excess_min'] = (r['duration_min'] - 30).clip(lower=0)
    r['charge']     = (BASE_FARE + r['excess_min'] * RATE_AFTER_30).clip(upper=MAX_FEE)
    return r

# 1. Strict ghost rides (>60 min AND <3 mph)
ghost_df = calc_charges(df[df['is_ghost']])
print(f"\n── Strict ghost rides (>60 min AND speed <3 mph) ──")
print(f"  Count:               {len(ghost_df):,}")
print(f"  Total charges:       ${ghost_df['charge'].sum():>12,.0f}")
print(f"  Avg charge/ride:     ${ghost_df['charge'].mean():>8.2f}")
print(f"  Hits $1,200 max:     {(ghost_df['charge'] >= MAX_FEE).sum():,}")

# 2. All rides >60 min regardless of speed
over60_df = calc_charges(df[df['duration_min'] > 60])
print(f"\n── All rides >60 min (broad definition) ──")
print(f"  Count:               {len(over60_df):,}")
print(f"  Total charges:       ${over60_df['charge'].sum():>12,.0f}")
print(f"  Avg charge/ride:     ${over60_df['charge'].mean():>8.2f}")
print(f"  Hits $1,200 max:     {(over60_df['charge'] >= MAX_FEE).sum():,}")

# 3. Casual riders >60 min (most likely to be unaware of docking protocol)
casual_over60 = calc_charges(df[(df['duration_min'] > 60) & (df['member_casual'] == 'casual')])
print(f"\n── Casual riders >60 min ──")
print(f"  Count:               {len(casual_over60):,}")
print(f"  Total charges:       ${casual_over60['charge'].sum():>12,.0f}")
print(f"  Avg charge/ride:     ${casual_over60['charge'].mean():>8.2f}")
print(f"  Hits $1,200 max:     {(casual_over60['charge'] >= MAX_FEE).sum():,}")

# 4. Member riders >60 min
member_over60 = calc_charges(df[(df['duration_min'] > 60) & (df['member_casual'] == 'member')])
print(f"\n── Member riders >60 min ──")
print(f"  Count:               {len(member_over60):,}")
print(f"  Total charges:       ${member_over60['charge'].sum():>12,.0f}")
print(f"  Avg charge/ride:     ${member_over60['charge'].mean():>8.2f}")
print(f"  Hits $1,200 max:     {(member_over60['charge'] >= MAX_FEE).sum():,}")

# 5. Ghost rides by month
print(f"\n── Ghost ride charges by month ──")
ghost_monthly = calc_charges(df[df['is_ghost']]).groupby('month').agg(
    count        = ('charge', 'count'),
    total_charge = ('charge', 'sum'),
    avg_charge   = ('charge', 'mean'),
).reindex(['October 2025', 'November 2025', 'December 2025', 'January 2026'])
print(ghost_monthly.to_string())

# 6. Duration buckets — where do charges accumulate?
print(f"\n── Ghost rides by duration bucket ──")
bins   = [60, 120, 180, 360, 720, 1440, float('inf')]
labels = ['60–120 min', '2–3 hrs', '3–6 hrs', '6–12 hrs', '12–24 hrs', '>24 hrs']
ghost_df['dur_bucket'] = pd.cut(ghost_df['duration_min'], bins=bins, labels=labels)
bucket_stats = ghost_df.groupby('dur_bucket', observed=True).agg(
    count        = ('charge', 'count'),
    total_charge = ('charge', 'sum'),
    avg_charge   = ('charge', 'mean'),
    avg_duration = ('duration_min', 'mean'),
)
print(bucket_stats.to_string())

# 7. Summary range for report
print(f"\n── SUMMARY RANGE FOR REPORT ──")
print(f"  Conservative (strict ghost, >60min + <3mph): ${ghost_df['charge'].sum():,.0f}")
print(f"  Broad        (all rides >60 min):            ${over60_df['charge'].sum():,.0f}")
print(f"  Casual only  (>60 min, casual riders):       ${casual_over60['charge'].sum():,.0f}")