"""
bimodal_check.py
Checks for bimodal distributions and daily nonconformity patterns.
Run: python src/bimodal_check.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import zipfile, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import FILES, OUTPUT_DIR

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return R * 2 * np.arcsin(np.sqrt(a))

def load(path):
    with zipfile.ZipFile(path) as z:
        csv_name = [f for f in z.namelist() if f.endswith('.csv') and not f.startswith('__MACOSX')][0]
        with z.open(csv_name) as f:
            df = pd.read_csv(f)
    df['started_at']   = pd.to_datetime(df['started_at'], errors='coerce')
    df['ended_at']     = pd.to_datetime(df['ended_at'],   errors='coerce')
    df                 = df.dropna(subset=['started_at','ended_at','start_lat','start_lng','end_lat','end_lng'])
    df['duration_min'] = (df['ended_at'] - df['started_at']).dt.total_seconds() / 60
    df['distance_km']  = haversine(df['start_lat'], df['start_lng'], df['end_lat'], df['end_lng'])
    df['speed_mph']    = (df['distance_km'] * 0.621371) / (df['duration_min'] / 60)
    df['date']         = df['started_at'].dt.date
    df['dow']          = df['started_at'].dt.day_name()
    df['is_weekend']   = df['started_at'].dt.dayofweek >= 5
    df['is_ghost']     = (df['duration_min'] > 60) & (df['speed_mph'] < 3)
    df['is_short']     = df['duration_min'] < 2
    df['nonconforming']= df['is_ghost'] | df['is_short']
    return df

# ── Load all data ─────────────────────────────────────────────────────────────
print("Loading data...")
all_dfs = []
for label, path in FILES.items():
    df = load(path)
    df['month'] = label
    all_dfs.append(df)
    print(f"  {label}: {len(df):,} rides")

combined = pd.concat(all_dfs, ignore_index=True)
valid    = combined[(combined['duration_min'] > 0) & (combined['duration_min'] < 1440)
                  & np.isfinite(combined['speed_mph']) & (combined['speed_mph'] > 0)]

# ── Daily aggregation ─────────────────────────────────────────────────────────
daily = valid.groupby('date').agg(
    total        = ('ride_id',       'count'),
    n_ghost      = ('is_ghost',      'sum'),
    n_short      = ('is_short',      'sum'),
    n_nonconform = ('nonconforming', 'sum'),
    is_weekend   = ('is_weekend',    'first'),
    dow          = ('dow',           'first')
).reset_index()
daily['p_nonconform'] = daily['n_nonconform'] / daily['total']

print("\n========== DAILY NONCONFORMITY COUNT ==========")
print(daily['n_nonconform'].describe(percentiles=[.25,.5,.75,.90,.95]))
print(f"\nWeekend avg nonconformities/day: {daily[daily['is_weekend']]['n_nonconform'].mean():.1f}")
print(f"Weekday avg nonconformities/day: {daily[~daily['is_weekend']]['n_nonconform'].mean():.1f}")
print(f"\nWeekend avg fraction nonconforming: {daily[daily['is_weekend']]['p_nonconform'].mean():.4f}")
print(f"Weekday avg fraction nonconforming: {daily[~daily['is_weekend']]['p_nonconform'].mean():.4f}")

# ── Plots ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle('Bimodal Investigation — Bluebikes', fontsize=13, fontweight='bold')

# 1. Distance distribution
ax = axes[0, 0]
dist = valid[valid['distance_km'] <= 10]
ax.hist(dist['distance_km'], bins=200, color='steelblue', alpha=0.7, edgecolor='none')
ax.set_title('Distance distribution (0–10 km)')
ax.set_xlabel('Distance (km)')
ax.set_ylabel('Count')
ax.grid(True, alpha=0.3)

# 2. Distance — loop vs non-loop
ax = axes[0, 1]
loop     = valid[valid['distance_km'] < 0.1]
non_loop = valid[(valid['distance_km'] >= 0.1) & (valid['distance_km'] <= 10)]
ax.hist(non_loop['distance_km'], bins=150, color='steelblue', alpha=0.6, label='Point-to-point', edgecolor='none')
ax.hist(loop['distance_km'],     bins=20,  color='coral',     alpha=0.8, label='Loop (< 0.1 km)', edgecolor='none')
ax.set_title('Distance — loop vs point-to-point')
ax.set_xlabel('Distance (km)')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
print(f"\nLoop rides (distance < 0.1 km): {len(loop):,} ({len(loop)/len(valid)*100:.2f}%)")

# 3. Daily nonconformity COUNT histogram — the one you saw in Excel
ax = axes[0, 2]
ax.hist(daily['n_nonconform'], bins=40, color='darkorange', alpha=0.7, edgecolor='none')
ax.set_title('Daily nonconformity count — bimodal?')
ax.set_xlabel('Nonconformities per day')
ax.set_ylabel('Number of days')
ax.grid(True, alpha=0.3)

# 4. Daily nonconformity COUNT — weekday vs weekend overlay
ax = axes[1, 0]
ax.hist(daily[~daily['is_weekend']]['n_nonconform'], bins=30, color='steelblue',  alpha=0.6, label='Weekday', edgecolor='none')
ax.hist(daily[ daily['is_weekend']]['n_nonconform'], bins=30, color='darkorange', alpha=0.6, label='Weekend', edgecolor='none')
ax.set_title('Daily nonconformities — weekday vs weekend')
ax.set_xlabel('Nonconformities per day')
ax.set_ylabel('Number of days')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# 5. Daily fraction nonconforming over time
ax = axes[1, 1]
daily_sorted = daily.sort_values('date')
colors = ['darkorange' if w else 'steelblue' for w in daily_sorted['is_weekend']]
ax.bar(range(len(daily_sorted)), daily_sorted['p_nonconform'], color=colors, alpha=0.7, width=1.0)
ax.set_title('Daily fraction nonconforming over time')
ax.set_xlabel('Day index')
ax.set_ylabel('Fraction nonconforming')
ax.grid(True, alpha=0.3)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color='steelblue', label='Weekday'), Patch(color='darkorange', label='Weekend')], fontsize=9)

# 6. Nonconformities by day of week
ax = axes[1, 2]
dow_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
dow_avg   = daily.groupby('dow')['n_nonconform'].mean().reindex(dow_order)
bar_colors = ['steelblue']*5 + ['darkorange']*2
ax.bar(dow_order, dow_avg.values, color=bar_colors, alpha=0.8)
ax.set_title('Avg nonconformities by day of week')
ax.set_xlabel('Day')
ax.set_ylabel('Avg nonconformities')
ax.tick_params(axis='x', rotation=30)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
out = os.path.join(OUTPUT_DIR, 'bimodal_check.png')
plt.savefig(out, dpi=150)
plt.show()
print(f"\nSaved: {out}")