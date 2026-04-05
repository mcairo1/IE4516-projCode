"""
diagnostics.py
Run this first — prints summary stats and saves distribution plots.
Share the console output so we can justify spec limits.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import FILES, OUTPUT_DIR

# ── Haversine distance (km) ───────────────────────────────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return R * 2 * np.arcsin(np.sqrt(a))

# ── Load & engineer features ──────────────────────────────────────────────────
def load_and_engineer(path):
    # Handle Mac ZIPs that contain __MACOSX metadata folders
    if path.endswith('.zip'):
        import zipfile
        with zipfile.ZipFile(path) as z:
            csv_files = [f for f in z.namelist() if f.endswith('.csv') and not f.startswith('__MACOSX')]
            if not csv_files:
                raise ValueError(f"No CSV found in {path}")
            with z.open(csv_files[0]) as f:
                df = pd.read_csv(f)
    else:
        df = pd.read_csv(path)
    df['started_at'] = pd.to_datetime(df['started_at'], errors='coerce')
    df['ended_at']   = pd.to_datetime(df['ended_at'],   errors='coerce')
    df = df.dropna(subset=['started_at', 'ended_at'])

    df['duration_min'] = (df['ended_at'] - df['started_at']).dt.total_seconds() / 60

    # Check what lat/lon columns are actually named — print them
    print("  Columns:", df.columns.tolist())

    # Attempt distance calc — adjust col names below if needed
    lat_cols = [c for c in df.columns if 'lat' in c.lower()]
    lon_cols = [c for c in df.columns if 'lng' in c.lower() or 'lon' in c.lower()]
    print(f"  Lat cols found: {lat_cols}")
    print(f"  Lon cols found: {lon_cols}")

    if len(lat_cols) >= 2 and len(lon_cols) >= 2:
        start_lat, end_lat = lat_cols[0], lat_cols[1]
        start_lon, end_lon = lon_cols[0], lon_cols[1]
        df['distance_km'] = haversine(
            df[start_lat], df[start_lon],
            df[end_lat],   df[end_lon]
        )
        df['speed_mph'] = (df['distance_km'] * 0.621371) / (df['duration_min'] / 60)
    else:
        df['distance_km'] = np.nan
        df['speed_mph']   = np.nan
        print("  WARNING: lat/lon columns not found — distance/speed will be NaN")

    return df

# ── Run diagnostics ───────────────────────────────────────────────────────────
all_dfs = []
for label, path in FILES.items():
    print(f"\nLoading {label}...")
    df = load_and_engineer(path)
    df['month'] = label
    all_dfs.append(df)

combined = pd.concat(all_dfs, ignore_index=True)

# Filter out clearly bad rows for stats
valid = combined[(combined['duration_min'] > 0) & (combined['duration_min'] < 1440)]  # < 24hrs

print("\n\n========== DURATION (minutes) ==========")
print(valid['duration_min'].describe(percentiles=[.01,.05,.25,.5,.75,.90,.95,.99]))

print("\n========== SPEED (mph) ==========")
sp = valid[valid['speed_mph'].notna() & np.isfinite(valid['speed_mph']) & (valid['speed_mph'] > 0)]
print(sp['speed_mph'].describe(percentiles=[.01,.05,.25,.5,.75,.90,.95,.99]))

print("\n========== DISTANCE (km) ==========")
print(valid['distance_km'].describe(percentiles=[.01,.05,.25,.5,.75,.90,.95,.99]))

print("\n========== RIDE COUNTS BY MONTH ==========")
print(combined.groupby('month').size())

print("\n========== GHOST RIDE SUSPECTS (duration > 60 min) ==========")
ghosts = valid[valid['duration_min'] > 60]
print(f"  Count: {len(ghosts):,} ({len(ghosts)/len(valid)*100:.2f}% of rides)")
if 'speed_mph' in ghosts.columns:
    slow_ghosts = ghosts[ghosts['speed_mph'] < 3]
    print(f"  Of those, speed < 3 mph: {len(slow_ghosts):,} ({len(slow_ghosts)/len(ghosts)*100:.1f}%)")

print("\n========== VERY SHORT RIDES (duration < 2 min) ==========")
short = valid[valid['duration_min'] < 2]
print(f"  Count: {len(short):,} ({len(short)/len(valid)*100:.2f}% of rides)")

# ── Plots ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Bluebikes Distribution Diagnostics', fontsize=13, fontweight='bold')

# Duration histogram
dur_plot = valid[valid['duration_min'] <= 120]  # zoom into 0-120 min
axes[0].hist(dur_plot['duration_min'], bins=200, color='steelblue', alpha=0.7, edgecolor='none')
axes[0].axvline(60, color='red', linestyle='--', label='60 min (Bluebikes claim)')
axes[0].set_xlabel('Duration (minutes)')
axes[0].set_ylabel('Count')
axes[0].set_title('Trip Duration Distribution (0–120 min)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Speed histogram
if sp is not None and len(sp) > 0:
    spd_plot = sp[sp['speed_mph'] <= 30]
    axes[1].hist(spd_plot['speed_mph'], bins=200, color='darkorange', alpha=0.7, edgecolor='none')
    axes[1].axvline(3, color='red', linestyle='--', label='3 mph (ghost threshold?)')
    axes[1].set_xlabel('Speed (mph)')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Trip Speed Distribution (0–30 mph)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
else:
    axes[1].text(0.5, 0.5, 'Speed data not available\n(lat/lon columns missing)',
                 ha='center', va='center', transform=axes[1].transAxes)

plt.tight_layout()
out = os.path.join(OUTPUT_DIR, 'diagnostics_distributions.png')
plt.savefig(out, dpi=150)
plt.show()
print(f"\nSaved plot: {out}")