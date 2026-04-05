"""
data_cleaning.py
Loads raw zip files, engineers features, flags nonconforming rides.
All other scripts import load_all_data() from here.
"""

import pandas as pd
import numpy as np
import zipfile
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import FILES, OUTPUT_DIR, LSL_DURATION, USL_DURATION, LSL_SPEED, USL_SPEED

# ── Haversine distance ────────────────────────────────────────────────────────
def haversine_km(lat1, lon1, lat2, lon2):
    """Straight-line surface distance between two lat/lon points in km."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2)**2
    return R * 2 * np.arcsin(np.sqrt(a))

# ── Single-file loader ────────────────────────────────────────────────────────
def _load_zip(path: str) -> pd.DataFrame:
    """Read a single Bluebikes ZIP, handling macOS __MACOSX metadata."""
    with zipfile.ZipFile(path) as z:
        csv_files = [f for f in z.namelist()
                     if f.endswith('.csv') and not f.startswith('__MACOSX')]
        if not csv_files:
            raise ValueError(f"No CSV found in {path}")
        with z.open(csv_files[0]) as f:
            return pd.read_csv(f)

# ── Feature engineering ───────────────────────────────────────────────────────
def _engineer(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Parse timestamps, compute distance/duration/speed, flag nonconforming."""

    df = df.copy()
    df['month'] = label

    # Timestamps
    df['started_at'] = pd.to_datetime(df['started_at'], errors='coerce')
    df['ended_at']   = pd.to_datetime(df['ended_at'],   errors='coerce')
    df = df.dropna(subset=['started_at', 'ended_at',
                            'start_lat', 'start_lng',
                            'end_lat',   'end_lng'])

    # Time features
    df['date']         = df['started_at'].dt.date
    df['hour']         = df['started_at'].dt.hour
    df['dow']          = df['started_at'].dt.day_name()
    df['is_weekend']   = df['started_at'].dt.dayofweek >= 5

    # Duration
    df['duration_min'] = (df['ended_at'] - df['started_at']).dt.total_seconds() / 60

    # Distance (Haversine — straight line, so a lower bound on true distance)
    df['distance_km']  = haversine_km(
        df['start_lat'], df['start_lng'],
        df['end_lat'],   df['end_lng']
    )
    df['distance_mi']  = df['distance_km'] * 0.621371

    # Speed — only meaningful if duration > 0
    df['speed_mph'] = np.where(
        df['duration_min'] > 0,
        df['distance_mi'] / (df['duration_min'] / 60),
        np.nan
    )

    # ── Nonconformity flags ───────────────────────────────────────────────────
    # Ghost ride: bike left unreturned, billing continues past 60 min
    # Requires BOTH conditions to avoid flagging long leisure rides at speed
    df['is_ghost'] = (
        (df['duration_min'] > USL_DURATION) &
        (df['speed_mph']    < LSL_SPEED)
    )

    # Dock error / immediate return (suspicious sub-2-min rides)
    df['is_short'] = df['duration_min'] < LSL_DURATION

    # Loop ride: returned to same station (valid, but flagged for awareness)
    df['is_loop']  = df['distance_km'] < 0.1

    # Overall nonconforming: ghost OR short
    # (loop rides are NOT counted as nonconforming — they are valid rides)
    df['nonconforming'] = df['is_ghost'] | df['is_short']

    return df

# ── Public API ────────────────────────────────────────────────────────────────
def load_all_data(verbose: bool = True) -> pd.DataFrame:
    """
    Load and clean all months defined in config.FILES.
    Returns a single combined DataFrame with all engineered columns.
    """
    dfs = []
    for label, path in FILES.items():
        if verbose:
            print(f"  Loading {label}...")
        raw   = _load_zip(path)
        n_raw = len(raw)

        # Count missing before cleaning
        missing_ts  = raw[['started_at','ended_at']].isnull().any(axis=1).sum()
        missing_loc = raw[['start_lat','start_lng','end_lat','end_lng']].isnull().any(axis=1).sum()

        cleaned = _engineer(raw, label)
        n = len(cleaned)
        n_dropped = n_raw - n
        ng = cleaned['is_ghost'].sum()
        ns = cleaned['is_short'].sum()

        if verbose:
            print(f"    Raw rows:            {n_raw:>7,}")
            print(f"    Missing timestamps:  {missing_ts:>7,}  ({missing_ts/n_raw*100:.2f}%)")
            print(f"    Missing location:    {missing_loc:>7,}  ({missing_loc/n_raw*100:.2f}%)")
            print(f"    Total dropped:       {n_dropped:>7,}  ({n_dropped/n_raw*100:.2f}%)")
            print(f"    Clean rows:          {n:>7,}")
            print(f"    Ghost rides:         {ng:>7,}  ({ng/n*100:.2f}%)")
            print(f"    Short rides:         {ns:>7,}  ({ns/n*100:.2f}%)")
        dfs.append(cleaned)

    combined = pd.concat(dfs, ignore_index=True)

    if verbose:
        n = len(combined)
        nc = combined['nonconforming'].sum()
        print(f"\n  Total: {n:,} rides | nonconforming: {nc:,} ({nc/n*100:.2f}%)")

    return combined


def make_daily(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate ride-level data to daily summaries for control charting.
    Returns one row per day with counts, fractions, and averages.
    """
    daily = df.groupby('date').agg(
        n_rides      = ('ride_id',       'count'),
        n_ghost      = ('is_ghost',      'sum'),
        n_short      = ('is_short',      'sum'),
        n_nonconform = ('nonconforming', 'sum'),
        n_member     = ('member_casual', lambda x: (x == 'member').sum()),
        avg_duration = ('duration_min',  'mean'),
        avg_speed    = ('speed_mph',     'mean'),
        avg_distance = ('distance_km',   'mean'),
        is_weekend   = ('is_weekend',    'first'),
        dow          = ('dow',           'first'),
        month        = ('month',         'first'),
    ).reset_index()

    daily['p_nonconform'] = daily['n_nonconform'] / daily['n_rides']
    daily['p_ghost']      = daily['n_ghost']      / daily['n_rides']
    daily['p_short']      = daily['n_short']      / daily['n_rides']
    daily['p_member']     = daily['n_member']      / daily['n_rides']
    daily['date']         = pd.to_datetime(daily['date'])

    return daily.sort_values('date').reset_index(drop=True)


if __name__ == '__main__':
    print("Running data_cleaning.py standalone — sanity check\n")
    df    = load_all_data(verbose=True)
    daily = make_daily(df)

    print("\n── Ride-level sample ──")
    print(df[['ride_id', 'duration_min', 'distance_km', 'speed_mph',
              'is_ghost', 'is_short', 'nonconforming']].head(10).to_string(index=False))

    print("\n── Daily summary sample ──")
    print(daily[['date', 'n_rides', 'n_nonconform', 'p_nonconform',
                 'avg_duration', 'avg_speed']].head(10).to_string(index=False))