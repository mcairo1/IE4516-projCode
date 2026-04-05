"""
supporting_analysis.py
Produces evidence to support ghost ride attribution claims.

Outputs:
  1. Top stations by ghost ride rate + count
  2. Electric vs classic bike ghost rate comparison
  3. Ghost rides by hour of day
  4. Ghost rides by day of week
  5. Repeat ghost stations (same station start AND end)
  6. Summary stats printed to console

Run: python src/supporting_analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OUTPUT_DIR
from data_cleaning import load_all_data

print("Loading data...")
df = load_all_data(verbose=False)

# Only work with rides that have station info
df_st = df.dropna(subset=['start_station_name', 'end_station_name'])
print(f"  Rides with station info: {len(df_st):,} / {len(df):,}")

ghosts = df_st[df_st['is_ghost']].copy()
shorts = df_st[df_st['is_short']].copy()

# ═══════════════════════════════════════════════════════════════════════════════
# 1. TOP STATIONS BY GHOST RIDE RATE
# ═══════════════════════════════════════════════════════════════════════════════
print("\n── Top stations by ghost ride rate ──")

station_stats = df_st.groupby('start_station_name').agg(
    total_rides  = ('ride_id',   'count'),
    ghost_rides  = ('is_ghost',  'sum'),
    short_rides  = ('is_short',  'sum'),
).reset_index()

# Only stations with enough volume to be meaningful
station_stats = station_stats[station_stats['total_rides'] >= 100]
station_stats['ghost_rate'] = station_stats['ghost_rides'] / station_stats['total_rides']
station_stats['short_rate'] = station_stats['short_rides'] / station_stats['total_rides']

top_ghost = station_stats.nlargest(15, 'ghost_rate')
top_ghost_count = station_stats.nlargest(15, 'ghost_rides')

print("\nTop 15 stations by GHOST RATE (min 100 rides):")
print(top_ghost[['start_station_name', 'total_rides', 'ghost_rides', 'ghost_rate']]
      .to_string(index=False))

print("\nTop 15 stations by GHOST COUNT:")
print(top_ghost_count[['start_station_name', 'total_rides', 'ghost_rides', 'ghost_rate']]
      .to_string(index=False))

# ═══════════════════════════════════════════════════════════════════════════════
# 2. ELECTRIC VS CLASSIC BIKE
# ═══════════════════════════════════════════════════════════════════════════════
print("\n── Electric vs Classic bike ghost rates ──")

bike_stats = df_st.groupby('rideable_type').agg(
    total  = ('ride_id',  'count'),
    ghost  = ('is_ghost', 'sum'),
    short  = ('is_short', 'sum'),
).reset_index()
bike_stats['ghost_rate'] = bike_stats['ghost'] / bike_stats['total']
bike_stats['short_rate'] = bike_stats['short'] / bike_stats['total']
print(bike_stats.to_string(index=False))

# ═══════════════════════════════════════════════════════════════════════════════
# 3. GHOST RIDES BY HOUR OF DAY
# ═══════════════════════════════════════════════════════════════════════════════
print("\n── Ghost rides by hour of day ──")

hourly = df_st.groupby('hour').agg(
    total = ('ride_id',  'count'),
    ghost = ('is_ghost', 'sum'),
).reset_index()
hourly['ghost_rate'] = hourly['ghost'] / hourly['total']
print(hourly.to_string(index=False))

# ═══════════════════════════════════════════════════════════════════════════════
# 4. GHOST RIDES BY DAY OF WEEK
# ═══════════════════════════════════════════════════════════════════════════════
print("\n── Ghost rides by day of week ──")

dow_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
dow_stats = df_st.groupby('dow').agg(
    total = ('ride_id',  'count'),
    ghost = ('is_ghost', 'sum'),
).reindex(dow_order).reset_index()
dow_stats['ghost_rate'] = dow_stats['ghost'] / dow_stats['total']
print(dow_stats.to_string(index=False))

# ═══════════════════════════════════════════════════════════════════════════════
# 5. LOOP GHOST RIDES (start station == end station)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n── Loop ghost rides (same start & end station) ──")

ghosts['is_loop_station'] = ghosts['start_station_name'] == ghosts['end_station_name']
loop_ghost_pct = ghosts['is_loop_station'].mean() * 100
print(f"  Ghost rides where start==end station: {ghosts['is_loop_station'].sum():,} ({loop_ghost_pct:.1f}%)")
print("  (These are most likely true docking failures — bike returned to same dock)")

# ═══════════════════════════════════════════════════════════════════════════════
# 6. MEMBER VS CASUAL GHOST RATE
# ═══════════════════════════════════════════════════════════════════════════════
print("\n── Member vs Casual ghost rates ──")

mem_stats = df_st.groupby('member_casual').agg(
    total = ('ride_id',  'count'),
    ghost = ('is_ghost', 'sum'),
    short = ('is_short', 'sum'),
).reset_index()
mem_stats['ghost_rate'] = mem_stats['ghost'] / mem_stats['total']
mem_stats['short_rate'] = mem_stats['short'] / mem_stats['total']
print(mem_stats.to_string(index=False))

# ═══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Supporting Evidence — Ghost Ride Attribution Analysis', fontsize=14, fontweight='bold')

# Plot 1: Top 15 stations by ghost rate
ax = axes[0, 0]
top15 = top_ghost.sort_values('ghost_rate')
bars = ax.barh(top15['start_station_name'], top15['ghost_rate'] * 100,
               color='steelblue', alpha=0.8)
ax.set_xlabel('Ghost ride rate (%)')
ax.set_title('Top 15 stations by ghost rate\n(min 100 rides)')
ax.tick_params(axis='y', labelsize=7)
ax.grid(True, alpha=0.3, axis='x')
overall_ghost_rate = ghosts.shape[0] / df_st.shape[0] * 100
ax.axvline(overall_ghost_rate, color='red', linestyle='--',
           linewidth=1.2, label=f'Overall avg ({overall_ghost_rate:.2f}%)')
ax.legend(fontsize=8)

# Plot 2: Top 15 stations by ghost count
ax = axes[0, 1]
top15c = top_ghost_count.sort_values('ghost_rides')
ax.barh(top15c['start_station_name'], top15c['ghost_rides'],
        color='darkorange', alpha=0.8)
ax.set_xlabel('Ghost ride count')
ax.set_title('Top 15 stations by ghost count\n(min 100 rides)')
ax.tick_params(axis='y', labelsize=7)
ax.grid(True, alpha=0.3, axis='x')

# Plot 3: Electric vs Classic
ax = axes[0, 2]
bike_types = bike_stats['rideable_type'].tolist()
ghost_rates = (bike_stats['ghost_rate'] * 100).tolist()
colors = ['steelblue', 'darkorange', 'green'][:len(bike_types)]
bars = ax.bar(bike_types, ghost_rates, color=colors, alpha=0.8, width=0.5)
for bar, val in zip(bars, ghost_rates):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f'{val:.2f}%', ha='center', va='bottom', fontsize=10)
ax.set_ylabel('Ghost ride rate (%)')
ax.set_title('Ghost rate by bike type')
ax.grid(True, alpha=0.3, axis='y')

# Plot 4: By hour of day
ax = axes[1, 0]
ax.bar(hourly['hour'], hourly['ghost_rate'] * 100, color='steelblue', alpha=0.8)
ax.set_xlabel('Hour of day')
ax.set_ylabel('Ghost ride rate (%)')
ax.set_title('Ghost rate by hour of day')
ax.set_xticks(range(0, 24, 2))
ax.grid(True, alpha=0.3, axis='y')
# Shade overnight hours
ax.axvspan(-0.5, 5.5, color='navy', alpha=0.08, label='Overnight (0–5)')
ax.axvspan(21.5, 23.5, color='navy', alpha=0.08)
ax.legend(fontsize=8)

# Plot 5: By day of week
ax = axes[1, 1]
bar_colors = ['steelblue']*5 + ['darkorange']*2
ax.bar(dow_stats['dow'], dow_stats['ghost_rate'] * 100,
       color=bar_colors, alpha=0.8)
ax.set_xlabel('Day of week')
ax.set_ylabel('Ghost ride rate (%)')
ax.set_title('Ghost rate by day of week')
ax.tick_params(axis='x', rotation=30)
ax.grid(True, alpha=0.3, axis='y')

# Plot 6: Member vs Casual
ax = axes[1, 2]
groups = mem_stats['member_casual'].tolist()
g_rates = (mem_stats['ghost_rate'] * 100).tolist()
s_rates = (mem_stats['short_rate'] * 100).tolist()
x = np.arange(len(groups))
w = 0.35
b1 = ax.bar(x - w/2, g_rates, w, label='Ghost rate', color='steelblue', alpha=0.8)
b2 = ax.bar(x + w/2, s_rates, w, label='Short rate', color='darkorange', alpha=0.8)
for bar, val in zip(list(b1)+list(b2), g_rates+s_rates):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f'{val:.2f}%', ha='center', va='bottom', fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(groups)
ax.set_ylabel('Rate (%)')
ax.set_title('Ghost & short rates\nby membership type')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
out = os.path.join(OUTPUT_DIR, 'supporting_analysis.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"\nSaved: {out}")