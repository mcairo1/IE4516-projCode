import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --- File paths and labels ---
files = {
    'October 2025':  "C:/Users/micha/Northeastern/BostonIV/qa/blue_data/202510-bluebikes-tripdata.csv",
    'November 2025': "C:/Users/micha/Northeastern/BostonIV/qa/blue_data/202511-bluebikes-tripdata.csv",
    'December 2025': "C:/Users/micha/Northeastern/BostonIV/qa/blue_data/202512-bluebikes-tripdata.csv",
    'January 2026':  "C:/Users/micha/Northeastern/BostonIV/qa/blue_data/202601-bluebikes-tripdata.csv",
}

def load_and_clean(path):
    df = pd.read_csv(path)
    df['started_at']   = pd.to_datetime(df['started_at'])
    df['ended_at']     = pd.to_datetime(df['ended_at'])
    df['time_seconds'] = (df['ended_at'] - df['started_at']).dt.total_seconds()
    df = df[df['time_seconds'] > 0].dropna(subset=['time_seconds'])
    return df

def classify_and_plot(df, title, save_name):
    mu    = df['time_seconds'].mean()
    sigma = df['time_seconds'].std()
    UCL   = mu + 3 * sigma
    LCL   = 60    # < 1 min suspicious
    UW    = mu + 2 * sigma
    LW    = 150   # < 2.5 min warning

    def classify(t):
        if t > UCL or t < LCL:
            return 'out_of_control'
        elif t > UW or t < LW:
            return 'warning'
        else:
            return 'normal'

    df = df.copy()
    df['status'] = df['time_seconds'].apply(classify)
    sample = df.reset_index(drop=True)

    colors       = {'normal': 'steelblue', 'warning': 'orange', 'out_of_control': 'red'}
    point_colors = sample['status'].map(colors)

    fig, ax = plt.subplots(figsize=(22, 8))

    for label, marker in [('member', 'o'), ('casual', '^')]:
        mask = sample['member_casual'] == label
        ax.scatter(sample.index[mask], sample.loc[mask, 'time_seconds'] / 60,
                   c=point_colors[mask], s=2, alpha=0.4, marker=marker,
                   label=f'{label.capitalize()}s', zorder=3)

    ax.axhline(mu  / 60, color='black',  linewidth=1.5, linestyle='-',  label=f'Mean ({mu/60:.1f} min)')
    ax.axhline(UCL / 60, color='red',    linewidth=1.5, linestyle='--', label=f'UCL +3σ ({UCL/60:.1f} min)')
    ax.axhline(LCL / 60, color='red',    linewidth=1.5, linestyle='--', label=f'LCL ({LCL/60:.1f} min)')
    ax.axhline(UW  / 60, color='orange', linewidth=1.2, linestyle=':',  label=f'UW +2σ ({UW/60:.1f} min)')
    ax.axhline(LW  / 60, color='orange', linewidth=1.2, linestyle=':',  label=f'LW ({LW/60:.1f} min)')

    y_max = df['time_seconds'].max() / 60 * 1.05

    ax.axhspan(LCL/60, LW/60,  alpha=0.05, color='orange')
    ax.axhspan(UW/60,  UCL/60, alpha=0.05, color='orange')
    ax.axhspan(0,      LCL/60, alpha=0.08, color='red')
    ax.axhspan(UCL/60, y_max,  alpha=0.08, color='red')

    ax.set_title(f'SPC Chart — Bluebikes Trip Duration October 2025 - January 2026', fontsize=14, fontweight='bold')
    ax.set_xlabel('Trip Index', fontsize=11)
    ax.set_ylabel('Duration (minutes)', fontsize=11)
    ax.legend(loc='upper right', fontsize=9)
    ax.set_ylim(bottom=0, top=y_max)
    ax.grid(True, alpha=0.3)

    n_oor  = (df['status'] == 'out_of_control').sum()
    n_warn = (df['status'] == 'warning').sum()
    n_norm = (df['status'] == 'normal').sum()
    n_mem  = (df['member_casual'] == 'member').sum()
    n_cas  = (df['member_casual'] == 'casual').sum()

    info = (f"Total trips: {len(df):,}\n"
            f"Members:      {n_mem:,} ({n_mem/len(df)*100:.1f}%)\n"
            f"Casuals:      {n_cas:,} ({n_cas/len(df)*100:.1f}%)\n"
            f"Normal:       {n_norm:,} ({n_norm/len(df)*100:.1f}%)\n"
            f"Warning:      {n_warn:,} ({n_warn/len(df)*100:.1f}%)\n"
            f"Out of ctrl:  {n_oor:,}  ({n_oor/len(df)*100:.1f}%)")

    ax.text(0.01, 0.97, info, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(f'spc_bluebikes_{save_name}.png', dpi=150)
    plt.show()
    print(f"Saved: spc_bluebikes_{save_name}.png")
    return df  # return cleaned df for combining later

# --- Individual charts ---
all_dfs = []
for title, path in files.items():
    print(f"Processing {title}...")
    df = load_and_clean(path)
    df = classify_and_plot(df, title, title.replace(' ', '_'))
    all_dfs.append(df)

# --- Combined chart ---
print("Processing combined dataset...")
combined = pd.concat(all_dfs, ignore_index=True)
classify_and_plot(combined, 'Oct 2025 – Jan 2026 (Combined)', 'combined')