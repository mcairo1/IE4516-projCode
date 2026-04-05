"""
main.py
Runs the full Bluebikes QA analysis pipeline end to end.

Steps:
  1. Load and clean data
  2. Verify key numbers for report
  3. Generate supporting evidence (stations, bike type, hour, dow, membership)
  4. Generate all control charts (p, p stratified, I-MR, EWMA, EWMA stratified, CUSUM)

All outputs saved to output/
Run: python main.py
"""

import sys
import os
import time

# ── make sure src/ is on the path ────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from config import OUTPUT_DIR
from data_cleaning import load_all_data, make_daily

def section(title):
    print(f"\n{'═'*60}")
    print(f"  {title}")
    print(f"{'═'*60}")

def run():
    start = time.time()

    # ── 1. Load & clean ───────────────────────────────────────────────────────
    section("1 / 4  —  Loading & cleaning data")
    df    = load_all_data(verbose=True)
    daily = make_daily(df)
    print(f"\n  Daily summary: {len(daily)} days "
          f"({daily['date'].min().date()} → {daily['date'].max().date()})")

    # ── 2. Key numbers ────────────────────────────────────────────────────────
    section("2 / 4  —  Verifying report numbers")
    import verify_numbers   # runs on import, prints to console

    # ── 3. Supporting evidence ────────────────────────────────────────────────
    section("3 / 4  —  Supporting evidence (stations, bike type, hour, dow)")
    import supporting_analysis  # runs on import, saves figure

    # ── 4. Control charts ─────────────────────────────────────────────────────
    section("4 / 4  —  Generating control charts")
    from control_charts import (
        p_chart,
        p_chart_stratified,
        imr_chart,
        ewma_chart,
        ewma_chart_stratified,
        cusum_chart,
        _remove_show,
    )

    _remove_show()
    p_chart(daily)
    p_chart_stratified(daily)
    imr_chart(daily)
    ewma_chart(daily)
    ewma_chart_stratified(daily)
    cusum_chart(daily)

    # ── Done ──────────────────────────────────────────────────────────────────
    elapsed = time.time() - start
    print(f"\n{'═'*60}")
    print(f"  ✓ All done in {elapsed:.1f}s")
    print(f"  Output folder: {OUTPUT_DIR}")
    print(f"{'═'*60}")
    print("""
  Files generated:
    output/p_chart.png
    output/p_chart_stratified.png
    output/imr_chart.png
    output/ewma_chart.png
    output/ewma_chart_stratified.png
    output/cusum_chart.png
    output/supporting_analysis.png
    output/bimodal_check.png          (if run separately)
    output/diagnostics_distributions.png  (if run separately)
    """)

if __name__ == '__main__':
    run()