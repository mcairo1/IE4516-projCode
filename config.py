import os

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

os.makedirs(OUTPUT_DIR, exist_ok=True)

FILES = {
    'October 2025':  os.path.join(DATA_DIR, '202510-bluebikes-tripdata.zip'),
    'November 2025': os.path.join(DATA_DIR, '202511-bluebikes-tripdata.zip'),
    'December 2025': os.path.join(DATA_DIR, '202512-bluebikes-tripdata.zip'),
    'January 2026':  os.path.join(DATA_DIR, '202601-bluebikes-tripdata.zip'),
}

# Phase I months (used to establish control limits)
PHASE1_MONTHS = ['October 2025', 'November 2025']
# Phase II months (monitored against Phase I limits)
PHASE2_MONTHS = ['December 2025', 'January 2026']

# ── Spec limits (justified from diagnostics) ──────────────────────────────────
USL_DURATION = 60    # min  — Bluebikes policy + aligns with 99th percentile
LSL_DURATION = 2     # min  — below this = dock error / immediate return
LSL_SPEED    = 3     # mph  — below this = natural valley in bimodal speed dist
USL_SPEED    = 15    # mph  — above 99th percentile, likely GPS/data error

# ── SPC settings ──────────────────────────────────────────────────────────────
SIGMA        = 3     # control limit multiplier (3-sigma)
EWMA_LAMBDA  = 0.2   # EWMA smoothing parameter
CUSUM_K      = 0.5   # allowance in sigma units
CUSUM_H      = 5.0   # decision interval in sigma units (standard recommendation)