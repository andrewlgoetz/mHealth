"""
Shared configuration for the Cross-Domain HAR preprocessing pipeline.

Every harmonization choice lives here so that the WISDM side (this repo) and the UCI/HAPT
side (Andrew's repo) can be confirmed to use *identical* settings. Matching settings is what
makes the two datasets' outputs interchangeable for the Random Forest, 1D CNN, and RQ3
adaptation experiments.
"""
from pathlib import Path

# ---- Paths ----
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs"
WISDM_RAW_FILE = RAW_DIR / "WISDM_ar_v1.1_raw.txt"

# ---- Units ----
# UCI/HAPT is in g and must be multiplied by this to get m/s^2 (Andrew's side).
# WISDM is already in m/s^2, so no conversion is applied here.
G_TO_MS2 = 9.80665

# ---- Sampling / resampling ----
TARGET_HZ = 20                 # common rate for both datasets
SAMPLE_PERIOD_S = 1.0 / TARGET_HZ   # 0.05 s grid
# A gap larger than this (seconds) between consecutive WISDM samples starts a new segment.
MAX_GAP_S = 0.25

# ---- Windowing ----
WINDOW_LEN = 100               # 5 s at 20 Hz
WINDOW_STRIDE = 50             # 50% overlap

# ---- Shared label space (saved IDs 0..4) ----
# WISDM text labels -> saved ID. Jogging is excluded (not shared with UCI HAPT).
LABEL_TO_ID = {
    "Walking": 0,
    "Upstairs": 1,
    "Downstairs": 2,
    "Sitting": 3,
    "Standing": 4,
}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}
N_CLASSES = len(LABEL_TO_ID)

# ---- Participant splits ----
SPLIT_SEEDS = [42, 43, 44, 45, 46]
TEST_FRACTION = 0.30           # fraction of participants reserved for test (round up)
VAL_FRACTION_OF_POOL = 0.20    # when source: fraction of dev pool for validation (round up)

# ---- RQ3 adaptation check ----
MIN_NONOVERLAP_PER_ACTIVITY = 50   # flag pools with fewer non-overlapping windows/activity

# ---- Dataset identity ----
DATASET_NAME = "wisdm"
PARTICIPANT_PREFIX = "wisdm_"      # e.g. wisdm_01  (so IDs can't collide with uci_01)
