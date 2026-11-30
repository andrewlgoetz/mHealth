"""
Load, segment, and resample the raw WISDM accelerometer file (WISDM_ar_v1.1_raw.txt).

Pipeline for this module:
  1. Parse the quirky raw text (comma fields, ';'-terminated records, malformed lines).
  2. Keep only the 5 shared activities (drop Jogging and anything else).
  3. Split into segments at participant change, activity change, timestamp reset, or a
     gap > MAX_GAP_S. Never join across these boundaries.
  4. Within each segment: drop duplicate timestamps, then interpolate x/y/z onto a regular
     0.05 s grid (no extrapolation).
  5. Return a list of segments, each a dict with regularly-sampled x/y/z in m/s^2.

All discard counts (malformed rows, bad timestamps, dropped activities, short-after-resample)
are tracked and returned so they can be reported.
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd

from config import (
    WISDM_RAW_FILE, LABEL_TO_ID, MAX_GAP_S, SAMPLE_PERIOD_S, PARTICIPANT_PREFIX,
)

COLUMNS = ["user", "activity", "timestamp", "x", "y", "z"]
NS_PER_S = 1_000_000_000

DOWNLOAD_HELP = f"""
WISDM raw data not found at:
    {WISDM_RAW_FILE}

Place 'WISDM_ar_v1.1_raw.txt' (WISDM Activity Recognition v1.1) in data/raw/.
Expected per record (comma-separated, ';'-terminated):
    user, activity, timestamp_ns, x, y, z;
"""


# --------------------------------------------------------------------------- parsing
def _parse_raw(path) -> tuple[pd.DataFrame, dict]:
    if not path.exists():
        sys.stderr.write(DOWNLOAD_HELP)
        raise FileNotFoundError(f"Missing WISDM raw file: {path}")

    rows, malformed = [], 0
    with open(path, "r", errors="ignore") as fh:
        for raw in fh:
            for chunk in raw.split(";"):
                rec = chunk.strip()
                if not rec:
                    continue
                parts = rec.split(",")
                if len(parts) != 6 or any(p.strip() == "" for p in parts):
                    malformed += 1
                    continue
                rows.append(parts)

    df = pd.DataFrame(rows, columns=COLUMNS)
    df["user"] = pd.to_numeric(df["user"], errors="coerce")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    for a in ("x", "y", "z"):
        df[a] = pd.to_numeric(df[a], errors="coerce")
    df["activity"] = df["activity"].str.strip()

    # Drop rows with non-finite numbers or bad timestamps (count them).
    n_before = len(df)
    finite = (
        df[["user", "timestamp", "x", "y", "z"]].notna().all(axis=1)
        & np.isfinite(df[["x", "y", "z"]].to_numpy(dtype="float64")).all(axis=1)
        & (df["timestamp"] > 0)
    )
    bad_numeric = int((~finite).sum())
    df = df.loc[finite].copy()
    df["user"] = df["user"].astype(int)
    df["timestamp"] = df["timestamp"].astype("int64")

    discard = {
        "malformed_lines": malformed,
        "bad_numeric_or_timestamp_rows": bad_numeric,
        "rows_after_parse": len(df),
        "rows_before_filter": n_before,
    }
    return df.reset_index(drop=True), discard


# --------------------------------------------------------------------------- segmentation
def _raw_segments(df: pd.DataFrame):
    """Yield (user, activity, sub_df) runs that are contiguous in file order and split at
    participant change, activity change, timestamp reset (non-increasing), or gap > MAX_GAP_S.

    We rely on the raw file's natural order (per user, per activity, time-ordered). We do NOT
    sort globally, because sorting could stitch together genuinely separate recording sessions.
    """
    if df.empty:
        return

    user = df["user"].to_numpy()
    act = df["activity"].to_numpy()
    ts = df["timestamp"].to_numpy()

    gap_ns = MAX_GAP_S * NS_PER_S
    start = 0
    n = len(df)
    for i in range(1, n):
        new_user = user[i] != user[i - 1]
        new_act = act[i] != act[i - 1]
        reset = ts[i] <= ts[i - 1]                 # non-increasing timestamp
        big_gap = (ts[i] - ts[i - 1]) > gap_ns
        if new_user or new_act or reset or big_gap:
            yield user[start], act[start], df.iloc[start:i]
            start = i
    yield user[start], act[start], df.iloc[start:]


# --------------------------------------------------------------------------- resampling
def _interp_to_grid(sub: pd.DataFrame):
    """Dedup timestamps, then interpolate x/y/z onto a regular 0.05 s grid (no extrapolation).

    Returns an (M, 3) float32 array of regularly-sampled accel, or None if too short.
    """
    sub = sub.drop_duplicates(subset="timestamp", keep="first")
    if len(sub) < 2:
        return None

    t = sub["timestamp"].to_numpy(dtype="float64") / NS_PER_S   # seconds
    t = t - t[0]                                                # start at 0
    xyz = sub[["x", "y", "z"]].to_numpy(dtype="float64")

    step = SAMPLE_PERIOD_S
    t_end = t[-1]
    if t_end < step:
        return None
    # Regular grid strictly within [0, t_end] -> no extrapolation.
    grid = np.arange(0.0, t_end + 1e-9, step)
    grid = grid[grid <= t_end]
    if len(grid) < 2:
        return None

    out = np.empty((len(grid), 3), dtype=np.float32)
    for j in range(3):
        out[:, j] = np.interp(grid, t, xyz[:, j])   # np.interp does not extrapolate past ends
    return out


def load_segments(path=WISDM_RAW_FILE):
    """Full load: parse -> filter activities -> segment -> resample.

    Returns
    -------
    segments : list of dicts, each with keys:
        participant_id (str, e.g. 'wisdm_01'), label (int 0..4),
        segment_id (str, unique), signal (np.ndarray (M,3) float32, m/s^2)
    stats : dict of discard / summary counts
    """
    df, discard = _parse_raw(path)

    # Keep only shared activities.
    keep = df["activity"].isin(LABEL_TO_ID)
    dropped_acts = sorted(set(df.loc[~keep, "activity"]))
    discard["dropped_activity_rows"] = int((~keep).sum())
    discard["dropped_activities"] = dropped_acts
    df = df.loc[keep].reset_index(drop=True)

    segments = []
    n_raw_segments = 0
    n_discarded_short = 0
    seg_counter = {}

    for user, activity, sub in _raw_segments(df):
        n_raw_segments += 1
        sig = _interp_to_grid(sub)
        if sig is None:
            n_discarded_short += 1
            continue
        pid = f"{PARTICIPANT_PREFIX}{int(user):02d}"
        # unique, stable segment id: participant + activity + running index for that pair
        key = (pid, activity)
        seg_counter[key] = seg_counter.get(key, 0) + 1
        seg_id = f"{pid}_{activity}_{seg_counter[key]:03d}"
        segments.append({
            "participant_id": pid,
            "label": LABEL_TO_ID[activity],
            "segment_id": seg_id,
            "signal": sig,
        })

    discard["raw_segments"] = n_raw_segments
    discard["segments_discarded_too_short"] = n_discarded_short
    discard["segments_kept"] = len(segments)
    return segments, discard


if __name__ == "__main__":
    segs, stats = load_segments()
    print("discard / summary stats:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"\nexample segment: {segs[0]['segment_id']} "
          f"label={segs[0]['label']} shape={segs[0]['signal'].shape}")
