"""
WISDM preprocessing — end to end (preprocessing only; no model training here).

Steps:
  load raw -> segment -> resample to 20 Hz grid -> window (100/50) ->
  build 5-seed participant split manifest -> save npz + JSON metadata -> verify.

Run from the har_pipeline/ folder:
    python -m src.preprocess_wisdm
"""
from __future__ import annotations
import json
import numpy as np

from config import (
    OUTPUT_DIR, TARGET_HZ, WINDOW_LEN, WINDOW_STRIDE, LABEL_TO_ID, DATASET_NAME,
)
from src.load_wisdm import load_segments
from src.windowing import window_segments
from src.splits import build_manifest, save_manifest
from src.features import FEATURE_NAMES
from src.verify import verify


def _save_outputs(windows: dict, discard: dict):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    npz_path = OUTPUT_DIR / f"{DATASET_NAME}_windows.npz"
    np.savez_compressed(
        npz_path,
        X=windows["X"],
        y=windows["y"],
        participant_id=windows["participant_id"],
        segment_id=windows["segment_id"],
        start_sample=windows["start_sample"],
    )

    meta = {
        "dataset": DATASET_NAME,
        "release": "WISDM Activity Recognition v1.1 (WISDM_ar_v1.1_raw.txt)",
        "units": "m/s^2 (gravity retained; no axis rotation; no per-window/global normalization)",
        "channels": ["x", "y", "z"],
        "sensor": "accelerometer only (gyroscope excluded)",
        "label_mapping": LABEL_TO_ID,
        "excluded_activities": ["Jogging"],
        "sampling_rate_hz": TARGET_HZ,
        "window_length": WINDOW_LEN,
        "stride": WINDOW_STRIDE,
        "feature_names": FEATURE_NAMES,
        "n_windows": int(len(windows["X"])),
        "discard_stats": discard,
    }
    meta_path = OUTPUT_DIR / f"{DATASET_NAME}_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    return npz_path, meta_path


def main():
    print("[1/5] Load + segment + resample...")
    segments, discard = load_segments()
    print(f"      kept {discard['segments_kept']} segments "
          f"(discarded {discard['segments_discarded_too_short']} too short)")

    print("[2/5] Windowing (100 samples / 50 stride)...")
    windows = window_segments(segments)
    print(f"      {len(windows['X'])} windows, shape {windows['X'].shape}")

    print("[3/5] Build 5-seed participant split manifest...")
    manifest = build_manifest(windows)
    man_path = save_manifest(manifest)
    print(f"      saved {man_path}")

    print("[4/5] Save npz + metadata...")
    npz_path, meta_path = _save_outputs(windows, discard)
    print(f"      saved {npz_path}")
    print(f"      saved {meta_path}")

    print("[5/5] Verify...\n")
    verify(windows, manifest)


if __name__ == "__main__":
    main()
