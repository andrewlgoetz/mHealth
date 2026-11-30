"""
Generate participant-level splits once and save them to a shared JSON manifest.

For each of the 5 seeds (42..46):
  - Reserve ceil(30%) of participants for TEST.
  - Remaining participants form the development/adaptation POOL.
  - Source role:  reserve ceil(20% of pool) for VALIDATION; rest is TRAIN.
  - Target role:  the whole pool is the ADAPTATION set (no train/val split).

Every group (train, val, test) must contain all five activities. If a shuffle fails that
check, we deterministically retry by advancing the RNG (class availability only, never model
performance). Participants never overlap across train/val/test.

All baseline and adaptation code must LOAD this manifest rather than regenerate splits.
"""
from __future__ import annotations
import json
import math
import numpy as np

from config import (
    SPLIT_SEEDS, TEST_FRACTION, VAL_FRACTION_OF_POOL, N_CLASSES, DATASET_NAME, OUTPUT_DIR,
)

MAX_RETRIES = 1000


def _labels_by_participant(participant_id, y):
    """Map each participant -> set of activity ids they have."""
    out = {}
    for p, lab in zip(participant_id, y):
        out.setdefault(str(p), set()).add(int(lab))
    return out


def _all_classes_present(participants, labels_map):
    present = set()
    for p in participants:
        present |= labels_map[p]
    return len(present) == N_CLASSES


def _split_once(participants, labels_map, seed):
    """One seeded split. Returns dict with test/val/train/adapt lists, or None if infeasible."""
    parts = sorted(participants)
    n = len(parts)
    n_test = math.ceil(TEST_FRACTION * n)

    for attempt in range(MAX_RETRIES):
        rng = np.random.default_rng(seed * 100003 + attempt)
        order = parts.copy()
        rng.shuffle(order)

        test = order[:n_test]
        pool = order[n_test:]           # development / adaptation pool
        if not pool or not test:
            continue

        n_val = math.ceil(VAL_FRACTION_OF_POOL * len(pool))
        val = pool[:n_val]
        train = pool[n_val:]
        if not train or not val:
            continue

        # Require all 5 activities in train, val, and test.
        if (_all_classes_present(train, labels_map)
                and _all_classes_present(val, labels_map)
                and _all_classes_present(test, labels_map)):
            return {
                "test": sorted(test),
                "val": sorted(val),
                "train": sorted(train),
                "adaptation_pool": sorted(pool),   # used when this dataset is the TARGET
                "retry_attempt": attempt,
            }
    return None


def build_manifest(windows: dict) -> dict:
    """Build the 5-seed split manifest from windowed data (needs participant_id and y)."""
    participant_id = windows["participant_id"]
    y = windows["y"]
    labels_map = _labels_by_participant(participant_id, y)
    participants = sorted(labels_map.keys())

    manifest = {
        "dataset": DATASET_NAME,
        "n_participants": len(participants),
        "participants": participants,
        "test_fraction": TEST_FRACTION,
        "val_fraction_of_pool": VAL_FRACTION_OF_POOL,
        "splits": {},
    }
    for seed in SPLIT_SEEDS:
        result = _split_once(participants, labels_map, seed)
        if result is None:
            raise RuntimeError(
                f"Could not find a valid split for seed {seed} with all 5 activities in "
                f"each of train/val/test. Check class availability across participants."
            )
        manifest["splits"][str(seed)] = result
    return manifest


def save_manifest(manifest: dict, path=None):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = path or (OUTPUT_DIR / f"{DATASET_NAME}_splits.json")
    path.write_text(json.dumps(manifest, indent=2))
    return path


if __name__ == "__main__":
    from load_wisdm import load_segments
    from windowing import window_segments
    segs, _ = load_segments()
    w = window_segments(segs)
    man = build_manifest(w)
    p = save_manifest(man)
    print(f"saved manifest: {p}")
    for seed, s in man["splits"].items():
        print(f"  seed {seed}: train={len(s['train'])} val={len(s['val'])} test={len(s['test'])}")
