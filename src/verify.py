"""
Compatibility and sanity checks for the preprocessed WISDM output.

Checks: array shapes, dtypes, finite values, label mapping, feature ordering/shape, and
participant separation across the split manifest. Also prints window counts by activity and
participant, and reports whether each adaptation pool has >= MIN_NONOVERLAP_PER_ACTIVITY
non-overlapping windows per activity (for RQ3). Shortages are flagged, never silently fixed.
"""
from __future__ import annotations
import collections
import numpy as np

from config import (
    WINDOW_LEN, N_CLASSES, ID_TO_LABEL, MIN_NONOVERLAP_PER_ACTIVITY, WINDOW_LEN as WL,
)
from src.features import features_for_windows, N_FEATURES


def _check(cond, msg, problems):
    status = "OK " if cond else "FAIL"
    print(f"  [{status}] {msg}")
    if not cond:
        problems.append(msg)


def verify(windows: dict, manifest: dict):
    problems = []
    X, y = windows["X"], windows["y"]
    pid, sid, start = windows["participant_id"], windows["segment_id"], windows["start_sample"]

    print("Array checks:")
    _check(X.ndim == 3 and X.shape[1] == WINDOW_LEN and X.shape[2] == 3,
           f"X shape is (N, {WINDOW_LEN}, 3): got {X.shape}", problems)
    _check(X.dtype == np.float32, f"X dtype float32: got {X.dtype}", problems)
    _check(y.dtype == np.int64, f"y dtype int64: got {y.dtype}", problems)
    _check(np.isfinite(X).all(), "all X values finite", problems)
    _check(len(X) == len(y) == len(pid) == len(sid) == len(start),
           "all arrays share row count", problems)

    print("Label checks:")
    labels = set(int(v) for v in np.unique(y))
    _check(labels.issubset(set(range(N_CLASSES))),
           f"labels within 0..{N_CLASSES-1}: got {sorted(labels)}", problems)

    print("Feature checks:")
    sample = features_for_windows(X[:min(5, len(X))])
    _check(sample.shape[1] == N_FEATURES,
           f"feature vector length {N_FEATURES}: got {sample.shape[1]}", problems)
    _check(np.isfinite(sample).all(), "sample features finite", problems)

    print("Participant separation (per seed):")
    for seed, s in manifest["splits"].items():
        tr, va, te = set(s["train"]), set(s["val"]), set(s["test"])
        disjoint = not (tr & va) and not (tr & te) and not (va & te)
        _check(disjoint, f"seed {seed}: train/val/test participants disjoint", problems)

    print("\nWindow counts by activity:")
    by_act = collections.Counter(y.tolist())
    for cid in range(N_CLASSES):
        print(f"  {ID_TO_LABEL[cid]:<12} {by_act.get(cid, 0)}")

    print("\nWindow counts by participant (top 5):")
    by_pid = collections.Counter(str(p) for p in pid)
    for p, c in sorted(by_pid.items())[:5]:
        print(f"  {p}: {c}")
    print(f"  ... ({len(by_pid)} participants total)")

    print("\nRQ3 adaptation-pool check (non-overlapping windows per activity, "
          f"threshold {MIN_NONOVERLAP_PER_ACTIVITY}):")
    _rq3_check(windows, manifest)

    print("\n" + ("ALL CHECKS PASSED" if not problems else f"{len(problems)} PROBLEM(S) FOUND"))
    return problems


def _rq3_check(windows, manifest):
    """Non-overlapping windows = those with start_sample a multiple of WINDOW_LEN
    (0, 100, 200, ...). Report per adaptation pool, per activity."""
    pid = np.array([str(p) for p in windows["participant_id"]])
    y = windows["y"]
    start = windows["start_sample"]
    nonoverlap = (start % WL == 0)

    for seed, s in manifest["splits"].items():
        pool = set(s["adaptation_pool"])
        in_pool = np.array([p in pool for p in pid]) & nonoverlap
        counts = collections.Counter(y[in_pool].tolist())
        shortages = []
        for cid in range(N_CLASSES):
            c = counts.get(cid, 0)
            if c < MIN_NONOVERLAP_PER_ACTIVITY:
                shortages.append(f"{ID_TO_LABEL[cid]}={c}")
        if shortages:
            print(f"  seed {seed}: SHORTAGE -> {', '.join(shortages)}")
        else:
            print(f"  seed {seed}: OK (all activities >= {MIN_NONOVERLAP_PER_ACTIVITY})")
