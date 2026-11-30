"""
Window the resampled segments into fixed-length windows.

Each segment (already on a regular 0.05 s grid) is sliced into WINDOW_LEN-sample windows with
WINDOW_STRIDE hop. Start positions are 0, 50, 100, ... within the segment. Only complete
windows are kept; short segments and incomplete trailing windows are dropped.

Every window carries its participant_id, label, segment_id, and start_sample so that RQ3 can
later select non-overlapping windows (those starting at 0, 100, 200, ...).
"""
from __future__ import annotations
import numpy as np

from config import WINDOW_LEN, WINDOW_STRIDE


def window_segments(segments):
    """Turn a list of segment dicts into aligned window arrays.

    Returns a dict of arrays with matching row order:
        X             float32 (N, WINDOW_LEN, 3)
        y             int64   (N,)
        participant_id object/str (N,)
        segment_id    object/str (N,)
        start_sample  int64   (N,)
    """
    X, y, pid, sid, start = [], [], [], [], []

    for seg in segments:
        sig = seg["signal"]           # (M, 3) float32
        m = len(sig)
        s = 0
        while s + WINDOW_LEN <= m:
            X.append(sig[s:s + WINDOW_LEN])
            y.append(seg["label"])
            pid.append(seg["participant_id"])
            sid.append(seg["segment_id"])
            start.append(s)
            s += WINDOW_STRIDE

    if not X:
        raise RuntimeError("No windows produced — check segment lengths vs. WINDOW_LEN.")

    return {
        "X": np.stack(X).astype(np.float32),
        "y": np.asarray(y, dtype=np.int64),
        "participant_id": np.asarray(pid, dtype=object),
        "segment_id": np.asarray(sid, dtype=object),
        "start_sample": np.asarray(start, dtype=np.int64),
    }


if __name__ == "__main__":
    from load_wisdm import load_segments
    segs, _ = load_segments()
    w = window_segments(segs)
    print("X", w["X"].shape, w["X"].dtype)
    print("y", w["y"].shape, "labels", sorted(set(w["y"].tolist())))
    print("example participant_id / segment_id / start_sample:",
          w["participant_id"][0], w["segment_id"][0], w["start_sample"][0])
