"""
Load preprocessed windows + the shared split manifest, and resolve RQ1 evaluation conditions.

This is the glue between Step 0 (preprocessing) and Step 1 (baselines). It never regenerates
splits — it only reads the manifest produced by splits.py. Normalization is NOT applied here;
the experiment code fits it on source-train only.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from config import OUTPUT_DIR, DATASET_NAME


class WindowSet:
    """Thin container over a preprocessed .npz dataset."""

    def __init__(self, name, X, y, participant_id, segment_id, start_sample):
        self.name = name
        self.X = X
        self.y = y
        self.participant_id = np.array([str(p) for p in participant_id])
        self.segment_id = np.array([str(s) for s in segment_id])
        self.start_sample = start_sample

    @classmethod
    def load(cls, name=DATASET_NAME, outputs_dir: Path = OUTPUT_DIR):
        npz = np.load(outputs_dir / f"{name}_windows.npz", allow_pickle=True)
        return cls(name, npz["X"], npz["y"], npz["participant_id"],
                   npz["segment_id"], npz["start_sample"])

    def mask_for_participants(self, participants):
        pset = set(participants)
        return np.array([p in pset for p in self.participant_id])

    def subset(self, mask):
        return self.X[mask], self.y[mask]


def load_manifest(name=DATASET_NAME, outputs_dir: Path = OUTPUT_DIR) -> dict:
    return json.loads((outputs_dir / f"{name}_splits.json").read_text())


def available(name, outputs_dir: Path = OUTPUT_DIR) -> bool:
    return (outputs_dir / f"{name}_windows.npz").exists()
