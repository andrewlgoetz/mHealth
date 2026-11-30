"""
Step 1 — baseline experiments for RQ1 (generalization gap).

Runs a selectable model (Random Forest and/or 1D CNN) under three conditions, over the 5 seeds
in the shared manifest:

  (1) in-domain      : train on source-train subjects, evaluate on source-VAL subjects
  (2) unseen-subject : train on source-train subjects, evaluate on source-TEST subjects
  (3) cross-dataset  : train on the full source dataset, evaluate on the target test subjects
                       (requires the target .npz to exist)

Design choices for this project:
  - Random Forest runs on CPU (fast; no GPU needed).
  - 1D CNN uses the GPU when available (meant for the Slurm gpunodes partition).
  - splits come from the shared manifest (never regenerated)
  - normalization fit on SOURCE-TRAIN only
  - every result is printed cleanly AND appended to outputs/results.xlsx

Usage (from har_pipeline/):
    python -m src.run_baselines --model rf                    # RF only, CPU
    python -m src.run_baselines --model cnn                   # CNN only (GPU if present)
    python -m src.run_baselines --model both --target uci     # both + cross-dataset
"""
from __future__ import annotations
import argparse

import numpy as np

from config import OUTPUT_DIR, DATASET_NAME
from src.datasets import WindowSet, load_manifest, available
from src.evaluation import (
    compute_metrics, aggregate_over_seeds, FeatureStandardizer, ChannelStandardizer,
)
from src.models import RandomForestBaseline, CNNBaseline
from src.reporting import Log, append_result, append_aggregate, RESULTS_XLSX


# --------------------------------------------------------------------------- single runs
def _rf_once(src, tr_mask, ev_mask, seed, tgt=None, tgt_mask=None):
    """Train RF on source-train features, evaluate on eval set (CPU)."""
    Xtr, ytr = src.subset(tr_mask)
    if tgt is None:
        Xev, yev = src.subset(ev_mask)
    else:
        Xev, yev = tgt.subset(tgt_mask)
    rf = RandomForestBaseline(random_state=seed)
    Ftr, Fev = rf.extract(Xtr), rf.extract(Xev)
    std = FeatureStandardizer().fit(Ftr)          # source-train only
    rf.fit(std.transform(Ftr), ytr)
    return compute_metrics(yev, rf.predict(std.transform(Fev)))


def _cnn_once(src, tr_mask, ev_mask, seed, tgt=None, tgt_mask=None):
    """Train CNN on source-train raw windows, evaluate on eval set (GPU if available)."""
    Xtr, ytr = src.subset(tr_mask)
    if tgt is None:
        Xev, yev = src.subset(ev_mask)
    else:
        Xev, yev = tgt.subset(tgt_mask)
    std = ChannelStandardizer().fit(Xtr)          # source-train only
    cnn = CNNBaseline(seed=seed)
    cnn.fit(std.transform(Xtr), ytr)
    return compute_metrics(yev, cnn.predict(std.transform(Xev)))


RUNNERS = {"rf": ("random_forest", _rf_once), "cnn": ("cnn", _cnn_once)}


# --------------------------------------------------------------------------- orchestration
def run_model(key, source_name, target_name=None):
    model_label, run_once = RUNNERS[key]
    src = WindowSet.load(source_name)
    manifest = load_manifest(source_name)
    seeds = sorted(manifest["splits"].keys(), key=int)

    tgt = tgt_manifest = None
    if target_name and available(target_name):
        tgt = WindowSet.load(target_name)
        try:
            tgt_manifest = load_manifest(target_name)
        except FileNotFoundError:
            tgt_manifest = None
            Log.step(f"target '{target_name}' split manifest not found — "
                     f"evaluating cross-dataset on ALL target participants")
    elif target_name:
        Log.step(f"target '{target_name}' not found — skipping cross-dataset")

    # device note for the CNN
    if key == "cnn":
        import torch
        dev = "GPU (cuda)" if torch.cuda.is_available() else "CPU"
        Log.step(f"CNN training device: {dev}")
    else:
        Log.step("Random Forest training device: CPU")

    conditions = {"in_domain": [], "unseen_subject": [], "cross_dataset": []}

    for seed in seeds:
        s = manifest["splits"][seed]
        tr_mask = src.mask_for_participants(s["train"])
        val_mask = src.mask_for_participants(s["val"])
        test_mask = src.mask_for_participants(s["test"])

        m_in = run_once(src, tr_mask, val_mask, int(seed))
        Log.seed(model_label, "in_domain", seed, m_in)
        conditions["in_domain"].append(m_in)
        append_result(model_label, source_name, None, "in_domain", seed, m_in)

        m_un = run_once(src, tr_mask, test_mask, int(seed))
        Log.seed(model_label, "unseen_subject", seed, m_un)
        conditions["unseen_subject"].append(m_un)
        append_result(model_label, source_name, None, "unseen_subject", seed, m_un)

        if tgt is not None:
            all_src = np.ones(len(src.y), dtype=bool)
            if tgt_manifest is not None:
                # spec-matched: evaluate on the target's per-seed held-out test participants
                tgt_mask = tgt.mask_for_participants(tgt_manifest["splits"][seed]["test"])
            else:
                # fallback: no target manifest -> evaluate on ALL target participants
                # (valid: the model never trains on any target data in this condition)
                tgt_mask = np.ones(len(tgt.y), dtype=bool)
            m_cx = run_once(src, all_src, None, int(seed), tgt=tgt, tgt_mask=tgt_mask)
            Log.seed(model_label, "cross_dataset", seed, m_cx)
            conditions["cross_dataset"].append(m_cx)
            append_result(model_label, source_name, target_name, "cross_dataset", seed, m_cx)

    # aggregates
    summary_rows = []
    for cond, per_seed in conditions.items():
        if not per_seed:
            continue
        agg = aggregate_over_seeds(per_seed)
        append_aggregate(model_label, source_name, target_name, cond, agg)
        summary_rows.append((model_label, cond, agg["accuracy_mean"], agg["accuracy_std"],
                             agg["macro_f1_mean"], agg["macro_f1_std"]))
    return summary_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["rf", "cnn", "both"], default="both")
    ap.add_argument("--source", default=DATASET_NAME)
    ap.add_argument("--target", default=None,
                    help="target dataset for cross-dataset (e.g. uci); runs if its npz exists")
    args = ap.parse_args()

    keys = ["rf", "cnn"] if args.model == "both" else [args.model]
    all_rows = []
    for key in keys:
        Log.section(f"Step 1 Baseline: {RUNNERS[key][0]}  (source={args.source})")
        all_rows += run_model(key, args.source, args.target)

    Log.section("FINAL SUMMARY")
    Log.summary_table(all_rows)
    print(f"\n  Results written to: {RESULTS_XLSX}")


if __name__ == "__main__":
    main()
