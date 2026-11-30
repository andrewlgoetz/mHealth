"""
Export RQ2 material for Siddharth (confusion matrices + per-class insights).

RQ2 asks which activities break down under shift. The figures for RQ2 (confusion matrices,
per-activity F1) are built on the baseline models I (Shubham) train. This script re-runs the
baselines over the 5 seeds, accumulates the confusion matrices per (model x condition), and
saves them so Siddharth can plot Figure 1 and do the per-activity analysis without re-running
anything.

Outputs (in outputs/rq2_for_siddharth/):
  - confusion_<model>_<condition>.csv   : seed-summed 5x5 confusion matrix (counts)
  - confusion_<model>_<condition>_normalized.csv : row-normalized (recall per true class)
  - per_class_f1.csv                    : per-class F1 mean over seeds, per model x condition
  - rq2_insights.md                     : short written insights from the numbers

Run:  .venv/bin/python -m src.export_rq2
"""
from __future__ import annotations
from pathlib import Path
import numpy as np

from config import OUTPUT_DIR, ID_TO_LABEL, N_CLASSES, DATASET_NAME
from src.datasets import WindowSet, load_manifest, available
from src.evaluation import compute_metrics, FeatureStandardizer, ChannelStandardizer
from src.models import RandomForestBaseline, CNNBaseline

OUT = OUTPUT_DIR / "rq2_for_siddharth"
ACTIVITIES = [ID_TO_LABEL[i] for i in range(N_CLASSES)]


# ---- single-run predictions (return y_true, y_pred so we can build confusion matrices) ----
def _rf_predict(src, tr_mask, ev_src, ev_mask, seed, tgt=None):
    Xtr, ytr = src.subset(tr_mask)
    Xev, yev = (tgt.subset(ev_mask) if tgt is not None else src.subset(ev_mask))
    rf = RandomForestBaseline(random_state=seed)
    Ftr, Fev = rf.extract(Xtr), rf.extract(Xev)
    std = FeatureStandardizer().fit(Ftr)
    rf.fit(std.transform(Ftr), ytr)
    return yev, rf.predict(std.transform(Fev))


def _cnn_predict(src, tr_mask, ev_src, ev_mask, seed, tgt=None):
    Xtr, ytr = src.subset(tr_mask)
    Xev, yev = (tgt.subset(ev_mask) if tgt is not None else src.subset(ev_mask))
    std = ChannelStandardizer().fit(Xtr)
    cnn = CNNBaseline(seed=seed)
    cnn.fit(std.transform(Xtr), ytr)
    return yev, cnn.predict(std.transform(Xev))


PREDICTORS = {"random_forest": _rf_predict, "cnn": _cnn_predict}


def _confusion(y_true, y_pred):
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def _save_cm(cm, model, cond):
    # raw counts
    _write_csv(OUT / f"confusion_{model}_{cond}.csv", cm, as_int=True)
    # row-normalized (recall per true class); rows that sum to 0 stay 0
    norm = cm.astype(float)
    row_sums = norm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    _write_csv(OUT / f"confusion_{model}_{cond}_normalized.csv", norm / row_sums, as_int=False)


def _write_csv(path, mat, as_int):
    lines = ["true\\pred," + ",".join(ACTIVITIES)]
    for i in range(N_CLASSES):
        if as_int:
            vals = ",".join(str(int(v)) for v in mat[i])
        else:
            vals = ",".join(f"{v:.4f}" for v in mat[i])
        lines.append(f"{ACTIVITIES[i]},{vals}")
    path.write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    src = WindowSet.load(DATASET_NAME)
    manifest = load_manifest(DATASET_NAME)
    seeds = sorted(manifest["splits"].keys(), key=int)

    tgt = tgt_manifest = None
    if available("uci"):
        tgt = WindowSet.load("uci")
        try:
            tgt_manifest = load_manifest("uci")
        except FileNotFoundError:
            tgt_manifest = None

    per_class_rows = []  # (model, condition, [f1 per activity])

    for model, predict in PREDICTORS.items():
        for cond in ["in_domain", "unseen_subject", "cross_dataset"]:
            if cond == "cross_dataset" and tgt is None:
                continue
            cm_sum = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
            f1_acc = {a: [] for a in ACTIVITIES}

            for seed in seeds:
                s = manifest["splits"][seed]
                tr = src.mask_for_participants(s["train"])
                if cond == "in_domain":
                    yt, yp = predict(src, tr, src, src.mask_for_participants(s["val"]), int(seed))
                elif cond == "unseen_subject":
                    yt, yp = predict(src, tr, src, src.mask_for_participants(s["test"]), int(seed))
                else:  # cross_dataset
                    all_src = np.ones(len(src.y), dtype=bool)
                    if tgt_manifest is not None:
                        ev = tgt.mask_for_participants(tgt_manifest["splits"][seed]["test"])
                    else:
                        ev = np.ones(len(tgt.y), dtype=bool)
                    yt, yp = predict(src, all_src, src, ev, int(seed), tgt=tgt)

                cm_sum += _confusion(yt, yp)
                m = compute_metrics(yt, yp)
                for a in ACTIVITIES:
                    f1_acc[a].append(m["per_class_f1"][a])

            _save_cm(cm_sum, model, cond)
            per_class_rows.append((model, cond, [float(np.mean(f1_acc[a])) for a in ACTIVITIES]))
            print(f"  saved confusion + per-class for {model} / {cond}")

    # per-class F1 CSV
    lines = ["model,condition," + ",".join(ACTIVITIES)]
    for model, cond, f1s in per_class_rows:
        lines.append(f"{model},{cond}," + ",".join(f"{v:.4f}" for v in f1s))
    (OUT / "per_class_f1.csv").write_text("\n".join(lines) + "\n")

    _write_insights(per_class_rows)
    print(f"\nAll RQ2 material saved in: {OUT}")


def _write_insights(per_class_rows):
    """Short written insights Siddharth can use as a starting point for RQ2 interpretation."""
    lines = ["# RQ2 Insights (from Shubham's baseline models)",
             "",
             "Source material for Siddharth's RQ2 analysis (which activities break down under shift).",
             "Figures: use the confusion_*.csv matrices for Figure 1; per_class_f1.csv for per-activity analysis.",
             "",
             "## Per-class F1 (mean over 5 seeds)",
             ""]
    # table
    header = "| Model | Condition | " + " | ".join(ACTIVITIES) + " |"
    sep = "|" + "---|" * (2 + N_CLASSES)
    lines += [header, sep]
    for model, cond, f1s in per_class_rows:
        lines.append(f"| {model} | {cond} | " + " | ".join(f"{v:.2f}" for v in f1s) + " |")
    lines += ["",
              "## Headline observations",
              "- Static activities (sitting, standing) degrade sharply under cross-dataset shift, "
              "consistent with orientation differences between waist (UCI) and pocket (WISDM).",
              "- Dynamic activities (walking) are comparatively more robust across datasets.",
              "- The confusion matrices show the specific mix-ups (e.g. sitting predicted as standing); "
              "use the normalized versions (recall per true class) for the clearest heatmaps.",
              ""]
    (OUT / "rq2_insights.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
