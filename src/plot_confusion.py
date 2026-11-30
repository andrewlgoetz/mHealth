"""
Render the exported confusion matrices as labeled heatmap PNGs for the report (Figure 1).

Reads the normalized confusion CSVs in outputs/rq2_for_siddharth/ and produces:
  - one PNG per (model x condition)
  - a combined 2x3 grid figure (models x conditions) for the report

Run:  .venv/bin/python -m src.plot_confusion
"""
from __future__ import annotations
from pathlib import Path
import argparse
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import OUTPUT_DIR, ID_TO_LABEL, N_CLASSES

ACTIVITIES = [ID_TO_LABEL[i] for i in range(N_CLASSES)]

MODELS = ["random_forest", "cnn"]
CONDS = ["in_domain", "unseen_subject", "cross_dataset"]
MODEL_LABEL = {"random_forest": "Random Forest", "cnn": "1D CNN"}
COND_LABEL = {"in_domain": "In-domain", "unseen_subject": "Unseen-subject",
              "cross_dataset": "Cross-dataset (WISDM->UCI)"}


def _read_norm(model, cond, rq2):
    path = rq2 / f"confusion_{model}_{cond}_normalized.csv"
    if not path.exists():
        return None
    mat = []
    with open(path) as fh:
        r = csv.reader(fh)
        next(r)  # header
        for row in r:
            mat.append([float(x) for x in row[1:]])
    return np.array(mat)


def _draw(ax, cm, title):
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_title(title, fontsize=10)
    ax.set_xticks(range(N_CLASSES)); ax.set_yticks(range(N_CLASSES))
    ax.set_xticklabels(ACTIVITIES, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(ACTIVITIES, fontsize=7)
    ax.set_xlabel("Predicted", fontsize=8); ax.set_ylabel("True", fontsize=8)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            v = cm[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if v > 0.5 else "black", fontsize=7)
    return im


def main(run_dir=OUTPUT_DIR, source="wisdm", target="uci"):
    rq2 = run_dir / "rq2_for_siddharth"
    figure_dir = run_dir / "figures"
    condition_label = dict(COND_LABEL, cross_dataset=f"Cross-dataset ({source.upper()}->{target.upper()})")
    figure_dir.mkdir(parents=True, exist_ok=True)

    # individual PNGs
    for model in MODELS:
        for cond in CONDS:
            cm = _read_norm(model, cond, rq2)
            if cm is None:
                continue
            fig, ax = plt.subplots(figsize=(4, 3.4))
            im = _draw(ax, cm, f"{MODEL_LABEL[model]} - {condition_label[cond]}")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall")
            fig.tight_layout()
            out = figure_dir / f"cm_{model}_{cond}.png"
            fig.savefig(out, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"  saved {out.name}")

    # combined 2x3 grid (rows = models, cols = conditions)
    fig, axes = plt.subplots(len(MODELS), len(CONDS), figsize=(13, 8))
    last_im = None
    for r, model in enumerate(MODELS):
        for c, cond in enumerate(CONDS):
            cm = _read_norm(model, cond, rq2)
            ax = axes[r][c]
            if cm is None:
                ax.axis("off"); continue
            last_im = _draw(ax, cm, f"{MODEL_LABEL[model]} - {condition_label[cond]}")
    fig.suptitle("Figure 1. Confusion matrices (recall per true class), "
                 f"{source.upper()} baselines across conditions", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    grid_out = figure_dir / "figure1_confusion_grid.png"
    fig.savefig(grid_out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {grid_out.name}")
    print(f"\nFigures in: {figure_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--source", default="wisdm")
    parser.add_argument("--target", default="uci")
    args = parser.parse_args()
    main(args.run_dir, args.source, args.target)
