"""Export per-class F1 and confusion matrices from saved baseline predictions."""
import argparse
import json
from pathlib import Path

import numpy as np

from config import DATASET_NAME, ID_TO_LABEL, N_CLASSES, OUTPUT_DIR, SPLIT_SEEDS


ACTIVITIES = [ID_TO_LABEL[i] for i in range(N_CLASSES)]
MODELS = ("random_forest", "cnn")
CONDITIONS = ("in_domain", "unseen_subject", "cross_dataset")


def write_confusion(path, matrix, normalized=False):
    if normalized:
        row_sums = np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        matrix = matrix / row_sums

    lines = ["true\\pred," + ",".join(ACTIVITIES)]
    for label, row in zip(ACTIVITIES, matrix):
        numbers = [f"{value:.4f}" if normalized else str(int(value)) for value in row]
        lines.append(",".join([label] + numbers))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--source", default=DATASET_NAME)
    args = parser.parse_args()

    output = args.run_dir / "rq2_for_siddharth"
    output.mkdir(parents=True, exist_ok=True)
    rows = ["model,condition," + ",".join(ACTIVITIES)]
    insights = [f"# RQ2 per-class F1 ({args.source.upper()} source)", "",
                "| Model | Condition | " + " | ".join(ACTIVITIES) + " |",
                "|---|---|" + "---|" * len(ACTIVITIES)]

    for model in MODELS:
        model_dir = args.run_dir / "models" / args.source / model
        if not model_dir.exists():
            continue
        runs = []
        for seed in SPLIT_SEEDS:
            path = model_dir / str(seed) / "metrics.json"
            runs.append(json.loads(path.read_text(encoding="utf-8")))

        for condition in CONDITIONS:
            if not any(condition in run for run in runs):
                continue
            results = [run[condition] for run in runs]
            confusion = np.sum([row["confusion"] for row in results], axis=0)
            class_scores = [np.mean([row["per_class_f1"][activity] for row in results])
                            for activity in ACTIVITIES]
            scores = [f"{score:.4f}" for score in class_scores]
            prefix = f"confusion_{model}_{condition}"
            write_confusion(output / f"{prefix}.csv", confusion)
            write_confusion(output / f"{prefix}_normalized.csv", confusion, normalized=True)
            rows.append(",".join([model, condition] + scores))
            insights.append("| " + " | ".join([model, condition] + scores) + " |")

    if len(rows) == 1:
        raise FileNotFoundError(f"No saved baseline metrics for {args.source} in {args.run_dir}")
    (output / "per_class_f1.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (output / "rq2_insights.md").write_text("\n".join(insights) + "\n", encoding="utf-8")
    print(f"Saved RQ2 exports to {output}")


if __name__ == "__main__":
    main()
