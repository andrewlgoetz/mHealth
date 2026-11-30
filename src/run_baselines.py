"""Train and save the RQ1 baselines, then evaluate the saved-split conditions."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from config import DATASET_NAME, OUTPUT_DIR
from src.datasets import WindowSet, load_manifest
from src.evaluation import (
    ChannelStandardizer, FeatureStandardizer, aggregate_over_seeds, compute_metrics,
)
from src.features import FEATURE_NAMES
from src.models import CNNBaseline, RandomForestBaseline
from src.reporting import Log, append_aggregate, append_result


MODEL_NAMES = {"rf": "random_forest", "cnn": "cnn"}


def train_and_save(key, source, labels, seed, artifact_dir, split):
    artifact_dir.mkdir(parents=True, exist_ok=True)
    details = {"seed": seed, "source_train_participants": split["train"]}
    if key == "rf":
        model = RandomForestBaseline(random_state=seed)
        standardizer = FeatureStandardizer().fit(source)
        model.fit(standardizer.transform(source), labels)
        np.savez_compressed(artifact_dir / "source_training.npz", X=source, y=labels)
        joblib.dump(model.clf, artifact_dir / "model.joblib")
        details["settings"] = model.clf.get_params()
        details["feature_order"] = FEATURE_NAMES
    else:
        model = CNNBaseline(seed=seed)
        standardizer = ChannelStandardizer().fit(source)
        model.fit(standardizer.transform(source), labels)
        weights = {name: value.cpu() for name, value in model.model.state_dict().items()}
        torch.save(weights, artifact_dir / "model.pt")
        details["settings"] = {
            "epochs": model.epochs, "batch_size": model.batch_size, "lr": model.lr,
        }
        details["channels"] = ["x", "y", "z"]
        details["final_layer"] = "classifier"

    details["mean"] = standardizer.mean_.tolist()
    details["std"] = standardizer.std_.tolist()
    (artifact_dir / "training.json").write_text(
        json.dumps(details, indent=2) + "\n", encoding="utf-8"
    )
    return model, standardizer


def run_model(key, source_name, target_name=None, run_dir=OUTPUT_DIR):
    model_label = MODEL_NAMES[key]
    source = WindowSet.load(source_name)
    source_splits = load_manifest(source_name)["splits"]
    source_inputs = source.X if key == "cnn" else RandomForestBaseline.extract(source.X)

    if target_name:
        target = WindowSet.load(target_name)
        target_splits = load_manifest(target_name)["splits"]
        target_inputs = target.X if key == "cnn" else RandomForestBaseline.extract(target.X)

    results_path = run_dir / "results.xlsx"
    conditions = {"in_domain": [], "unseen_subject": [], "cross_dataset": []}

    for seed in sorted(source_splits, key=int):
        split = source_splits[seed]
        train = source.mask_for_participants(split["train"])
        artifact_dir = run_dir / "models" / source_name / model_label / seed
        model, standardizer = train_and_save(
            key, source_inputs[train], source.y[train], int(seed), artifact_dir, split
        )

        evaluation_sets = [
            ("in_domain", None, source_inputs, source.y, source.mask_for_participants(split["val"])),
            ("unseen_subject", None, source_inputs, source.y, source.mask_for_participants(split["test"])),
        ]
        seed_results = {}
        if target_name:
            target_test = target_splits[seed]["test"]
            test = target.mask_for_participants(target_test)
            evaluation_sets.append(("cross_dataset", target_name, target_inputs, target.y, test))
            seed_results["target"] = target_name
            seed_results["target_test_participants"] = target_test

        for condition, evaluated_target, inputs, labels, mask in evaluation_sets:
            predicted = model.predict(standardizer.transform(inputs[mask]))
            metrics = compute_metrics(labels[mask], predicted)
            Log.seed(model_label, condition, seed, metrics)
            conditions[condition].append(metrics)
            append_result(model_label, source_name, evaluated_target, condition, seed, metrics,
                          path=results_path)
            seed_results[condition] = metrics

        (artifact_dir / "metrics.json").write_text(
            json.dumps(seed_results, indent=2) + "\n", encoding="utf-8"
        )

    summary = []
    for condition, results in conditions.items():
        if not results:
            continue
        aggregate = aggregate_over_seeds(results)
        evaluated_target = target_name if condition == "cross_dataset" else None
        append_aggregate(model_label, source_name, evaluated_target, condition, aggregate,
                         path=results_path)
        summary.append((model_label, condition, aggregate["accuracy_mean"], aggregate["accuracy_std"],
                        aggregate["macro_f1_mean"], aggregate["macro_f1_std"]))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["rf", "cnn", "both"], default="both")
    parser.add_argument("--source", default=DATASET_NAME)
    parser.add_argument("--target", help="dataset for cross-dataset evaluation")
    parser.add_argument("--run-dir", type=Path, default=OUTPUT_DIR,
                        help="directory for the results workbook and model artifacts")
    args = parser.parse_args()

    keys = ["rf", "cnn"] if args.model == "both" else [args.model]
    all_rows = []
    for key in keys:
        Log.section(f"Step 1 Baseline: {MODEL_NAMES[key]} (source={args.source})")
        all_rows.extend(run_model(key, args.source, args.target, args.run_dir))

    Log.summary_table(all_rows)
    print(f"Results written to: {args.run_dir / 'results.xlsx'}")


if __name__ == "__main__":
    main()
