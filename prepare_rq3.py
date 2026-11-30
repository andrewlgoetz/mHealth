"""Prepare target normalization statistics and labeled samples for RQ3."""

import argparse
import json
from pathlib import Path

import numpy as np

from config import OUTPUT_DIR
from prepare_uci import validate_splits, validate_windows
from preprocessing_common import ACTIVITY_NAMES, CHANNELS, RF_FEATURE_NAMES, WINDOW_LENGTH
from src.features import FEATURE_NAMES, features_for_windows


BUDGETS = (1, 5, 10, 20, 50)
SAMPLING_REPETITIONS = 3


def sample_label_budgets(data, adaptation_rows, split_seed):
    """Draw one ordered sample per activity and repetition."""
    starts = data["start_sample"][adaptation_rows]
    candidates = adaptation_rows[starts % WINDOW_LENGTH == 0]
    candidates_by_activity = {}

    for label, activity in enumerate(ACTIVITY_NAMES):
        rows = candidates[data["y"][candidates] == label]
        if len(rows) < max(BUDGETS):
            raise ValueError(
                f"Split {split_seed}: {activity} has {len(rows)} non-overlapping "
                f"adaptation windows. The largest budget requires {max(BUDGETS)}."
            )
        candidates_by_activity[activity] = rows

    # Smaller budgets take prefixes of the same draw, keeping budgets nested.
    rng = np.random.default_rng(split_seed)
    repetitions = []
    for _ in range(SAMPLING_REPETITIONS):
        sample = {}
        for activity, rows in candidates_by_activity.items():
            sample[activity] = rng.choice(rows, size=max(BUDGETS), replace=False).tolist()
        repetitions.append(sample)

    counts = {activity: len(rows) for activity, rows in candidates_by_activity.items()}
    return repetitions, counts


def normalization_statistics(values, axis):
    mean = np.mean(values, axis=axis, dtype=np.float64)
    std = np.std(values, axis=axis, dtype=np.float64, ddof=0)
    return {"mean": mean.tolist(), "std": std.tolist()}


def prepare_target(data, rf_features, splits):
    result = {}
    for seed, split in splits.items():
        in_adaptation = np.isin(data["participant_id"], split["adaptation"])
        adaptation_rows = np.flatnonzero(in_adaptation)
        repetitions, counts = sample_label_budgets(data, adaptation_rows, int(seed))

        # Fit on the full adaptation pool for every budget and repetition.
        cnn_windows = data["X"][adaptation_rows]
        forest_features = rf_features[adaptation_rows]
        if not np.isfinite(forest_features).all():
            raise ValueError(f"Split {seed}: adaptation features contain nonfinite values.")
        result[seed] = {
            "non_overlapping_candidates_by_activity": counts,
            "sampled_rows_by_repetition": repetitions,
            "normalization": {
                "cnn": normalization_statistics(cnn_windows, axis=(0, 1)),
                "rf": normalization_statistics(forest_features, axis=0),
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["uci", "wisdm"], default="uci")
    parser.add_argument("--processed-dir", type=Path)
    args = parser.parse_args()
    if args.target == "uci":
        processed = args.processed_dir or Path(__file__).resolve().parent / "data" / "processed"
        window_file = "uci.npz"
        manifest = json.loads((processed / "participant_splits.json").read_text(encoding="utf-8"))
        splits = manifest["uci"]
        metadata = json.loads((processed / "uci_metadata.json").read_text(encoding="utf-8"))
        if metadata["rf_feature_order"] != RF_FEATURE_NAMES:
            raise ValueError("UCI Random Forest features do not match the shared column order.")
        rf_features = np.load(processed / "uci_rf_features.npy", allow_pickle=False)
        feature_order = RF_FEATURE_NAMES
    else:
        processed = args.processed_dir or OUTPUT_DIR
        window_file = "wisdm_windows.npz"
        manifest = json.loads((processed / "wisdm_splits.json").read_text(encoding="utf-8"))
        splits = {}
        for seed, split in manifest["splits"].items():
            splits[seed] = {
                "train": split["train"],
                "validation": split["val"],
                "test": split["test"],
                "adaptation": split["adaptation_pool"],
            }
        feature_order = FEATURE_NAMES

    with np.load(processed / window_file, allow_pickle=False) as saved:
        data = dict(saved)
    validate_windows(data, participant_prefix=f"{args.target}_")
    validate_splits(data, splits)
    if args.target == "wisdm":
        rf_features = features_for_windows(data["X"])
    if rf_features.shape != (len(data["y"]), len(feature_order)):
        raise ValueError("Expected one row of Random Forest features per window.")

    split_results = prepare_target(data, rf_features, splits)
    output = {
        "target": args.target,
        "window_file": window_file,
        "budgets_per_activity": BUDGETS,
        "sampling_repetitions": SAMPLING_REPETITIONS,
        "sampling_seed_rule": "Seed each split's sampler with its saved split seed.",
        "row_index_rule": "Use the first budget rows per activity in the selected repetition.",
        "cnn_channel_order": CHANNELS,
        "rf_feature_order": feature_order,
        "splits": split_results,
    }
    output_path = processed / f"{args.target}_rq3_preparation.json"
    output_path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.target.upper()} RQ3 preparation for {len(split_results)} splits to {output_path}")
    for seed, split_result in split_results.items():
        counts = split_result["non_overlapping_candidates_by_activity"]
        print(f"Split {seed} non-overlapping windows in activity order 0 to 4: {list(counts.values())}")


if __name__ == "__main__":
    main()
