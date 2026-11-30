"""Prepare UCI target normalization statistics and labeled samples for RQ3."""

import argparse
import json
from pathlib import Path

import numpy as np

from prepare_uci import validate_splits, validate_windows
from preprocessing_common import ACTIVITY_NAMES, CHANNELS, RF_FEATURE_NAMES, WINDOW_LENGTH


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
    default_dir = Path(__file__).resolve().parent / "data" / "processed"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=default_dir)
    args = parser.parse_args()
    processed = args.processed_dir

    with np.load(processed / "uci.npz", allow_pickle=False) as saved:
        data = dict(saved)
    rf_features = np.load(processed / "uci_rf_features.npy", allow_pickle=False)
    manifest = json.loads((processed / "participant_splits.json").read_text(encoding="utf-8"))
    metadata = json.loads((processed / "uci_metadata.json").read_text(encoding="utf-8"))

    validate_windows(data)
    validate_splits(data, manifest["uci"])
    if metadata["rf_feature_order"] != RF_FEATURE_NAMES:
        raise ValueError("UCI Random Forest features do not match the shared column order.")
    if rf_features.shape != (len(data["y"]), len(RF_FEATURE_NAMES)):
        raise ValueError("Expected one row of 21 Random Forest features per UCI window.")

    split_results = prepare_target(data, rf_features, manifest["uci"])
    output = {
        "target": "uci",
        "window_file": "uci.npz",
        "budgets_per_activity": BUDGETS,
        "sampling_repetitions": SAMPLING_REPETITIONS,
        "sampling_seed_rule": "Seed each split's sampler with its saved split seed.",
        "row_index_rule": "Use the first budget rows per activity in the selected repetition.",
        "cnn_channel_order": CHANNELS,
        "rf_feature_order": RF_FEATURE_NAMES,
        "splits": split_results,
    }
    output_path = processed / "uci_rq3_preparation.json"
    output_path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved UCI RQ3 preparation for {len(split_results)} splits to {output_path}")
    for seed, split_result in split_results.items():
        counts = split_result["non_overlapping_candidates_by_activity"]
        print(f"Split {seed} non-overlapping windows in activity order 0 to 4: {list(counts.values())}")


if __name__ == "__main__":
    main()
