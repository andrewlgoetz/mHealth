"""Prepare UCI HAPT windows, Random Forest features, and participant splits."""

import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from preprocessing_common import (
    ACTIVITY_NAMES,
    CHANNELS,
    RF_FEATURE_NAMES,
    SAMPLING_RATE_HZ,
    STRIDE,
    WINDOW_LENGTH,
    extract_rf_features,
)


ACTIVITY_IDS = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
GRAVITY = 9.80665
SPLIT_SEEDS = range(42, 47)


def read_acceleration(path):
    readings = []
    with path.open() as recording:
        for line in recording:
            fields = line.split()
            if len(fields) == 3:
                try:
                    readings.append([float(value) for value in fields])
                    continue
                except ValueError:
                    pass

            # Keep a placeholder so later annotation indices still line up.
            readings.append([np.nan, np.nan, np.nan])

    return np.array(readings).reshape(-1, 3)


def recording_segments(readings, intervals, discarded):
    valid = np.isfinite(readings).all(axis=1)
    discarded["invalid_raw_readings"] += int(np.count_nonzero(~valid))
    previous_end = 0

    for activity, first, last in intervals:
        # Treat the annotation endpoints as one-based and inclusive.
        start = first - 1
        end = last
        if not previous_end <= start < end <= len(readings):
            raise ValueError(f"Invalid or overlapping UCI annotation [{first}, {last}]")

        # Count invalid rows separately so they only appear once in the raw totals.
        discarded["unlabelled_raw_readings"] += int(np.count_nonzero(valid[previous_end:start]))
        if start > previous_end:
            discarded["unlabelled_segments"] += 1
        previous_end = end

        if activity not in ACTIVITY_IDS:
            discarded["excluded_activity_segments"] += 1
            discarded["excluded_activity_raw_readings"] += int(np.count_nonzero(valid[start:end]))
            continue

        # Split at missing readings before filtering so no window crosses a gap.
        boundaries = np.flatnonzero(np.diff(valid[start:end], prepend=False, append=False))
        if len(boundaries) == 0:
            discarded["all_invalid_segments"] += 1

        for left, right in boundaries.reshape(-1, 2):
            raw_start = start + left
            segment = readings[raw_start:start + right] * GRAVITY
            yield ACTIVITY_IDS[activity], raw_start, segment

    discarded["unlabelled_raw_readings"] += int(np.count_nonzero(valid[previous_end:]))
    if len(readings) > previous_end:
        discarded["unlabelled_segments"] += 1


def make_windows(raw_dir):
    labels = np.loadtxt(raw_dir / "labels.txt", dtype=np.int64, ndmin=2)
    recordings = {}
    for experiment, user, activity, first, last in labels.tolist():
        recordings.setdefault((experiment, user), []).append((activity, first, last))

    windows, activities, participants, segments, starts = [], [], [], [], []
    discarded = dict.fromkeys([
        "invalid_raw_readings", "unlabelled_segments", "unlabelled_raw_readings",
        "excluded_activity_segments", "excluded_activity_raw_readings",
        "all_invalid_segments", "short_segments", "unused_resampled_readings",
    ], 0)

    for (experiment, user), intervals in sorted(recordings.items()):
        readings = read_acceleration(raw_dir / f"acc_exp{experiment:02d}_user{user:02d}.txt")
        intervals.sort(key=lambda row: row[1])
        person = f"uci_{user:02d}"

        for label, raw_start, segment in recording_segments(readings, intervals, discarded):
            samples = resample_poly(segment, up=2, down=5, axis=0)
            if len(samples) < WINDOW_LENGTH:
                discarded["short_segments"] += 1
                discarded["unused_resampled_readings"] += len(samples)
                continue

            segment_id = f"{person}_exp{experiment:02d}_start{raw_start}"
            for start in range(0, len(samples) - WINDOW_LENGTH + 1, STRIDE):
                windows.append(samples[start:start + WINDOW_LENGTH])
                activities.append(label)
                participants.append(person)
                segments.append(segment_id)
                starts.append(start)

            discarded["unused_resampled_readings"] += len(samples) - start - WINDOW_LENGTH

    data = {
        "X": np.array(windows, dtype=np.float32).reshape(-1, WINDOW_LENGTH, 3),
        "y": np.array(activities, dtype=np.int64),
        "participant_id": np.array(participants, dtype=str),
        "segment_id": np.array(segments, dtype=str),
        "start_sample": np.array(starts, dtype=np.int64),
    }
    return data, discarded


def make_splits(data):
    participants = np.unique(data["participant_id"])
    all_labels = set(ACTIVITY_IDS.values())
    labels_by_person = {}
    for person in participants:
        labels_by_person[person] = set(data["y"][data["participant_id"] == person])

    test_size = ceil(0.30 * len(participants))
    val_size = ceil(0.20 * (len(participants) - test_size))
    splits = {}
    for seed in SPLIT_SEEDS:
        rng = np.random.default_rng(seed)
        for _ in range(1000):
            shuffled = rng.permutation(participants).tolist()
            test = shuffled[:test_size]
            validation = shuffled[test_size:test_size + val_size]
            train = shuffled[test_size + val_size:]

            # Retry based only on whether all five activities are present.
            for group in [train, validation, test]:
                group_labels = set()
                for person in group:
                    group_labels.update(labels_by_person[person])
                if group_labels != all_labels:
                    break
            else:
                splits[str(seed)] = {
                    "train": sorted(train),
                    "validation": sorted(validation),
                    "test": sorted(test),
                    "adaptation": sorted(train + validation),
                }
                break
        else:
            raise ValueError(f"Could not find a split with all five activities for seed {seed}")

    return splits


def validate_windows(data, participant_prefix="uci_"):
    windows = data["X"]
    count = len(windows)
    if windows.shape != (count, WINDOW_LENGTH, len(CHANNELS)) or windows.dtype != np.float32:
        raise ValueError("Expected float32 windows with shape (N, 100, 3)")
    if not np.isfinite(windows).all():
        raise ValueError("Prepared windows contain nonfinite values")

    for key in ["y", "start_sample"]:
        if data[key].shape != (count,) or data[key].dtype != np.int64:
            raise ValueError(f"Expected an int64 vector of length N for {key}")
    for key in ["participant_id", "segment_id"]:
        if data[key].shape != (count,) or data[key].dtype.kind != "U":
            raise ValueError(f"Expected a string vector of length N for {key}")
    if set(data["y"]) != set(range(len(ACTIVITY_NAMES))):
        raise ValueError("Expected all five activity IDs, 0 through 4")
    if not all(person.startswith(participant_prefix) for person in data["participant_id"]):
        raise ValueError(f"Expected participant IDs to start with {participant_prefix}")

    # Each segment has one participant and activity, with consecutive window starts.
    segment_info = {}
    for segment, person, label, start in zip(
        data["segment_id"], data["participant_id"], data["y"], data["start_sample"]
    ):
        expected = segment_info.get(segment, (person, label, 0))
        if (person, label, start) != expected:
            raise ValueError(f"Inconsistent window sequence for {segment}")
        segment_info[segment] = (person, label, start + STRIDE)


def validate_splits(data, splits):
    participants = set(data["participant_id"])
    test_size = ceil(0.30 * len(participants))
    val_size = ceil(0.20 * (len(participants) - test_size))
    sizes = {"train": len(participants) - test_size - val_size,
             "validation": val_size, "test": test_size}
    all_labels = set(range(len(ACTIVITY_NAMES)))

    if set(splits) != {str(seed) for seed in SPLIT_SEEDS}:
        raise ValueError("Expected participant splits for seeds 42 through 46")

    for seed, split in splits.items():
        assigned = set()
        for group, size in sizes.items():
            group_participants = split[group]
            unique_participants = set(group_participants)
            if len(group_participants) != size or len(unique_participants) != size:
                raise ValueError(f"Wrong number of participants in {group} for seed {seed}")
            if assigned & unique_participants:
                raise ValueError(f"Participant overlap for seed {seed}")
            assigned.update(unique_participants)

            in_group = np.isin(data["participant_id"], group_participants)
            if set(data["y"][in_group]) != all_labels:
                raise ValueError(f"Missing activities in {group} for seed {seed}")

        if assigned != participants:
            raise ValueError(f"Incorrect participants for seed {seed}")
        if set(split["adaptation"]) != set(split["train"] + split["validation"]):
            raise ValueError(f"Incorrect adaptation pool for seed {seed}")


def print_checks(data, splits, discarded):
    print(f"Saved {len(data['y'])} windows.")
    print("Windows by activity")
    for label, activity in enumerate(ACTIVITY_NAMES):
        print(f"  {activity}: {np.count_nonzero(data['y'] == label)}")

    print("Windows by participant")
    for person, count in sorted(Counter(data["participant_id"]).items()):
        print(f"  {person}: {count}")

    print("Discard counts")
    for name, count in discarded.items():
        print(f"  {name}: {count}")

    print("Non-overlapping adaptation windows by activity, in label order 0 to 4")
    non_overlapping = data["start_sample"] % WINDOW_LENGTH == 0
    for seed, split in splits.items():
        in_pool = np.isin(data["participant_id"], split["adaptation"])
        counts = np.bincount(data["y"][in_pool & non_overlapping], minlength=len(ACTIVITY_NAMES))
        print(f"  Seed {seed}: {counts.tolist()}")
        for activity, count in zip(ACTIVITY_NAMES, counts):
            if count < 50:
                print(f"    {activity} has only {count} of the required 50 windows.")


def main():
    data_dir = Path(__file__).resolve().parent / "data"
    release_folder = "smartphone+based+recognition+of+human+activities+and+postural+transitions"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=data_dir / release_folder / "RawData")
    parser.add_argument("--output-dir", type=Path, default=data_dir / "processed")
    args = parser.parse_args()

    data, discarded = make_windows(args.raw_dir)
    validate_windows(data)
    features = extract_rf_features(data["X"])
    if features.shape != (len(data["y"]), 21) or not np.isfinite(features).all():
        raise ValueError("Expected 21 finite Random Forest features per window")

    metadata = {
        "release": "UCI 341 HAPT v2.1",
        "units": "m/s²",
        "channels": CHANNELS,
        "label_mapping": dict(zip(ACTIVITY_NAMES, range(len(ACTIVITY_NAMES)))),
        "sampling_rate_hz": SAMPLING_RATE_HZ,
        "window_length_samples": WINDOW_LENGTH,
        "stride_samples": STRIDE,
        "annotation_indexing": "one-based, inclusive endpoints",
        "rf_feature_file": "uci_rf_features.npy",
        "rf_feature_order": RF_FEATURE_NAMES,
        "discard_counts": discarded,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "participant_splits.json"
    manifest = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "uci" not in manifest:
        manifest["uci"] = make_splits(data)
    splits = manifest["uci"]
    validate_splits(data, splits)

    np.savez_compressed(args.output_dir / "uci.npz", **data)
    np.save(args.output_dir / "uci_rf_features.npy", features)
    (args.output_dir / "uci_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print_checks(data, splits, discarded)


if __name__ == "__main__":
    main()
