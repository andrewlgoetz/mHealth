"""Run RF and CNN adaptation on the same held-out subjects as the baselines."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import f1_score
import torch

from config import ID_TO_LABEL, N_CLASSES, OUTPUT_DIR, ROOT, SPLIT_SEEDS, WINDOW_LEN
from prepare_rq3 import BUDGETS, SAMPLING_REPETITIONS
from src.datasets import WindowSet, load_manifest
from src.evaluation import ChannelStandardizer, FeatureStandardizer, compute_metrics
from src.features import FEATURE_NAMES, features_for_windows
from src.models import load_baseline


DIRECTIONS = (("uci", "wisdm"), ("wisdm", "uci"))
CORAL_RIDGE = 1.0
LEARNING_RATES = (0.001, 0.003, 0.01)
UPDATE_STEPS = (10, 30)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_checkpoint(baseline_dir, source, target, model, seed, train, test):
    directory = baseline_dir / f"{source}_to_{target}" / "models" / source / model / seed
    training = read_json(directory / "training.json")
    metrics = read_json(directory / "metrics.json")
    if set(training["source_train_participants"]) != set(train):
        raise ValueError(f"{directory}: source-training participants differ from the manifest.")
    if metrics["target"] != target or set(metrics["target_test_participants"]) != set(test):
        raise ValueError(f"{directory}: target-test participants differ from the manifest.")
    return directory, load_baseline(directory)


def covariance_power(features, power):
    covariance = np.cov(features, rowvar=False)
    regularized = covariance + CORAL_RIDGE * np.eye(covariance.shape[0])
    values, vectors = np.linalg.eigh(regularized)
    return (vectors * values ** power) @ vectors.T


def align_source(source, target_adaptation):
    # Whiten source features, then give them the target covariance.
    whiten = covariance_power(source, -0.5)
    recolor = covariance_power(target_adaptation, 0.5)
    return (source @ whiten) @ recolor


@torch.no_grad()
def cnn_embeddings(cnn, standardizer, windows):
    # Evaluation mode also freezes the batch-normalization running statistics.
    cnn.model.eval()
    embeddings = []
    for start in range(0, len(windows), cnn.batch_size):
        batch = standardizer.transform(windows[start:start + cnn.batch_size])
        tensor = cnn._to_tensor(batch).to(cnn.device)
        embeddings.append(cnn.model.net(tensor).squeeze(-1))
    return torch.cat(embeddings)


def tune_classifier(original, embeddings, labels, rate, steps):
    # Every fit starts from the same checkpoint, including at the smallest budget.
    classifier = deepcopy(original)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=rate)
    loss_function = torch.nn.CrossEntropyLoss()
    labels = torch.as_tensor(labels, dtype=torch.long, device=embeddings.device)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = loss_function(classifier(embeddings), labels)
        loss.backward()
        optimizer.step()
    return classifier


@torch.no_grad()
def predict_classifier(classifier, embeddings):
    return classifier(embeddings).argmax(dim=1).cpu().numpy()


def choose_fine_tuning(cnn, standardizer, source, validation_people, seed):
    """Select settings by leaving one source-validation participant out at a time."""
    validation = source.mask_for_participants(validation_people)
    people = source.participant_id[validation]
    labels = source.y[validation]
    starts = source.start_sample[validation]
    embeddings = cnn_embeddings(cnn, standardizer, source.X[validation])
    rng = np.random.default_rng(int(seed))

    folds = []
    for person in validation_people:
        query = people == person
        candidates = np.flatnonzero(~query & (starts % WINDOW_LEN == 0))
        by_label = [candidates[labels[candidates] == label] for label in range(N_CLASSES)]
        if all(len(rows) for rows in by_label):
            support = [rng.choice(rows) for rows in by_label]
            folds.append((support, np.flatnonzero(query)))

    if not folds:
        raise ValueError(f"No source-validation folds can supply all classes for seed {seed}.")
    actual = np.concatenate([labels[query] for _, query in folds])
    observed = np.unique(actual)
    scores = []
    for steps in UPDATE_STEPS:
        for rate in LEARNING_RATES:
            predictions = []
            for support, query in folds:
                classifier = tune_classifier(
                    cnn.model.classifier, embeddings[support], labels[support], rate, steps
                )
                predictions.append(predict_classifier(classifier, embeddings[query]))
            macro_f1 = f1_score(actual, np.concatenate(predictions), labels=observed,
                                average="macro", zero_division=0)
            scores.append({"rate": rate, "steps": steps, "macro_f1": float(macro_f1)})

    # The first maximum favors fewer steps, then a smaller learning rate.
    selected = max(scores, key=lambda score: score["macro_f1"])
    return {
        "selected": selected,
        "eligible_validation_people": len(folds),
        "scored_activity_ids": observed.tolist(),
        "candidate_scores": scores,
    }


def sampled_target_rows(repetitions, target, adaptation):
    """Check saved sample labels, participant membership, and non-overlap."""
    if len(repetitions) != SAMPLING_REPETITIONS:
        raise ValueError("The target sample plan must have three repetitions.")
    all_rows = []
    for draw in repetitions:
        rows = []
        for label, name in ID_TO_LABEL.items():
            indices = np.asarray(draw[name], dtype=int)
            if (len(indices) != max(BUDGETS) or np.any(indices < 0)
                    or np.any(indices >= len(target.y))):
                raise ValueError(f"Invalid saved sample rows for {name}.")
            if not np.all(adaptation[indices] & (target.y[indices] == label)):
                raise ValueError(f"Samples for {name} must come from target adaptation participants.")
            rows.append(indices)
        used = np.concatenate(rows)
        windows = set(zip(target.segment_id[used], target.start_sample[used]))
        if len(windows) != len(used) or np.any(target.start_sample[used] % WINDOW_LEN):
            raise ValueError("Fine-tuning samples must be unique and non-overlapping.")
        all_rows.append(rows)
    return all_rows


def run_split(baseline_dir, source, target, source_split, target_split, seed,
              target_features, repetitions, selected):
    train_people = source_split["train"]
    test_people = target_split["test"]
    test = target.mask_for_participants(test_people)
    adaptation = target.mask_for_participants(target_split["adaptation_pool"])
    if np.any(test & adaptation):
        raise ValueError("Target adaptation and test participants overlap.")
    test_labels = target.y[test]
    test_windows = target.X[test]
    direction = f"{source.name}_to_{target.name}"
    results = []

    def record(model, method, predicted, budget=0, repetition=None):
        metrics = compute_metrics(test_labels, predicted)
        results.append({
            "direction": direction, "seed": int(seed), "model": model,
            "method": method, "labels_per_activity": budget, "repetition": repetition,
            **metrics,
        })

    rf_dir, (forest, source_rf) = load_checkpoint(
        baseline_dir, source.name, target.name, "random_forest", seed, train_people, test_people
    )
    if read_json(rf_dir / "training.json")["feature_order"] != FEATURE_NAMES:
        raise ValueError(f"{rf_dir}: unexpected Random Forest feature order.")
    target_rf = FeatureStandardizer().fit(target_features[adaptation])
    test_features = target_features[test]
    target_test_rf = target_rf.transform(test_features)
    record("RF", "Unadapted", forest.predict(source_rf.transform(test_features)))
    record("RF", "Normalization", forest.predict(target_test_rf))

    with np.load(rf_dir / "source_training.npz", allow_pickle=False) as saved:
        source_features = source_rf.transform(saved["X"])
        source_labels = saved["y"]
    target_adapt_rf = target_rf.transform(target_features[adaptation])
    aligned = align_source(source_features, target_adapt_rf)
    coral_forest = clone(forest.clf).fit(aligned, source_labels)
    record("RF", "CORAL", coral_forest.predict(target_test_rf))

    _, (cnn, source_cnn) = load_checkpoint(
        baseline_dir, source.name, target.name, "cnn", seed, train_people, test_people
    )
    target_cnn = ChannelStandardizer().fit(target.X[adaptation])
    test_embeddings = cnn_embeddings(cnn, source_cnn, test_windows)
    record("CNN", "Unadapted", predict_classifier(cnn.model.classifier, test_embeddings))
    record("CNN", "Normalization", cnn.predict(target_cnn.transform(test_windows)))

    for repetition, rows in enumerate(sampled_target_rows(repetitions, target, adaptation), start=1):
        # Compute the frozen embeddings once for the largest budget in this repetition.
        row_ids = np.concatenate(rows)
        labels = target.y[row_ids]
        embeddings = cnn_embeddings(cnn, source_cnn, target.X[row_ids])
        positions_by_activity = np.arange(len(row_ids)).reshape(N_CLASSES, max(BUDGETS))
        for budget in BUDGETS:
            selected_rows = positions_by_activity[:, :budget].ravel()
            classifier = tune_classifier(cnn.model.classifier, embeddings[selected_rows],
                                         labels[selected_rows], selected["rate"], selected["steps"])
            predicted = predict_classifier(classifier, test_embeddings)
            record("CNN", "Fine-tuning", predicted, budget, repetition)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, default=OUTPUT_DIR / "baseline_rerun")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "rq3")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    datasets = {name: WindowSet.load(name) for name in ["uci", "wisdm"]}
    manifests = {name: load_manifest(name)["splits"] for name in datasets}
    calibration = {}
    for source, target in DIRECTIONS:
        calibration[source] = {}
        for seed in map(str, SPLIT_SEEDS):
            split = manifests[source][seed]
            _, (cnn, standardizer) = load_checkpoint(
                args.baseline_dir, source, target, "cnn", seed,
                split["train"], manifests[target][seed]["test"],
            )
            settings = choose_fine_tuning(cnn, standardizer, datasets[source], split["val"], seed)
            calibration[source][seed] = settings
        print(f"Selected classifier settings using {source.upper()} validation participants.")
    write_json(args.output_dir / "calibration.json", calibration)

    plan_paths = {
        "uci": ROOT / "data" / "processed" / "uci_rq3_preparation.json",
        "wisdm": OUTPUT_DIR / "wisdm_rq3_preparation.json",
    }
    results = []
    for source, target in DIRECTIONS:
        plan = read_json(plan_paths[target])
        if plan["target"] != target or tuple(plan["budgets_per_activity"]) != BUDGETS:
            raise ValueError(f"Unexpected RQ3 sample plan for {target}.")
        features = features_for_windows(datasets[target].X)
        for seed in map(str, SPLIT_SEEDS):
            selected = calibration[source][seed]["selected"]
            repetitions = plan["splits"][seed]["sampled_rows_by_repetition"]
            results.extend(run_split(
                args.baseline_dir, datasets[source], datasets[target], manifests[source][seed],
                manifests[target][seed], seed, features, repetitions, selected,
            ))
            print(f"Evaluated {source.upper()} to {target.upper()}, split {seed}.")
    write_json(args.output_dir / "runs.json", {"coral_ridge": CORAL_RIDGE, "runs": results})
    print(f"Saved {len(results)} evaluations in {args.output_dir}.")


if __name__ == "__main__":
    main()
