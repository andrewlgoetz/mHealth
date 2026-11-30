"""Build Table 3, the RQ3 results workbook, and the label-efficiency figure."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from config import ID_TO_LABEL, N_CLASSES, OUTPUT_DIR, SPLIT_SEEDS
from prepare_rq3 import BUDGETS, SAMPLING_REPETITIONS


DIRECTIONS = ("uci_to_wisdm", "wisdm_to_uci")
TABLE_METHODS = (
    ("RF", "Unadapted", 0), ("RF", "Normalization", 0), ("RF", "CORAL", 0),
    ("CNN", "Unadapted", 0), ("CNN", "Normalization", 0), ("CNN", "Fine-tuning", 20),
)
METHODS = TABLE_METHODS[:-1] + tuple(("CNN", "Fine-tuning", budget) for budget in BUDGETS)
ACTIVITIES = list(ID_TO_LABEL.values())
METRIC_NAMES = ["Accuracy", "Macro F1", *ACTIVITIES]


def method_key(run):
    return (run["direction"], run["model"], run["method"], run["labels_per_activity"])


def scores(run):
    return [run["accuracy"], run["macro_f1"]] + [
        run["per_class_f1"][activity] for activity in ACTIVITIES
    ]


def summarize(runs):
    by_split = defaultdict(list)
    for row in runs:
        key = method_key(row) + (row["seed"],)
        by_split[key].append(row)

    split_scores = {}
    for direction in DIRECTIONS:
        for model, method, budget in METHODS:
            key = (direction, model, method, budget)
            seed_scores = []
            for seed in SPLIT_SEEDS:
                rows = by_split.pop(key + (seed,), [])
                repetitions = [row["repetition"] for row in rows]
                expected = list(range(1, SAMPLING_REPETITIONS + 1)) if budget else [None]
                if len(repetitions) != len(expected) or set(repetitions) != set(expected):
                    raise ValueError(f"Missing or duplicate RQ3 runs for {key}, split {seed}.")
                seed_scores.append(np.mean([scores(row) for row in rows], axis=0))
            split_scores[key] = np.asarray(seed_scores)
    if by_split:
        raise ValueError("Found unexpected RQ3 runs.")
    return split_scores


def paired_changes(split_scores, key):
    direction, model, _, _ = key
    baseline = split_scores[(direction, model, "Unadapted", 0)]
    return split_scores[key][:, 1] - baseline[:, 1]


def as_percent(values, signed=False):
    mean = 100 * values.mean()
    std = 100 * values.std(ddof=0)
    mean_text = f"{mean:.1f}"
    if signed:
        mean_text = f"{mean:+.1f}" if abs(mean) >= 0.05 else "0.0"
    return f"{mean_text} ± {std:.1f}"


def direction_title(direction):
    return direction.upper().replace("_TO_", " → ")


def write_workbook(output, runs, split_scores, calibration):
    workbook = Workbook()
    table = workbook.active
    table.title = "Table 3"
    table.append(["Model and method", "Target labels", direction_title(DIRECTIONS[0]), None, None,
                  direction_title(DIRECTIONS[1])])
    table.merge_cells("C1:E1")
    table.merge_cells("F1:H1")
    table.append([None, None] + ["Macro F1 (%)", "Accuracy (%)", "ΔF1 (pp)"] * 2)
    for model, method, budget in TABLE_METHODS:
        row = [f"{model} {method}", budget * N_CLASSES]
        for direction in DIRECTIONS:
            key = (direction, model, method, budget)
            values = split_scores[key]
            row.extend([
                as_percent(values[:, 1]), as_percent(values[:, 0]),
                as_percent(paired_changes(split_scores, key), signed=True),
            ])
        table.append(row)
    table.append([])
    table.append(["Mean ± SD across five participant splits."])
    table.append(["Fine-tuning uses 20 labels per activity in this table."])
    table.append(["ΔF1 is the paired change from the same model's unadapted score, before rounding."])
    for row in range(10, 13):
        table.merge_cells(start_row=row, end_row=row, start_column=1, end_column=8)
    table.column_dimensions["A"].width = 24
    for column in "BCDEFGH":
        table.column_dimensions[column].width = 16

    summary = workbook.create_sheet("All budgets")
    summary.append(["Transfer", "Model", "Method", "Labels per activity", "Total labels",
                    *[f"{metric} {stat}" for metric in METRIC_NAMES for stat in ["mean", "SD"]],
                    "Paired ΔF1 mean (pp)", "Paired ΔF1 SD (pp)", "Splits improved"])
    splits = workbook.create_sheet("Split means")
    splits.append(["Transfer", "Model", "Method", "Labels per activity", "Split",
                   *METRIC_NAMES, "Paired ΔF1 (pp)"])
    for key, values in split_scores.items():
        direction, model, method, budget = key
        changes = 100 * paired_changes(split_scores, key)
        prefix = [direction_title(direction), model, method, budget]
        statistics = [stat for column in values.T for stat in [column.mean(), column.std(ddof=0)]]
        summary.append(prefix + [budget * N_CLASSES, *statistics, changes.mean(),
                                 changes.std(ddof=0), int(np.count_nonzero(changes > 0))])
        for seed, row, change in zip(SPLIT_SEEDS, values, changes):
            splits.append(prefix + [seed, *row, change])

    individual = workbook.create_sheet("Individual runs")
    individual.append(["Transfer", "Model", "Method", "Labels per activity",
                       "Split", "Sampling repetition", *METRIC_NAMES])
    for run in runs:
        direction, model, method, budget = method_key(run)
        individual.append([direction_title(direction), model, method, budget, run["seed"],
                           run["repetition"], *scores(run)])

    settings = workbook.create_sheet("CNN source validation")
    settings.append(["Source", "Split", "Learning rate", "Updates", "Source validation macro F1",
                     "Validation folds", "Scored activities", "Selected"])
    for source, source_runs in calibration.items():
        for seed, calibration_run in source_runs.items():
            activities = [ID_TO_LABEL[label] for label in calibration_run["scored_activity_ids"]]
            for candidate in calibration_run["candidate_scores"]:
                settings.append([
                    source.upper(), int(seed), candidate["rate"], candidate["steps"],
                    candidate["macro_f1"], calibration_run["eligible_validation_people"],
                    ", ".join(activities), candidate == calibration_run["selected"],
                ])
    settings.column_dimensions["G"].width = 52

    for sheet in workbook:
        sheet.freeze_panes = "C3" if sheet == table else "A2"
        header_count = 2 if sheet == table else 1
        for row in sheet.iter_rows(max_row=header_count):
            for cell in row:
                cell.fill = PatternFill("solid", fgColor="233E58")
                cell.font = Font(color="FFFFFF", bold=True)
                cell.alignment = Alignment(horizontal="center", wrap_text=True)
        if sheet != table:
            sheet.auto_filter.ref = sheet.dimensions
            for column in sheet.columns:
                letter = column[0].column_letter
                if letter not in sheet.column_dimensions:
                    sheet.column_dimensions[letter].width = max(13, len(column[0].value) + 2)

    for sheet, start in [(summary, 6), (splits, 6), (individual, 7)]:
        count = len(METRIC_NAMES) * (2 if sheet == summary else 1)
        for row in sheet.iter_rows(min_row=2, min_col=start, max_col=start + count - 1):
            for cell in row:
                cell.number_format = "0.0%"
    workbook.save(output / "rq3_results.xlsx")


def plot_label_efficiency(output, split_scores):
    labels = np.asarray(BUDGETS) * N_CLASSES
    highest = 0.0
    for (_, model, method, _), values in split_scores.items():
        if model == "CNN":
            mean = values[:, 1].mean()
            error = values[:, 1].std() if method == "Fine-tuning" else 0.0
            highest = max(highest, 100 * (mean + error))
    upper = min(100, max(10, int(np.ceil(highest / 10)) * 10))

    fig, panels = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True)
    for panel, direction in zip(panels, DIRECTIONS):
        curves = [split_scores[(direction, "CNN", "Fine-tuning", budget)][:, 1]
                  for budget in BUDGETS]
        fine_tuning = panel.errorbar(
            labels, 100 * np.mean(curves, axis=1), yerr=100 * np.std(curves, axis=1),
            color="#17658c", marker="o", capsize=3, linewidth=2, label="CNN fine-tuning",
        )
        unadapted = split_scores[(direction, "CNN", "Unadapted", 0)][:, 1]
        normalized = split_scores[(direction, "CNN", "Normalization", 0)][:, 1]
        baseline = panel.axhline(100 * unadapted.mean(), color="#41494f", linestyle="--",
                                 linewidth=1.6, label="Unadapted (0 labels)")
        normalization = panel.axhline(100 * normalized.mean(), color="#a75118", linestyle=":",
                                      linewidth=2.1, label="Normalization (0 labels)")
        panel.set_title(direction_title(direction), loc="left", fontweight="bold")
        panel.set_xlim(-8, 260)
        panel.set_ylim(0, upper)
        panel.set_xticks(labels)
        panel.set_yticks(range(0, upper + 1, 10))
        panel.grid(axis="y", alpha=0.25)
        panel.spines[["top", "right"]].set_visible(False)

    panels[0].set_ylabel("Macro F1 (%)")
    fig.supxlabel("Total labeled target windows")
    fig.legend(handles=[fine_tuning, baseline, normalization], loc="upper center",
               ncols=3, frameon=False, bbox_to_anchor=(0.5, 0.98))
    fig.tight_layout(rect=(0, 0.06, 1, 0.88))
    fig.savefig(output / "figure2_label_efficiency.png", dpi=300)
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(output / "figure2_label_efficiency.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "rq3")
    args = parser.parse_args()
    runs = json.loads((args.output_dir / "runs.json").read_text(encoding="utf-8"))["runs"]
    calibration = json.loads((args.output_dir / "calibration.json").read_text(encoding="utf-8"))
    split_scores = summarize(runs)
    write_workbook(args.output_dir, runs, split_scores, calibration)
    plot_label_efficiency(args.output_dir, split_scores)
    print(f"Saved Table 3, full results, and Figure 2 to {args.output_dir}.")


if __name__ == "__main__":
    main()
