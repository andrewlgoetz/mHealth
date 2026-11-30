"""
Clean terminal logging + Excel results export.

Goal: the terminal shows only the important steps (section headers, per-seed progress, final
results table), and every completed training+evaluation result is appended to a single Excel
workbook (outputs/results.xlsx) with consistent columns.
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime

from openpyxl import Workbook, load_workbook

from config import OUTPUT_DIR, ID_TO_LABEL, N_CLASSES

RESULTS_XLSX = OUTPUT_DIR / "results.xlsx"

# One consistent column schema for every result row.
PER_CLASS_COLS = [f"f1_{ID_TO_LABEL[i]}" for i in range(N_CLASSES)]
COLUMNS = (
    ["timestamp", "model", "source", "target", "condition", "seed",
     "accuracy", "macro_f1"]
    + PER_CLASS_COLS
)


# --------------------------------------------------------------------------- logging
class Log:
    """Minimal, readable terminal logger."""

    @staticmethod
    def section(title):
        print("\n" + "=" * 60)
        print(title)
        print("=" * 60)

    @staticmethod
    def step(msg):
        print(f"  -> {msg}")

    @staticmethod
    def seed(model, condition, seed, metrics):
        print(f"    [{model} | {condition} | seed {seed}] "
              f"acc={metrics['accuracy']:.3f}  macroF1={metrics['macro_f1']:.3f}")

    @staticmethod
    def summary_table(rows):
        """rows: list of (model, condition, acc_mean, acc_std, f1_mean, f1_std)."""
        print("\n  RESULTS (mean +/- std over seeds)")
        print("  " + "-" * 64)
        print(f"  {'model':<14}{'condition':<16}{'accuracy':<16}{'macro F1':<16}")
        print("  " + "-" * 64)
        for model, cond, am, asd, fm, fsd in rows:
            print(f"  {model:<14}{cond:<16}"
                  f"{am:.3f}+/-{asd:.3f}    {fm:.3f}+/-{fsd:.3f}")
        print("  " + "-" * 64)


# --------------------------------------------------------------------------- Excel export
def _ensure_workbook(path: Path):
    if path.exists():
        wb = load_workbook(path)
        ws = wb.active
    else:
        wb = Workbook()
        ws = wb.active
        ws.title = "results"
        ws.append(COLUMNS)
    return wb, ws


def append_result(model, source, target, condition, seed, metrics,
                  path: Path = RESULTS_XLSX):
    """Append one result row (one model/condition/seed) to the Excel workbook."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    wb, ws = _ensure_workbook(path)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model, "source": source, "target": target or "",
        "condition": condition, "seed": seed,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
    }
    for i in range(N_CLASSES):
        row[f"f1_{ID_TO_LABEL[i]}"] = metrics["per_class_f1"][ID_TO_LABEL[i]]
    ws.append([row[c] for c in COLUMNS])
    for cell in ws[ws.max_row][6:]:
        cell.number_format = "0.0000"
    wb.save(path)


def append_aggregate(model, source, target, condition, agg, path: Path = RESULTS_XLSX):
    """Append an aggregate (mean+/-std) summary row, marked with seed='AGG(mean)'/'AGG(std)'."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    wb, ws = _ensure_workbook(path)
    base = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model, "source": source, "target": target or "", "condition": condition,
    }
    mean_row = dict(base, seed="AGG(mean)",
                    accuracy=round(agg["accuracy_mean"], 4),
                    macro_f1=round(agg["macro_f1_mean"], 4))
    std_row = dict(base, seed="AGG(std)",
                   accuracy=round(agg["accuracy_std"], 4),
                   macro_f1=round(agg["macro_f1_std"], 4))
    for r in (mean_row, std_row):
        for c in COLUMNS:
            r.setdefault(c, "")
        ws.append([r[c] for c in COLUMNS])
    wb.save(path)
