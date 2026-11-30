"""
Build a clean, report-ready Excel workbook from outputs/results.xlsx.

Produces outputs/final_report_results.xlsx with four sheets:
  1. Summary        - mean +/- std per model x condition (accuracy + macro F1)
  2. Table1_RQ1     - generalization gap, formatted like the report's Table 1
  3. Table2_PerClass- per-class F1 (mean over seeds) per model x condition
  4. RawPerSeed     - every per-seed row (deduplicated, latest run)

Only the latest complete run's rows are used (deduplicated by model/condition/seed).
Run:  .venv/bin/python -m src.make_report_excel
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from openpyxl import load_workbook, Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side

from config import OUTPUT_DIR, ID_TO_LABEL, N_CLASSES


CONDITION_ORDER = ["in_domain", "unseen_subject", "cross_dataset"]
CONDITION_LABEL = {
    "in_domain": "In-domain",
    "unseen_subject": "Unseen-subject",
    "cross_dataset": "Cross-dataset (WISDM->UCI)",
}
MODEL_LABEL = {"random_forest": "Random Forest", "cnn": "1D CNN"}
PER_CLASS_COLS = [f"f1_{ID_TO_LABEL[i]}" for i in range(N_CLASSES)]

HEAD_FILL = PatternFill("solid", fgColor="17365D")
HEAD_FONT = Font(bold=True, color="FFFFFF")
SUB_FILL = PatternFill("solid", fgColor="E8EEF7")
BOLD = Font(bold=True)
CENTER = Alignment(horizontal="center")
THIN = Border(*[Side(style="thin", color="BBBBBB")] * 4)


def _load_rows(path):
    ws = load_workbook(path).active
    rows = list(ws.iter_rows(values_only=True))
    hdr = {name: i for i, name in enumerate(rows[0])}
    latest = {}
    for r in rows[1:]:
        model, cond, seed = r[hdr["model"]], r[hdr["condition"]], r[hdr["seed"]]
        if isinstance(seed, str) and seed.isdigit():
            latest[(model, cond, seed)] = r
    return hdr, latest


def _collect(hdr, latest, model, cond):
    """Return per-seed accuracy, macro_f1 arrays and per-class F1 means."""
    accs, f1s, perclass = [], [], {ID_TO_LABEL[i]: [] for i in range(N_CLASSES)}
    for (m, c, seed), r in latest.items():
        if m == model and c == cond:
            accs.append(r[hdr["accuracy"]])
            f1s.append(r[hdr["macro_f1"]])
            for i in range(N_CLASSES):
                perclass[ID_TO_LABEL[i]].append(r[hdr[f"f1_{ID_TO_LABEL[i]}"]])
    return np.array(accs, float), np.array(f1s, float), perclass


def _style_header(ws, row, ncols):
    for c in range(1, ncols + 1):
        cell = ws.cell(row=row, column=c)
        cell.fill = HEAD_FILL
        cell.font = HEAD_FONT
        cell.alignment = CENTER
        cell.border = THIN


def build(run_dir=OUTPUT_DIR, source="wisdm", target="uci"):
    hdr, latest = _load_rows(run_dir / "results.xlsx")
    output = run_dir / "final_report_results.xlsx"
    condition_label = dict(CONDITION_LABEL, cross_dataset=f"Cross-dataset ({source.upper()}->{target.upper()})")
    wb = Workbook()

    # ---------------- Sheet 1: Summary ----------------
    ws = wb.active
    ws.title = "Summary"
    ws.append(["Model", "Condition", "Accuracy (mean)", "Accuracy (std)",
               "Macro F1 (mean)", "Macro F1 (std)", "n_seeds"])
    _style_header(ws, 1, 7)
    for model in ["random_forest", "cnn"]:
        for cond in CONDITION_ORDER:
            acc, f1, _ = _collect(hdr, latest, model, cond)
            if len(acc) == 0:
                continue
            ws.append([MODEL_LABEL[model], condition_label[cond],
                       round(acc.mean(), 3), round(acc.std(), 3),
                       round(f1.mean(), 3), round(f1.std(), 3), len(acc)])
    for col in "ABCDEFG":
        ws.column_dimensions[col].width = 20

    # ---------------- Sheet 2: Table 1 (RQ1 gap) ----------------
    ws2 = wb.create_sheet("Table1_RQ1")
    ws2.append([f"Table 1 - RQ1: Generalization gap ({source.upper()} source). Mean +/- std over 5 seeds."])
    ws2["A1"].font = BOLD
    ws2.append(["Model", "Condition", "Accuracy", "Macro F1"])
    _style_header(ws2, 2, 4)
    for model in ["random_forest", "cnn"]:
        for cond in CONDITION_ORDER:
            acc, f1, _ = _collect(hdr, latest, model, cond)
            if len(acc) == 0:
                continue
            ws2.append([MODEL_LABEL[model], condition_label[cond],
                        f"{acc.mean():.3f} +/- {acc.std():.3f}",
                        f"{f1.mean():.3f} +/- {f1.std():.3f}"])
    for col, w in zip("ABCD", [16, 26, 18, 18]):
        ws2.column_dimensions[col].width = w

    # ---------------- Sheet 3: Table 2 (per-class F1) ----------------
    ws3 = wb.create_sheet("Table2_PerClass")
    ws3.append(["Table 2 - RQ2: Per-class F1 (mean over 5 seeds)."])
    ws3["A1"].font = BOLD
    header = ["Model", "Condition"] + [ID_TO_LABEL[i] for i in range(N_CLASSES)]
    ws3.append(header)
    _style_header(ws3, 2, len(header))
    for model in ["random_forest", "cnn"]:
        for cond in CONDITION_ORDER:
            acc, f1, perclass = _collect(hdr, latest, model, cond)
            if len(acc) == 0:
                continue
            row = [MODEL_LABEL[model], condition_label[cond]]
            row += [round(float(np.mean(perclass[ID_TO_LABEL[i]])), 3) for i in range(N_CLASSES)]
            ws3.append(row)
    for col in "ABCDEFG":
        ws3.column_dimensions[col].width = 16

    # ---------------- Sheet 4: Raw per-seed ----------------
    ws4 = wb.create_sheet("RawPerSeed")
    cols = ["model", "source", "target", "condition", "seed", "accuracy", "macro_f1"] + PER_CLASS_COLS
    ws4.append(cols)
    _style_header(ws4, 1, len(cols))
    for (model, cond, seed), r in sorted(latest.items(), key=lambda kv: (kv[0][0], kv[0][1], int(kv[0][2]))):
        ws4.append([
            MODEL_LABEL[model], r[hdr["source"]], r[hdr["target"]] or "", condition_label[cond], seed,
            r[hdr["accuracy"]], r[hdr["macro_f1"]],
        ] + [r[hdr[c]] for c in PER_CLASS_COLS])
    for col in "ABCDEFGHIJKLM":
        ws4.column_dimensions[col].width = 15

    wb.save(output)
    print(f"Wrote {output}")
    # quick console echo of the headline table
    print("\nTable 1 (RQ1 generalization gap):")
    for model in ["random_forest", "cnn"]:
        for cond in CONDITION_ORDER:
            acc, f1, _ = _collect(hdr, latest, model, cond)
            if len(acc):
                print(f"  {MODEL_LABEL[model]:<14} {condition_label[cond]:<26} "
                      f"acc {acc.mean():.3f}+/-{acc.std():.3f}  macroF1 {f1.mean():.3f}+/-{f1.std():.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--source", default="wisdm")
    parser.add_argument("--target", default="uci")
    args = parser.parse_args()
    build(args.run_dir, args.source, args.target)
