"""Run both datasets through preprocessing, RQ1, RQ2, and RQ3 in order."""

import argparse
from datetime import datetime, timezone
from importlib.util import find_spec
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys

from config import OUTPUT_DIR, ROOT, WISDM_RAW_FILE


PROCESSED_DIR = ROOT / "data" / "processed"
UCI_RAW_DIR = (
    ROOT / "data" / "smartphone+based+recognition+of+human+activities+and+postural+transitions"
    / "RawData"
)
DIRECTIONS = (("wisdm", "uci"), ("uci", "wisdm"))
SPLIT_KEYS = {
    "train": "train", "validation": "val", "test": "test", "adaptation": "adaptation_pool",
}


def run(label, *arguments):
    print(f"\n{label}", flush=True)
    subprocess.run([sys.executable, "-u", *arguments], cwd=ROOT, check=True)


def split_groups(splits):
    """Compare assignments independent of ordering and extra manifest fields."""
    return {
        seed: {group: set(split[group]) for group in SPLIT_KEYS.values()}
        for seed, split in splits.items()
    }


def preprocess_wisdm():
    manifest_path = OUTPUT_DIR / "wisdm_splits.json"
    saved = manifest_path.read_bytes() if manifest_path.is_file() else None
    try:
        run("Preprocess WISDM", "-m", "src.preprocess_wisdm")
        if saved is not None:
            old = json.loads(saved)["splits"]
            new = json.loads(manifest_path.read_bytes())["splits"]
            if split_groups(old) != split_groups(new):
                raise ValueError("WISDM preprocessing produced different participant splits.")
    finally:
        # Keep the shared manifest, including when preprocessing fails partway.
        if saved is not None and (not manifest_path.exists() or manifest_path.read_bytes() != saved):
            manifest_path.write_bytes(saved)


def preprocess_uci(raw_dir):
    handoff_path = OUTPUT_DIR / "uci_splits.json"
    shared_path = PROCESSED_DIR / "participant_splits.json"
    shared = json.loads(shared_path.read_bytes()) if shared_path.is_file() else {}
    if handoff_path.is_file():
        existing = json.loads(handoff_path.read_bytes())["splits"]
        if "uci" not in shared:
            # A fresh checkout already has the baseline assignments in outputs/.
            shared["uci"] = {
                seed: {group: split[other] for group, other in SPLIT_KEYS.items()}
                for seed, split in existing.items()
            }
            PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
            shared_path.write_text(json.dumps(shared, indent=2) + "\n", encoding="utf-8")

    run("Preprocess UCI", "prepare_uci.py", "--raw-dir", str(raw_dir))
    saved = json.loads(shared_path.read_bytes())["uci"]
    baseline_splits = {
        seed: {other: split[group] for group, other in SPLIT_KEYS.items()}
        for seed, split in saved.items()
    }
    if handoff_path.is_file():
        if split_groups(existing) != split_groups(baseline_splits):
            raise ValueError("The UCI preprocessing and baseline manifests disagree.")
    else:
        handoff = {"dataset": "uci", "splits": baseline_splits}
        handoff_path.write_text(json.dumps(handoff, indent=2) + "\n", encoding="utf-8")
    copyfile(PROCESSED_DIR / "uci.npz", OUTPUT_DIR / "uci_windows.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uci-raw-dir", type=Path, default=UCI_RAW_DIR,
                        help="path to the UCI HAPT RawData directory")
    args = parser.parse_args()
    raw_dir = args.uci_raw_dir.resolve()

    for file in ("src/run_rq3.py", "src/report_rq3.py"):
        if not (ROOT / file).is_file():
            parser.error("The full pipeline needs the integration code from andrew-rq3. "
                         "Run this script on that branch or after it is merged.")
    if not WISDM_RAW_FILE.is_file():
        parser.error(f"Missing WISDM raw input at {WISDM_RAW_FILE}")
    if not (raw_dir / "labels.txt").is_file() or not any(raw_dir.glob("acc_exp*_user*.txt")):
        parser.error(f"Missing UCI HAPT annotations or accelerometer recordings in {raw_dir}")
    packages = ("numpy", "pandas", "scipy", "sklearn", "torch", "openpyxl", "matplotlib")
    missing = [package for package in packages if find_spec(package) is None]
    if missing:
        parser.error(f"Missing packages: {', '.join(missing)}. Install requirements.txt first.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = OUTPUT_DIR / "baseline_rerun" / stamp
    run_dir.mkdir(parents=True)
    print(f"Experiment outputs will be saved in {run_dir}", flush=True)
    preprocess_wisdm()
    preprocess_uci(raw_dir)

    for source, target in DIRECTIONS:
        direction_dir = run_dir / f"{source}_to_{target}"
        report_args = ("--run-dir", str(direction_dir), "--source", source)
        run(f"RQ1 baselines ({source} to {target})", "-m", "src.run_baselines",
            "--model", "both", *report_args, "--target", target)
        run(f"RQ1 workbook ({source} to {target})", "-m", "src.make_report_excel",
            *report_args, "--target", target)
        run(f"RQ2 exports ({source} to {target})", "-m", "src.export_rq2", *report_args)
        run(f"RQ2 confusion figures ({source} to {target})", "-m", "src.plot_confusion",
            *report_args, "--target", target)

    for target in ("uci", "wisdm"):
        run(f"Prepare RQ3 adaptation data for {target}", "prepare_rq3.py", "--target", target)
    rq3_dir = str(run_dir / "rq3")
    run("RQ3 adaptation experiments", "-m", "src.run_rq3",
        "--baseline-dir", str(run_dir), "--output-dir", rq3_dir)
    run("RQ3 Table 3 and Figure 2", "-m", "src.report_rq3", "--output-dir", rq3_dir)
    print(f"\nPipeline complete. Results are in {run_dir}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Pipeline stopped: {error}")
