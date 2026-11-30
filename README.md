# Cross-Domain HAR — WISDM Workstream

Preprocessing, baseline models, and RQ1 (generalization-gap) experiments for the WISDM dataset,
part of the **Cross-Domain Generalization for Wearable-Based Human Activity Recognition** project.

Owner: Shubham Sharma · Role: WISDM dataset owner, baseline system, RQ1.

The WISDM windows are produced to a shared spec so they are **interchangeable with the UCI/HAPT
side** for cross-dataset transfer and RQ3 adaptation experiments.

---

## Pipeline overview

```
Step 0  preprocessing   raw WISDM  ->  harmonized windows + split manifest
Step 1  baselines       windows    ->  Random Forest + 1D CNN, RQ1 conditions
        reporting       results    ->  Excel workbooks + confusion-matrix figures
        RQ2 export      models     ->  confusion matrices + per-class F1 (for Siddharth)
```

## What the preprocessing does (shared spec)

- **Signals/units:** accelerometer x/y/z in m/s² (WISDM is already m/s²). Gravity retained, no axis
  rotation, no normalization saved. Gyroscope excluded.
- **Labels (saved IDs):** Walking 0, Upstairs 1, Downstairs 2, Sitting 3, Standing 4. Jogging dropped.
- **Segmentation:** ns timestamps; new segment at participant/activity change, timestamp reset, or
  gap > 0.25 s. Recordings never joined.
- **Resampling:** duplicate timestamps dropped; each segment interpolated onto a regular 0.05 s
  (20 Hz) grid, no extrapolation.
- **Windows:** 100 samples (5 s), stride 50 (50% overlap), complete windows only; each keeps
  `segment_id` and `start_sample`.
- **Splits:** 5 seeds (42–46); 30% participants → test, 20% of pool → val, rest → train; all five
  activities required in each split; no participant overlap. Saved to a JSON manifest.

## Layout

```
wisdm_pipeline/
├── config.py                  # all shared settings (mirror on the UCI side)
├── requirements.txt
├── data/raw/                  # WISDM_ar_v1.1_raw.txt  (not committed)
├── src/
│   ├── load_wisdm.py          # parse, segment, dedup, resample
│   ├── windowing.py           # 100/50 windows + segment_id + start_sample
│   ├── features.py            # SHARED 21-feature RF function (UCI side imports this)
│   ├── splits.py              # 5-seed participant manifest
│   ├── datasets.py            # load windows + manifest, resolve RQ1 conditions
│   ├── evaluation.py          # metrics + source-train-only normalization
│   ├── models.py              # Random Forest + 1D CNN
│   ├── run_baselines.py       # Step 1 — RQ1 experiments (--model rf|cnn|both)
│   ├── verify.py              # preprocessing compatibility + RQ3 checks
│   ├── preprocess_wisdm.py    # Step 0 entry point
│   ├── make_report_excel.py   # build final_report_results.xlsx
│   ├── export_rq2.py          # confusion matrices + per-class F1 for RQ2
│   └── plot_confusion.py      # render confusion-matrix heatmap figures
├── slurm/                     # GPU cluster job scripts (see below)
└── outputs/                   # generated artifacts (npz not committed)
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place `WISDM_ar_v1.1_raw.txt` (WISDM Activity Recognition v1.1) in `data/raw/`.

## Run (local, CPU)

```bash
# Step 0 — preprocessing
python -m src.preprocess_wisdm

# Step 1 — baselines + RQ1 (RF on CPU; CNN on CPU here, GPU via slurm below)
python -m src.run_baselines --model both --source wisdm --target uci

# Reporting + figures
python -m src.make_report_excel      # -> outputs/final_report_results.xlsx
python -m src.export_rq2             # -> outputs/rq2_for_siddharth/
python -m src.plot_confusion         # -> outputs/figures/figure1_confusion_grid.png
```

`--target uci` runs the cross-dataset condition and requires `outputs/uci_windows.npz`
(+ `uci_splits.json`) from the UCI side. Without them, in-domain and unseen-subject still run.

## Run the CNN on a GPU (CS Slurm cluster)

```bash
# on a comps[0-3].cs machine, inside this folder
bash slurm/setup_env.sh              # builds the cluster venv
mkdir -p slurm/logs
sbatch slurm/run_cnn.sbatch          # CNN only, GPU
# or
sbatch slurm/run_baselines.sbatch    # RF + CNN
squeue --me
```

Notes: always set `-c`, `--mem`, `-t` (defaults will kill jobs). On AMD (`amdgpunodes`) set
`MIOPEN_DISABLE_CACHE=1` (already in the scripts). Results append to `outputs/results.xlsx`.

## Output schema (`wisdm_windows.npz`)

| Key | Format |
|---|---|
| `X` | float32 `(N, 100, 3)`, accel m/s² |
| `y` | int64 `(N,)`, labels 0–4 |
| `participant_id` | str `(N,)`, e.g. `wisdm_01` |
| `segment_id` | str `(N,)`, unique within dataset |
| `start_sample` | int64 `(N,)`, start within the resampled segment |

The CNN uses `X` directly (transpose to `(N, 3, 100)`). Non-overlapping windows for RQ3 are
those with `start_sample % 100 == 0`.

## Results (RQ1, macro F1, mean ± std over 5 seeds)

| Model | In-domain | Unseen-subject | Cross-dataset (WISDM→UCI) |
|---|---|---|---|
| Random Forest | 0.715 ± 0.059 | 0.709 ± 0.064 | 0.338 ± 0.032 |
| 1D CNN | 0.749 ± 0.104 | 0.804 ± 0.022 | 0.222 ± 0.030 |

Subject shift is mild; cross-dataset shift roughly halves macro F1. Full tables and per-class F1
are in `outputs/final_report_results.xlsx`; Figure 1 is `outputs/figures/figure1_confusion_grid.png`.

## Note for the UCI side

Import `src/features.py` directly (don't re-implement it), mirror `config.py`, and produce the same
npz schema with `participant_id` prefixed `uci_` plus a matching `uci_splits.json`.
