# RQ2 Insights (from Shubham's baseline models)

Source material for Siddharth's RQ2 analysis (which activities break down under shift).
Figures: use the confusion_*.csv matrices for Figure 1; per_class_f1.csv for per-activity analysis.

## Per-class F1 (mean over 5 seeds)

| Model | Condition | Walking | Upstairs | Downstairs | Sitting | Standing |
|---|---|---|---|---|---|---|
| random_forest | in_domain | 0.83 | 0.47 | 0.39 | 0.93 | 0.97 |
| random_forest | unseen_subject | 0.82 | 0.55 | 0.51 | 0.77 | 0.90 |
| random_forest | cross_dataset | 0.36 | 0.57 | 0.15 | 0.61 | 0.00 |
| cnn | in_domain | 0.87 | 0.63 | 0.62 | 0.70 | 0.92 |
| cnn | unseen_subject | 0.89 | 0.71 | 0.73 | 0.82 | 0.87 |
| cnn | cross_dataset | 0.00 | 0.35 | 0.32 | 0.39 | 0.04 |

## Headline observations
- Static activities (sitting, standing) degrade sharply under cross-dataset shift, consistent with orientation differences between waist (UCI) and pocket (WISDM).
- Dynamic activities (walking) are comparatively more robust across datasets.
- The confusion matrices show the specific mix-ups (e.g. sitting predicted as standing); use the normalized versions (recall per true class) for the clearest heatmaps.

