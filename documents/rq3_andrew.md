# RQ3 adaptation methods and results

## 3.2 System design

We compared normalization, CORrelation ALignment (CORAL), and supervised CNN fine-tuning against source-trained baselines. For normalization, we kept the trained parameters fixed and estimated target means and standard deviations from the unlabeled adaptation pool. We standardized the Random Forest inputs per feature and the CNN inputs per accelerometer channel.

For CORAL, we standardized the source-training and target-adaptation features with their respective statistics. We then whitened the source features and recolored them with the target-adaptation covariance. We added the identity matrix to each covariance for regularization and retrained the Random Forest on the transformed source features with the original source labels and baseline hyperparameters. At evaluation, we standardized the target inputs with the adaptation-pool statistics. [Sun, Feng, and Saenko, 2016](https://cdn.aaai.org/ojs/10306/10306-13-13834-1-2-20201228.pdf#page=4)

For fine-tuning, we reused the source CNN and its original source normalization. We froze the convolutional layers and their batch-normalization statistics and updated only the final linear classifier using Adam and cross-entropy. Every fine-tuning run started from the same source checkpoint for its split.

## 4.2 Experiment design

We evaluated both UCI → WISDM and WISDM → UCI on the same five participant splits as the baselines. Within a split, all methods used exactly the same held-out target participants. Only the target adaptation pool supplied normalization statistics, CORAL covariances, or fine-tuning examples.

Before target evaluation, we chose the CNN learning rate (0.001, 0.003, or 0.01) and the number of full-batch updates (10 or 30) for each source split. We left one source-validation participant out at a time and sampled one non-overlapping window per activity from the other validation participants. We skipped folds that could not supply all five activities and scored candidates by pooled macro F1 over the activities represented in the eligible held-out folds. Ties favored fewer updates and then the lower learning rate.

Fine-tuning used 1, 5, 10, 20, or 50 non-overlapping labeled windows per activity, equivalent to 5, 25, 50, 100, or 250 labels. For each split we drew three samples, with smaller budgets nested within larger budgets in each draw. We averaged the three runs within each split before computing the mean and standard deviation across splits. Macro F1 was the primary metric. We also measured accuracy and per-class F1.

## 6.2 Results

**Table 3.** Adaptation comparison on held-out target participants. Values are mean ± standard deviation across five splits. ΔF1 is the paired change from the corresponding unadapted model in percentage points, computed before rounding.

| Model and method | Target labels | UCI → WISDM macro F1 (%) | Accuracy (%) | ΔF1 (pp) | WISDM → UCI macro F1 (%) | Accuracy (%) | ΔF1 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF unadapted | 0 | 7.6 ± 2.9 | 10.4 ± 5.1 | 0.0 ± 0.0 | 26.9 ± 4.4 | 40.6 ± 3.6 | 0.0 ± 0.0 |
| RF normalization | 0 | 19.1 ± 2.8 | 27.3 ± 8.1 | +11.5 ± 4.0 | 17.5 ± 2.0 | 22.7 ± 1.4 | −9.3 ± 3.5 |
| RF CORAL | 0 | 16.9 ± 1.9 | 17.3 ± 3.9 | +9.3 ± 4.2 | 16.1 ± 1.3 | 22.3 ± 1.6 | −10.8 ± 3.5 |
| CNN unadapted | 0 | 14.0 ± 6.8 | 16.4 ± 4.2 | 0.0 ± 0.0 | 20.2 ± 3.5 | 29.8 ± 1.1 | 0.0 ± 0.0 |
| CNN normalization | 0 | 23.7 ± 5.7 | 38.9 ± 11.6 | +9.7 ± 11.3 | 29.7 ± 3.3 | 37.2 ± 3.1 | +9.5 ± 3.2 |
| CNN fine-tuning | 100 | 15.7 ± 7.1 | 17.1 ± 4.3 | +1.7 ± 7.8 | 40.1 ± 10.4 | 44.7 ± 10.4 | +19.9 ± 10.1 |

CNN normalization increased mean macro F1 in both directions. The Random Forest responded differently by direction. Normalization and CORAL each improved on the unadapted Random Forest in all five UCI → WISDM splits, with mean gains of 11.5 and 9.3 percentage points, respectively. Both methods reduced its macro F1 in every WISDM → UCI split.

![CNN macro F1 versus labeling budget in both transfer directions](../outputs/rq3/figure2_label_efficiency.png)

**Figure 2.** CNN label efficiency on held-out target participants. The error bars show one standard deviation across five split means after averaging three sampling runs within each split. The horizontal lines show the mean unadapted and normalization scores.

For WISDM → UCI, five labels (one per activity) improved CNN macro F1 over the unadapted model in all five splits. The mean increased from 32.6% at five labels to 38.6% at 25 labels, then gained another 2.1 percentage points through 250 labels. At 100 labels, mean standing F1 rose from 0.0% to 54.5% and downstairs F1 rose from 20.0% to 40.9%.

For UCI → WISDM, normalization reached 23.7% mean macro F1, and fine-tuning means ranged from 13.9% to 16.7% across the five budgets. No fine-tuning budget improved macro F1 over the unadapted model in all five splits. Normalization raised mean walking F1 from 1.7% to 57.1% while sitting F1 fell from 34.2% to 3.2%, so the overall gain varied substantially by activity.

The [results workbook](../outputs/rq3/rq3_results.xlsx) contains Table 3, the full budget sweep, per-class scores, individual runs, and the source-validation settings. The [vector figure](../outputs/rq3/figure2_label_efficiency.pdf) is ready to insert into the report.

## Reproduction

With the processed windows, split manifests, and per-direction baseline checkpoints in place, run `python prepare_rq3.py` and `python prepare_rq3.py --target wisdm`. Then run `python -m src.run_rq3` and `python -m src.report_rq3` from the repository root.
