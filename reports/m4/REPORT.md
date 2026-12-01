# M4: field-level burn classification (labels v1)

> Research prototype, decision support only. Labels are one labeller's reading of the imagery (no field visits); every number below is an estimate on ~180 items.

## 1. Labels v1 and the r3 re-test

r3: 40 random first-showing items re-labelled blind (seed 20251201, same display with chart + ΔNBR, 4 s speed bump), compared with their final labels after r1/r2.

| | agreement | Cohen's kappa [95 % bootstrap] |
|---|---|---|
| 3 classes (n=40) | 0.70 | 0.30 [0.02, 0.56] |
| burnt vs not, unsure dropped (n=39) | 0.72 | 0.33 [0.06, 0.60] |

Final -> r3: burnt: burnt 23, not_burnt 1, unsure 1; not_burnt: burnt 10, not_burnt 5, unsure 0.

Most changes go one way: 10 of 15 final not_burnt items became burnt in r3, against 1 the other way. This matches the drift toward burnt seen in r1/r2 (kappa 0.17 on the 20 chart-on/off repeats). The items had been seen up to three times before, so memory may inflate agreement; kappa about 0.3 is fair at best. **Read every metric below as agreement with a noisy labeller, not accuracy against ground truth.**

Labels v1 (`data/labels/labels_v1.csv`, SHA-256 `4c8067633902…`): {'burnt': 134, 'not_burnt': 57, 'unsure': 9}. The final labels are the primary labels (chart-on); r3 rows are stored but never replace them.

## Findings

- **(d) does not beat (b).** Against b) logistic regression, 4 features (the better (b) by ROC-AUC), the fine-tuned ResNet18 is higher only on F1 and lower on the rest (folds where (d) is better: F1 2/5, ROC-AUC 2/5, PR-AUC 2/5, balanced acc. 1/5). The small CNN is no better. With ~180 noisy labels this is a valid result: the deep models do not learn more than four indices already carry.
- **No learned model beats the M2.1 rule** on mean F1, ROC-AUC or PR-AUC; only balanced accuracy is higher for logreg, RF, by a margin well inside the fold spread. And the rule itself has a lower F1 (0.791) than predicting burnt for everything (0.828); its edge shows only in ROC-AUC (0.67) and balanced accuracy (0.56). No method separates burnt from not-burnt well *as this labeller labels them* (best mean ROC-AUC 0.67; the deep models are near 0.5).
- Label stability caps all of this: r3 re-test kappa 0.30 [0.02, 0.56], with re-labels drifting toward burnt.

## 2. Data and folds

- 184 items (130 burnt) after excluding unsure; 7 dropped for having no usable post view within 20 days (M3-0011, M3-0076, M3-0138, M3-0287, M3-0333, M3-0350, M3-0392).
- Chip: 32 x 32 px (320 m) at the crosshair; 13 channels = pre and post composites (median of the clear pixels of up to 3 usable dates within 20 days before `default_before` / after `default_after`) of B2, B3, B4, B8, B11, B12, plus dNBR. The window is the M3 sampling window (the M2.1 burn window for flagged items, the sampled week for unflagged cells), never the labeller's date.
- Hand-crafted features (3 x 3 at the crosshair, pre - post): dNBR, dAlbedo, dNBR2, NDVI drop.
- 5-fold StratifiedGroupKFold grouped by 5 km cell (seed 20251201); a cell's items are always in the same fold. Threshold p >= 0.5, fixed.
- Device: cuda (NVIDIA GeForce RTX 4060 Laptop GPU). CNN 60 epochs, ResNet 30 epochs (encoder frozen for 5), AdamW, class-weighted BCE, flips / rot90 / ±2 px shifts, 3 seeds averaged per fold, rot90 test-time averaging. Time: logreg 0 s, rf 7 s, cnn 76 s, resnet18_ssl4eo 78 s.

| fold | items | burnt | cells |
|---|---|---|---|
| 0 | 38 | 26 | 15 |
| 1 | 36 | 26 | 20 |
| 2 | 36 | 26 | 19 |
| 3 | 36 | 26 | 19 |
| 4 | 38 | 26 | 24 |

## 3. Results (mean ± std over the 5 spatial folds)

| method | F1 | precision | recall | ROC-AUC | PR-AUC | balanced acc. |
|---|---|---|---|---|---|---|
| always burnt (trivial) | 0.828 ± 0.014 | 0.707 ± 0.021 | 1.000 ± 0.000 | 0.500 ± 0.000 | 0.707 ± 0.021 | 0.500 ± 0.000 |
| a) M2.1 rule (flag = burnt) | 0.791 ± 0.042 | 0.737 ± 0.054 | 0.862 ± 0.088 | 0.674 ± 0.057 | 0.830 ± 0.051 | 0.557 ± 0.075 |
| b) logistic regression, 4 features | 0.679 ± 0.085 | 0.771 ± 0.046 | 0.615 ± 0.118 | 0.619 ± 0.092 | 0.805 ± 0.063 | 0.584 ± 0.081 |
| b) random forest, 4 features | 0.712 ± 0.041 | 0.752 ± 0.038 | 0.677 ± 0.044 | 0.609 ± 0.036 | 0.790 ± 0.031 | 0.569 ± 0.055 |
| c) small CNN (scratch) | 0.699 ± 0.053 | 0.728 ± 0.036 | 0.677 ± 0.084 | 0.526 ± 0.074 | 0.756 ± 0.061 | 0.532 ± 0.034 |
| d) ResNet18 SSL4EO-S12, fine-tuned | 0.699 ± 0.065 | 0.709 ± 0.051 | 0.700 ± 0.117 | 0.527 ± 0.086 | 0.753 ± 0.073 | 0.502 ± 0.052 |

Burnt is the positive class and about 70 % of the items, so F1 for burnt is high even for the trivial "always burnt" row (its ROC-AUC is 0.5 and its PR-AUC is just the burnt share). Balanced accuracy and ROC-AUC are the fairer comparison.

**Verdict.** **(d) does not beat (b).** Against b) logistic regression, 4 features (the better (b) by ROC-AUC), the fine-tuned ResNet18 is higher only on F1 and lower on the rest (folds where (d) is better: F1 2/5, ROC-AUC 2/5, PR-AUC 2/5, balanced acc. 1/5). The small CNN is no better. With ~180 noisy labels this is a valid result: the deep models do not learn more than four indices already carry.

**No learned model beats the M2.1 rule** on mean F1, ROC-AUC or PR-AUC; only balanced accuracy is higher for logreg, RF, by a margin well inside the fold spread. And the rule itself has a lower F1 (0.791) than predicting burnt for everything (0.828); its edge shows only in ROC-AUC (0.67) and balanced accuracy (0.56). No method separates burnt from not-burnt well *as this labeller labels them* (best mean ROC-AUC 0.67; the deep models are near 0.5).

Paired per-fold differences (mean; folds where the first is better):

| comparison | F1 | ROC-AUC | PR-AUC | balanced acc. |
|---|---|---|---|---|
| resnet18_ssl4eo - logreg | +0.021 (2/5) | -0.092 (2/5) | -0.053 (2/5) | -0.083 (1/5) |
| resnet18_ssl4eo - rf | -0.013 (2/5) | -0.082 (2/5) | -0.037 (2/5) | -0.067 (1/5) |
| cnn - logreg | +0.021 (3/5) | -0.094 (1/5) | -0.049 (2/5) | -0.053 (1/5) |
| logreg - rule | -0.112 (1/5) | -0.055 (1/5) | -0.025 (2/5) | +0.027 (3/5) |
| rf - rule | -0.079 (1/5) | -0.065 (1/5) | -0.041 (1/5) | +0.011 (2/5) |

Design-weighted pooled out-of-fold precision / recall / F1 (`subset_inclusion_weight`):

| method | precision | recall | F1 |
|---|---|---|---|
| always burnt (trivial) | 0.726 | 1.000 | 0.842 |
| a) M2.1 rule (flag = burnt) | 0.779 | 0.896 | 0.833 |
| b) logistic regression, 4 features | 0.819 | 0.737 | 0.776 |
| b) random forest, 4 features | 0.814 | 0.764 | 0.788 |
| c) small CNN (scratch) | 0.749 | 0.729 | 0.739 |
| d) ResNet18 SSL4EO-S12, fine-tuned | 0.735 | 0.790 | 0.761 |

## 4. Breakdowns (pooled out-of-fold, 95 % bootstrap CI)

Percentile bootstrap over items: 2000 resamples for the all-items row, 1000 for every breakdown row (the section 3 table is fold mean ± std, no bootstrap).

Best learned model by mean ROC-AUC: **b) logistic regression, 4 features**. Cells: F1 / ROC-AUC.

### All items

| subset | n (burnt) | rule | logreg | RF | CNN | ResNet18 |
|---|---|---|---|---|---|---|
| all | 184 (130) | 0.79 [0.74, 0.84] / 0.67 [0.59, 0.75] | 0.68 [0.61, 0.75] / 0.62 [0.53, 0.71] | 0.71 [0.64, 0.77] / 0.61 [0.52, 0.69] | 0.70 [0.63, 0.76] / 0.53 [0.44, 0.62] | 0.70 [0.64, 0.76] / 0.52 [0.43, 0.61] |

### Headline: west vs east

| subset | n (burnt) | rule | logreg | RF | CNN | ResNet18 |
|---|---|---|---|---|---|---|
| west | 80 (53) | 0.73 [0.63, 0.81] / 0.66 [0.55, 0.78] | 0.61 [0.49, 0.72] / 0.65 [0.52, 0.77] | 0.71 [0.59, 0.79] / 0.62 [0.48, 0.75] | 0.63 [0.51, 0.73] / 0.47 [0.33, 0.60] | 0.63 [0.51, 0.73] / 0.50 [0.36, 0.64] |
| east | 104 (77) | 0.83 [0.77, 0.89] / 0.66 [0.54, 0.78] | 0.73 [0.64, 0.80] / 0.59 [0.46, 0.72] | 0.72 [0.63, 0.80] / 0.59 [0.46, 0.72] | 0.75 [0.68, 0.82] / 0.58 [0.47, 0.70] | 0.75 [0.67, 0.82] / 0.52 [0.40, 0.65] |

### Supplement: region x strip length

| subset | n (burnt) | rule | logreg | RF | CNN | ResNet18 |
|---|---|---|---|---|---|---|
| west/short | 53 (35) | 0.71 [0.57, 0.83] / 0.67 [0.53, 0.81] | 0.58 [0.41, 0.72] / 0.63 [0.47, 0.78] | 0.71 [0.58, 0.83] / 0.60 [0.43, 0.79] | 0.66 [0.52, 0.77] / 0.49 [0.31, 0.65] | 0.62 [0.47, 0.74] / 0.47 [0.30, 0.65] |
| west/long | 27 (18) | 0.76 [0.59, 0.90] / 0.63 [0.40, 0.85] | 0.69 [0.46, 0.86] / 0.67 [0.41, 0.90] | 0.71 [0.52, 0.87] / 0.67 [0.41, 0.87] | 0.59 [0.37, 0.76] / 0.43 [0.18, 0.66] | 0.65 [0.44, 0.82] / 0.58 [0.36, 0.79] |
| east | 104 (77) | 0.83 [0.77, 0.89] / 0.66 [0.54, 0.78] | 0.73 [0.64, 0.80] / 0.59 [0.46, 0.72] | 0.72 [0.63, 0.80] / 0.59 [0.46, 0.72] | 0.75 [0.68, 0.82] / 0.58 [0.47, 0.70] | 0.75 [0.67, 0.82] / 0.52 [0.40, 0.65] |

### Strip length

| subset | n (burnt) | rule | logreg | RF | CNN | ResNet18 |
|---|---|---|---|---|---|---|
| short | 53 (35) | 0.71 [0.57, 0.83] / 0.67 [0.53, 0.81] | 0.58 [0.41, 0.72] / 0.63 [0.47, 0.78] | 0.71 [0.58, 0.83] / 0.60 [0.43, 0.79] | 0.66 [0.52, 0.77] / 0.49 [0.31, 0.65] | 0.62 [0.47, 0.74] / 0.47 [0.30, 0.65] |
| long | 131 (95) | 0.82 [0.77, 0.87] / 0.66 [0.55, 0.76] | 0.72 [0.64, 0.79] / 0.61 [0.50, 0.71] | 0.71 [0.64, 0.79] / 0.61 [0.51, 0.71] | 0.72 [0.64, 0.79] / 0.55 [0.45, 0.66] | 0.73 [0.66, 0.80] / 0.55 [0.44, 0.66] |

### Sample source

| subset | n (burnt) | rule | logreg | RF | CNN | ResNet18 |
|---|---|---|---|---|---|---|
| flagged | 153 (112) | 0.84 [0.80, 0.89] / 0.68 [0.58, 0.77] | 0.74 [0.67, 0.81] / 0.65 [0.54, 0.75] | 0.75 [0.69, 0.81] / 0.61 [0.51, 0.72] | 0.73 [0.66, 0.80] / 0.52 [0.43, 0.62] | 0.72 [0.65, 0.78] / 0.47 [0.37, 0.57] |
| unflagged_cropland | 31 (18) | 0.00 [0.00, 0.00] / 0.50 [0.50, 0.50] | 0.17 [0.00, 0.36] / 0.43 [0.22, 0.65] | 0.45 [0.22, 0.65] / 0.52 [0.29, 0.72] | 0.50 [0.29, 0.69] / 0.47 [0.27, 0.69] | 0.61 [0.37, 0.78] / 0.59 [0.37, 0.79] |

### Chart-on vs chart-off labels (the 20 hidden-repeat items, unsure dropped)

| subset | n (burnt) | rule | logreg | RF | CNN | ResNet18 |
|---|---|---|---|---|---|---|
| chart-on labels (first showing) | 18 (12) | 0.80 [0.58, 0.93] / 0.61 [0.27, 0.91] | 0.50 [0.22, 0.73] / 0.44 [0.18, 0.71] | 0.55 [0.27, 0.79] / 0.44 [0.14, 0.79] | 0.75 [0.50, 0.90] / 0.60 [0.30, 0.88] | 0.52 [0.21, 0.74] / 0.49 [0.20, 0.78] |
| chart-off labels (hidden repeat) | 18 (9) | 0.64 [0.33, 0.83] / 0.63 [0.36, 0.86] | 0.47 [0.14, 0.72] / 0.54 [0.25, 0.81] | 0.74 [0.47, 0.91] / 0.78 [0.53, 0.96] | 0.57 [0.27, 0.79] / 0.56 [0.26, 0.83] | 0.50 [0.17, 0.74] / 0.53 [0.25, 0.81] |

### Final vs r3 re-test labels (same items)

| subset | n (burnt) | rule | logreg | RF | CNN | ResNet18 |
|---|---|---|---|---|---|---|
| final labels | 38 (23) | 0.70 [0.55, 0.83] / 0.65 [0.46, 0.84] | 0.63 [0.45, 0.80] / 0.64 [0.44, 0.82] | 0.85 [0.73, 0.94] / 0.86 [0.72, 0.96] | 0.74 [0.57, 0.86] / 0.58 [0.39, 0.76] | 0.68 [0.51, 0.81] / 0.57 [0.37, 0.78] |
| r3 re-test labels | 38 (32) | 0.82 [0.71, 0.91] / 0.55 [0.26, 0.81] | 0.64 [0.47, 0.78] / 0.57 [0.36, 0.78] | 0.82 [0.70, 0.91] / 0.78 [0.61, 0.92] | 0.66 [0.50, 0.80] / 0.31 [0.08, 0.59] | 0.75 [0.62, 0.86] / 0.42 [0.18, 0.67] |

Columns: a) rule; b) logreg, RF; c) CNN; d) ResNet18. West/long has few not-burnt items: its intervals are wide, do not over-read it. The repeat and re-test rows score the *same predictions* against two label sets, so their difference is label noise, not model change.

## 5. Confusion matrix and examples

![confusion](confusion_best_vs_rule.png)

![examples](example_chips.png)

Examples (seeded random pick of 2 per cell): TP M3-0323 (p=0.645), TP M3-0142 (p=0.608), FP M3-0117 (p=0.615), FP M3-0369 (p=0.597), FN M3-0226 (p=0.263), FN M3-0042 (p=0.487), TN M3-0236 (p=0.136), TN M3-0164 (p=0.488).

## 6. Limitations

- **Label noise dominates.** Self-agreement kappa ~0.2-0.3 (repeats, r3) caps any measurable model skill; a model that disagrees with the labeller may be right.
- **Chart-on labels.** The primary labels were made with the NBR/albedo chart and the ΔNBR row, i.e. the same signals as the rule and the hand-crafted features, which may favour (a) and (b). Chart-on vs chart-off on 20 pairs: McNemar p = 0.289 (rough check).
- **Windows come from the sampling design.** For flagged items the chip window is the rule's own burn window, so every model sees the burn where the rule saw it; for unflagged cells a burn outside the sampled week is invisible in the chip.
- **Small n, spatial folds.** ~37 test items per fold; fold std is large. No hyper-parameter search was done (fixed settings), so results are not tuned to the test folds, but they are not optimised either.
- **Pretraining mismatch.** SSL4EO-S12 weights were learned on 13-band L1C at 264 px; we feed 6 L2A bands twice plus dNBR at 32 px upsampled to 128.
- **Confidence not calibrated yet.** p is a model score, not a probability of burning; calibration (temperature scaling) is a later step and needs more labels.

Files: `oof_predictions.parquet` (+ `.csv`), `metrics_folds.csv` and `run_meta.json` are written straight after training; `results.json`, `metrics_summary.csv`, this report and the figures are rebuilt from them with `stubble m4-report` (no retraining). Models in `models/` (gitignored).
