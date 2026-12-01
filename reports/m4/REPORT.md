# M4: field-level burn classification (labels v1)

> Research prototype, decision support only. Labels are one labeller's reading of the imagery (no field visits); every number below is an estimate on ~180 items.

## Findings

Headline metrics are **ROC-AUC** (threshold-free) and **balanced accuracy** (mean of the burnt and not-burnt recall); both are 0.5 for a method that cannot separate the classes, whatever the class mix. F1, precision and recall for burnt follow.

- **No learned model beats the M2.1 rule on ROC-AUC** (rule 0.67; logreg 0.62, RF 0.61, CNN 0.53, ResNet18 0.53). On balanced accuracy (rule 0.56) logreg and RF are slightly higher, well inside the fold spread. Every method is weak at separating burnt from not-burnt *as this labeller labels them*; the deep models are close to chance (ROC-AUC about 0.5, balanced accuracy 0.50-0.53).
- **(d) does not beat (b).** Against b) logistic regression, 4 features (the better (b) by ROC-AUC), the fine-tuned ResNet18 is higher only on F1 and lower on the rest (folds where (d) is better: ROC-AUC 2/5, balanced acc. 1/5, PR-AUC 2/5, F1 2/5). The small CNN is no better. With ~180 noisy labels this is a valid result: the deep models add nothing measurable over four spectral indices.
- **F1 is misleading here.** 71% of the items are labelled burnt, so predicting burnt for everything scores F1 = 2p / (1 + p) = 0.83 with no skill at all (ROC-AUC 0.5, balanced accuracy 0.5). The rule's F1 (0.79) is below that, and the learned models' F1 (0.68-0.71) is lower still because they flag fewer items.
- **The labelling threshold moved.** In the blind r3 re-test, 10 of 15 items finally labelled not burnt became burnt, against 1 in the other direction (kappa 0.30 [0.02, 0.56]). Random noise would move items both ways; a one-way shift means the labeller's threshold for calling a field burnt drifted lower over the sessions (the same direction as the r1/r2 review changes). The labels are a moving target, which caps any measurable model skill.

## 1. Labels v1 and the r3 re-test

r3: 40 random first-showing items re-labelled blind (seed 20251201, same display with chart + ΔNBR, 4 s speed bump), compared with their final labels after r1/r2.

| | agreement | Cohen's kappa [95 % bootstrap] |
|---|---|---|
| 3 classes (n=40) | 0.70 | 0.30 [0.02, 0.56] |
| burnt vs not, unsure dropped (n=39) | 0.72 | 0.33 [0.06, 0.60] |

Final -> r3: burnt: burnt 23, not_burnt 1, unsure 1; not_burnt: burnt 10, not_burnt 5, unsure 0.

Most changes go one way: 10 of 15 final not_burnt items became burnt in r3, against 1 the other way. This matches the drift toward burnt seen in r1/r2 (kappa 0.17 on the 20 chart-on/off repeats). The items had been seen up to three times before, so memory may inflate agreement; kappa about 0.3 is fair at best. **Read every metric below as agreement with a noisy labeller, not accuracy against ground truth.**

Labels v1 (`data/labels/labels_v1.csv`, SHA-256 `4c8067633902…`): {'burnt': 134, 'not_burnt': 57, 'unsure': 9}. The final labels are the primary labels (chart-on); r3 rows are stored but never replace them.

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

| method | ROC-AUC | balanced acc. | PR-AUC | F1 | precision | recall |
|---|---|---|---|---|---|---|
| always burnt (trivial) | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.707 ± 0.021 | 0.828 ± 0.014 | 0.707 ± 0.021 | 1.000 ± 0.000 |
| a) M2.1 rule (flag = burnt) | 0.674 ± 0.057 | 0.557 ± 0.075 | 0.830 ± 0.051 | 0.791 ± 0.042 | 0.737 ± 0.054 | 0.862 ± 0.088 |
| b) logistic regression, 4 features | 0.619 ± 0.092 | 0.584 ± 0.081 | 0.805 ± 0.063 | 0.679 ± 0.085 | 0.771 ± 0.046 | 0.615 ± 0.118 |
| b) random forest, 4 features | 0.609 ± 0.036 | 0.569 ± 0.055 | 0.790 ± 0.031 | 0.712 ± 0.041 | 0.752 ± 0.038 | 0.677 ± 0.044 |
| c) small CNN (scratch) | 0.526 ± 0.074 | 0.532 ± 0.034 | 0.756 ± 0.061 | 0.699 ± 0.053 | 0.728 ± 0.036 | 0.677 ± 0.084 |
| d) ResNet18 SSL4EO-S12, fine-tuned | 0.527 ± 0.086 | 0.502 ± 0.052 | 0.753 ± 0.073 | 0.699 ± 0.065 | 0.709 ± 0.051 | 0.700 ± 0.117 |

ROC-AUC and balanced accuracy lead because burnt is the positive class and 71% of the items: the trivial "always burnt" row gets F1 0.83 from prevalence alone (precision = the burnt share, recall = 1), while its ROC-AUC and balanced accuracy are 0.5 and its PR-AUC is just the burnt share.

**Verdict.** **(d) does not beat (b).** Against b) logistic regression, 4 features (the better (b) by ROC-AUC), the fine-tuned ResNet18 is higher only on F1 and lower on the rest (folds where (d) is better: ROC-AUC 2/5, balanced acc. 1/5, PR-AUC 2/5, F1 2/5). The small CNN is no better. With ~180 noisy labels this is a valid result: the deep models add nothing measurable over four spectral indices.

**No learned model beats the M2.1 rule on ROC-AUC** (rule 0.67; logreg 0.62, RF 0.61, CNN 0.53, ResNet18 0.53). On balanced accuracy (rule 0.56) logreg and RF are slightly higher, well inside the fold spread. Every method is weak at separating burnt from not-burnt *as this labeller labels them*; the deep models are close to chance (ROC-AUC about 0.5, balanced accuracy 0.50-0.53).

Paired per-fold differences (mean; folds where the first is better):

| comparison | ROC-AUC | balanced acc. | PR-AUC | F1 |
|---|---|---|---|---|
| resnet18_ssl4eo - logreg | -0.092 (2/5) | -0.083 (1/5) | -0.053 (2/5) | +0.021 (2/5) |
| resnet18_ssl4eo - rf | -0.082 (2/5) | -0.067 (1/5) | -0.037 (2/5) | -0.013 (2/5) |
| cnn - logreg | -0.094 (1/5) | -0.053 (1/5) | -0.049 (2/5) | +0.021 (3/5) |
| logreg - rule | -0.055 (1/5) | +0.027 (3/5) | -0.025 (2/5) | -0.112 (1/5) |
| rf - rule | -0.065 (1/5) | +0.011 (2/5) | -0.041 (1/5) | -0.079 (1/5) |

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

Best learned model by mean ROC-AUC: **b) logistic regression, 4 features**. Cells: ROC-AUC / balanced accuracy.

### All items

| subset | n (burnt) | rule | logreg | RF | CNN | ResNet18 |
|---|---|---|---|---|---|---|
| all | 184 (130) | 0.67 [0.59, 0.75] / 0.55 [0.49, 0.62] | 0.62 [0.53, 0.71] / 0.58 [0.51, 0.66] | 0.61 [0.52, 0.69] / 0.57 [0.49, 0.65] | 0.53 [0.44, 0.62] / 0.53 [0.46, 0.61] | 0.52 [0.43, 0.61] / 0.50 [0.43, 0.58] |

### Headline: west vs east

| subset | n (burnt) | rule | logreg | RF | CNN | ResNet18 |
|---|---|---|---|---|---|---|
| west | 80 (53) | 0.66 [0.55, 0.78] / 0.56 [0.46, 0.68] | 0.65 [0.52, 0.77] / 0.58 [0.47, 0.70] | 0.62 [0.48, 0.75] / 0.60 [0.48, 0.70] | 0.47 [0.33, 0.60] / 0.51 [0.39, 0.62] | 0.50 [0.36, 0.64] / 0.49 [0.38, 0.61] |
| east | 104 (77) | 0.66 [0.54, 0.78] / 0.52 [0.46, 0.59] | 0.59 [0.46, 0.72] / 0.58 [0.47, 0.69] | 0.59 [0.46, 0.72] / 0.54 [0.44, 0.65] | 0.58 [0.47, 0.70] / 0.55 [0.45, 0.66] | 0.52 [0.40, 0.65] / 0.49 [0.41, 0.59] |

### Supplement: region x strip length

| subset | n (burnt) | rule | logreg | RF | CNN | ResNet18 |
|---|---|---|---|---|---|---|
| west/short | 53 (35) | 0.67 [0.53, 0.81] / 0.59 [0.45, 0.75] | 0.63 [0.47, 0.78] / 0.55 [0.41, 0.69] | 0.60 [0.43, 0.79] / 0.59 [0.45, 0.74] | 0.49 [0.31, 0.65] / 0.54 [0.39, 0.67] | 0.47 [0.30, 0.65] / 0.47 [0.33, 0.60] |
| west/long | 27 (18) | 0.63 [0.40, 0.85] / 0.50 [0.39, 0.64] | 0.67 [0.41, 0.90] / 0.64 [0.43, 0.83] | 0.67 [0.41, 0.87] / 0.61 [0.41, 0.81] | 0.43 [0.18, 0.66] / 0.44 [0.26, 0.64] | 0.58 [0.36, 0.79] / 0.53 [0.32, 0.72] |
| east | 104 (77) | 0.66 [0.54, 0.78] / 0.52 [0.46, 0.59] | 0.59 [0.46, 0.72] / 0.58 [0.47, 0.69] | 0.59 [0.46, 0.72] / 0.54 [0.44, 0.65] | 0.58 [0.47, 0.70] / 0.55 [0.45, 0.66] | 0.52 [0.40, 0.65] / 0.49 [0.41, 0.59] |

### Strip length

| subset | n (burnt) | rule | logreg | RF | CNN | ResNet18 |
|---|---|---|---|---|---|---|
| short | 53 (35) | 0.67 [0.53, 0.81] / 0.59 [0.45, 0.75] | 0.63 [0.47, 0.78] / 0.55 [0.41, 0.69] | 0.60 [0.43, 0.79] / 0.59 [0.45, 0.74] | 0.49 [0.31, 0.65] / 0.54 [0.39, 0.67] | 0.47 [0.30, 0.65] / 0.47 [0.33, 0.60] |
| long | 131 (95) | 0.66 [0.55, 0.76] / 0.52 [0.47, 0.58] | 0.61 [0.50, 0.71] / 0.59 [0.51, 0.69] | 0.61 [0.51, 0.71] / 0.56 [0.47, 0.66] | 0.55 [0.45, 0.66] / 0.53 [0.44, 0.62] | 0.55 [0.44, 0.66] / 0.51 [0.43, 0.59] |

### Sample source

| subset | n (burnt) | rule | logreg | RF | CNN | ResNet18 |
|---|---|---|---|---|---|---|
| flagged | 153 (112) | 0.68 [0.58, 0.77] / 0.50 [0.50, 0.50] | 0.65 [0.54, 0.75] / 0.60 [0.52, 0.70] | 0.61 [0.51, 0.72] / 0.58 [0.49, 0.67] | 0.52 [0.43, 0.62] / 0.53 [0.45, 0.61] | 0.47 [0.37, 0.57] / 0.46 [0.39, 0.54] |
| unflagged_cropland | 31 (18) | 0.50 [0.50, 0.50] / 0.50 [0.50, 0.50] | 0.43 [0.22, 0.65] / 0.40 [0.25, 0.55] | 0.52 [0.29, 0.72] / 0.46 [0.29, 0.65] | 0.47 [0.27, 0.69] / 0.49 [0.32, 0.68] | 0.59 [0.37, 0.79] / 0.58 [0.41, 0.75] |

### Chart-on vs chart-off labels (the 20 hidden-repeat items, unsure dropped)

| subset | n (burnt) | rule | logreg | RF | CNN | ResNet18 |
|---|---|---|---|---|---|---|
| chart-on labels (first showing) | 18 (12) | 0.61 [0.27, 0.91] / 0.67 [0.42, 0.91] | 0.44 [0.18, 0.71] / 0.46 [0.21, 0.71] | 0.44 [0.14, 0.79] / 0.42 [0.19, 0.69] | 0.60 [0.30, 0.88] / 0.62 [0.38, 0.88] | 0.49 [0.20, 0.78] / 0.33 [0.14, 0.54] |
| chart-off labels (hidden repeat) | 18 (9) | 0.63 [0.36, 0.86] / 0.56 [0.33, 0.77] | 0.54 [0.25, 0.81] / 0.50 [0.25, 0.72] | 0.78 [0.53, 0.96] / 0.72 [0.50, 0.90] | 0.56 [0.26, 0.83] / 0.50 [0.29, 0.72] | 0.53 [0.25, 0.81] / 0.44 [0.22, 0.67] |

### Final vs r3 re-test labels (same items)

| subset | n (burnt) | rule | logreg | RF | CNN | ResNet18 |
|---|---|---|---|---|---|---|
| final labels | 38 (23) | 0.65 [0.46, 0.84] / 0.51 [0.39, 0.65] | 0.64 [0.44, 0.82] / 0.62 [0.45, 0.77] | 0.86 [0.72, 0.96] / 0.80 [0.67, 0.92] | 0.58 [0.39, 0.76] / 0.67 [0.52, 0.82] | 0.57 [0.37, 0.78] / 0.54 [0.38, 0.70] |
| r3 re-test labels | 38 (32) | 0.55 [0.26, 0.81] / 0.49 [0.35, 0.69] | 0.57 [0.36, 0.78] / 0.58 [0.36, 0.79] | 0.78 [0.61, 0.92] / 0.78 [0.55, 0.92] | 0.31 [0.08, 0.59] / 0.36 [0.23, 0.55] | 0.42 [0.18, 0.67] / 0.43 [0.29, 0.62] |

Columns: a) rule; b) logreg, RF; c) CNN; d) ResNet18. West/long has few not-burnt items: its intervals are wide, do not over-read it. The repeat and re-test rows score the *same predictions* against two label sets, so their difference is label noise, not model change.

## 5. Confusion matrix and examples

![confusion](confusion_best_vs_rule.png)

![examples](example_chips.png)

Examples (seeded random pick of 2 per cell): TP M3-0323 (p=0.645), TP M3-0142 (p=0.608), FP M3-0117 (p=0.615), FP M3-0369 (p=0.597), FN M3-0226 (p=0.263), FN M3-0042 (p=0.487), TN M3-0236 (p=0.136), TN M3-0164 (p=0.488).

## 6. Threats to validity

The labels were made with the rule's own signals. On every first showing the labelling tool drew the NBR / albedo / NDVI chart at the crosshair and the ΔNBR row, the same quantities the M2.1 rule thresholds and the four hand-crafted features measure. A label is therefore partly a reading of the rule's inputs, not an independent observation of fire. This favours (a) and (b) over the CNN and ResNet, which see raw reflectance; it can make the rule look better than it is (agreement with the rule's own evidence is not accuracy); and it means no result here can show that any method detects burning on the ground. The chart-on vs chart-off check (20 pairs, McNemar p = 0.289) is too small to rule this out. Two further threats compound it: the labelling threshold drifted toward burnt between sessions (r3: 10 of 15 vs 1), and the chip window for flagged items is the rule's own burn window, so the burn appears where the rule saw it. An independent check needs a second labeller (the session is built with the same display, `stubble label --review --labeller labeller2`; future work, ideally with a chart-off arm), or field observations. Public field labels for Punjab exist (Walker et al. 2022, 3 206 GPS-surveyed fields, 2018-2019) but are withheld as personal data under the original IRB (`EXTERNAL_LABELS_CHECK.md`).

## 7. Limitations

- **Label noise dominates.** Self-agreement kappa ~0.2-0.3 (repeats, r3) caps any measurable model skill; a model that disagrees with the labeller may be right.
- **Chart-on labels.** The primary labels were made with the NBR/albedo chart and the ΔNBR row, i.e. the same signals as the rule and the hand-crafted features, which may favour (a) and (b). Chart-on vs chart-off on 20 pairs: McNemar p = 0.289 (rough check).
- **Windows come from the sampling design.** For flagged items the chip window is the rule's own burn window, so every model sees the burn where the rule saw it; for unflagged cells a burn outside the sampled week is invisible in the chip.
- **Small n, spatial folds.** ~37 test items per fold; fold std is large. No hyper-parameter search was done (fixed settings), so results are not tuned to the test folds, but they are not optimised either.
- **Pretraining mismatch.** SSL4EO-S12 weights were learned on 13-band L1C at 264 px; we feed 6 L2A bands twice plus dNBR at 32 px upsampled to 128.
- **Confidence not calibrated yet.** p is a model score, not a probability of burning; calibration (temperature scaling) is a later step and needs more labels.

Files: `oof_predictions.parquet` (+ `.csv`), `metrics_folds.csv` and `run_meta.json` are written straight after training; `results.json`, `metrics_summary.csv`, this report and the figures are rebuilt from them with `stubble m4-report` (no retraining). Models in `models/` (gitignored).
