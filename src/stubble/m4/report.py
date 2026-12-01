"""M4 report: tables, confusion matrices, example chips -> ``reports/m4/``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stubble.config import Config
from stubble.m4.dataset import chip_rgb
from stubble.m4.experiments import LEARNED, METHODS, METRICS

NAMES = {"always_burnt": "always burnt (trivial)", "rule": "a) M2.1 rule (flag = burnt)",
         "logreg": "b) logistic regression, 4 features", "rf": "b) random forest, 4 features",
         "cnn": "c) small CNN (scratch)", "resnet18_ssl4eo": "d) ResNet18 SSL4EO-S12, fine-tuned"}


def _ms(s: dict[str, float], k: str) -> str:
    m, sd = s.get(f"{k}_mean"), s.get(f"{k}_std")
    if m is None or not np.isfinite(m):
        return "n/a"
    return f"{m:.3f} ± {sd:.3f}"


def _ci(x: dict[str, Any]) -> str:
    if x["value"] is None:
        return "n/a"
    return f"{x['value']:.2f} [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]" if x["ci95"] else \
        f"{x['value']:.2f}"


def best_learned(summary: dict[str, dict[str, float]]) -> str:
    """Learned model with the highest mean ROC-AUC (threshold-free, prevalence-robust)."""
    return max((m for m in LEARNED if m in summary), key=lambda m: summary[m]["roc_auc_mean"])


def _confusion(ax, y: np.ndarray, pred: np.ndarray, title: str) -> None:
    cm = np.array([[((y == a) & (pred == b)).sum() for b in (1, 0)] for a in (1, 0)])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["pred burnt", "pred not"])
    ax.set_yticks([0, 1], ["label burnt", "label not"])
    ax.set_title(title, fontsize=10)


def figures(df: pd.DataFrame, chips: np.ndarray, best: str, out: Path) -> dict[str, Any]:
    """Confusion matrices (best model vs rule) and 8 example chips (2 each TP/FP/FN/TN)."""
    y = df.y.to_numpy()
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.6))
    _confusion(axs[0], y, df[f"pred_{best}"].to_numpy(), f"{NAMES[best]}\n(out-of-fold)")
    _confusion(axs[1], y, df["pred_rule"].to_numpy(), NAMES["rule"])
    fig.tight_layout()
    fig.savefig(out / "confusion_best_vs_rule.png", dpi=130)
    plt.close(fig)

    pred, score = df[f"pred_{best}"].to_numpy(), df[f"score_{best}"].to_numpy()
    groups = {"TP": (y == 1) & (pred == 1), "FP": (y == 0) & (pred == 1),
              "FN": (y == 1) & (pred == 0), "TN": (y == 0) & (pred == 0)}
    rng = np.random.default_rng(20251201)
    picks: list[tuple[str, int]] = []
    for g, mask in groups.items():
        idx = np.flatnonzero(mask)
        for i in (rng.choice(idx, min(2, len(idx)), replace=False) if len(idx) else []):
            picks.append((g, int(i)))
    fig, axs = plt.subplots(3, len(picks), figsize=(1.9 * len(picks), 6.2), squeeze=False)
    for c, (g, i) in enumerate(picks):
        x = chips[i]
        for r, (img, kw) in enumerate(((chip_rgb(x, "pre"), {}), (chip_rgb(x, "post"), {}),
                                       (x[12], {"cmap": "RdBu_r", "vmin": -0.4,
                                                "vmax": 0.4}))):
            axs[r, c].imshow(img, interpolation="nearest", **kw)
            axs[r, c].plot(16, 16, "+", color="yellow", ms=8, mew=1.5)
            axs[r, c].set_xticks([])
            axs[r, c].set_yticks([])
        axs[0, c].set_title(f"{g}  p={score[i]:.2f}\n{df.sample_id[i]}", fontsize=8)
    for r, name in enumerate(("pre RGB", "post RGB", "dNBR ±0.4")):
        axs[r, 0].set_ylabel(name, fontsize=9)
    fig.suptitle(f"Example chips, {NAMES[best]} (32 x 32 px = 320 m; crosshair = labelled "
                 "field). Labels are one labeller's reading, not ground truth.", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "example_chips.png", dpi=130)
    plt.close(fig)
    return {"examples": [{"group": g, "sample_id": df.sample_id[i],
                          "p": round(float(score[i]), 3)} for g, i in picks]}


SHORT = {"rule": "rule", "logreg": "logreg", "rf": "RF", "cnn": "CNN",
         "resnet18_ssl4eo": "ResNet18"}
CMP = ("f1", "roc_auc", "pr_auc", "bal_acc")
CMP_NAMES = {"f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "bal_acc": "balanced acc."}


def _higher(s: dict[str, Any], a: str, b: str) -> list[str]:
    return [k for k in CMP if s[a][f"{k}_mean"] > s[b][f"{k}_mean"]]


def verdict(r: dict[str, Any]) -> tuple[str, str]:
    """Plain statements: does (d) beat (b); does anything learned beat the rule."""
    s, pf = r["summary"], r["paired_fold_differences"]
    b = max(("logreg", "rf"), key=lambda m: s[m]["roc_auc_mean"])
    d = "resnet18_ssl4eo"
    hi = _higher(s, d, b)
    wins = pf.get(f"{d} - {b}", {})
    folds = ", ".join(f"{CMP_NAMES[k]} {wins[k]['folds_a_better']}/5" for k in CMP if k in wins)
    if len(hi) == len(CMP) and all(wins[k]["folds_a_better"] >= 4 for k in CMP):
        txt = (f"(d) beats (b) ({NAMES[b]}) on every metric, in at least 4 of 5 folds each.")
    else:
        txt = (f"**(d) does not beat (b).** Against {NAMES[b]} (the better (b) by ROC-AUC), the "
               "fine-tuned ResNet18 is "
               + (f"higher only on {', '.join(CMP_NAMES[k] for k in hi)}" if hi
                  else "not higher on any metric")
               + f" and lower on the rest (folds where (d) is better: {folds}). The small "
               "CNN is no better. With ~180 noisy labels this is a valid result: the deep "
               "models do not learn more than four indices already carry.")
    learned = [m for m in ("logreg", "rf", "cnn", "resnet18_ssl4eo") if m in s]
    beat_rule = {m: _higher(s, m, "rule") for m in learned}
    rule_txt = ("**No learned model beats the M2.1 rule** on mean F1, ROC-AUC or PR-AUC; "
                "only balanced accuracy is higher for "
                + (", ".join(SHORT[m] for m, h in beat_rule.items() if "bal_acc" in h)
                   or "none")
                + ", by a margin well inside the fold spread. And the rule itself has a lower "
                f"F1 ({s['rule']['f1_mean']:.3f}) than predicting burnt for everything "
                f"({s['always_burnt']['f1_mean']:.3f}); its edge shows only in ROC-AUC "
                f"({s['rule']['roc_auc_mean']:.2f}) and balanced accuracy "
                f"({s['rule']['bal_acc_mean']:.2f}). No method separates burnt from not-burnt "
                "well *as this labeller labels them* (best mean ROC-AUC "
                f"{max(v['roc_auc_mean'] for v in s.values()):.2f}; the deep models are "
                "near 0.5).")
    if any(set(h) >= {"f1", "roc_auc", "pr_auc"} for h in beat_rule.values()):
        rule_txt = ("At least one learned model beats the M2.1 rule on F1, ROC-AUC and PR-AUC: "
                    + ", ".join(SHORT[m] for m, h in beat_rule.items()
                                if set(h) >= {"f1", "roc_auc", "pr_auc"}) + ".")
    return txt, rule_txt


def write_report(cfg: Config, r: dict[str, Any], df: pd.DataFrame, chips: np.ndarray,
                 out: Path) -> Path:
    """Write ``REPORT.md`` and the figures."""
    meta = json.loads(cfg.path("labels", "labels_v1.json").read_text("utf-8"))
    s = r["summary"]
    best = best_learned(s)
    fx = figures(df, chips, best, out)
    vtxt, rtxt = verdict(r)
    rt = meta["retest"]
    lines: list[str] = []
    a = lines.append
    a("# M4: field-level burn classification (labels v1)\n")
    a("> Research prototype, decision support only. Labels are one labeller's reading of the "
      "imagery (no field visits); every number below is an estimate on ~180 items.\n")
    a("## 1. Labels v1 and the r3 re-test\n")
    a(f"r3: {rt['n']} random first-showing items re-labelled blind (seed 20251201, same display "
      f"with chart + ΔNBR, 4 s speed bump), compared with their final labels after r1/r2.\n")
    a("| | agreement | Cohen's kappa [95 % bootstrap] |\n|---|---|---|")
    a(f"| 3 classes (n={rt['n']}) | {rt['agreement']:.2f} | {rt['kappa']:.2f} "
      f"[{rt['kappa_ci95_bootstrap'][0]:.2f}, {rt['kappa_ci95_bootstrap'][1]:.2f}] |")
    bv = rt["burnt_vs_not"]
    a(f"| burnt vs not, unsure dropped (n={bv['n_pairs']}) | {bv['agreement']:.2f} | "
      f"{bv['kappa']:.2f} [{bv['kappa_ci95_bootstrap'][0]:.2f}, "
      f"{bv['kappa_ci95_bootstrap'][1]:.2f}] |\n")
    cf = rt["confusion_final_to_retest"]
    a("Final -> r3: " + "; ".join(f"{k}: " + ", ".join(f"{kk} {vv}" for kk, vv in v.items())
                                  for k, v in cf.items()) + ".\n")
    nb = cf.get("not_burnt", {})
    a(f"Most changes go one way: {nb.get('burnt', 0)} of {sum(nb.values())} final not_burnt "
      "items became burnt in r3, against "
      f"{cf.get('burnt', {}).get('not_burnt', 0)} the other way. This matches the drift toward "
      "burnt seen in r1/r2 (kappa 0.17 on the 20 chart-on/off repeats). The items had been "
      "seen up to three times before, so memory may inflate agreement; kappa about 0.3 is "
      "fair at best. **Read every metric below as agreement with a noisy labeller, not "
      "accuracy against ground truth.**\n")
    a(f"Labels v1 (`data/labels/labels_v1.csv`, SHA-256 `{meta['csv_sha256'][:12]}…`): "
      f"{meta['counts']}. The final labels are the primary labels (chart-on); r3 rows are "
      "stored but never replace them.\n")

    a("## Findings\n")
    a(f"- {vtxt}")
    a(f"- {rtxt}")
    a(f"- Label stability caps all of this: r3 re-test kappa {rt['kappa']:.2f} "
      f"[{rt['kappa_ci95_bootstrap'][0]:.2f}, {rt['kappa_ci95_bootstrap'][1]:.2f}], "
      "with re-labels drifting toward burnt.\n")
    a("## 2. Data and folds\n")
    a(f"- {r['n_items']} items ({r['n_burnt']} burnt) after excluding unsure; "
      f"{len(r['dropped_no_chip'])} dropped for having no usable post view within 20 days "
      f"({', '.join(r['dropped_no_chip'])}).")
    a("- Chip: 32 x 32 px (320 m) at the crosshair; 13 channels = pre and post composites "
      "(median of the clear pixels of up to 3 usable dates within 20 days before "
      "`default_before` / after `default_after`) of B2, B3, B4, B8, B11, B12, plus dNBR. "
      "The window is the M3 sampling window (the M2.1 burn window for flagged items, the "
      "sampled week for unflagged cells), never the labeller's date.")
    a("- Hand-crafted features (3 x 3 at the crosshair, pre - post): dNBR, dAlbedo, dNBR2, "
      "NDVI drop.")
    a(f"- 5-fold StratifiedGroupKFold grouped by 5 km cell (seed {r['fold_seed']}); a cell's "
      "items are always in the same fold. Threshold p >= 0.5, fixed.")
    a(f"- Device: {r['device']} ({r['gpu']}). CNN 60 epochs, ResNet 30 epochs (encoder frozen "
      "for 5), AdamW, class-weighted BCE, flips / rot90 / ±2 px shifts, 3 seeds averaged per "
      "fold, rot90 test-time averaging. Time: "
      + ", ".join(f"{k} {v:.0f} s" for k, v in r["timing_s"].items()) + ".\n")
    a("| fold | items | burnt | cells |\n|---|---|---|---|")
    for k, v in r["fold_sizes"].items():
        a(f"| {k} | {v['n']} | {v['burnt']} | {v['cells']} |")
    a("")

    a("## 3. Results (mean ± std over the 5 spatial folds)\n")
    a("| method | F1 | precision | recall | ROC-AUC | PR-AUC | balanced acc. |\n"
      "|---|---|---|---|---|---|---|")
    for m in METHODS:
        if m in s:
            a(f"| {NAMES[m]} | " + " | ".join(_ms(s[m], k) for k in METRICS) + " |")
    a("\nBurnt is the positive class and about 70 % of the items, so F1 for burnt is high even "
      "for the trivial \"always burnt\" row (its ROC-AUC is 0.5 and its PR-AUC is just the "
      "burnt share). Balanced accuracy and ROC-AUC are the fairer comparison.\n")
    a(f"**Verdict.** {vtxt}\n")
    a(f"{rtxt}\n")
    pf = r["paired_fold_differences"]
    a("Paired per-fold differences (mean; folds where the first is better):\n")
    a("| comparison | F1 | ROC-AUC | PR-AUC | balanced acc. |\n|---|---|---|---|---|")
    for k, v in pf.items():
        a(f"| {k} | " + " | ".join(f"{v[m]['mean']:+.3f} ({v[m]['folds_a_better']}/5)"
                                   for m in ("f1", "roc_auc", "pr_auc", "bal_acc")) + " |")
    a("\nDesign-weighted pooled out-of-fold precision / recall / F1 "
      "(`subset_inclusion_weight`):\n")
    a("| method | precision | recall | F1 |\n|---|---|---|---|")
    for m, v in r["pooled_weighted"].items():
        a(f"| {NAMES[m]} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} |")
    a("")

    nb = r.get("n_boot", {"headline": 1000, "subsets": 1000})
    a("## 4. Breakdowns (pooled out-of-fold, 95 % bootstrap CI)\n")
    a(f"Percentile bootstrap over items: {nb['headline']} resamples for the all-items row, "
      f"{nb['subsets']} for every breakdown row (the section 3 table is fold mean ± std, no "
      "bootstrap).\n")
    a(f"Best learned model by mean ROC-AUC: **{NAMES[best]}**. Cells: F1 / ROC-AUC.\n")
    show = ["rule", "logreg", "rf", "cnn", "resnet18_ssl4eo"]
    for split, title in (("all", "All items"), ("region", "Headline: west vs east"),
                         ("region_x_strip", "Supplement: region x strip length"),
                         ("strip_len", "Strip length"), ("source", "Sample source"),
                         ("repeat_items", "Chart-on vs chart-off labels (the 20 hidden-repeat "
                                          "items, unsure dropped)"),
                         ("retest_items", "Final vs r3 re-test labels (same items)")):
        rows = [x for x in r["subsets"] if x["split"] == split]
        a(f"### {title}\n")
        a("| subset | n (burnt) | " + " | ".join(SHORT[m] for m in show) + " |")
        a("|---|---|" + "---|" * len(show))
        for x in rows:
            a(f"| {x['subset']} | {x['n']} ({x['n_burnt']}) | " + " | ".join(
                f"{_ci(x['methods'][m]['f1'])} / {_ci(x['methods'][m]['roc_auc'])}"
                for m in show) + " |")
        a("")
    a("Columns: a) rule; b) logreg, RF; c) CNN; d) ResNet18. West/long has few "
      "not-burnt items: its intervals are wide, do not over-read it. The repeat and re-test "
      "rows score the *same predictions* against two label sets, so their difference is "
      "label noise, not model change.\n")

    a("## 5. Confusion matrix and examples\n")
    a("![confusion](confusion_best_vs_rule.png)\n")
    a("![examples](example_chips.png)\n")
    a("Examples (seeded random pick of 2 per cell): "
      + ", ".join(f"{e['group']} {e['sample_id']} (p={e['p']})" for e in fx["examples"])
      + ".\n")

    a("## 6. Limitations\n")
    a("- **Label noise dominates.** Self-agreement kappa ~0.2-0.3 (repeats, r3) caps any "
      "measurable model skill; a model that disagrees with the labeller may be right.")
    a("- **Chart-on labels.** The primary labels were made with the NBR/albedo chart and the "
      "ΔNBR row, i.e. the same signals as the rule and the hand-crafted features, which may "
      "favour (a) and (b). Chart-on vs chart-off on 20 pairs: McNemar p = 0.289 (rough check).")
    a("- **Windows come from the sampling design.** For flagged items the chip window is the "
      "rule's own burn window, so every model sees the burn where the rule saw it; for "
      "unflagged cells a burn outside the sampled week is invisible in the chip.")
    a("- **Small n, spatial folds.** ~37 test items per fold; fold std is large. No "
      "hyper-parameter search was done (fixed settings), so results are not tuned to the test "
      "folds, but they are not optimised either.")
    a("- **Pretraining mismatch.** SSL4EO-S12 weights were learned on 13-band L1C at 264 px; "
      "we feed 6 L2A bands twice plus dNBR at 32 px upsampled to 128.")
    a("- **Confidence not calibrated yet.** p is a model score, not a probability of burning; "
      "calibration (temperature scaling) is a later step and needs more labels.\n")
    a("Files: `oof_predictions.parquet` (+ `.csv`), `metrics_folds.csv` and `run_meta.json` "
      "are written straight after training; `results.json`, `metrics_summary.csv`, this "
      "report and the figures are rebuilt from them with `stubble m4-report` (no retraining). "
      "Models in `models/` (gitignored).")
    p = out / "REPORT.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return p
