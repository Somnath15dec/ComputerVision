"""M4 experiments on labels v1: same spatial folds for every method, out-of-fold results.

Folds: 5-fold ``StratifiedGroupKFold`` grouped by the 5 km cell holding the crosshair
(``cell_id``), seed ``FOLD_SEED``, so neighbouring fields never sit in both train and test.
Positive class = burnt. A probabilistic model flags burnt at p >= 0.5 (fixed, never tuned on a
test fold).

Methods:
  a) ``rule``: M2.1 flag = burnt (score for ROC/PR = ``detection_score``; unflagged items get
     the lowest score);
  ``always_burnt``: trivial reference (predicts burnt for everything);
  b) ``logreg`` / ``rf`` on the four hand-crafted features;
  c) ``cnn``: small CNN from scratch;
  d) ``resnet18_ssl4eo``: ResNet18, SSL4EO-S12 S2 weights, encoder frozen 5 epochs, then
     fine-tuned.

Per fold: F1, precision, recall, ROC-AUC, PR-AUC (average precision), balanced accuracy;
reported as mean +/- std over the folds. Subsets (region, strip length, source, chart-on /
chart-off and r3 labels) use the pooled out-of-fold predictions with 95 % bootstrap
intervals (resampling items).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stubble.config import Config
from stubble.m4.dataset import load_dataset
from stubble.m4.labels import load_v1
from stubble.m4.models import TrainCfg, device, train_predict
from stubble.provenance import code_version

FOLD_SEED = 20251201
N_FOLDS = 5
METHODS = ["always_burnt", "rule", "logreg", "rf", "cnn", "resnet18_ssl4eo"]
LEARNED = ["logreg", "rf", "cnn", "resnet18_ssl4eo"]
TRAIN = {"cnn": TrainCfg("cnn", epochs=60, lr=1e-3),
         "resnet18_ssl4eo": TrainCfg("resnet", epochs=30, lr=1e-3, lr_encoder=1e-4,
                                     freeze_epochs=5)}
METRICS = ["f1", "precision", "recall", "roc_auc", "pr_auc", "bal_acc"]
N_BOOT_HEADLINE = 2000   # all-items bootstrap rows
N_BOOT_SUBSET = 1000     # breakdown rows (region, strip, source, label subsets)
OOF_COLS = ["sample_id", "source", "region", "strip_len", "cell_id", "fold", "y", "label_3",
            "repeat_label_3", "retest_label_3", "detection_score", "subset_inclusion_weight"]


def metrics(y: np.ndarray, pred: np.ndarray, score: np.ndarray) -> dict[str, float]:
    """Binary metrics with burnt as the positive class (NaN when undefined)."""
    both = len(np.unique(y)) == 2
    return {"f1": f1_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, score) if both else np.nan,
            "pr_auc": average_precision_score(y, score) if both else np.nan,
            "bal_acc": balanced_accuracy_score(y, pred) if both else np.nan}


def make_folds(df: pd.DataFrame) -> np.ndarray:
    """Fold index per item, grouped by 5 km cell, stratified on the label."""
    sgk = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SEED)
    fold = np.full(len(df), -1)
    for k, (_, te) in enumerate(sgk.split(df, df.y, groups=df.cell_id)):
        fold[te] = k
    return fold


def models_dir(cfg: Config) -> Path:
    """``models/`` next to the config (gitignored)."""
    return cfg.root / "models"


def run(cfg: Config, methods: list[str] | None = None, log=print) -> dict[str, Any]:
    """Run every method on the same folds; returns out-of-fold predictions and fold metrics."""
    methods = methods or METHODS
    lab = load_v1(cfg)
    ds = load_dataset(cfg)
    order = {s: i for i, s in enumerate(ds["sample_id"])}
    dropped = sorted(set(lab.sample_id) - set(order))
    df = lab[lab.sample_id.isin(order)].copy()
    df["ix"] = df.sample_id.map(order)
    df = df.sort_values("ix").reset_index(drop=True)
    chips, feats = ds["X"][df.ix], ds["F"][df.ix]
    y = df.y.to_numpy()
    df["fold"] = make_folds(df)
    mdir = models_dir(cfg)
    mdir.mkdir(exist_ok=True)

    score_rule = df.detection_score.fillna(df.detection_score.min() - 1).to_numpy()
    oof = {"always_burnt": (np.ones(len(df), int), np.full(len(df), 0.5)),
           "rule": ((df.source == "flagged").astype(int).to_numpy(), score_rule)}
    prob: dict[str, np.ndarray] = {m: np.full(len(df), np.nan) for m in LEARNED}
    timing: dict[str, float] = {}
    for m in [m for m in methods if m in LEARNED]:
        t0 = time.time()
        for k in range(N_FOLDS):
            tr, te = df.fold.to_numpy() != k, df.fold.to_numpy() == k
            if m in ("logreg", "rf"):
                est = (make_pipeline(StandardScaler(),
                                     LogisticRegression(class_weight="balanced", max_iter=1000))
                       if m == "logreg" else
                       RandomForestClassifier(500, min_samples_leaf=3, class_weight="balanced",
                                              random_state=FOLD_SEED + k, n_jobs=-1))
                est.fit(feats[tr], y[tr])
                prob[m][te] = est.predict_proba(feats[te])[:, 1]
                joblib.dump(est, mdir / f"m4_{m}_fold{k}.joblib")
            else:
                tc = TRAIN[m]
                ps = []
                for s in range(tc.n_seeds):
                    p, model, st = train_predict(tc, chips[tr], y[tr], chips[te], seed=1000 * k + s)
                    ps.append(p)
                    torch.save({"state_dict": model.state_dict(), "norm": st,
                                "train_cfg": tc.__dict__, "fold": k, "seed": s},
                               mdir / f"m4_{m}_fold{k}_seed{s}.pt")
                prob[m][te] = np.mean(ps, axis=0)
            log(f"  {m} fold {k}: n_test {int(te.sum())}")
        timing[m] = round(time.time() - t0, 1)
        oof[m] = ((prob[m] >= 0.5).astype(int), prob[m])

    rows = []
    for m, (pred, score) in oof.items():
        for k in range(N_FOLDS):
            te = df.fold.to_numpy() == k
            rows.append({"method": m, "fold": k, "n": int(te.sum()),
                         "n_burnt": int(y[te].sum()), **metrics(y[te], pred[te], score[te])})
    folds = pd.DataFrame(rows)
    for m, (pred, score) in oof.items():
        df[f"pred_{m}"], df[f"score_{m}"] = pred, score
    return {"df": df, "folds": folds, "dropped": dropped, "timing_s": timing,
            "X": chips, "device": str(device()),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def summarise(folds: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over folds per method and metric."""
    g = folds.groupby("method", sort=False)[METRICS]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std"))
    return out.loc[[m for m in METHODS if m in out.index]]


def fast_metrics(y: np.ndarray, pred: np.ndarray, score: np.ndarray) -> dict[str, float]:
    """Same metrics as :func:`metrics` in plain numpy (for the bootstrap loops).

    ROC-AUC = Mann-Whitney U with tied scores counted half; PR-AUC = average precision with
    tied scores grouped (the sklearn definition).
    """
    from scipy.stats import rankdata

    tp = float(((pred == 1) & (y == 1)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    tn = float(((pred == 0) & (y == 0)).sum())
    npos, nneg = tp + fn, fp + tn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / npos if npos else 0.0
    out = {"f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0, "precision": prec,
           "recall": rec, "roc_auc": np.nan, "pr_auc": np.nan, "bal_acc": np.nan}
    if npos and nneg:
        r = rankdata(score)
        out["roc_auc"] = (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)
        o = np.argsort(-score, kind="mergesort")
        ss, yy = score[o], y[o]
        last = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]  # end of each tie group
        ctp = np.cumsum(yy)[last]
        p_at, r_at = ctp / (last + 1), ctp / npos
        out["pr_auc"] = float(np.sum(np.diff(np.r_[0.0, r_at]) * p_at))
        out["bal_acc"] = (rec + tn / nneg) / 2
    return out


def bootstrap(y: np.ndarray, pred: np.ndarray, score: np.ndarray, n: int = 1000,
              seed: int = 0) -> dict[str, Any]:
    """Point metrics and 95 % percentile bootstrap intervals over items (``n`` resamples)."""
    pt = metrics(y, pred, score)
    rng = np.random.default_rng(seed)
    bs: dict[str, list[float]] = {k: [] for k in pt}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        for k, v in fast_metrics(y[i], pred[i], score[i]).items():
            bs[k].append(v)
    return {k: {"value": round(float(v), 3) if np.isfinite(v) else None,
                "ci95": [round(float(np.nanpercentile(bs[k], 2.5)), 3),
                         round(float(np.nanpercentile(bs[k], 97.5)), 3)] if bs[k] else None}
            for k, v in pt.items()}


def weighted(y: np.ndarray, pred: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """Design-weighted precision / recall / F1 (``subset_inclusion_weight``)."""
    tp = float((w * (pred == 1) * (y == 1)).sum())
    fp = float((w * (pred == 1) * (y == 0)).sum())
    fn = float((w * (pred == 0) * (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


def subsets(df: pd.DataFrame, methods: list[str]) -> list[dict[str, Any]]:
    """Pooled out-of-fold metrics by region, strip length, source and alternative labels.

    Bootstrap: ``N_BOOT_HEADLINE`` resamples for the all-items row, ``N_BOOT_SUBSET`` for the
    breakdown rows.
    """
    df = df.copy()
    df["cell"] = np.where(df.region == "east", "east", "west/" + df.strip_len)
    defs: list[tuple[str, str, pd.Series, str]] = [("all", "all", df.y == df.y, "label_3")]
    defs += [("region", r, df.region == r, "label_3") for r in ("west", "east")]
    defs += [("region_x_strip", c, df.cell == c, "label_3")
             for c in ("west/short", "west/long", "east")]
    defs += [("strip_len", s, df.strip_len == s, "label_3") for s in ("short", "long")]
    defs += [("source", s, df.source == s, "label_3") for s in ("flagged", "unflagged_cropland")]
    rep = df.repeat_label_3.isin(["burnt", "not_burnt"])
    defs += [("repeat_items", "chart-on labels (first showing)", rep, "label_3"),
             ("repeat_items", "chart-off labels (hidden repeat)", rep, "repeat_label_3")]
    rt = df.retest_label_3.isin(["burnt", "not_burnt"])
    defs += [("retest_items", "final labels", rt, "label_3"),
             ("retest_items", "r3 re-test labels", rt, "retest_label_3")]
    out = []
    for split, name, mask, col in defs:
        d = df[mask]
        y = (d[col] == "burnt").astype(int).to_numpy()
        nb = N_BOOT_HEADLINE if split == "all" else N_BOOT_SUBSET
        row: dict[str, Any] = {"split": split, "subset": name, "labels": col, "n": len(d),
                               "n_burnt": int(y.sum()), "n_boot": nb, "methods": {}}
        for m in methods:
            row["methods"][m] = bootstrap(y, d[f"pred_{m}"].to_numpy(),
                                          d[f"score_{m}"].to_numpy(), n=nb)
        out.append(row)
    return out


def save_run(cfg: Config, res: dict[str, Any], out_dir: Path) -> None:
    """Persist everything a report needs straight after training, before any analysis:
    ``oof_predictions.parquet`` (+ CSV copy), ``metrics_folds.csv`` and ``run_meta.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = res["df"]
    oof = df[OOF_COLS + [c for c in df if c.startswith(("pred_", "score_"))]]
    oof.to_parquet(out_dir / "oof_predictions.parquet", index=False)
    oof.to_csv(out_dir / "oof_predictions.csv", index=False, float_format="%.6f",
               lineterminator="\n")
    res["folds"].to_csv(out_dir / "metrics_folds.csv", index=False, float_format="%.6f",
                        lineterminator="\n")
    meta = {"code_version": code_version(), "labels": "labels_v1", "device": res["device"],
            "gpu": res["gpu"], "dropped_no_chip": res["dropped"], "fold_seed": FOLD_SEED,
            "n_folds": N_FOLDS, "threshold": 0.5,
            "train": {k: v.__dict__ for k, v in TRAIN.items()}, "timing_s": res["timing_s"]}
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def load_run(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """(out-of-fold predictions, per-fold metrics, run metadata) saved by :func:`save_run`."""
    pq = out_dir / "oof_predictions.parquet"
    df = pd.read_parquet(pq) if pq.exists() else pd.read_csv(out_dir / "oof_predictions.csv")
    if "y" not in df:
        df["y"] = (df.label_3 == "burnt").astype(int)
    meta = json.loads((out_dir / "run_meta.json").read_text("utf-8"))
    return df, pd.read_csv(out_dir / "metrics_folds.csv"), meta


def compute_results(out_dir: Path) -> dict[str, Any]:
    """Analysis from the saved run only (no training): summary, paired fold differences,
    weighted pooled metrics, bootstrap breakdowns -> ``metrics_summary.csv``, ``results.json``.
    """
    df, folds, meta = load_run(out_dir)
    methods = [m for m in METHODS if f"pred_{m}" in df]
    summ = summarise(folds)
    summ.to_csv(out_dir / "metrics_summary.csv", float_format="%.4f", lineterminator="\n")
    y, w = df.y.to_numpy(), df.subset_inclusion_weight.to_numpy()
    pairs = {}
    for a, b in (("resnet18_ssl4eo", "logreg"), ("resnet18_ssl4eo", "rf"),
                 ("cnn", "logreg"), ("logreg", "rule"), ("rf", "rule")):
        if a in methods and b in methods:
            fa = folds[folds.method == a].set_index("fold")
            fb = folds[folds.method == b].set_index("fold")
            pairs[f"{a} - {b}"] = {k: {"per_fold": (fa[k] - fb[k]).round(3).tolist(),
                                       "mean": round(float((fa[k] - fb[k]).mean()), 3),
                                       "folds_a_better": int((fa[k] > fb[k]).sum())}
                                   for k in METRICS}
    out = {**meta, "analysis_code_version": code_version(), "n_items": len(df),
           "n_burnt": int(y.sum()),
           "fold_sizes": df.groupby("fold").agg(n=("y", "size"), burnt=("y", "sum"),
                                                cells=("cell_id", "nunique")
                                                ).to_dict(orient="index"),
           "n_boot": {"headline": N_BOOT_HEADLINE, "subsets": N_BOOT_SUBSET},
           "summary": {m: {k: round(float(v), 4) for k, v in r.items()}
                       for m, r in summ.iterrows()},
           "paired_fold_differences": pairs,
           "pooled_weighted": {m: weighted(y, df[f"pred_{m}"].to_numpy(), w) for m in methods},
           "subsets": subsets(df, methods)}
    (out_dir / "results.json").write_text(json.dumps(out, indent=1, default=float),
                                          encoding="utf-8")
    return out


def load_model(path: Path) -> dict[str, Any]:
    """Load a saved fold model checkpoint (torch) or estimator (joblib)."""
    if path.suffix == ".joblib":
        return {"estimator": joblib.load(path)}
    return torch.load(path, map_location="cpu", weights_only=False)
