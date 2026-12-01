"""M4: chip geometry, composites, spatial folds, metrics, model shapes (synthetic, no data)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from stubble.config import load_config
from stubble.m4 import dataset, experiments


def test_chip_bounds_centre_on_anchor():
    cfg = load_config()
    r = cfg.aoi.resolution_m
    g = box(500003, 3300003, 500047, 3300047)
    b = dataset.chip_bounds(cfg, g)
    assert b[2] - b[0] == b[3] - b[1] == dataset.CHIP * r
    a = dataset.anchor_point(cfg, g)
    col = (a.x - b[0]) / r - 0.5
    row = (b[3] - a.y) / r - 0.5
    assert (row, col) == (dataset.CENTRE, dataset.CENTRE)


def test_composite_median_of_clear_and_fill():
    x1 = np.full((6, 4, 4), 100, np.float32)
    x2 = np.full((6, 4, 4), 300, np.float32)
    c1 = np.ones((4, 4), bool)
    c2 = np.ones((4, 4), bool)
    c2[0, 0] = False
    none = np.zeros((4, 4), bool)
    comp, fill = dataset._composite([(date(2025, 10, 1), x1, c1),
                                     (date(2025, 10, 2), x2, c2)])
    assert comp[0, 0, 0] == 100 and comp[0, 1, 1] == 200 and fill == 0.0
    comp, fill = dataset._composite([(date(2025, 10, 1), x1, none | (np.arange(16)
                                                                     .reshape(4, 4) > 0))])
    assert fill == pytest.approx(1 / 16) and comp[0, 0, 0] == 100  # filled by chip median


def test_folds_grouped_by_cell():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"cell_id": rng.integers(0, 40, 180).astype(str),
                       "y": (rng.random(180) < 0.7).astype(int)})
    f = experiments.make_folds(df)
    assert set(f) == set(range(experiments.N_FOLDS))
    assert (df.assign(f=f).groupby("cell_id").f.nunique() == 1).all()
    assert (f == experiments.make_folds(df)).all()  # seeded


def test_metrics_and_weighted():
    y = np.array([1, 1, 0, 0])
    m = experiments.metrics(y, np.array([1, 0, 1, 0]), np.array([0.9, 0.4, 0.6, 0.1]))
    assert m["precision"] == m["recall"] == m["f1"] == 0.5 and m["roc_auc"] == 0.75
    w = experiments.weighted(y, np.array([1, 0, 1, 0]), np.array([3.0, 1.0, 1.0, 1.0]))
    assert w["precision"] == 0.75 and w["recall"] == 0.75


def test_models_forward_shapes():
    torch = pytest.importorskip("torch")
    from stubble.m4.models import SmallCNN, augment

    x = torch.randn(4, 13, 32, 32)
    assert SmallCNN()(x).shape == (4,)
    assert augment(x, torch.Generator().manual_seed(0)).shape == x.shape


def test_fast_metrics_match_sklearn():
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = (rng.random(60) < 0.7).astype(int)
        score = np.round(rng.random(60), 1)  # many ties
        pred = (score >= 0.5).astype(int)
        a, b = experiments.metrics(y, pred, score), experiments.fast_metrics(y, pred, score)
        for k in a:
            assert a[k] == pytest.approx(b[k], abs=1e-12), k


def test_save_run_then_compute_results(tmp_path):
    rng = np.random.default_rng(2)
    n = 60
    df = pd.DataFrame({"sample_id": [f"M3-{i:04d}" for i in range(n)],
                       "source": rng.choice(["flagged", "unflagged_cropland"], n),
                       "region": rng.choice(["west", "east"], n),
                       "strip_len": rng.choice(["short", "long"], n),
                       "cell_id": rng.integers(0, 15, n).astype(str),
                       "y": (rng.random(n) < 0.7).astype(int),
                       "repeat_label_3": rng.choice(["burnt", "not_burnt", None], n),
                       "retest_label_3": rng.choice(["burnt", "not_burnt", None], n),
                       "detection_score": rng.random(n),
                       "subset_inclusion_weight": rng.random(n) + 1})
    df["label_3"] = np.where(df.y == 1, "burnt", "not_burnt")
    df["fold"] = experiments.make_folds(df)
    rows = []
    for m in ("rule", "logreg"):
        s = rng.random(n)
        df[f"score_{m}"], df[f"pred_{m}"] = s, (s >= 0.5).astype(int)
        for k in range(experiments.N_FOLDS):
            te = df.fold == k
            rows.append({"method": m, "fold": k, **experiments.metrics(
                df.y[te].to_numpy(), df[f"pred_{m}"][te].to_numpy(),
                df[f"score_{m}"][te].to_numpy())})
    res = {"df": df, "folds": pd.DataFrame(rows), "dropped": [], "timing_s": {},
           "device": "cpu", "gpu": None}
    experiments.save_run(load_config(), res, tmp_path)
    assert {p.name for p in tmp_path.iterdir()} >= {"oof_predictions.parquet",
                                                     "metrics_folds.csv", "run_meta.json"}
    r = experiments.compute_results(tmp_path)  # from disk only
    assert r["n_items"] == n and set(r["summary"]) == {"rule", "logreg"}
    assert r["subsets"][0]["n_boot"] == experiments.N_BOOT_HEADLINE
    assert all(x["n_boot"] == experiments.N_BOOT_SUBSET for x in r["subsets"][1:])
