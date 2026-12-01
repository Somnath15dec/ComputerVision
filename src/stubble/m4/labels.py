"""Labels v1: the frozen label set used by every M4 experiment.

``stubble labels-freeze`` writes ``data/labels/labels_v1.csv`` and ``labels_v1.json`` once
(after the r3 re-test) and refuses to overwrite them. One row per labelled first showing
(200 items): the final label after review rounds r1 / r2 (chart-on, the primary label), the
chart-off repeat label where the item was a hidden repeat, the r3 re-test label where it was
re-tested, and the design / grouping fields M4 needs:

* ``cell_id``: the 5 km analysis grid cell holding the crosshair (CV groups);
* ``region``: west / east of easting 584 602 m (EPSG:32643), as in M5-lite;
* ``strip_n_dates`` / ``strip_len``: usable dates in the labelling strip, short (<= 16) or
  long (> 16), from the strip cache (same dates the labeller saw).

The JSON records SHA-256 hashes of the CSV and the label store, counts, the r3 result and the
code version, so any later change to the labels is visible.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from stubble.config import Config
from stubble.m5lite import REGION_SPLIT_E
from stubble.provenance import code_version

SHORT_STRIP_MAX = 16  # <= 16 usable dates = short strip (M4 breakdown fixed 2026-11-19)


def v1_paths(cfg: Config) -> tuple[Path, Path]:
    """(CSV, JSON) paths of labels v1."""
    return cfg.path("labels", "labels_v1.csv"), cfg.path("labels", "labels_v1.json")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def kappa_bootstrap(a: list[str], b: list[str], n: int = 2000, seed: int = 0
                    ) -> list[float] | None:
    """Percentile 95 % bootstrap interval of Cohen's kappa over item pairs."""
    from stubble.labelling.blind import cohen_kappa

    if len(a) < 5:
        return None
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    ks = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        k = cohen_kappa(a[i].tolist(), b[i].tolist())
        if k is not None:
            ks.append(k)
    return [round(float(np.percentile(ks, 2.5)), 3), round(float(np.percentile(ks, 97.5)), 3)]


def build_v1(cfg: Config) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Labels v1 table and metadata (pure apart from reading the stores and strip cache)."""
    from stubble.labelling.chips import strip
    from stubble.labelling.review import round_rows

    lab = gpd.read_file(cfg.path("labels", "m3_labels.geojson"))
    lab = lab[lab.display == "aids"].copy()
    g = lab.geometry.to_crs(cfg.aoi.crs)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lab.crosshair_lon, lab.crosshair_lat),
                           crs=4326).to_crs(cfg.aoi.crs)
    grid = gpd.read_file(cfg.path("processed", "aoi", "grid.geojson")).to_crs(cfg.aoi.crs)
    j = gpd.sjoin(pts, grid[["cell_id", "geometry"]], how="left", predicate="within")
    lab["cell_id"] = j.cell_id.to_numpy()
    lab["crosshair_e"], lab["crosshair_n"] = pts.geometry.x.round(1).to_numpy(), \
        pts.geometry.y.round(1).to_numpy()
    lab["region"] = np.where(lab.crosshair_e < REGION_SPLIT_E, "west", "east")
    lab["strip_n_dates"] = [len(strip(cfg, s, geom, True)[0])
                            for s, geom in zip(lab.sample_id, g, strict=True)]
    lab["strip_len"] = np.where(lab.strip_n_dates <= SHORT_STRIP_MAX, "short", "long")

    rnd = cfg.labelling.retest_rounds[-1] if cfg.labelling.retest_rounds else None
    if rnd:
        rt = round_rows(cfg, rnd)
        rt = rt[rt["pass"] == 1].set_index("sample_id")
        lab["retest_label_3"] = lab.sample_id.map(rt.label_3)
        lab["retest_burn_first_seen"] = lab.sample_id.map(rt.burn_first_seen)

    cols = ["sample_id", "field_id", "source", "stratum", "score_bin", "sample_week",
            "detection_score", "area_ha", "subset_inclusion_weight", "default_before",
            "default_after", "detected_window", "harvest_date", "label_3", "display",
            "burn_first_seen", "burn_last_clear_before", "repeat_label_3", "repeat_display",
            "repeat_burn_first_seen", "retest_label_3", "retest_burn_first_seen",
            "crosshair_lon", "crosshair_lat", "crosshair_e", "crosshair_n", "cell_id",
            "region", "strip_n_dates", "strip_len"]
    df = lab[[c for c in cols if c in lab.columns]].sort_values("sample_id")
    for c in ("default_before", "default_after", "harvest_date", "burn_first_seen",
              "burn_last_clear_before", "repeat_burn_first_seen", "retest_burn_first_seen"):
        if c in df:
            df[c] = pd.to_datetime(df[c]).dt.strftime("%Y-%m-%d")
    df = df.reset_index(drop=True)

    meta: dict[str, Any] = {
        "version": "v1", "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_version": code_version(), "n_items": len(df),
        "primary_label": "label_3: final first-showing label after review rounds r1/r2 "
                         "(made with the chart + dNBR row, chart-on)",
        "counts": {k: int(v) for k, v in df.label_3.value_counts().items()},
        "counts_by_source": {f"{s}|{k}": int(v) for (s, k), v in
                             df.groupby(["source", "label_3"]).size().items()},
        "cells": int(df.cell_id.nunique()),
        "region_x_strip": {f"{r}|{s}": int(v) for (r, s), v in
                           df.groupby(["region", "strip_len"]).size().items()},
        "label_store_sha256": _sha(cfg.path("labels", "labels.sqlite")),
    }
    if rnd:
        rep = json.loads(cfg.path("labels", f"m3_review_{rnd}_report.json").read_text("utf-8"))
        rv = rep["retest_vs_final"]
        m = df.dropna(subset=["retest_label_3"])
        bn = m[(m.label_3 != "unsure") & (m.retest_label_3 != "unsure")]
        meta["retest"] = {
            "round": rnd, "n": rv["n_pairs"], "agreement": rv["agreement"],
            "kappa": rv["kappa"],
            "kappa_ci95_bootstrap": kappa_bootstrap(m.label_3.tolist(),
                                                    m.retest_label_3.tolist()),
            "burnt_vs_not": {**rv["burnt_vs_not"], "kappa_ci95_bootstrap": kappa_bootstrap(
                (bn.label_3 == "burnt").astype(str).tolist(),
                (bn.retest_label_3 == "burnt").astype(str).tolist())},
            "confusion_final_to_retest": rv["confusion"],
            "view_seconds": rv.get("view_seconds")}
    return df, meta


def freeze_v1(cfg: Config, force: bool = False) -> tuple[Path, dict[str, Any], bool]:
    """Write labels v1 once. Returns (csv path, metadata, written now)."""
    csv, js = v1_paths(cfg)
    if csv.exists() and js.exists() and not force:
        return csv, json.loads(js.read_text("utf-8")), False
    df, meta = build_v1(cfg)
    df.to_csv(csv, index=False, lineterminator="\n")
    meta["csv_sha256"] = _sha(csv)
    js.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return csv, meta, True


def load_v1(cfg: Config, drop_unsure: bool = True) -> pd.DataFrame:
    """Labels v1 (hash-checked); ``drop_unsure`` removes the unsure items."""
    csv, js = v1_paths(cfg)
    meta = json.loads(js.read_text("utf-8"))
    if _sha(csv) != meta["csv_sha256"]:
        raise RuntimeError(f"{csv} changed after it was frozen (SHA-256 mismatch)")
    df = pd.read_csv(csv)
    if drop_unsure:
        df = df[df.label_3 != "unsure"].reset_index(drop=True)
    df["y"] = (df.label_3 == "burnt").astype(int)
    return df
