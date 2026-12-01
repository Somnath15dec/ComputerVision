"""M4 dataset: one 32 x 32 chip per labelled item (labels v1, unsure excluded).

Window (label-independent): each item's sampling window ``default_before`` /
``default_after`` from the M3 sample. For M2.1 candidates that is the detector's burn-date
window (last clear look before, first clear look after); for unflagged cropland cells it is the
sampled week. The labeller's burn date is never used, so the window carries no label
information (it does carry the rule's own window for flagged items; every model gets the same
chips).

Views: every cached S2 acquisition that is not scene-excluded (same exclusions as M2.1), cut
to the chip with the detector's per-pixel clear test (SCL valid, haze blue / cloud-buffer /
AOT tests, all bands present). A date is *usable* when at least ``MIN_BOX_CLEAR`` of the
central 10 x 10 px (100 m box, as in the labelling tool) is clear; with several files on one
date the clearest is kept. Raw L2A reflectance (x 10 000, BOA offset applied), no PIF offsets.

* pre composite: per-pixel median of the clear pixels of the last ``N_VIEWS`` usable dates in
  ``[default_before - MAX_GAP_DAYS, default_before]``;
* post composite: same for the first ``N_VIEWS`` usable dates in
  ``[default_after, default_after + MAX_GAP_DAYS]``.

Channels (13): pre B02 B03 B04 B08 B11 B12, post B02 B03 B04 B08 B11 B12 (reflectance x 10 000),
dNBR = NBR_pre - NBR_post. Pixels with no clear value in a composite are filled with that
band's chip median (``fill_frac`` records how much). Items with no usable pre or post date
are dropped and listed.

Hand-crafted features (mean of the clear 3 x 3 at the crosshair, which is chip pixel
(16, 16)): dNBR, dAlbedo (visible+NIR albedo, detector definition), dNBR2
(NBR2 = (B11-B12)/(B11+B12)) and NDVI drop, each as pre minus post.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window, from_bounds

from stubble.config import Config, load_config
from stubble.data.ancillary import aot_path
from stubble.data.composites import NODATA, scl_valid
from stubble.detect.radiometry import haze_components
from stubble.detect.timeseries import _s2_days
from stubble.labelling.chips import anchor_point, excluded_days
from stubble.provenance import code_version

CHIP = 32
CENTRE = 16                  # anchor pixel index (row and column)
BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
READ = [*BANDS, "B8A", "SCL"]
N_VIEWS = 3
MAX_GAP_DAYS = 20
MIN_BOX_CLEAR = 0.5
CHANNELS = [f"pre_{b}" for b in BANDS] + [f"post_{b}" for b in BANDS] + ["dNBR"]
FEATURES = ["dNBR", "dAlbedo", "dNBR2", "NDVI_drop"]


def dataset_path(cfg: Config) -> Path:
    """Path of the chip dataset (NPZ) built from labels v1."""
    return cfg.path("processed", "m4", "chips_v1.npz")


def chip_bounds(cfg: Config, geom) -> tuple[float, float, float, float]:
    """32 x 32 px bounds with the anchor pixel at (row 16, col 16)."""
    r = cfg.aoi.resolution_m
    a = anchor_point(cfg, geom)
    left, top = a.x - 0.5 * r - CENTRE * r, a.y + 0.5 * r + CENTRE * r
    return (left, top - CHIP * r, left + CHIP * r, top)


def _read(path: Path, bounds: tuple, halo: int, aot: Path | None) -> dict[str, np.ndarray]:
    with rasterio.open(path) as ds:
        ix = {d: i + 1 for i, d in enumerate(ds.descriptions)}
        w = from_bounds(*bounds, transform=ds.transform).round_offsets().round_lengths()
        big = Window(w.col_off - halo, w.row_off - halo, w.width + 2 * halo,
                     w.height + 2 * halo)
        arr = ds.read([ix[b] for b in READ], window=big, boundless=True, fill_value=NODATA)
    out = dict(zip(READ, arr, strict=True))
    if aot is not None and aot.exists():
        with rasterio.open(aot) as ds:
            w = from_bounds(*bounds, transform=ds.transform).round_offsets().round_lengths()
            out["AOT"] = ds.read(1, window=Window(w.col_off - halo, w.row_off - halo,
                                                  w.width + 2 * halo, w.height + 2 * halo),
                                 boundless=True, fill_value=NODATA)
    return out


def _clear(cfg: Config, a: dict[str, np.ndarray], halo: int) -> np.ndarray:
    hc = haze_components(a["B02"], a["SCL"], a.get("AOT"), cfg, halo)
    hz = hc["blue"] | hc["buffer"] | hc["aot"]
    core = (slice(halo, halo + CHIP), slice(halo, halo + CHIP))
    ok = scl_valid(a["SCL"][core], cfg.sentinel2.scl_invalid) & ~hz[core]
    for b in [*BANDS, "B8A"]:
        ok &= a[b][core] != NODATA
    return ok


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / (a + b)


def _views(cfg: Config, bounds: tuple, days: dict[date, list[Path]], halo: int
           ) -> list[tuple[date, np.ndarray, np.ndarray]]:
    """Usable (day, bands (6, 32, 32) float32, clear (32, 32) bool), date order."""
    box = slice(CENTRE - 5, CENTRE + 5)
    out = []
    for d, paths in days.items():
        best = None
        for p in paths:
            a = _read(p, bounds, halo, aot_path(cfg, p))
            ok = _clear(cfg, a, halo)
            frac = float(ok[box, box].mean())
            if frac >= MIN_BOX_CLEAR and (best is None or frac > best[0]):
                core = (slice(halo, halo + CHIP), slice(halo, halo + CHIP))
                best = (frac, np.stack([a[b][core] for b in BANDS]).astype(np.float32), ok)
        if best is not None:
            out.append((d, best[1], best[2]))
    return out


def _composite(vs: list[tuple[date, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, float]:
    x = np.stack([v[1] for v in vs])                      # (n, 6, h, w)
    m = np.stack([v[2] for v in vs])[:, None]             # (n, 1, h, w)
    x = np.where(m, x, np.nan)
    with np.errstate(all="ignore"):
        comp = np.nanmedian(x, axis=0)                    # (6, h, w)
    miss = ~np.isfinite(comp[0])
    for i in range(comp.shape[0]):
        if miss.all():
            break
        comp[i][miss] = np.nanmedian(comp[i])
    return comp, float(miss.mean())


def item_chip(cfg: Config, geom, before: date, after: date) -> dict[str, Any]:
    """Chip, features and provenance for one item (``{"error": ...}`` when unusable)."""
    halo = round(cfg.quality.haze_cloud_buffer_m / cfg.aoi.resolution_m)
    excl = excluded_days(cfg)
    lo, hi = before - timedelta(MAX_GAP_DAYS), after + timedelta(MAX_GAP_DAYS)
    days = {d: p for d, p in _s2_days(cfg).items() if lo <= d <= hi and d not in excl}
    bounds = chip_bounds(cfg, geom)
    vs = _views(cfg, bounds, days, halo)
    pre = [v for v in vs if v[0] <= before][-N_VIEWS:]
    post = [v for v in vs if v[0] >= after][:N_VIEWS]
    if not pre or not post:
        return {"error": f"no usable {'pre' if not pre else 'post'} date within "
                         f"{MAX_GAP_DAYS} d"}
    cpre, fpre = _composite(pre)
    cpost, fpost = _composite(post)
    if fpre == 1.0 or fpost == 1.0:
        return {"error": "composite has no clear pixel"}
    nbr_pre, nbr_post = _ratio(cpre[3], cpre[5]), _ratio(cpost[3], cpost[5])
    x = np.concatenate([cpre, cpost, (nbr_pre - nbr_post)[None]]).astype(np.float32)

    # hand-crafted features at the crosshair: 3 x 3 mean of pixels clear in both composites
    s = slice(CENTRE - 1, CENTRE + 2)

    def clear_any(vv):
        return np.stack([v[2] for v in vv]).any(axis=0)

    ok = (clear_any(pre) & clear_any(post))[s, s]
    if not ok.any():
        ok = np.ones_like(ok)

    def at(arr):
        return float(arr[s, s][ok].mean())

    scale = cfg.sentinel2.reflectance_scale
    alb = [(c[0] + c[1] + c[2] + c[3]) / 4 / scale for c in (cpre, cpost)]
    feats = {"dNBR": at(nbr_pre - nbr_post), "dAlbedo": at(alb[0] - alb[1]),
             "dNBR2": at(_ratio(cpre[4], cpre[5]) - _ratio(cpost[4], cpost[5])),
             "NDVI_drop": at(_ratio(cpre[3], cpre[2]) - _ratio(cpost[3], cpost[2]))}
    return {"x": x, "features": feats,
            "pre_days": [v[0].isoformat() for v in pre],
            "post_days": [v[0].isoformat() for v in post],
            "fill_frac_pre": round(fpre, 3), "fill_frac_post": round(fpost, 3)}


def _work(args: tuple[str | None, str, Any, str, str]) -> tuple[str, dict[str, Any]]:
    cfg_path, sid, geom, b, a = args
    cfg = load_config(cfg_path) if cfg_path else load_config()
    return sid, item_chip(cfg, geom, date.fromisoformat(b), date.fromisoformat(a))


def build_dataset(cfg: Config, labels: pd.DataFrame, workers: int = 4,
                  cfg_path: str | None = None) -> tuple[Path, dict[str, Any]]:
    """Build ``chips_v1.npz`` (+ provenance JSON) for the labels v1 items in ``labels``."""
    smp = gpd.read_file(cfg.path("labels", "m3_sample.geojson")).to_crs(cfg.aoi.crs)
    geom = smp.set_index("sample_id").geometry
    jobs = [(cfg_path, r.sample_id, geom[r.sample_id], r.default_before, r.default_after)
            for r in labels.itertuples()]
    with ProcessPoolExecutor(workers) as ex:
        res = dict(ex.map(_work, jobs))
    ok = [s for s in labels.sample_id if "error" not in res[s]]
    dropped = {s: res[s]["error"] for s in labels.sample_id if "error" in res[s]}
    chips = np.stack([res[s]["x"] for s in ok])
    feats = np.array([[res[s]["features"][k] for k in FEATURES] for s in ok], dtype=np.float32)
    p = dataset_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, X=chips, F=feats, sample_id=np.array(ok), channels=np.array(CHANNELS),
                        features=np.array(FEATURES))
    prov = {"created_by": "stubble m4-dataset", "code_version": code_version(),
            "labels": "labels_v1", "n_items": len(ok), "dropped": dropped,
            "chip_px": CHIP, "anchor_px": [CENTRE, CENTRE], "channels": CHANNELS,
            "features": FEATURES, "n_views": N_VIEWS, "max_gap_days": MAX_GAP_DAYS,
            "min_box_clear": MIN_BOX_CLEAR,
            "items": {s: {k: res[s][k] for k in ("pre_days", "post_days", "fill_frac_pre",
                                                 "fill_frac_post")} for s in ok}}
    p.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
    return p, prov


def load_dataset(cfg: Config) -> dict[str, np.ndarray]:
    """The chip dataset as a dict of arrays."""
    with np.load(dataset_path(cfg)) as z:
        return {k: z[k] for k in z.files}


def chip_rgb(x: np.ndarray, which: str = "post") -> np.ndarray:
    """(32, 32, 3) display RGB of a chip (B04, B03, B02), fixed 0-2000 stretch."""
    o = 0 if which == "pre" else 6
    rgb = np.stack([x[o + 2], x[o + 1], x[o]], axis=-1) / 2000.0
    return np.clip(rgb, 0, 1)

