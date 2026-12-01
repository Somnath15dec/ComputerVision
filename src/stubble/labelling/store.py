"""Label storage: append-only SQLite (latest row per queue entry wins) + GeoJSON export.

A queue entry is ``(sample_id, pass)``; pass 2 is the hidden repeat (see
:mod:`stubble.labelling.blind`). Every change in the app writes a new row immediately
(autosave), so the history is kept and nothing is lost when the app is closed.

No personal data is stored: no labeller names, only the label, the optional burn date, an
optional free-text note, the queue position and a UTC timestamp.

Classes: ``labelling.classes`` (burnt / not_burnt / unsure). Earlier 5-class labels
(``labelling.legacy_classes``: tilled_not_burnt, harvested_not_burnt, wet) are still accepted
and stored as written; reads keep the raw ``label`` and add ``label_3`` (folded).

Burn date: ``burn_first_seen`` is the first strip date on which the labeller sees the burn;
``burn_last_clear_before`` is the strip date just before it, so the burn happened in
``(burn_last_clear_before, burn_first_seen]``. Only kept for ``burnt`` labels.

Display: ``display`` records what the labeller saw: ``aids`` (chart + ΔNBR row, every first
showing) or ``imagery`` (true colour + SWIR only, the hidden repeats). NULL = a label from the
earlier tool, made without the chart; the app asks for those to be re-labelled.

Labellers: the primary labeller (``PRIMARY_LABELLER``) uses ``labels.sqlite``. Any other
labeller id (pseudonymous, e.g. ``labeller2``; no names) gets its own store
``labels_<id>.sqlite`` and its rows carry ``labeller``, so a second labeller can never change
the primary labels or labels v1.

``review_round`` is set on rows saved in a review round (:mod:`stubble.labelling.review`);
rows of a re-test round (``labelling.retest_rounds``) are kept but never become current;
``view_seconds`` is the time from the item appearing on screen to the save.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from stubble.config import Config

SCHEMA = """
CREATE TABLE IF NOT EXISTS labels (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id TEXT NOT NULL,
    field_id TEXT NOT NULL,
    label TEXT NOT NULL,
    note TEXT,
    before_date TEXT,
    after_date TEXT,
    created_utc TEXT NOT NULL,
    code_version TEXT,
    pass INTEGER NOT NULL DEFAULT 1,
    queue_position INTEGER,
    burn_first_seen TEXT,
    burn_last_clear_before TEXT,
    display TEXT,
    review_round TEXT,
    view_seconds REAL,
    labeller TEXT
);
CREATE INDEX IF NOT EXISTS ix_labels_sample ON labels(sample_id);
"""
DISPLAYS = ("aids", "imagery")
_ADDED = {"pass": "INTEGER NOT NULL DEFAULT 1", "queue_position": "INTEGER",
          "burn_first_seen": "TEXT", "burn_last_clear_before": "TEXT",
          "display": "TEXT", "review_round": "TEXT", "view_seconds": "REAL",
          "labeller": "TEXT"}
PRIMARY_LABELLER = "labeller1"
_ID_OK = set("abcdefghijklmnopqrstuvwxyz0123456789_")


def check_labeller(labeller: str | None) -> str | None:
    """None for the primary labeller, else the validated pseudonymous id."""
    if labeller in (None, "", PRIMARY_LABELLER):
        return None
    if not set(labeller) <= _ID_OK or len(labeller) > 32:
        raise ValueError("labeller id: lowercase letters, digits, underscore (no names)")
    return labeller


def db_path(cfg: Config, labeller: str | None = None) -> Path:
    """Path of the append-only SQLite label store (one per non-primary labeller)."""
    lab = check_labeller(labeller)
    return cfg.path("labels", "labels.sqlite" if lab is None else f"labels_{lab}.sqlite")


def connect(cfg: Config, labeller: str | None = None) -> sqlite3.Connection:
    """Open a labeller's store, creating the schema and adding newer columns if needed."""
    lab = check_labeller(labeller)
    p = db_path(cfg) if lab is None else db_path(cfg, lab)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p)
    con.executescript(SCHEMA)
    have = {r[1] for r in con.execute("PRAGMA table_info(labels)")}
    for col, decl in _ADDED.items():  # older stores
        if col not in have:
            con.execute(f"ALTER TABLE labels ADD COLUMN {col} {decl}")
    return con


def save_label(cfg: Config, sample_id: str, field_id: str, label: str, note: str = "",
               before: str | None = None, after: str | None = None,
               code_version: str | None = None, *, pass_no: int = 1,
               queue_position: int | None = None, burn_first_seen: str | None = None,
               burn_last_clear_before: str | None = None, display: str | None = None,
               review_round: str | None = None, view_seconds: float | None = None,
               labeller: str | None = None) -> None:
    """Append a label row (re-labelling keeps history; the latest row per pass counts)."""
    allowed = [*cfg.labelling.classes, *cfg.labelling.legacy_classes]
    if label not in allowed:
        raise ValueError(f"unknown label {label!r}; allowed: {allowed}")
    if pass_no not in (1, 2):
        raise ValueError("pass_no must be 1 or 2")
    if display not in (None, *DISPLAYS):
        raise ValueError(f"display must be one of {DISPLAYS}")
    if label != "burnt":
        burn_first_seen = burn_last_clear_before = None
    lab = check_labeller(labeller)
    con = connect(cfg, lab)
    try:
        with con:
            con.execute(
                "INSERT INTO labels (sample_id, field_id, label, note, before_date, after_date, "
                "created_utc, code_version, pass, queue_position, burn_first_seen, "
                "burn_last_clear_before, display, review_round, view_seconds, labeller) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (sample_id, field_id, label, note or None, before, after,
                 datetime.now(UTC).isoformat(timespec="seconds"), code_version, pass_no,
                 queue_position, burn_first_seen, burn_last_clear_before, display,
                 review_round, None if view_seconds is None else round(view_seconds, 2),
                 lab))
    finally:
        con.close()


def latest_labels(cfg: Config, pass_no: int | None = 1, labeller: str | None = None
                  ) -> pd.DataFrame:
    """One row per labelled queue entry (its most recent label); ``pass_no=None`` = both.

    Rows of re-test rounds (``labelling.retest_rounds``) are ignored: a re-test measures
    stability and never replaces the current label.
    """
    rt = list(cfg.labelling.retest_rounds)
    where = (f"WHERE review_round IS NULL OR review_round NOT IN ({','.join('?' * len(rt))}) "
             if rt else "")
    con = connect(cfg, labeller)
    try:
        df = pd.read_sql_query(
            "SELECT l.* FROM labels l JOIN (SELECT sample_id, pass, MAX(id) AS id FROM labels "
            f"{where}GROUP BY sample_id, pass) m ON l.id = m.id ORDER BY l.sample_id, l.pass",
            con, params=rt)
    finally:
        con.close()
    df["label_3"] = df.label.replace(cfg.labelling.legacy_classes)
    return df if pass_no is None else df[df["pass"] == pass_no].reset_index(drop=True)


def all_labels(cfg: Config, labeller: str | None = None) -> pd.DataFrame:
    """Every stored row of a labeller (the full history), oldest first, with ``label_3``."""
    con = connect(cfg, labeller)
    try:
        df = pd.read_sql_query("SELECT * FROM labels ORDER BY id", con)
    finally:
        con.close()
    df["label_3"] = df.label.replace(cfg.labelling.legacy_classes)
    return df


def label_queue(cfg: Config, sample_ids: list[str]) -> list:
    """The blind labelling queue for the current config (see :mod:`.blind`)."""
    from stubble.labelling.blind import build_queue

    lc = cfg.labelling
    return build_queue(sorted(sample_ids), lc.queue_seed, lc.n_repeats, lc.repeat_min_gap,
                       lc.n_label)


def labels_path(cfg: Config) -> Path:
    """Path of the exported label GeoJSON."""
    return cfg.path("labels", "m3_labels.geojson")


def agreement_path(cfg: Config) -> Path:
    """Path of the exported repeat-agreement JSON."""
    return cfg.path("labels", "m3_repeat_agreement.json")


def repeat_agreement(cfg: Config) -> dict[str, Any]:
    """Repeat agreement (pass 1 vs hidden repeat) and the chart-on vs chart-off comparison.

    ``chart_effect`` uses only pairs whose first label was made with the aids and whose repeat
    was made with imagery only (labels from the earlier tool are left out).
    """
    from stubble.labelling.blind import agreement, chart_effect

    lc = cfg.labelling
    f, r = latest_labels(cfg, 1), latest_labels(cfg, 2)
    res = agreement(f, r, lc.legacy_classes)
    m = f[["sample_id", "label_3", "display"]].merge(
        r[["sample_id", "label_3", "display"]], on="sample_id", suffixes=("_1", "_2"))
    m = m[(m.display_1 == "aids") & (m.display_2 == "imagery")].rename(
        columns={"label_3_1": "label_1", "label_3_2": "label_2"})
    smp_p = cfg.path("labels", "m3_sample.geojson")
    if smp_p.exists() and not m.empty:
        src = gpd.read_file(smp_p, columns=["sample_id", "source"], ignore_geometry=True)
        m = m.merge(src, on="sample_id", how="left")
        m["flagged"] = m.source == "flagged"
    else:
        m["flagged"] = pd.Series(dtype=bool)
    res["chart_effect"] = chart_effect(m)
    res["chart_effect"]["display"] = {"first": "chart + ΔNBR + imagery",
                                      "repeat": "imagery only" if not lc.repeat_show_aids
                                      else "chart + ΔNBR + imagery"}
    return {"queue_seed": lc.queue_seed, "n_label": lc.n_label,
            "n_repeats_in_queue": lc.n_repeats, "classes": lc.classes,
            "repeat_min_gap": lc.repeat_min_gap, **res}


def export_geojson(cfg: Config) -> tuple[Path, dict[str, Any]]:
    """Write ``data/labels/m3_labels.geojson`` and ``m3_repeat_agreement.json``.

    One feature per labelled sample item: the original sample geometry (polygon or 100 m
    cell) and design fields (stratum, inclusion weight, ...) + the first-pass label; items that
    were repeated also carry the repeat label (``repeat_label``, ``repeat_burn_first_seen``).
    ``label`` is as stored; ``label_3`` folds legacy labels into the 3 classes.

    Weights: only the first ``n_label`` items of the seeded shuffled order are queued, a simple
    random subsample of the stratified sample. ``labelling_subset`` marks them and
    ``subset_inclusion_weight`` = stratum population / items of that stratum in the subset
    (``inclusion_weight`` is the full-sample weight). Use the subset weight for estimates.
    The label describes the field under the crosshair (``crosshair_lon`` / ``crosshair_lat``,
    the centre of the pixel holding the geometry's representative point;
    ``crosshair_in_geometry`` says whether that pixel centre lies in the geometry).
    Returns (path, agreement).
    """
    smp = gpd.read_file(cfg.path("labels", "m3_sample.geojson"))
    cols = ["sample_id", "label", "label_3", "display", "burn_first_seen",
            "burn_last_clear_before", "note",
            "queue_position", "created_utc", "code_version"]
    first = latest_labels(cfg, 1)[cols].rename(columns={"code_version": "label_code_version"})
    rep = latest_labels(cfg, 2)[["sample_id", "label", "label_3", "display", "burn_first_seen",
                                 "queue_position"]]
    rep = rep.rename(columns={"label": "repeat_label", "label_3": "repeat_label_3",
                              "display": "repeat_display",
                              "burn_first_seen": "repeat_burn_first_seen",
                              "queue_position": "repeat_queue_position"})
    subset = {it.sample_id for it in label_queue(cfg, smp.sample_id.tolist())}
    smp["labelling_subset"] = smp.sample_id.isin(subset)
    n_sub = smp[smp.labelling_subset].groupby("stratum").size()
    smp["subset_inclusion_weight"] = [
        round(pop / n_sub[s], 3) if ins and s in n_sub else None
        for pop, s, ins in zip(smp.stratum_population, smp.stratum, smp.labelling_subset,
                               strict=True)]
    out = smp.merge(first, on="sample_id", how="inner").merge(rep, on="sample_id", how="left")
    if not out.empty:  # what the labeller saw: the crosshair (anchor pixel centre)
        from stubble.labelling.chips import anchor_point

        g = out.geometry.to_crs(cfg.aoi.crs)
        anc = gpd.GeoSeries([anchor_point(cfg, x) for x in g], crs=cfg.aoi.crs)
        ll = anc.to_crs(4326)
        out["crosshair_lon"], out["crosshair_lat"] = ll.x.round(7), ll.y.round(7)
        out["crosshair_in_geometry"] = [bool(x.covers(a)) for x, a in zip(g, anc, strict=True)]
    p = labels_path(cfg)
    if out.empty:
        p.write_text(json.dumps({"type": "FeatureCollection", "features": []}),
                     encoding="utf-8")
    else:
        out.sort_values("sample_id").to_file(p, driver="GeoJSON")
    agr = repeat_agreement(cfg)
    agreement_path(cfg).write_text(json.dumps(agr, indent=1, default=str), encoding="utf-8")
    return p, agr
