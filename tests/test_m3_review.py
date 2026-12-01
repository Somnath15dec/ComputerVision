"""Review round: frozen selection of fast labels + control, appended review rows, report."""

import json
from collections import Counter

import pandas as pd
import pytest

from stubble.config import load_config
from stubble.labelling import review, store


def _labels(gaps):
    """Current-label frame with saves separated by ``gaps`` seconds."""
    t = pd.Timestamp("2026-11-19T10:00:00Z")
    rows = []
    for i, g in enumerate([0, *gaps]):
        t = t + pd.Timedelta(seconds=g)
        rows.append({"id": i + 1, "sample_id": f"M3-{i + 1:04d}", "pass": 1,
                     "label": "not_burnt", "display": "aids", "created_utc": t.isoformat()})
    return pd.DataFrame(rows)


def test_select_fast_plus_control_seeded():
    cfg = load_config()
    gaps = [1, 2, 3, 10, 1, 5, 2.5, 0, 7, 9] * 5  # 51 saves
    m = review.select_fast_control(cfg, _labels(gaps))
    n_fast = sum(g <= cfg.labelling.review_fast_gap_s for g in gaps)
    assert m["n_fast"] == n_fast
    assert m["n_control"] == min(cfg.labelling.review_n_control, 51 - n_fast)
    grp = Counter(e["group"] for e in m["entries"])
    assert grp == {"fast": n_fast, "control": m["n_control"]}
    assert len({(e["sample_id"], e["pass"]) for e in m["entries"]}) == len(m["entries"])
    assert m["entries"] == review.select_fast_control(cfg, _labels(gaps))["entries"]  # seeded
    assert [e["group"] for e in m["entries"]] != sorted(e["group"] for e in m["entries"])
    lab = _labels(gaps).set_index("sample_id")
    for e in m["entries"]:  # fast really fast, control really slower (or the first save)
        g = None if e["sample_id"] == "M3-0001" else gaps[int(e["sample_id"][3:]) - 2]
        assert (e["group"] == "fast") == (g is not None and g <= 2)
        assert e["label_before"] == lab.label[e["sample_id"]]


def test_review_rows_appended_and_report(tmp_path, monkeypatch):
    cfg = load_config()
    monkeypatch.setattr(store, "db_path", lambda c: tmp_path / "l.sqlite")
    monkeypatch.setattr(review, "manifest_path", lambda c: tmp_path / "rev.json")
    monkeypatch.setattr(store, "agreement_path", lambda c: tmp_path / "agr.json")
    ids = ["M3-0001", "M3-0002", "M3-0003"]
    for s in ids:
        store.save_label(cfg, s, "F", "not_burnt", display="aids", view_seconds=1.234)
    m = {"round": "r1", "entries": [
        {"position": 0, "sample_id": "M3-0001", "pass": 1, "group": "fast",
         "label_before": "not_burnt", "gap_s": 1.0},
        {"position": 1, "sample_id": "M3-0002", "pass": 1, "group": "control",
         "label_before": "not_burnt", "gap_s": 9.0},
        {"position": 2, "sample_id": "M3-0003", "pass": 1, "group": "fast",
         "label_before": "not_burnt", "gap_s": 0.0}]}
    (tmp_path / "rev.json").write_text(json.dumps(m), encoding="utf-8")
    assert [it.group for it in review.review_queue(cfg)] == ["fast", "control", "fast"]
    store.save_label(cfg, "M3-0001", "F", "burnt", display="aids", review_round="r1")
    store.save_label(cfg, "M3-0002", "F", "not_burnt", display="aids", review_round="r1")
    cur = store.latest_labels(cfg, 1)
    assert cur.set_index("sample_id").label["M3-0001"] == "burnt"   # review row wins
    assert cur.set_index("sample_id").view_seconds["M3-0003"] == 1.23
    import sqlite3
    n = sqlite3.connect(tmp_path / "l.sqlite").execute("select count(*) from labels").fetchone()
    assert n == (5,)                                                 # originals kept
    if not cfg.path("labels", "m3_sample.geojson").exists():
        return
    r = review.review_report(cfg)
    assert r["groups"]["fast"] | {"transitions": None} == {
        "n": 2, "reviewed": 1, "changed": 1, "changed_share": 1.0,
        "changed_ci95": r["groups"]["fast"]["changed_ci95"], "transitions": None,
        "burnt_with_date": 0}
    assert r["groups"]["fast"]["transitions"] == {"not_burnt->burnt": 1}
    assert r["groups"]["control"]["changed"] == 0
    assert r["final_counts_first_pass"] == {"not_burnt": 2, "burnt": 1}


def test_wilson_ci():
    lo, hi = review._ci(5, 10)
    assert lo < 0.5 < hi and lo >= 0 and hi <= 1
    assert review._ci(0, 0) is None


def test_select_remaining_carryover_and_dates():
    cfg = load_config()
    cur = pd.DataFrame([
        # sample, pass, label, display, review_round, burn date
        ("M3-0001", 1, "burnt", "aids", "r1", None),          # r1 burnt, no date -> dates
        ("M3-0002", 1, "burnt", "aids", "r1", "2025-11-01"),  # r1 burnt with date -> skip
        ("M3-0003", 1, "not_burnt", "aids", "r1", None),      # r1 reviewed -> skip
        ("M3-0004", 1, "burnt", "aids", None, None),          # in r1, never reviewed -> carry
        ("M3-0005", 1, "not_burnt", "aids", None, None),      # not in r1 -> remaining
        ("M3-0006", 2, "burnt", "imagery", None, None),       # not in r1 -> remaining
        ("M3-0007", 1, "burnt", None, None, None),            # old tool -> ignored
    ], columns=["sample_id", "pass", "label", "display", "review_round", "burn_first_seen"])
    cur["label_3"] = cur.label
    rows = cur.copy()
    prior = [{"round": "r1", "entries": [{"sample_id": f"M3-000{i}", "pass": 1}
                                         for i in (1, 2, 3, 4)]}]
    m = review.select_remaining(cfg, cur, rows, prior)
    grp = {(e["sample_id"], e["pass"]): e["group"] for e in m["entries"]}
    assert grp == {("M3-0001", 1): "dates", ("M3-0004", 1): "carryover",
                   ("M3-0005", 1): "remaining", ("M3-0006", 2): "remaining"}
    assert m["entries"][-1]["group"] == "dates"                       # dates pass last
    assert [e["position"] for e in m["entries"]] == list(range(4))
    assert m["entries"] == review.select_remaining(cfg, cur, rows, prior)["entries"]


def test_round_rows_stable_after_later_round(tmp_path, monkeypatch):
    cfg = load_config()
    monkeypatch.setattr(store, "db_path", lambda c: tmp_path / "l.sqlite")
    store.save_label(cfg, "M3-0001", "F", "not_burnt", display="aids")
    store.save_label(cfg, "M3-0001", "F", "burnt", display="aids", review_round="r1")
    store.save_label(cfg, "M3-0001", "F", "burnt", display="aids", review_round="r2",
                     burn_first_seen="2025-11-02")
    r1 = review.round_rows(cfg, "r1")
    assert pd.isna(r1.loc[[("M3-0001", 1)]].iloc[0].burn_first_seen)
    assert store.latest_labels(cfg, 1).review_round.iloc[0] == "r2"


def test_retest_rows_never_replace_current(tmp_path, monkeypatch):
    cfg = load_config()
    cfg.labelling.review_round, cfg.labelling.review_rule = "r3", "retest"
    cfg.labelling.retest_rounds, cfg.labelling.retest_n = ["r3"], 3
    monkeypatch.setattr(store, "db_path", lambda c: tmp_path / "l.sqlite")
    ids = [f"M3-{i:04d}" for i in range(1, 9)]
    for s in ids:
        store.save_label(cfg, s, "F", "not_burnt", display="aids")
    store.save_label(cfg, "M3-0009", "F", "burnt", display="imagery", pass_no=2,
                     burn_first_seen="2025-11-01")
    m = review.select_review(cfg)
    assert m["n_retest"] == 3 and {e["group"] for e in m["entries"]} == {"retest"}
    assert all(e["pass"] == 1 for e in m["entries"])
    assert m["entries"] == review.select_review(cfg)["entries"]  # seeded
    sid = m["entries"][0]["sample_id"]
    store.save_label(cfg, sid, "F", "unsure", display="aids", review_round="r3")
    cur = store.latest_labels(cfg, 1).set_index("sample_id")
    assert cur.label[sid] == "not_burnt"  # the re-test did not replace the final label
    rev = review.round_rows(cfg, "r3")
    a = review.retest_agreement(cfg, m, rev)
    assert a["n_pairs"] == 1 and a["agreement"] == 0.0


def test_second_labeller_own_store_and_agreement(tmp_path, monkeypatch):
    from stubble.labelling import agreement

    cfg = load_config()
    cfg.labelling.review_round, cfg.labelling.review_rule = "r3", "retest"
    cfg.labelling.retest_rounds, cfg.labelling.retest_n = ["r3"], 6
    monkeypatch.setattr(type(cfg), "path", lambda self, key, *parts: tmp_path.joinpath(*parts))
    ids = [f"M3-{i:04d}" for i in range(1, 7)]
    for k, s in enumerate(ids):
        store.save_label(cfg, s, "F", "burnt" if k % 2 else "not_burnt", display="aids")
    m = review.select_review(cfg)
    review.manifest_path(cfg).write_text(json.dumps(m), encoding="utf-8")
    for e in m["entries"]:
        store.save_label(cfg, e["sample_id"], "F", "burnt", display="aids", review_round="r3")
        store.save_label(cfg, e["sample_id"], "F", "burnt", display="aids", review_round="r3",
                         labeller="labeller2")
    assert (tmp_path / "labels_labeller2.sqlite").exists()
    # the second labeller never touches the primary store or the current labels
    assert store.latest_labels(cfg, 1).label.tolist().count("burnt") == 3
    assert store.all_labels(cfg).labeller.isna().all()
    assert (store.all_labels(cfg, "labeller2").labeller == "labeller2").all()
    r = agreement.labeller_agreement(cfg, "labeller2")
    assert r["labelled"] == {"labeller1_final": 6, "labeller1_r3": 6, "labeller2": 6}
    assert r["pairs"]["labeller1_r3 vs labeller2"]["agreement"] == 1.0
    assert r["pairs"]["labeller1_final vs labeller2"]["agreement"] == 0.5
    with pytest.raises(ValueError):
        store.check_labeller("Jane Doe")
