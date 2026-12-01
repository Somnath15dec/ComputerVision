"""M3 labelling tool (Streamlit), blind. Run with ``stubble label``.

* Blind: no sample id, detection score, stratum / score bin or flagged / unflagged source is
  shown. Items come in a seeded shuffled order (``labelling.queue_seed``); the first
  ``n_label`` of it are queued with ``n_repeats`` hidden repeats (:mod:`stubble.labelling.blind`).
* Evidence: a time strip of every usable clear date. Per row: a chart of NBR, albedo and NDVI
  at the crosshair, then true colour, SWIR false colour and ΔNBR to the previous date (tiles
  x4, one stretch per item). Every item has the same 310 m window centred on the pixel holding
  its representative point, with a crosshair and a neutral 100 m box; no geometry outline, so
  flagged polygons and unflagged cells look alike. The label = the field under the crosshair
  (:mod:`stubble.labelling.chips`).
* Keys: 1 burnt, 2 not_burnt, 3 unsure (saves and moves on); left / right arrows = previous /
  next item. The burn date (first date the field turns dark) is picked before pressing 1; with
  ``labelling.require_burn_date`` the burnt key stays disabled until a date is picked.
* Hidden repeats are shown with imagery only (no chart, no ΔNBR row), so their agreement with
  the first showing measures how much the aids move labels (``labelling.repeat_show_aids``).
  Labels from the earlier tool (no ``display``) count as unlabelled until labelled again.
* Speed bump: the label keys are disabled for ``min_view_seconds`` after an item appears
  (countdown shown); a save arriving earlier is refused on the server side too. Each row
  records ``view_seconds``.
* Review mode (``stubble label --review``): the frozen review queue
  (:mod:`stubble.labelling.review`), same display per entry, nothing marking the group or the
  earlier label. Review labels are appended (``review_round``); originals stay as history.
  Re-test rounds (``retest_rounds``, r3) are stored but never replace the current label.
  Entries of the ``dates`` group (burnt in an earlier round, no burn date) come after the blind
  ones and say so, so the date can be added.
* Autosave: every label, burn-date or note change is written to SQLite at once.
"""

from __future__ import annotations

import contextlib
import math
import sys
import threading
import time
from datetime import date

import geopandas as gpd
import streamlit as st

from stubble.config import load_config
from stubble.labelling.chips import strip
from stubble.labelling.review import review_queue, round_rows
from stubble.labelling.store import (
    check_labeller,
    export_geojson,
    label_queue,
    latest_labels,
    save_label,
)
from stubble.provenance import code_version

st.set_page_config(page_title="Stubble labelling (M3)", layout="wide")
cfg = load_config()
lc = cfg.labelling
classes = lc.classes
REVIEW = "--review" in sys.argv
ROUND = lc.review_round if REVIEW else None
# second labeller: own store (labels_<id>.sqlite), review queue only, nothing of labeller 1 shown
LABELLER = (sys.argv[sys.argv.index("--labeller") + 1]
            if "--labeller" in sys.argv else None)
LABELLER = check_labeller(LABELLER)
if LABELLER is not None and not REVIEW:
    st.error("A second labeller only labels the frozen review queue (use --review).")
    st.stop()


@st.cache_resource
def load_sample() -> gpd.GeoDataFrame:
    """The M3 sample polygons in the grid CRS, indexed by sample_id."""
    g = gpd.read_file(cfg.path("labels", "m3_sample.geojson")).to_crs(cfg.aoi.crs)
    return g[["sample_id", "field_id", "geometry"]].set_index("sample_id")


@st.cache_resource
def queue(review: bool) -> list:
    """The current labelling queue, or the review queue when ``review`` is set."""
    if review:
        return review_queue(cfg)
    return label_queue(cfg, list(load_sample().index))


@st.cache_resource
def _prefetch_state() -> dict:
    return {"lock": threading.Lock(), "busy": set()}


def shows_aids(pass_no: int) -> bool:
    """First showings get the chart + ΔNBR row; hidden repeats imagery only (by default)."""
    return pass_no == 1 or lc.repeat_show_aids


def get_strip(sample_id: str, aids: bool = True) -> tuple[list[date], bytes]:
    """Rendered image strip (dates, PNG bytes) for a sample item, with or without aids."""
    return strip(cfg, sample_id, load_sample().geometry[sample_id], aids)


def prefetch(entries: list[tuple[str, bool]]) -> None:
    """Render upcoming strips ``(sample_id, aids)`` into the disk cache on a background thread."""
    stt = _prefetch_state()
    with stt["lock"]:
        todo = [e for e in entries if e not in stt["busy"]]
        stt["busy"].update(todo)
    if not todo:
        return

    def run() -> None:
        try:
            for sid, aids in todo:
                with contextlib.suppress(Exception):  # best effort; the page retries
                    get_strip(sid, aids)
        finally:
            with stt["lock"]:
                stt["busy"].difference_update(todo)

    threading.Thread(target=run, daemon=True).start()


smp, q = load_sample(), queue(REVIEW)
if not q:
    st.error("The review queue is empty: run `stubble review-select` first.")
    st.stop()
# in review mode only this round's rows count, so the earlier label is never shown
_cur = round_rows(cfg, ROUND, LABELLER) if REVIEW else latest_labels(cfg, None)
saved = {(r.sample_id, int(r["pass"])): r for _, r in _cur.iterrows()}
n_q = len(q)
orig_pos = {(it.sample_id, it.pass_no): it.position
            for it in label_queue(cfg, list(smp.index))}


def is_done(sample_id: str, pass_no: int) -> bool:
    """Labelled in this tool (labels from the earlier tool, display NULL, need re-labelling)."""
    r = saved.get((sample_id, pass_no))
    return r is not None and isinstance(r.display, str)


def first_unlabelled() -> int:
    """Queue position of the first item without a saved label."""
    for it in q:
        if not is_done(it.sample_id, it.pass_no):
            return it.position
    return n_q - 1


if "pos" not in st.session_state:
    st.session_state.pos = first_unlabelled()


def go(delta: int) -> None:
    """Move the queue position by ``delta`` (clamped)."""
    st.session_state.pos = min(max(st.session_state.pos + delta, 0), n_q - 1)


def go_to(pos: int) -> None:
    """Jump to queue position ``pos`` (clamped)."""
    st.session_state.pos = min(max(pos, 0), n_q - 1)


def _elapsed() -> float:
    return time.time() - st.session_state.get("shown_at", 0.0)


def _save(pos: int, label: str, days: list[date], advance: bool, gate: bool = True) -> None:
    if gate and (pos != st.session_state.get("shown_pos")
                 or _elapsed() < lc.min_view_seconds):
        st.toast(f"Look at the item for {lc.min_view_seconds:g} s before labelling.")
        return
    it = q[pos]
    bd = st.session_state.get(f"bd_{pos}")
    if label == "burnt" and lc.require_burn_date and bd is None:
        st.toast("Burnt needs a burn date: click the first date the field turns dark.")
        return
    first = prev = None
    if label == "burnt" and bd is not None:
        k = days.index(bd)
        first, prev = bd.isoformat(), (days[k - 1].isoformat() if k > 0 else None)
    save_label(cfg, it.sample_id, smp.field_id[it.sample_id], label,
               st.session_state.get(f"note_{pos}", ""), code_version=code_version(),
               pass_no=it.pass_no, queue_position=orig_pos.get((it.sample_id, it.pass_no), pos),
               burn_first_seen=first, burn_last_clear_before=prev,
               display="aids" if shows_aids(it.pass_no) else "imagery", review_round=ROUND,
               view_seconds=_elapsed() if gate else None, labeller=LABELLER)
    st.toast(f"item {pos + 1}: saved {label}")
    if advance:
        go(1)


def _resave(pos: int, days: list[date]) -> None:
    """Autosave a burn-date / note change on an item that already has a label."""
    cur = saved.get((q[pos].sample_id, q[pos].pass_no))
    if cur is not None:
        _save(pos, cur.label, days, advance=False, gate=False)


# ---------------------------------------------------------------------------- sidebar
n_done = sum(is_done(it.sample_id, it.pass_no) for it in q)
st.sidebar.markdown((f"**Labeller: {LABELLER}**  \n" if LABELLER else "")
                    + (f"**Review round {ROUND}**  \n" if REVIEW else "")
                    + f"**{n_done} / {n_q} labelled**")
st.sidebar.progress(n_done / max(n_q, 1))
st.sidebar.button("Next unlabelled", on_click=lambda: go_to(first_unlabelled()),
                  shortcut="n")
st.sidebar.number_input("Go to item", 1, n_q, value=st.session_state.pos + 1,
                        key=f"goto_{st.session_state.pos}",
                        on_change=lambda: go_to(
                            st.session_state[f"goto_{st.session_state.pos}"] - 1))
st.sidebar.markdown(
    "**Keys**  \n" + "  \n".join(f"`{i + 1}` {c}" for i, c in enumerate(classes))
    + "  \n`←` / `→` previous / next  \n`N` next unlabelled")
if LABELLER is None and st.sidebar.button("Export labels"):
    p, agr = export_geojson(cfg)
    st.sidebar.success(f"wrote {p.name} ({agr['n_pairs']} repeat pairs so far)")

# ---------------------------------------------------------------------------- item
pos = st.session_state.pos
it = q[pos]
cur = saved.get((it.sample_id, it.pass_no))
if cur is not None and not isinstance(cur.display, str) and not REVIEW:  # earlier tool
    st.warning(f"Labelled earlier as **{cur.label}** in the old tool, which had no chart. "
               "Please label again: press a key.")
st.caption("Decision support only: labels describe what the imagery shows, not an offence. "
           "No personal data is collected.")
st.subheader(f"Item {pos + 1} / {n_q}")
if st.session_state.get("shown_pos") != pos:  # the item just appeared: start the speed bump
    st.session_state.shown_pos, st.session_state.shown_at = pos, time.time()

if getattr(it, "group", None) == "dates":
    st.info("**Burn-date pass.** You labelled this item **burnt** in an earlier review round, "
            "without a burn date. Click the first date the field turns dark, then press `1`. "
            "If it does not look burnt after all, press `2` or `3`.")
aids = shows_aids(it.pass_no)
days, png = get_strip(it.sample_id, aids)
prefetch([(q[k].sample_id, shows_aids(q[k].pass_no)) for k in range(pos + 1, min(pos + 4, n_q))])
st.image(png, width="stretch")
if not aids:
    st.caption("Label the field under the yellow crosshair (cyan box = 100 m, for scale). "
               "Imagery only for this item: true colour (B4, B3, B2) above SWIR false colour "
               "(B12, B8A, B4). One contrast stretch per item. Only usable clear dates are "
               "shown.")
else:
    st.caption("Label the field under the yellow crosshair (cyan box = 100 m, for scale). "
               "Per row: chart at the crosshair (NBR red, albedo x4 dark, NDVI green; each "
               "marker sits above its date), true colour (B4, B3, B2), SWIR false colour (B12, "
               "B8A, B4), and ΔNBR = NBR(previous date) - NBR(this date), red = drop, fixed "
               f"scale ±{lc.dnbr_display_max}, grey = cloud. A burn after harvest: NBR and "
               "albedo fall suddenly, one red ΔNBR date. One contrast stretch per item. Only "
               "usable clear dates are shown.")

cur_bd = (date.fromisoformat(cur.burn_first_seen)
          if cur is not None and isinstance(cur.burn_first_seen, str) else None)
# pills (buttons), not a selectbox: a focused text input would swallow the 1-5 keys
st.pills("Burn first visible on: the first date the field turns dark ("
         + ("required for burnt" if lc.require_burn_date else "optional, for burnt")
         + "; click again to clear)", days,
         default=cur_bd if cur_bd in days else None,
         format_func=lambda d: d.strftime("%d %b"), key=f"bd_{pos}",
         on_change=_resave, args=(pos, days))
st.text_input("Note (optional, no personal data; click outside the box before using keys)",
              value=(cur.note or "") if cur is not None and isinstance(cur.note, str) else "",
              key=f"note_{pos}", on_change=_resave, args=(pos, days))



@st.fragment(run_every=0.5)
def label_buttons(pos: int, days: list[date]) -> None:
    """Label keys, disabled (with a countdown) for ``min_view_seconds`` after the item appears."""
    if st.session_state.pos != pos:  # a key press moved on: redraw the whole page
        st.rerun(scope="app")
    left = lc.min_view_seconds - _elapsed()
    no_date = lc.require_burn_date and st.session_state.get(f"bd_{pos}") is None
    cols = st.columns(len(classes))
    for i, c in enumerate(classes):
        cols[i].button(f"{i + 1} · {c}", key=f"lab_{c}", width="stretch",
                       type="primary" if cur is not None and cur.label == c else "secondary",
                       shortcut=str(i + 1), on_click=_save, args=(pos, c, days, True),
                       disabled=left > 0 or (c == "burnt" and no_date))
    msg = f"Label keys unlock in {math.ceil(left)} s" if left > 0 else "Label keys ready"
    if no_date and "burnt" in classes:
        msg += " · burnt needs a burn date first"
    st.caption(msg)


label_buttons(pos, days)
n1, n2, _ = st.columns([1, 1, 4])
n1.button("← previous", on_click=go, args=(-1,), shortcut="left", disabled=pos == 0)
n2.button("next →", on_click=go, args=(1,), shortcut="right", disabled=pos == n_q - 1)
if cur is not None:
    extra = f", burn first visible {cur.burn_first_seen}" if isinstance(
        cur.burn_first_seen, str) else ""
    st.info(f"Saved: **{cur.label}**{extra}")
