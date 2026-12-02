"""Dashboard smoke tests: the hero stays small and self-contained, and the single page renders."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HERO = ROOT / "app" / "hero.html"
SUMMARY = ROOT / "deploy" / "data" / "summary.json"


def test_hero_small_and_self_contained():
    html = HERO.read_text("utf-8")
    assert len(html.encode("utf-8")) < 60_000
    # no external CDNs, fonts or scripts: only the SVG namespace URI may appear
    urls = set(re.findall(r"https?://[^\s\"')]+", html))
    assert urls <= {"http://www.w3.org/2000/svg"}
    assert "prefers-reduced-motion" in html
    assert "__BURNT_HA__" in html and "__HOTSPOTS__" in html


def test_hero_counters_come_from_deploy_data():
    # the page fills the counters from summary.json, never from numbers in the HTML
    src = (ROOT / "app" / "dashboard.py").read_text("utf-8")
    assert 'hero_html(m5["season_burnt_ha"], m5["season_hotspots"])' in src
    html = HERO.read_text("utf-8")
    assert "135835" not in html and "135,835" not in html and ">857<" not in html
    m5 = json.loads(SUMMARY.read_text("utf-8"))["m5lite"]
    assert round(m5["season_burnt_ha"]) == 135835 and m5["season_hotspots"] == 857


def test_loader_small_pure_css_svg():
    html = (ROOT / "app" / "loader.html").read_text("utf-8")
    assert len(html.encode("utf-8")) < 10_000
    assert "<script" not in html.lower()
    assert set(re.findall(r"https?://[^\s\"')]+", html)) <= {"http://www.w3.org/2000/svg"}
    assert "prefers-reduced-motion" in html and "#C4532B" in html  # palette B burn accent
    assert "\n\n" not in html  # a blank line would end the HTML block in st.markdown


def test_loader_steps_and_removal_in_map_page():
    src = (ROOT / "app" / "dashboard.py").read_text("utf-8")
    for step in ("Loading burn-area estimates…", "Loading VIIRS hotspots…", "Drawing the map…"):
        assert step in src
    assert src.index("placeholder = st.empty()") < src.index("components.html(hero_html(")
    assert "placeholder.empty()" in src
    # the loader hides itself once the map canvas exists in the browser
    html = (ROOT / "app" / "loader.html").read_text("utf-8")
    assert 'body:has([data-testid="stDeckGlJsonChart"] canvas)' in html
    assert ":has(.sbl-st)" in html  # its status line too (no full rerun clears it)


def test_compact_deck_same_spec_as_pydeck():
    pdk = pytest.importorskip("pydeck")
    import sys

    sys.path.insert(0, str(ROOT / "app"))
    from fastdeck import CompactDeck

    data = json.loads((ROOT / "deploy" / "data" / "firms_hotspots.geojson").read_text("utf-8"))
    kw = {"map_style": None, "tooltip": {"html": "{week}"},
          "initial_view_state": pdk.ViewState(latitude=30.14, longitude=75.88, zoom=9.2)}

    def layers():
        return [pdk.Layer("GeoJsonLayer", data, pickable=True, get_fill_color=[30, 136, 229]),
                pdk.Layer("ScatterplotLayer", [{"lon": 75.9, "lat": 30.1, "color": [1, 2, 3]}],
                          get_position=["lon", "lat"], get_fill_color="color")]

    def content(spec):  # pydeck gives each Layer a random uuid id; compare everything else
        d = json.loads(spec)
        for layer in d["layers"]:
            layer.pop("id")
        return d

    ref = pdk.Deck(layers=layers(), **kw).to_json()
    deck = CompactDeck(layers=layers(), **kw)
    out = deck.to_json()
    assert content(out) == content(ref)
    assert len(out) < len(ref) and deck.to_json() is out  # compact and memoised


def _run_app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=60).run()


def test_single_page_sections_in_order():
    pytest.importorskip("streamlit")
    at = _run_app()
    assert not at.exception
    assert len(at.sidebar) == 0 or all(type(e).__name__ == "SpecialBlock" for e in at.sidebar)
    assert [h.value for h in at.header] == [
        "Stubble burn-area audit: Sangrur 2025",
        "Our burnt-area estimate vs FIRMS hotspots, per week",
        "Method & limitations"]
    assert [h.proto.anchor for h in at.header] == ["map", "trends", "method"]
    md = " ".join(m.value for m in at.markdown)
    assert '<div id="intro"' in md
    for anchor in ("#intro", "#map", "#trends", "#method"):  # sticky top bar links
        assert f'href="{anchor}"' in md
    assert "position: fixed" in md and "height: 48px" in md
    text = md + " ".join(c.value for c in at.caption)
    assert "unvalidated estimate" in text
    assert "### M4: field-level classifiers" in md
    assert any("Streamlit's wake-up screen for ~1 minute (free hosting)" in c.value
               for c in at.caption)


def test_no_page_navigation_and_map_is_a_fragment():
    src = (ROOT / "app" / "dashboard.py").read_text("utf-8")
    assert "st.sidebar" not in src and "st.navigation" not in src
    assert "@st.fragment\ndef map_section" in src
    # section order on the page
    order = [src.index(f'st.container(key="sec-{k}")')
             for k in ("intro", "map", "trends", "method")]
    assert order == sorted(order)
    # loader and hero first, then the map
    assert src.index("placeholder = st.empty()") < src.index("components.html(hero_html(")


def test_hero_cue_scrolls_to_map():
    html = HERO.read_text("utf-8")
    assert 'getElementById("map")' in html and "scrollIntoView" in html


def test_week_slider_updates_metrics():
    pytest.importorskip("streamlit")
    at = _run_app()
    season = at.metric[0].value
    at.select_slider[0].set_value("w04").run()
    assert not at.exception
    assert at.metric[0].value != season
    assert len(at.header) == 3  # the rest of the page is still there
