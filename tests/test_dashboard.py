"""Dashboard smoke tests: the hero stays small and self-contained, and every page renders."""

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
    assert "prefers-reduced-motion" in html and "#E8693C" in html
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


def test_method_page_wake_up_note():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=60).run()
    at.sidebar.radio[0].set_value("Method & limitations").run()
    assert any("Streamlit's wake-up screen for ~1 minute (free hosting)" in c.value
               for c in at.caption)


@pytest.mark.parametrize("page", ["Map", "Weekly comparison", "Method & limitations"])
def test_pages_render(page):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=60).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    assert "unvalidated estimate" in text
