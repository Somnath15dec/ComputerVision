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


@pytest.mark.parametrize("page", ["Map", "Weekly comparison", "Method & limitations"])
def test_pages_render(page):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=60).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    assert "unvalidated estimate" in text
