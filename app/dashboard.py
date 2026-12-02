"""Stubble Burn-Area Audit, Sangrur 2025: public dashboard (research prototype).

One scrolling page, sections #intro (loader, hero), #map, #trends and #method, reached from a
sticky top bar. Only the map section reruns when its widgets change (``st.fragment``).

Reads only ``deploy/data/`` (precomputed by ``stubble deploy-data``). Weeks are always the
season weeks of each polygon's first clear burnt view (``detect_date``): w00 = 1-5 Oct, then
7-day weeks from 6 Oct (w08 = 24-30 Nov).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st
import streamlit.components.v1 as components
from fastdeck import CompactDeck

APP = Path(__file__).resolve().parent
DATA = APP.parent / "deploy" / "data"
HERO_HEIGHT = 760
LOADER_STEPS = ("Loading burn-area estimates…", "Loading VIIRS hotspots…", "Drawing the map…")
AREA = "M2.1 candidate burnt area (unvalidated estimate)"
DISCLAIMER = ("**Research prototype.** Burnt areas are unvalidated satellite estimates for "
              "decision support only. They are not evidence that any person or field burned "
              "residue, and must not be used for enforcement, fines or contacting anyone. "
              "Every candidate has status `pending_field_verification`. No personal data.")
# Palette B "Harvest earth" (light theme; .streamlit/config.toml, app/hero.html, app/loader.html)
BG, CARD, BORDER = "#F7F3EA", "#FFFFFF", "#E4DCCB"
TEXT, MUTED, DARK = "#2B2A26", "#6E6A60", "#3B3A36"
BURN, BURN_TEXT, GOLD, GREEN = "#C4532B", "#A8461F", "#D9A441", "#5E8B3A"  # BURN_TEXT: AA on BG
WEEK_COLORS = {  # w00..w08, harvest gold -> burn -> deep sienna (sequential, OKLab, light to dark)
    "w00": [230, 188, 92], "w01": [224, 176, 79], "w02": [217, 164, 65], "w03": [208, 125, 54],
    "w04": [196, 83, 43], "w05": [168, 70, 36], "w06": [141, 58, 30], "w07": [115, 46, 23],
    "w08": [90, 35, 17]}
WEEK_TEXT_DARK = ("w00", "w01", "w02", "w03")  # chip labels: dark text >= 4.56:1, white >= 4.55:1


def rgb(hex_color: str, alpha: int | None = None) -> list[int]:
    """'#RRGGBB' -> [r, g, b] (or [r, g, b, a]) for pydeck."""
    c = [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]
    return c if alpha is None else [*c, alpha]


st.set_page_config(page_title="Stubble burn-area audit: Sangrur 2025", layout="wide",
                   page_icon=":fire:", initial_sidebar_state="collapsed")


@st.cache_data(show_spinner=False)
def load_json(name: str) -> dict:
    """Read a JSON file from deploy/data (cached; each call gets its own copy)."""
    return json.loads((DATA / name).read_text("utf-8"))


@st.cache_data(show_spinner=False)
def load_csv(name: str) -> pd.DataFrame:
    """Read a CSV file from deploy/data (cached)."""
    return pd.read_csv(DATA / name)


@st.cache_data(show_spinner=False)
def load_text(name: str) -> str:
    """Read a text file from deploy/data (cached)."""
    return (DATA / name).read_text("utf-8")


@st.cache_data(show_spinner=False)
def load_bytes(name: str) -> bytes:
    """Read a binary file (figure) from deploy/data (cached)."""
    return (DATA / name).read_bytes()


@st.cache_data(show_spinner=False)
def base_data() -> tuple[dict, pd.DataFrame, dict[str, str]]:
    """summary.json, weekly.csv and the week labels used by every section."""
    weekly = load_csv("weekly.csv")
    week_label = {r.week: f"{r.week} ({pd.Timestamp(r.start):%d %b}-{pd.Timestamp(r.end):%d %b})"
                  for r in weekly.itertuples()}
    return load_json("summary.json"), weekly, week_label


@st.cache_resource(show_spinner=False)
def polygons() -> list[dict]:
    """Largest M2.1 candidate polygons with their week colour. Shared and read-only: the file is
    7.9 MB, so it is parsed once per process instead of copied out of st.cache_data each rerun."""
    feats = json.loads(load_text("m21_polygons_top.geojson"))["features"]
    for f in feats:
        f["properties"]["color"] = WEEK_COLORS[f["properties"]["week"]]
    return feats


@st.cache_resource(show_spinner=False)
def hotspots() -> list[dict]:
    """FIRMS VIIRS hotspot features (shared, read-only)."""
    return json.loads(load_text("firms_hotspots.geojson"))["features"]


@st.cache_resource(show_spinner=False, max_entries=32)
def build_deck(wsel: tuple[str, ...], show_poly: bool, show_pts: bool, show_fire: bool,
               show_lab: bool) -> CompactDeck:
    """The map for one week selection and layer choice, serialised once (shared, read-only)."""
    layers = [pdk.Layer("GeoJsonLayer", load_json("aoi.geojson"), stroked=True, filled=False,
                        get_line_color=rgb(DARK, 200), line_width_min_pixels=1.5)]
    if show_poly:
        feats = [f for f in polygons() if f["properties"]["week"] in wsel]
        layers.append(pdk.Layer(
            "GeoJsonLayer", {"type": "FeatureCollection", "features": feats}, pickable=True,
            stroked=False, filled=True, get_fill_color="properties.color", opacity=0.85))
    if show_pts:
        p = load_csv("m21_centroids.csv")
        p = p[p.week.isin(wsel)].copy()
        p["color"] = p.week.map(WEEK_COLORS)
        layers.append(pdk.Layer("ScatterplotLayer", p.to_dict(orient="records"),
                                get_position=["lon", "lat"], get_fill_color="color",
                                get_radius=40, radius_min_pixels=1, opacity=0.6))
    if show_fire:
        ff = [f for f in hotspots() if f["properties"].get("week") in wsel]
        layers.append(pdk.Layer(
            "GeoJsonLayer", {"type": "FeatureCollection", "features": ff}, pickable=True,
            get_fill_color=rgb(DARK, 235), get_line_color=rgb(CARD),
            point_radius_min_pixels=4, get_point_radius=180, line_width_min_pixels=1))
    if show_lab:
        lab = load_json("labelled_sample.geojson")
        # all in crop green: burnt = filled, not burnt = hollow ring, unsure = pale fill
        cmap = {"burnt": (rgb(GREEN), rgb(CARD)), "not_burnt": (rgb(CARD), rgb(GREEN)),
                "unsure": (rgb("#CFDDC2"), rgb(GREEN))}
        for f in lab["features"]:
            fill, line = cmap.get(f["properties"]["label"], cmap["unsure"])
            f["properties"]["color"], f["properties"]["line"] = fill, line
        layers.append(pdk.Layer("GeoJsonLayer", lab, pickable=True,
                                get_fill_color="properties.color", point_radius_min_pixels=5,
                                get_point_radius=150, get_line_color="properties.line",
                                line_width_min_pixels=2))
    tip = {"html": "<b>{field_id}{sample_id}</b> {week}<br/>area {area_ha} ha · detected "
                   "{detected_window}<br/>{status}<br/>hotspot {acq_date_ist} {acq_time_ist} "
                   "{sensor}<br/>label {label} {burn_first_seen}",
           "style": {"fontSize": "12px", "backgroundColor": CARD, "color": TEXT,
                     "border": f"1px solid {BORDER}", "borderRadius": "8px"}}
    deck = CompactDeck(layers=layers, map_provider="carto", map_style=pdk.map_styles.CARTO_LIGHT,
                       tooltip=tip,
                       initial_view_state=pdk.ViewState(latitude=30.14, longitude=75.88,
                                                        zoom=9.2))
    deck.to_json()  # serialise now, inside the cache
    return deck


@st.cache_data(show_spinner=False)
def loader_html() -> str:
    """Map loader (app/loader.html, pure CSS/SVG) joined onto one line for st.markdown."""
    return "".join(line.strip() for line in (APP / "loader.html").read_text("utf-8").splitlines())


def loader_step(status, text: str) -> None:
    """Show a loader status line (no-op when the loader is not shown)."""
    if status is not None:
        status.markdown(f'<div class="sbl-st" role="status" aria-live="polite">{text}</div>',
                        unsafe_allow_html=True)


SECTIONS = (("intro", "Intro"), ("map", "Map"), ("trends", "Trends"), ("method", "Method"))
NAV = ('<nav class="sb-nav" aria-label="Sections"><span class="sb-brand">'
       '<span class="sb-full">Stubble burn-area audit<span class="sb-sub"> · Sangrur 2025</span>'
       '</span><span class="sb-short">Stubble audit</span></span><span class="sb-links">'
       + '<span class="sb-sep" aria-hidden="true">·</span>'.join(
           f'<a href="#{a}">{t}</a>' for a, t in SECTIONS) + "</span></nav>")
CSS = """
<style>
/* one page: no sidebar, no page navigation, Streamlit's own header replaced by the top bar */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarNav"],
[data-testid="stHeader"] { display: none !important; }
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], .main {
  scroll-behavior: smooth; }
.block-container { padding-top: 4.2rem; padding-bottom: 4rem; }
.sb-nav { position: fixed; top: 0; left: 0; right: 0; z-index: 1000001; height: 48px;
  display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 0 20px;
  background: rgba(247,243,234,0.9);
  backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
  border-bottom: 1px solid #E4DCCB; font-size: 14px; }
.sb-brand { font-weight: 700; color: #2B2A26; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; min-width: 0; }
.sb-brand::before { content: ""; display: inline-block; width: 8px; height: 8px; margin-right: 9px;
  border-radius: 50%; background: #C4532B; box-shadow: 0 0 8px rgba(196,83,43,0.55);
  vertical-align: 1px; }
.sb-sub { color: #6E6A60; font-weight: 500; }
.sb-short { display: none; }
.sb-links { display: flex; align-items: center; flex: 0 0 auto; white-space: nowrap; }
.sb-links a { display: block; line-height: 48px; padding: 0 9px; color: #3B3A36 !important;
  text-decoration: none !important; }
.sb-links a:hover, .sb-links a:focus-visible { color: #A8461F !important; }
.sb-sep { color: #6E6A60; }
.sb-anchor, h2[id] { scroll-margin-top: 64px; }
@media (max-width: 640px) {
  .sb-nav { padding: 0 8px 0 12px; gap: 6px; font-size: 13px; }
  .sb-full { display: none; } .sb-short { display: inline; }
  .sb-sep { display: none; }
  .sb-links a { padding: 0 7px; }
  h2 { font-size: 1.6rem !important; }
  .block-container { padding-left: 0.9rem; padding-right: 0.9rem; }
}
/* sections: generous spacing, subtle divider, fade in on load (CSS only) */
.st-key-sec-intro, .st-key-sec-map, .st-key-sec-trends, .st-key-sec-method {
  animation: sbFade 0.7s ease-out both; }
.st-key-sec-map, .st-key-sec-trends, .st-key-sec-method {
  margin-top: 3.5rem; padding-top: 2.5rem; border-top: 1px solid #E4DCCB; }
.st-key-sec-map { animation-delay: 0.1s; } .st-key-sec-trends { animation-delay: 0.2s; }
.st-key-sec-method { animation-delay: 0.3s; }
h1, h2, h3 { letter-spacing: -0.01em; }
h2 { padding-left: 0.75rem; border-left: 4px solid #C4532B; }
h3 { margin-top: 1.4rem; padding-left: 0.6rem; border-left: 3px solid #D9A441; }
[data-testid="stMetric"] {
  background: #FFFFFF; border: 1px solid #E4DCCB; box-shadow: 0 1px 2px rgba(59,58,54,0.05);
  border-radius: 12px; padding: 0.9rem 1.1rem; animation: sbFade 0.6s ease-out both; }
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] { animation-delay: 0.08s; }
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] { animation-delay: 0.16s; }
[data-testid="stMetricValue"] { font-weight: 700; }
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
  white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }
[data-testid="stDeckGlJsonChart"], [data-testid="stDeckGlJsonChart"] > div,
[data-testid="stDeckGlJsonChart"] canvas {
  border-radius: 14px; overflow: hidden; }
[data-testid="stDeckGlJsonChart"] { border: 1px solid #E4DCCB; }
/* burn as small text is 4.11:1 on the background (fails AA): the slider value uses #A8461F */
[data-testid="stSliderThumbValue"], [data-testid="stSliderThumbValue"] * {
  color: #A8461F !important; }
[data-testid="stDataFrame"], [data-testid="stImage"] img { border-radius: 10px; }
[data-testid="stIFrame"], iframe[title="st.iframe"] { border-radius: 18px; }
@keyframes sbFade { from { opacity: 0; transform: translateY(6px); }
                    to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) {
  [data-testid="stMetric"], [class*="st-key-sec-"] { animation: none; }
  html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], .main {
    scroll-behavior: auto; } }
</style>
"""
st.markdown(CSS + NAV, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def hero_html(burnt_ha: float, hotspots: int) -> str:
    """Landing hero (app/hero.html) with its counters filled from deploy/data."""
    html = (APP / "hero.html").read_text("utf-8")
    return html.replace("__BURNT_HA__", f"{burnt_ha:.0f}").replace("__HOTSPOTS__", str(hotspots))


# ---------------------------------------------------------------------------------- intro
def intro_section():
    """#intro: loader, then hero. Returns the loader's status line (None once the map is ready)."""
    st.markdown('<div id="intro" class="sb-anchor"></div>', unsafe_allow_html=True)
    # Loader, for the session's first map only. The placeholder always exists (an empty element
    # takes no space), so the elements below keep their positions on reruns. After the script has
    # sent the map, the browser still downloads and draws it (~15 s on the hosted app), so the
    # loader hides itself once the deck.gl canvas exists (CSS in app/loader.html) and the
    # placeholder is emptied on the session's next full run.
    placeholder = st.empty()
    status = None
    if st.session_state.get("map_ready"):
        placeholder.empty()
    else:
        with placeholder.container():
            st.markdown(loader_html(), unsafe_allow_html=True)
            status = st.empty()
    loader_step(status, LOADER_STEPS[0])
    m5 = base_data()[0]["m5lite"]
    components.html(hero_html(m5["season_burnt_ha"], m5["season_hotspots"]),
                    height=HERO_HEIGHT)
    return status


# ------------------------------------------------------------------------------------ map
def map_data(status) -> None:
    """Load the map's shared data before the map fragment runs, updating the loader. Done
    outside the fragment: a fragment rerun may not write to the loader, which lives outside it."""
    polygons()
    loader_step(status, LOADER_STEPS[1])
    hotspots()
    loader_step(status, LOADER_STEPS[2])


@st.fragment
def map_section() -> None:
    """#map: week slider, layer toggles, metrics, pydeck map and the per-cell table. A fragment,
    so moving the slider or a toggle reruns only this function, not the whole page."""
    summary, weekly, week_label = base_data()
    weeks = weekly.week.tolist()
    opts = ["All season", *weeks]
    sel = st.select_slider("Week (week of first clear burnt view / hotspot date, IST)", opts,
                           value="All season",
                           format_func=lambda w: week_label.get(w, w))
    c1, c2, c3, c4 = st.columns(4)
    show_poly = c1.checkbox("Candidate polygons (largest)", True)
    show_pts = c2.checkbox("All candidates (points)", False)
    show_fire = c3.checkbox("VIIRS hotspots", True)
    show_lab = c4.checkbox("Labelled sample (200)", False)
    wsel = weeks if sel == "All season" else [sel]

    ha = float(weekly[weekly.week.isin(wsel)].burnt_ha.sum())
    hs = int(weekly[weekly.week.isin(wsel)].hotspots.sum())
    k1, k2, k3 = st.columns(3)
    k1.metric(AREA, f"{ha:,.0f} ha")
    k2.metric("VIIRS hotspot detections (S-NPP + NOAA-20)", f"{hs:,}")
    grid = load_json("grid_week_summary.geojson")
    views = pd.Series([f["properties"]["mean_clear_views"] for f in grid["features"]]).dropna()
    k3.metric("Clear Sentinel-2 views (median per cell)", f"{views.median():.1f}",
              help="Season-wide, not per week: per 5 km cell, the mean number of clear "
                   "Sentinel-2 views of its M2.1 candidate polygons; median over cells. Fewer "
                   "views mean wider burn-date windows and less certain estimates.")

    st.pydeck_chart(build_deck(tuple(wsel), show_poly, show_pts, show_fire, show_lab),
                    height=620)
    st.session_state["map_ready"] = True
    pm = summary["polygons"]
    st.caption(
        f"Polygons: {AREA}, coloured by week (light = early October, dark = late November). "
        f"For speed the map draws the {pm['n_shown']:,} largest polygons (>= "
        f"{pm['min_area_ha_shown']} ha, {pm['ha_shown']:,.0f} ha, simplified 10 m); the points "
        f"layer shows all {pm['n_total_in_season']:,} in-season candidates. Dark dots: VIIRS "
        "375 m active-fire detections. Labelled sample (green): filled = labelled burnt, hollow "
        "= not burnt, pale = unsure (one labeller; see Method & limitations).")
    st.markdown("**Colour key (week):** " + " ".join(
        f"<span style='background:rgb({c[0]},{c[1]},{c[2]});padding:1px 6px;border-radius:3px;"
        f"color:{TEXT if w in WEEK_TEXT_DARK else CARD}'>{w}</span>"
        for w, c in WEEK_COLORS.items()), unsafe_allow_html=True)

    st.subheader("Per 5 km cell")
    rows = []
    for f in grid["features"]:
        p = f["properties"]
        rows.append({"cell": p["grid_cell"], "region": p["region"],
                     "area_ha": round(sum(p[f"ha_{w}"] for w in wsel), 1),
                     "hotspots": int(sum(p[f"hs_{w}"] for w in wsel)),
                     "mean clear S2 views": p["mean_clear_views"]})
    df = pd.DataFrame(rows).sort_values("area_ha", ascending=False)
    df = df.rename(columns={"area_ha": f"{AREA}, ha"})
    st.dataframe(df, hide_index=True, width="stretch", height=300)


# --------------------------------------------------------------------------------- trends
def themed(chart):
    """Palette B on an Altair chart: transparent on the light page, AA axis text, soft grid."""
    return (chart.configure(background="transparent", font="sans-serif")
            .configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, titleColor=TEXT, labelFontSize=12, titleFontSize=12,
                            titleFontWeight=600, gridColor=BORDER, domainColor="#CFC6B3",
                            tickColor="#CFC6B3"))


def trends_section() -> None:
    """#trends (former Weekly comparison page): area vs hotspot chart, IST-hour chart, grid
    maps."""
    import altair as alt  # imported after the map has been sent, off the map's path

    summary, weekly, week_label = base_data()
    m5 = summary["m5lite"]
    st.header("Our burnt-area estimate vs FIRMS hotspots, per week", anchor="trends")
    w = weekly.copy()
    w["label"] = w.week.map(week_label)
    base = alt.Chart(w).encode(x=alt.X("label:N", sort=None, title="week (season calendar)"))
    bars = base.mark_bar(color=BURN, opacity=0.9).encode(
        y=alt.Y("burnt_ha:Q", title=f"{AREA}, ha"),
        tooltip=["label", alt.Tooltip("burnt_ha:Q", format=",.0f"), "hotspots"])
    line = base.mark_line(color=DARK, point=alt.OverlayMarkDef(color=DARK, size=40),
                          strokeWidth=2.5).encode(
        y=alt.Y("hotspots:Q", title="VIIRS hotspot detections (dark line)"))
    st.altair_chart(themed(alt.layer(bars, line).resolve_scale(y="independent")
                           .properties(height=380)), width="stretch")
    st.caption(f"Red bars: {AREA}, by week of the first clear Sentinel-2 view showing the burn "
               "(the burn happened up to the burn-date window earlier). Dark line: NASA FIRMS "
               "VIIRS S-NPP + NOAA-20 detections in the district, by IST date. Hotspots peak in "
               "w04, the area estimate in w05: the 28 Oct scene was 1.4 % clear and the 30 Oct "
               "scene was excluded, so late-October burns are first seen in November.")
    st.dataframe(w[["week", "start", "end", "burnt_ha", "hotspots"]].rename(
        columns={"burnt_ha": f"{AREA}, ha"}), hide_index=True)

    st.subheader("When does VIIRS look? Hotspots by overpass hour (IST)")
    hrs = m5["hotspot_ist_hour_counts"]
    h = pd.DataFrame({"hour": list(range(24))})
    h["hotspots"] = h.hour.map(lambda x: hrs.get(str(x), 0))
    st.altair_chart(themed(alt.Chart(h).mark_bar(color=DARK).encode(
        x=alt.X("hour:O", title="acquisition hour (IST)"),
        y=alt.Y("hotspots:Q", title="VIIRS hotspots")).properties(height=240)), width="stretch")
    n_mid = sum(v for k, v in hrs.items() if 12 <= int(k) <= 14)
    st.caption(
        f"{n_mid} of {m5['season_hotspots']} detections were acquired 12:00-14:59 IST, the rest "
        "at night (01:00-02:59). A study by ISRO's Space Applications Centre (SAC), published in "
        "Current Science, reports that peak stubble burning in Punjab shifted from about 13:30 "
        "to about 17:00 IST over 2020-2024, i.e. after these afternoon overpasses. Fires that "
        "start and end between passes are not detected by VIIRS, while a burn scar stays "
        "visible to Sentinel-2 for days. These data alone do not measure how much burning is "
        "missed.")

    st.subheader("Per cell: estimate vs hotspots")
    st.image(load_bytes("figures/grid_maps.png"),
             caption=f"Left: {AREA} per 5 km cell. Middle: VIIRS hotspots. Right: hotspot share "
                     "minus area share (red = fewer hotspots than the cell's share of the "
                     "estimate). A mismatch is a prompt for field checks, not a finding about "
                     "any village.")
    c = st.columns(2)
    c[0].image(load_bytes("figures/cell_scatter.png"),
               caption=f"Per cell: {AREA} vs hotspots (Spearman "
                       f"{m5['cell_spearman_burnt_vs_hotspots']}).")
    reg = pd.DataFrame(m5["region"]).rename(columns={"burnt_ha": f"{AREA}, ha"})
    c[1].markdown("**West vs east** (west has fewer clear Sentinel-2 views, so less certain "
                  "estimates)")
    c[1].dataframe(reg, hide_index=True)


# --------------------------------------------------------------------------------- method
def method_section() -> None:
    """#method (former Method & limitations page): disclaimer, method, validation numbers, M4,
    ethics, wake-up note."""
    summary = base_data()[0]
    m5 = summary["m5lite"]
    lb = summary["labels"]
    ra = lb["repeat_agreement"]
    ce = ra.get("chart_effect") or {}
    d = ce.get("burnt_discordant", {})
    fc = lb["final_counts_first_pass"]
    br = lb["burnt_rate_by_source"]
    st.header("Method & limitations", anchor="method")
    st.warning(DISCLAIMER, icon="⚠️")
    st.markdown(f"""
### Why burnt area?
Official counts of stubble burning rely on active-fire hotspots from polar-orbiting satellites
(MODIS, VIIRS) that pass over Punjab around 13:30 IST and at night. If burning happens at other
times, it is not counted. A burnt field stays dark for days, so mapping **burnt area** from
Sentinel-2 does not depend on the time of the fire.

### Data
- **Sentinel-2 L2A** (10-20 m; B02, B03, B04, B08, B8A, B11, B12, SCL, AOT) via Microsoft
  Planetary Computer, every usable view 20 Sep - 30 Nov 2025.
- **Sentinel-1 RTC** (VV, VH): stored as supporting evidence only, never used to flag alone.
- **NASA FIRMS VIIRS** 375 m active fire, S-NPP and NOAA-20 standard-processing archive.
- **AOI:** Sangrur district (OpenStreetMap relation 9513553, ODbL); 5 km analysis grid.

### Method (M2.1, harvest-aware)
1. Clouds, shadow and haze masked per view (SCL classes, blue reflectance, cloud buffer,
   Sen2Cor aerosol optical thickness); per-acquisition radiometric normalisation on
   pseudo-invariant pixels.
2. **Harvest** per pixel: first clear view with NDVI < 0.3 after a green view (NDVI > 0.6).
3. **Burn** tested only between consecutive clear views after harvest: NBR drop > 0.10,
   relative albedo drop > 0.15 and NBR2 drop > 0.02, all three.
4. Each candidate gets a **burn-date window** [last clear unburnt view, first clear burnt
   view]; weeks here use the end of that window.
5. Cleaning: morphological opening, patches >= 0.1 ha. The first baseline (pre-season dNBR >
   0.27) flagged 80.6 % of the district: it was largely measuring harvest, not fire, which is
   why M2.1 was built.

{AREA}: **{m5['season_burnt_ha']:,.0f} ha** in the season, against **{m5['season_hotspots']}**
VIIRS detections.

### Validation study (small, one labeller)
A blind, stratified random sample of 200 items (159 M2.1 candidates, 41 unflagged cropland
cells), labelled in a purpose-built tool (time strip of every clear Sentinel-2 view, chart of
NBR / albedo / NDVI, ΔNBR row), with 20 hidden repeats and two blind review rounds.
- Final labels: burnt {fc.get('burnt', 0)}, not burnt {fc.get('not_burnt', 0)}, unsure
  {fc.get('unsure', 0)}.
- Labelled burnt: candidates {br['flagged']['burnt']}/{br['flagged']['n']}
  ({br['flagged']['rate']:.0%}); unflagged cropland {br['unflagged_cropland']['burnt']}/
  {br['unflagged_cropland']['n']} ({br['unflagged_cropland']['rate']:.0%}).
- **Repeat agreement {ra['agreement']:.0%} of {ra['n_pairs']} pairs (Cohen's kappa
  {ra['kappa']})**: low. Labels shifted strongly toward "burnt" across review rounds.
- Chart-on vs chart-off (repeats shown with imagery only): burnt only with the chart
  {d.get('burnt_only_with_chart')}, only without {d.get('burnt_only_without_chart')}, exact
  McNemar p = {d.get('mcnemar_exact_p')}. Not significant with 20 pairs, but the chart may pull
  labels toward the rule.

These labels are **not** reliable enough to calibrate or correct the estimate; they are shown
for transparency.

### M4: field-level classifiers (offline experiment, not on the map)
A blind re-test of 40 items gave agreement 70 %, kappa 0.30 [0.02, 0.56], and 10 of 15
not-burnt items became burnt (1 the other way): the labelling threshold drifted. On the
frozen labels (184 items, 5 folds grouped by 5 km cell), no learned classifier beat the M2.1
rule on ROC-AUC (rule 0.67, logistic regression on four indices 0.62, small CNN 0.53, ResNet18
fine-tuned from SSL4EO-S12 Sentinel-2 weights 0.53); balanced accuracy is 0.50-0.58 for all.
The labels were made with the rule's own chart, so agreement with them is not accuracy. **No
model output is shown on this dashboard**; the map shows only the M2.1 rule's candidates.
Details: `reports/m4/REPORT.md`.

### Limitations
- **Unvalidated estimate.** Threshold rules, no calibrated confidence; label reliability is low
  (kappa above).
- **10-20 m resolution:** small fields and mixed pixels at field edges.
- **Tilled or wet soil** can look like a burn scar (darker, lower NBR).
- **Haze and smoke** remove views; the 28 Oct scene was 1.4 % clear and the 30 Oct scene was
  excluded, which shifts first detections into November.
- **Observation gaps in the west:** about 21 clear views per candidate vs 30 in the east.
- **Hotspots are not area:** VIIRS duplicates between satellites are not merged; small or short
  fires can be missed.

### Ethics
Decision support only: no contacting anyone, no fines, no automated enforcement. Every
candidate is `pending_field_verification` until a human checks it. Fields have synthetic IDs
derived from geometry; no owner names, phone numbers or land records are used.
""")
    st.image(load_bytes("figures/random_candidates_rgb.png"),
             caption="Random M2.1 candidates (true colour before / after); for illustration.")
    st.caption("First visit after idle may show Streamlit's wake-up screen for ~1 minute (free "
               "hosting).")


# ----------------------------------------------------------------------------------- page
with st.container(key="sec-intro"):
    loader_status = intro_section()
with st.container(key="sec-map"):
    st.header("Stubble burn-area audit: Sangrur 2025", anchor="map")
    st.caption("Sangrur district, Punjab · 1 Oct - 30 Nov 2025 · Sentinel-2 / Sentinel-1 "
               "burnt-area estimate vs NASA FIRMS VIIRS hotspots.")
    map_data(loader_status)
    map_section()
with st.container(key="sec-trends"):
    trends_section()
with st.container(key="sec-method"):
    method_section()
