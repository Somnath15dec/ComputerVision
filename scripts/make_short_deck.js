// Build reports/final/Stubble_Burn_Audit_Short.pptx (6 slides, palette B).
// Needs pptxgenjs, react, react-dom, react-icons, sharp (set NODE_PATH if installed elsewhere).
// Run scripts/prep_short_deck_assets.py first.
// Usage: node scripts/make_short_deck.js [path/to/apply_theme.js]
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");

const ROOT = path.resolve(__dirname, "..");
const A = (f) => path.join(ROOT, "reports/final/short_deck_assets", f);
const OUT = path.join(ROOT, "reports/final/Stubble_Burn_Audit_Short.pptx");
const LIVE = "https://sangrur-burn-audit.streamlit.app";
const GH = "https://github.com/Somnath15dec/ComputerVision";

const HEX = { bg: "F7F3EA", text: "2B2A26", muted: "6E6A60", accent: "C4532B", gold: "D9A441", green: "5E8B3A", card: "FFFFFF", line: "E4DCCB" };
const THEME = {
  name: "Harvest Earth",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: HEX.text, lt1: HEX.card, dk2: HEX.muted, lt2: HEX.bg,
    accent1: HEX.accent, accent2: HEX.gold, accent3: HEX.green, accent4: "8A5A3C", accent5: "A39E92", accent6: HEX.line,
    hlink: HEX.accent, folHlink: "8A5A3C",
  },
};

async function icon(Comp, color, px = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: px }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
  pres.title = "Stubble Burn-Area Audit - Sangrur 2025 (short)";
  pres.author = "Somnath Kumar";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  pres.defineSlideMaster({
    title: "Title Only",
    background: { color: HEX.bg },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 0.9, fontSize: 40, bold: true, color: C.text1, valign: "middle", margin: 0 }, text: "" } },
    ],
    slideNumber: { x: 12.3, y: 6.9, w: 0.6, h: 0.35, fontSize: 12, color: C.text2, align: "right" },
  });
  pres.defineSlideMaster({ title: "Blank", background: { color: HEX.bg }, objects: [] });

  const shadow = () => ({ type: "outer", color: "000000", opacity: 0.12, blur: 8, offset: 2, angle: 90 });
  const card = (s, x, y, w, h, name) =>
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.18, fill: { color: C.background1 }, line: { color: HEX.line, width: 1 }, shadow: shadow(), objectName: name });
  const T = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, margin: 0, color: C.text1 }, o));

  // ---------- 1. Title ----------
  pres.addSection({ title: "Opening" });
  let s = pres.addSlide({ masterName: "Blank", sectionTitle: "Opening" });
  s.addImage({ path: A("hero_dim.jpg"), x: 0, y: 0, w: 13.333, h: 7.926, sizing: { type: "crop", w: 13.333, h: 7.5 }, objectName: "Hero background" });
  T(s, [
    { text: "Stubble Burn-Area Audit —", options: { breakLine: true } },
    { text: "Sangrur 2025", options: { color: C.accent1 } },
  ], { x: 0.8, y: 0.9, w: 8.8, h: 2.2, fontSize: 54, bold: true, valign: "top", objectName: "Title" });
  T(s, "An open satellite check on what fire counts miss", { x: 0.8, y: 3.2, w: 8.6, h: 0.6, fontSize: 26, color: C.text2, objectName: "Subtitle" });
  T(s, [
    { text: "Somnath Kumar", options: { bold: true, breakLine: true } },
    { text: "Reg. No. 12414229 · Lovely Professional University (LPU)" },
  ], { x: 0.8, y: 4.3, w: 8.6, h: 0.9, fontSize: 24, objectName: "Author" });
  T(s, [
    { text: "Live: sangrur-burn-audit.streamlit.app", options: { hyperlink: { url: LIVE }, color: C.accent1, breakLine: true } },
    { text: "GitHub: github.com/Somnath15dec/ComputerVision", options: { hyperlink: { url: GH }, color: C.accent1 } },
  ], { x: 0.8, y: 5.55, w: 8.8, h: 1.0, fontSize: 20, paraSpaceAfter: 4, objectName: "Links" });
  card(s, 9.85, 3.55, 2.8, 3.2, "QR card");
  s.addImage({ path: A("qr_live.png"), x: 10.1, y: 3.75, w: 2.3, h: 2.3, altText: "QR code to " + LIVE, objectName: "QR live site" });
  T(s, "Scan for the live site", { x: 9.85, y: 6.15, w: 2.8, h: 0.4, fontSize: 14, color: C.text2, align: "center" });
  s.addNotes("Good morning. My project is an audit of stubble burning in Sangrur district, Punjab, for the 2025 season. I used free satellite images to measure the area that was actually burnt, and compared it with the official fire counts. Everything is open: you can scan the QR code to see the live dashboard.");

  // ---------- 2. The problem ----------
  pres.addSection({ title: "Problem" });
  s = pres.addSlide({ masterName: "Title Only", sectionTitle: "Problem" });
  s.addText("The problem", { placeholder: "title" });
  const stat2 = (x, label, value, valueColor, keepFrac, barColor, name) => {
    card(s, x, 1.6, 5.85, 3.1, name);
    T(s, label, { x: x + 0.45, y: 1.85, w: 5, h: 0.5, fontSize: 26, color: C.text2 });
    T(s, value, { x: x + 0.45, y: 2.35, w: 5, h: 1.3, fontSize: 80, bold: true, color: valueColor });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.45, y: 3.95, w: 4.95, h: 0.35, rectRadius: 0.17, fill: { color: C.background2 }, line: { type: "none" }, objectName: name + " track" });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.45, y: 3.95, w: Math.max(0.35, 4.95 * keepFrac), h: 0.35, rectRadius: 0.17, fill: { color: barColor }, line: { type: "none" }, objectName: name + " bar" });
  };
  stat2(0.6, "Fire counts", "↓ 90%", C.accent1, 0.1, C.accent1, "Counts card");
  stat2(6.85, "Burnt area", "↓ 25–35%", C.text1, 0.7, C.accent2, "Area card");
  s.addImage({ data: await icon(fa.FaClock, HEX.accent), x: 0.6, y: 5.12, w: 0.6, h: 0.6, objectName: "Clock icon" });
  T(s, "Satellites look at 1:30 pm. Farmers now burn after 3 pm.", { x: 1.45, y: 5.05, w: 11.2, h: 0.75, fontSize: 28, bold: true, valign: "middle" });
  T(s, "Sources: iFOREST 2025; ISRO SAC, Current Science 2025", { x: 0.6, y: 6.85, w: 9, h: 0.35, fontSize: 14, color: C.text2 });
  s.addNotes("Official fire counts in Punjab fell by more than 90 percent since 2021. But iFOREST mapped the burnt area with satellites, and it fell by only about 25 to 35 percent. The reason is timing: the fire-detecting satellites pass in the early afternoon, and most large fires are now lit after 3 pm. So counting fires is no longer enough; we need to measure burnt area.");

  // ---------- 3. Approach ----------
  pres.addSection({ title: "Approach" });
  s = pres.addSlide({ masterName: "Title Only", sectionTitle: "Approach" });
  s.addText("My approach", { placeholder: "title" });
  const steps = [
    [fa.FaSatellite, "Satellite images", C.accent1],
    [fa.FaSeedling, "Find harvest", C.accent3],
    [fa.FaFire, "Detect burn scars", C.accent1],
    [fa.FaBalanceScale, "Compare with fire counts", C.accent2],
  ];
  const sx = [0.85, 4.0, 7.15, 10.3], cw = 2.2;
  for (let i = 0; i < 4; i++) {
    const [Ic, label, col] = steps[i];
    const cx = sx[i];
    s.addShape(pres.shapes.OVAL, { x: cx + 0.2, y: 2.0, w: 1.8, h: 1.8, fill: { color: col }, line: { type: "none" }, shadow: shadow(), objectName: "Step " + (i + 1) + " circle" });
    s.addImage({ data: await icon(Ic, "FFFFFF"), x: cx + 0.6, y: 2.4, w: 1.0, h: 1.0, objectName: "Step " + (i + 1) + " icon" });
    T(s, label, { x: cx - 0.2, y: 4.1, w: cw + 0.4, h: 1.0, fontSize: 24, bold: true, align: "center", valign: "top" });
    if (i < 3) s.addImage({ data: await icon(fa.FaArrowRight, HEX.muted), x: cx + 2.4, y: 2.65, w: 0.5, h: 0.5, objectName: "Arrow " + (i + 1) });
  }
  T(s, "Sentinel-2 (10 m) · NASA VIIRS · Oct–Nov 2025", { x: 0.6, y: 5.9, w: 12.1, h: 0.5, fontSize: 20, color: C.text2, align: "center" });
  s.addNotes("First, I collected free Sentinel-2 satellite images, with 10 metre pixels, for October and November 2025. Then I found where and when each field was harvested. Next, I looked for the dark burn scars that appear after a fire, because a scar stays visible for days, whatever time the fire was lit. Finally, I compared these burnt areas with the NASA VIIRS fire detections.");

  // ---------- 4. Findings ----------
  pres.addSection({ title: "Findings" });
  s = pres.addSlide({ masterName: "Title Only", sectionTitle: "Findings" });
  s.addText("What I found", { placeholder: "title" });
  s.addImage({ path: A("map_district.jpg"), x: 0.6, y: 1.5, w: 5.0, h: 5.17, altText: "Map of estimated burnt areas (orange) and VIIRS fire detections (dark dots) in Sangrur district", objectName: "Burnt-area map" });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 1.5, w: 5.0, h: 5.17, fill: { type: "none" }, line: { color: HEX.line, width: 1.5 }, objectName: "Map frame" });
  const stats = [
    ["135,835 ha", "estimated burnt area", C.accent1],
    ["857", "official fire detections", C.text1],
    ["852 of 857", "seen between 12–3 pm", C.text1],
  ];
  for (let i = 0; i < 3; i++) {
    const [v, l, col] = stats[i];
    const y = 1.5 + i * 1.81;
    card(s, 6.2, y, 6.5, 1.55, "Stat " + (i + 1));
    T(s, v, { x: 6.6, y: y + 0.12, w: 5.9, h: 0.85, fontSize: 48, bold: true, color: col, valign: "middle" });
    T(s, l, { x: 6.6, y: y + 0.95, w: 5.9, h: 0.45, fontSize: 24, color: C.text2, valign: "middle" });
  }
  s.addNotes("This map shows the estimated burnt areas in orange and the official fire detections as dark dots. My method estimates about 135,835 hectares of burnt area for the season, against only 857 fire detections. Almost all detections, 852 of 857, were made between 12 and 3 pm, which is when the satellites pass. Fires lit later in the day can be missed, but their scars are still seen.");

  // ---------- 5. Dashboard ----------
  pres.addSection({ title: "Dashboard" });
  s = pres.addSlide({ masterName: "Title Only", sectionTitle: "Dashboard" });
  s.addText("Live dashboard", { placeholder: "title" });
  s.addImage({ path: A("map_panel.jpg"), x: 3.2, y: 2.75, w: 6.2, h: 3.0, altText: "Dashboard map view", objectName: "Map screenshot", shadow: shadow() });
  s.addImage({ path: A("hero.jpg"), x: 0.6, y: 1.5, w: 5.4, h: 3.21, altText: "Dashboard landing page", objectName: "Hero screenshot", shadow: shadow() });
  card(s, 9.85, 1.5, 2.85, 3.35, "QR card");
  s.addImage({ path: A("qr_live.png"), x: 10.12, y: 1.72, w: 2.3, h: 2.3, altText: "QR code to " + LIVE, objectName: "QR live site" });
  T(s, "Scan to open", { x: 9.85, y: 4.15, w: 2.85, h: 0.45, fontSize: 18, color: C.text2, align: "center" });
  T(s, "Open, free, reproducible.", { x: 0.6, y: 6.0, w: 9.0, h: 0.6, fontSize: 32, bold: true, color: C.accent3 });
  T(s, "sangrur-burn-audit.streamlit.app", { x: 0.6, y: 6.6, w: 9.0, h: 0.5, fontSize: 24, color: C.accent1, hyperlink: { url: LIVE } });
  s.addNotes("All results are on a live public dashboard. You can move week by week, see the burnt areas on the map, and compare them with fire detections. The code is on GitHub, so anyone can repeat the analysis for free. The free hosting sleeps when idle, so the first load can take about a minute.");

  // ---------- 6. Limits + thanks ----------
  pres.addSection({ title: "Close" });
  s = pres.addSlide({ masterName: "Title Only", sectionTitle: "Close" });
  s.addText("Limits & next steps", { placeholder: "title" });
  const pts = [
    [fa.FaExclamationTriangle, "Estimates, not field-verified", C.accent2],
    [fa.FaRobot, "AI model needs better labels", C.accent1],
    [fa.FaMapMarkedAlt, "Next: ground truth, all of Punjab", C.accent3],
  ];
  for (let i = 0; i < 3; i++) {
    const [Ic, txt, col] = pts[i];
    const y = 1.75 + i * 1.5;
    s.addShape(pres.shapes.OVAL, { x: 0.6, y, w: 1.0, h: 1.0, fill: { color: col }, line: { type: "none" }, objectName: "Point " + (i + 1) + " circle" });
    s.addImage({ data: await icon(Ic, "FFFFFF"), x: 0.85, y: y + 0.25, w: 0.5, h: 0.5, objectName: "Point " + (i + 1) + " icon" });
    T(s, txt, { x: 1.9, y, w: 5.8, h: 1.0, fontSize: 26, bold: true, valign: "middle" });
  }
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.0, y: 1.6, w: 4.7, h: 4.9, rectRadius: 0.25, fill: { color: C.accent1 }, line: { type: "none" }, shadow: shadow(), objectName: "Thanks panel" });
  T(s, [
    { text: "Thank you", options: { fontSize: 48, bold: true, breakLine: true } },
    { text: "Questions?", options: { fontSize: 36 } },
  ], { x: 8.3, y: 2.3, w: 4.1, h: 3.5, color: C.background1, align: "center", valign: "middle", paraSpaceAfter: 12 });
  s.addNotes("These results are satellite estimates; they have not yet been checked in the field. I also tried an AI model, but it did not beat the simple rule, because it needs more and better labels. Next, I want to collect ground truth and extend the audit to all of Punjab. Thank you, I am happy to take questions.");

  await pres.writeFile({ fileName: OUT });
  const applyThemePath = process.argv[2];
  if (applyThemePath) await require(applyThemePath).applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
