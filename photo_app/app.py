"""Photo check (demo): zero-shot CLIP guess of whether a field photo shows a burnt field.

Gradio app for Hugging Face Spaces (CPU). Uploads are processed in memory and never saved
or logged by this code; Gradio's own temporary upload copies are deleted within minutes.
"""

from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import pandas as pd
from clip_model import MODEL_ID, ClipScorer
from PIL import Image
from scoring import CLASSES, Assessment, assess

MAX_MB = 10
ALLOWED_FORMATS = {"JPEG", "PNG", "MPO"}  # MPO = JPEG variant some phones write

DISCLAIMER = f"""
**Zero-shot demo only.** This uses CLIP (`{MODEL_ID}`) with short text descriptions: first
"is this an outdoor farm field?", then burnt / harvested / ploughed / green. It was
**not trained or validated on Punjab fields** and can be wrong in either direction (shadows,
dark soil, wet fields and burnt-looking crops fool it). It is **not evidence about any person
or field** and must not be used to accuse anyone. **Uploads are not stored**: the photo is
processed in memory, never saved or logged by this app, and Gradio's temporary copy is
deleted within a few minutes.
"""

_model: ClipScorer | None = None


def model() -> ClipScorer:
    """Load CLIP once (first request or startup)."""
    global _model
    if _model is None:
        _model = ClipScorer()
    return _model


STAGE1, STAGE2 = "1: field check", "2: field type"


def chart(a: Assessment | None) -> pd.DataFrame:
    """Bar-chart data in percent: the two stage-1 group sums, then the four stage-2 classes
    (zero when stage 1 rejected the photo, since stage 2 does not run)."""
    s1 = [a.field_prob, a.nonfield_prob] if a else [0.0, 0.0]
    s2 = [(a.scores or {}).get(k, 0.0) if a else 0.0 for k, _ in CLASSES]
    return pd.DataFrame({
        "class": ["outdoor farm field", "not a field", *(p for _, p in CLASSES)],
        "score (%)": [round(100 * v, 1) for v in s1 + s2],
        "stage": [STAGE1] * 2 + [STAGE2] * len(CLASSES),
    })


def check(image: Image.Image | None) -> tuple[str, pd.DataFrame]:
    """Gradio handler: photo -> (verdict markdown, bar-chart data)."""
    if image is None:
        return "Upload a JPG or PNG photo of a field.", chart(None)
    fmt = (getattr(image, "format", None) or "").upper()
    if fmt and fmt not in ALLOWED_FORMATS:
        return f"Please upload a JPG or PNG photo (got {fmt}).", chart(None)
    a = assess(image.convert("RGB"), model())
    return a.message, chart(a)


with gr.Blocks(title="Photo check (demo)", delete_cache=(120, 300)) as demo:
    gr.Markdown("# Photo check (demo)\nDoes a phone or drone photo look like a burnt field?")
    gr.Markdown(DISCLAIMER)
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", sources=["upload"], image_mode=None,
                           label=f"Field photo (JPG/PNG, max {MAX_MB} MB)")
            btn = gr.Button("Check photo", variant="primary")
        with gr.Column():
            verdict = gr.Markdown()
            bars = gr.BarPlot(chart(None), x="class", y="score (%)", color="stage",
                              y_lim=[0, 100], sort=None, title="Zero-shot scores",
                              x_title="", y_title="score (%)")
    btn.click(check, inp, [verdict, bars])
    inp.upload(check, inp, [verdict, bars])
    inp.clear(lambda: ("", chart(None)), None, [verdict, bars])

if __name__ == "__main__":
    model()  # load before serving so the first visitor does not wait
    demo.queue(default_concurrency_limit=2).launch(
        max_file_size=f"{MAX_MB}mb", footer_links=["gradio"])
