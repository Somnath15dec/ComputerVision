"""Zero-shot photo check: prompts, two-stage logic and likelihood band (no torch / gradio).

Stage 1 asks whether the photo is an outdoor farm field: softmax over a group of field
prompts and a group of non-field prompts, summed per group. It passes only if the field group
wins and has at least ``FIELD_MIN``. Stage 2 (only after a pass) scores the four field classes
and turns the burnt share into a Low / Medium / High band.

The model is anything that maps (image, prompts) to one probability per prompt, so this logic
is tested with a dummy model and the CLIP wrapper in ``clip_model.py`` stays thin.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

# Stage 1: is it an outdoor farm field?
FIELD_PROMPTS: list[str] = [
    "a photo of an agricultural field",
    "farmland seen from above",
    "a crop field outdoors",
]
NONFIELD_PROMPTS: list[str] = [
    "a chart or graph",
    "a screenshot of a computer screen",
    "a document or text",
    "an indoor room",
    "a person or selfie",
    "a road or street",
    "a building",
    "a satellite radar image",
    "a map",
]
GATE_PROMPTS: list[str] = FIELD_PROMPTS + NONFIELD_PROMPTS
FIELD_MIN = 0.6

# Stage 2: (class key, CLIP prompt). Order = bar chart order.
CLASSES: list[tuple[str, str]] = [
    ("burnt", "burnt field with black ash"),
    ("stubble", "harvested field with straw stubble"),
    ("ploughed", "freshly ploughed brown soil"),
    ("green", "green crop field"),
]
KEYS: list[str] = [k for k, _ in CLASSES]
PROMPTS: list[str] = [p for _, p in CLASSES]
BURNT = "burnt"
NOT_FIELD = "not_field"  # label used for a stage-1 rejection (eval folders, confusion matrix)

# Band thresholds on the burnt share among the four field classes. With four classes a share
# of 0.25 means "no preference", so Low is below chance, High is a clear majority.
MEDIUM_FROM = 0.25
HIGH_FROM = 0.50

CANT_ASSESS = "Can't assess: please upload a photo of a field."

Model = Callable[[object, Sequence[str]], Sequence[float]]


@dataclass(frozen=True)
class Assessment:
    """Result of one photo."""

    field_prob: float  # stage 1: summed probability of the field prompts
    nonfield_prob: float  # stage 1: summed probability of the non-field prompts
    is_field: bool  # stage 1 passed
    scores: dict[str, float] | None  # stage 2 class probabilities; None if stage 1 failed
    top: str  # winning stage-2 class, or NOT_FIELD
    burnt_share: float | None  # burnt / sum of the four classes; None if stage 1 failed
    band: str | None  # "Low" / "Medium" / "High"; None if stage 1 failed
    message: str


def _normalise(probs: Sequence[float], n: int) -> list[float]:
    if len(probs) != n:
        raise ValueError(f"expected {n} scores, got {len(probs)}")
    total = float(sum(probs))
    if total <= 0:
        raise ValueError("scores must have a positive sum")
    return [float(p) / total for p in probs]


def gate(probs: Sequence[float]) -> tuple[float, float, bool]:
    """Stage 1 from one probability per ``GATE_PROMPTS``: (field, non-field, passed)."""
    p = _normalise(probs, len(GATE_PROMPTS))
    field = sum(p[: len(FIELD_PROMPTS)])
    nonfield = sum(p[len(FIELD_PROMPTS):])
    return field, nonfield, field > nonfield and field >= FIELD_MIN


def band_for(burnt_share: float) -> str:
    """Likelihood band (Low / Medium / High) for a burnt share in [0, 1]."""
    if not 0.0 <= burnt_share <= 1.0:
        raise ValueError(f"burnt share must be in [0, 1], got {burnt_share}")
    if burnt_share >= HIGH_FROM:
        return "High"
    if burnt_share >= MEDIUM_FROM:
        return "Medium"
    return "Low"


def assess_scores(gate_probs: Sequence[float],
                  class_probs: Sequence[float] | None) -> Assessment:
    """Assessment from stage-1 probabilities and (if stage 1 passed) stage-2 probabilities."""
    field, nonfield, ok = gate(gate_probs)
    if not ok:
        return Assessment(field, nonfield, False, None, NOT_FIELD, None, None, CANT_ASSESS)
    if class_probs is None:
        raise ValueError("stage 1 passed: stage-2 scores are required")
    scores = dict(zip(KEYS, _normalise(class_probs, len(KEYS)), strict=True))
    top = max(KEYS, key=lambda k: scores[k])
    share = scores[BURNT]  # already normalised over the four field classes
    band = band_for(share)
    msg = (f"Likelihood that this field is burnt: **{band}** "
           f"(burnt share {share:.0%}; closest description: \"{dict(CLASSES)[top]}\"; "
           f"field check {field:.0%}).")
    return Assessment(field, nonfield, True, scores, top, share, band, msg)


def assess(image: object, model: Model) -> Assessment:
    """Run stage 1 and, only if it passes, stage 2 on ``image``."""
    g = list(model(image, GATE_PROMPTS))
    if not gate(g)[2]:
        return assess_scores(g, None)
    return assess_scores(g, list(model(image, PROMPTS)))
