"""Zero-shot photo check: prompts, likelihood band and verdict (no torch / gradio imports).

The model is anything that maps (image, prompts) to one probability per prompt, so the logic
here is tested with a dummy model and the CLIP wrapper in ``app.py`` stays thin.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

# (class key, CLIP prompt). Order is the order of the bar chart and of the eval folders.
CLASSES: list[tuple[str, str]] = [
    ("burnt", "burnt field with black ash"),
    ("stubble", "harvested field with straw stubble"),
    ("ploughed", "freshly ploughed brown soil"),
    ("green", "green crop field"),
    ("not_field", "not a farm field"),
]
KEYS: list[str] = [k for k, _ in CLASSES]
PROMPTS: list[str] = [p for _, p in CLASSES]
BURNT, NOT_FIELD = "burnt", "not_field"
FARM_KEYS: list[str] = [k for k in KEYS if k != NOT_FIELD]

# Band thresholds on the burnt share among the four farm-field classes. With four classes a
# share of 0.25 means "no preference", so Low is below chance, High is a clear majority.
MEDIUM_FROM = 0.25
HIGH_FROM = 0.50

CANT_ASSESS = "Can't assess: please upload a photo of a field."

Model = Callable[[object, Sequence[str]], Sequence[float]]


@dataclass(frozen=True)
class Assessment:
    """Result of one photo: per-class scores, the winning class, band and message."""

    scores: dict[str, float]  # class key -> probability (sums to 1 over all five)
    top: str  # winning class key
    burnt_share: float | None  # burnt / (sum of farm classes); None when not a field
    band: str | None  # "Low" / "Medium" / "High"; None when not a field
    message: str


def band_for(burnt_share: float) -> str:
    """Likelihood band (Low / Medium / High) for a burnt share in [0, 1]."""
    if not 0.0 <= burnt_share <= 1.0:
        raise ValueError(f"burnt share must be in [0, 1], got {burnt_share}")
    if burnt_share >= HIGH_FROM:
        return "High"
    if burnt_share >= MEDIUM_FROM:
        return "Medium"
    return "Low"


def burnt_share(scores: dict[str, float]) -> float:
    """Burnt score relative to the other farm-field classes (not-a-field left out)."""
    farm = sum(scores[k] for k in FARM_KEYS)
    return scores[BURNT] / farm if farm > 0 else 0.0


def assess_scores(probs: Sequence[float]) -> Assessment:
    """Turn one probability per prompt (in ``PROMPTS`` order) into an assessment."""
    if len(probs) != len(KEYS):
        raise ValueError(f"expected {len(KEYS)} scores, got {len(probs)}")
    total = float(sum(probs))
    if total <= 0:
        raise ValueError("scores must have a positive sum")
    scores = {k: float(p) / total for k, p in zip(KEYS, probs, strict=True)}
    top = max(KEYS, key=lambda k: scores[k])
    if top == NOT_FIELD:
        return Assessment(scores, top, None, None, CANT_ASSESS)
    share = burnt_share(scores)
    band = band_for(share)
    msg = (f"Likelihood that this field is burnt: **{band}** "
           f"(burnt share among field classes {share:.0%}; closest description: "
           f"\"{dict(CLASSES)[top]}\").")
    return Assessment(scores, top, share, band, msg)


def assess(image: object, model: Model) -> Assessment:
    """Score ``image`` with ``model`` on all prompts and assess the result."""
    return assess_scores(model(image, PROMPTS))
