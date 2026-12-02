"""Photo-check demo (photo_app/): prompts, two-stage logic, band logic.

The logic tests use a dummy model (no torch / gradio). The real-image regression tests run
CLIP and are skipped unless ``transformers`` is installed (photo_app/requirements.txt).
"""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "photo_app" / "scoring.py").exists():  # e.g. the submission zip has no photo_app/
    pytest.skip("photo_app/ not present", allow_module_level=True)
sys.path.insert(0, str(ROOT / "photo_app"))

import scoring  # noqa: E402

N_FIELD = len(scoring.FIELD_PROMPTS)
N_NON = len(scoring.NONFIELD_PROMPTS)


def gate_probs(field: float) -> list[float]:
    """Stage-1 probabilities with the field group summing to ``field``."""
    return [field / N_FIELD] * N_FIELD + [(1 - field) / N_NON] * N_NON


def dummy_model(field: float, classes: list[float] | None = None):
    """Stand-in for CLIP: fixed stage-1 / stage-2 probabilities; records the calls."""
    calls = []

    def model(image, prompts):
        calls.append(list(prompts))
        if list(prompts) == scoring.GATE_PROMPTS:
            return gate_probs(field)
        assert list(prompts) == scoring.PROMPTS
        return classes
    model.calls = calls
    return model


def test_prompt_lists():
    assert scoring.FIELD_PROMPTS == [
        "a photo of an agricultural field", "farmland seen from above", "a crop field outdoors"]
    assert scoring.NONFIELD_PROMPTS == [
        "a chart or graph", "a screenshot of a computer screen", "a document or text",
        "an indoor room", "a person or selfie", "a road or street", "a building",
        "a satellite radar image", "a map"]
    assert scoring.PROMPTS == [
        "burnt field with black ash", "harvested field with straw stubble",
        "freshly ploughed brown soil", "green crop field"]
    assert scoring.KEYS == ["burnt", "stubble", "ploughed", "green"]
    assert scoring.FIELD_MIN == 0.6


@pytest.mark.parametrize(("field", "ok"), [
    (0.0, False), (0.45, False), (0.55, False), (0.599, False), (0.6, True), (0.95, True)])
def test_gate_threshold(field, ok):
    f, nf, passed = scoring.gate(gate_probs(field))
    assert f == pytest.approx(field) and nf == pytest.approx(1 - field)
    assert passed is ok


def test_gate_sums_groups():
    # one strong non-field prompt beats three weak field prompts
    p = [0.1, 0.1, 0.1, 0.7] + [0.0] * (N_NON - 1)
    f, nf, ok = scoring.gate(p)
    assert (f, nf, ok) == (pytest.approx(0.3), pytest.approx(0.7), False)


@pytest.mark.parametrize(("share", "band"), [
    (0.0, "Low"), (0.249, "Low"), (0.25, "Medium"), (0.499, "Medium"),
    (0.5, "High"), (1.0, "High")])
def test_band_thresholds(share, band):
    assert scoring.band_for(share) == band


def test_band_rejects_out_of_range():
    with pytest.raises(ValueError):
        scoring.band_for(1.2)


def test_bands_from_dummy_model():
    assert scoring.assess(None, dummy_model(0.9, [0.7, 0.1, 0.1, 0.1])).band == "High"
    assert scoring.assess(None, dummy_model(0.9, [0.3, 0.5, 0.1, 0.1])).band == "Medium"
    a = scoring.assess(None, dummy_model(0.9, [0.05, 0.15, 0.2, 0.6]))
    assert (a.band, a.top, a.is_field) == ("Low", "green", True)
    assert a.burnt_share == pytest.approx(0.05)
    assert "Low" in a.message


@pytest.mark.parametrize("field", [0.3, 0.59])
def test_not_a_field_skips_stage_two(field):
    m = dummy_model(field, classes=None)  # stage 2 would fail if it ran
    a = scoring.assess(None, m)
    assert m.calls == [scoring.GATE_PROMPTS]
    assert a.message == "Can't assess: please upload a photo of a field."
    assert (a.is_field, a.top, a.band, a.scores, a.burnt_share) == (
        False, scoring.NOT_FIELD, None, None, None)
    assert a.field_prob == pytest.approx(field)


def test_field_runs_both_stages():
    m = dummy_model(0.8, [0.25, 0.25, 0.25, 0.25])
    a = scoring.assess(None, m)
    assert m.calls == [scoring.GATE_PROMPTS, scoring.PROMPTS]
    assert a.is_field and a.band == "Medium"


def test_scores_validated():
    a = scoring.assess_scores(gate_probs(0.9), [2, 1, 1, 0])  # renormalised
    assert sum(a.scores.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        scoring.assess_scores([0.5, 0.5], None)
    with pytest.raises(ValueError):
        scoring.assess_scores(gate_probs(0.9), None)
    with pytest.raises(ValueError):
        scoring.assess_scores(gate_probs(0.9), [0, 0, 0, 0])


# --- real CLIP on project figures that passed as "fields" before the two-stage check -------

REGRESSION_IMAGES = [
    "reports/m4/confusion_best_vs_rule.png",  # confusion-matrix plot: was "High" burnt
    "reports/m1/s1_vh_db.png",  # Sentinel-1 SAR image: was "Medium" burnt
]


@pytest.fixture(scope="module")
def clip():
    pytest.importorskip("transformers")
    from clip_model import ClipScorer
    return ClipScorer()


@pytest.mark.parametrize("rel", REGRESSION_IMAGES)
def test_non_field_figures_cant_be_assessed(clip, rel):
    from PIL import Image
    with Image.open(ROOT / rel) as im:
        a = scoring.assess(im.convert("RGB"), clip)
    assert a.message == scoring.CANT_ASSESS, (rel, a.field_prob)


# --- eval script ----------------------------------------------------------------------------

def _eval_module():
    spec = importlib.util.spec_from_file_location(
        "eval_photo_app", ROOT / "scripts" / "eval_photo_app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_does_nothing_without_photos(tmp_path, capsys):
    ev = _eval_module()
    assert ev.main(["--eval-dir", str(tmp_path)]) == 0
    assert "nothing to do" in capsys.readouterr().out


def test_eval_finds_photos_and_reports(tmp_path):
    ev = _eval_module()
    assert ev.KEYS == ["burnt", "stubble", "ploughed", "green", "not_field"]
    for d in ("burnt", "not_field", "unknown_class"):
        (tmp_path / d).mkdir()
    (tmp_path / "burnt" / "a.JPG").write_bytes(b"")
    (tmp_path / "burnt" / "notes.txt").write_text("x")
    (tmp_path / "not_field" / "c.png").write_bytes(b"")
    (tmp_path / "unknown_class" / "b.png").write_bytes(b"")
    assert ev.find_photos(tmp_path) == [(tmp_path / "burnt" / "a.JPG", "burnt"),
                                        (tmp_path / "not_field" / "c.png", "not_field")]
    txt = ev.report([("burnt", "burnt", "High"), ("green", "burnt", "Medium"),
                     ("not_field", "not_field", None)])
    assert "accuracy (top class): 66.7%" in txt
