"""Photo-check demo (photo_app/): prompts, band logic, not-a-field path. No torch / gradio."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "photo_app" / "scoring.py").exists():  # e.g. the submission zip has no photo_app/
    pytest.skip("photo_app/ not present", allow_module_level=True)
sys.path.insert(0, str(ROOT / "photo_app"))

import scoring  # noqa: E402


def dummy_model(probs):
    """A stand-in for CLIP that returns fixed probabilities and checks the prompts."""
    def model(image, prompts):
        assert list(prompts) == scoring.PROMPTS
        return probs
    return model


def test_prompt_list():
    assert scoring.PROMPTS == [
        "burnt field with black ash",
        "harvested field with straw stubble",
        "freshly ploughed brown soil",
        "green crop field",
        "not a farm field",
    ]
    assert scoring.KEYS == ["burnt", "stubble", "ploughed", "green", "not_field"]
    assert scoring.FARM_KEYS == ["burnt", "stubble", "ploughed", "green"]


@pytest.mark.parametrize(("share", "band"), [
    (0.0, "Low"), (0.249, "Low"), (0.25, "Medium"), (0.499, "Medium"),
    (0.5, "High"), (1.0, "High"),
])
def test_band_thresholds(share, band):
    assert scoring.band_for(share) == band


def test_band_rejects_out_of_range():
    with pytest.raises(ValueError):
        scoring.band_for(1.2)


def test_burnt_share_ignores_not_a_field():
    # burnt 0.2 of the 0.4 farm mass -> share 0.5 although burnt is only ~21 % overall
    a = scoring.assess_scores([0.2, 0.1, 0.05, 0.05, 0.19])
    assert a.top == "burnt"
    assert a.burnt_share == pytest.approx(0.5)
    assert a.band == "High"


def test_bands_from_dummy_model():
    assert scoring.assess(None, dummy_model([0.7, 0.1, 0.1, 0.05, 0.05])).band == "High"
    assert scoring.assess(None, dummy_model([0.3, 0.4, 0.1, 0.1, 0.1])).band == "Medium"
    a = scoring.assess(None, dummy_model([0.05, 0.1, 0.2, 0.6, 0.05]))
    assert (a.band, a.top) == ("Low", "green")
    assert "Low" in a.message


def test_not_a_farm_field_path():
    a = scoring.assess(None, dummy_model([0.3, 0.1, 0.1, 0.1, 0.4]))
    assert a.top == "not_field"
    assert a.band is None and a.burnt_share is None
    assert a.message == "Can't assess: please upload a photo of a field."
    assert set(a.scores) == set(scoring.KEYS)  # chart still gets all five scores


def test_scores_normalised_and_validated():
    a = scoring.assess_scores([2, 1, 1, 0, 0])  # logits-like input is renormalised
    assert sum(a.scores.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        scoring.assess_scores([0.5, 0.5])
    with pytest.raises(ValueError):
        scoring.assess_scores([0, 0, 0, 0, 0])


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
    (tmp_path / "burnt").mkdir()
    (tmp_path / "burnt" / "a.JPG").write_bytes(b"")
    (tmp_path / "burnt" / "notes.txt").write_text("x")
    (tmp_path / "unknown_class").mkdir()
    (tmp_path / "unknown_class" / "b.png").write_bytes(b"")
    assert ev.find_photos(tmp_path) == [(tmp_path / "burnt" / "a.JPG", "burnt")]
    txt = ev.report([("burnt", "burnt", "High"), ("green", "burnt", "Medium"),
                     ("not_field", "not_field", None)])
    assert "accuracy (top class): 66.7%" in txt
