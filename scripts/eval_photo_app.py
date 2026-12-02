"""Evaluate the photo-check demo on labelled photos, if there are any.

Put photos in ``photo_app/eval/<class>/`` with ``<class>`` one of
burnt, stubble, ploughed, green, not_field. Then run (needs photo_app/requirements.txt):

    python scripts/eval_photo_app.py

Prints accuracy, the confusion matrix (rows = true class, columns = predicted;
predicted not_field = stage 1 said "can't assess") and the
likelihood band per true class. With no labelled photos it prints a note and does nothing.
Photos in photo_app/eval/ are git-ignored; nothing is written.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "photo_app"))

from scoring import KEYS as CLASS_KEYS  # noqa: E402
from scoring import NOT_FIELD, assess  # noqa: E402

IMAGE_EXT = {".jpg", ".jpeg", ".png"}
BANDS = ["Low", "Medium", "High", "-"]
KEYS = [*CLASS_KEYS, NOT_FIELD]  # eval folders; not_field = stage-1 rejection


def find_photos(eval_dir: Path) -> list[tuple[Path, str]]:
    """(photo path, true class) for every JPG/PNG in ``eval_dir/<class>/``."""
    out = []
    for key in KEYS:
        d = eval_dir / key
        if d.is_dir():
            out += [(p, key) for p in sorted(d.iterdir())
                    if p.is_file() and p.suffix.lower() in IMAGE_EXT]
    return out


def report(results: list[tuple[str, str, str | None]]) -> str:
    """Text report from (true class, predicted class, band) triples."""
    n = len(results)
    acc = sum(t == p for t, p, _ in results) / n
    w = max(len(k) for k in KEYS) + 2
    lines = [f"photos: {n}   accuracy (top class): {acc:.1%}", "",
             "confusion matrix (rows = true, columns = predicted)",
             " " * w + "".join(f"{k:>{w}}" for k in KEYS)]
    for t in KEYS:
        row = [sum(1 for tt, pp, _ in results if tt == t and pp == k) for k in KEYS]
        lines.append(f"{t:<{w}}" + "".join(f"{c:>{w}}" for c in row))
    lines += ["", "likelihood band per true class ('-' = can't assess)",
              " " * w + "".join(f"{b:>{w}}" for b in BANDS)]
    for t in KEYS:
        row = [sum(1 for tt, _, b in results if tt == t and (b or "-") == bb) for bb in BANDS]
        lines.append(f"{t:<{w}}" + "".join(f"{c:>{w}}" for c in row))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval-dir", type=Path, default=ROOT / "photo_app" / "eval")
    args = ap.parse_args(argv)
    photos = find_photos(args.eval_dir)
    if not photos:
        print(f"No labelled photos in {args.eval_dir}/<class>/ "
              f"(classes: {', '.join(KEYS)}): nothing to do.")
        return 0

    from clip_model import ClipScorer  # heavy import only when there is work
    from PIL import Image

    model = ClipScorer()
    results = []
    for path, true in photos:
        with Image.open(path) as im:
            a = assess(im.convert("RGB"), model)
        results.append((true, a.top, a.band))
    print(report(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
