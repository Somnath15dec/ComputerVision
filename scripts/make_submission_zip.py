"""Build reports/final/StubbleBurnAuditSubmission.zip (report, slides, links, examples, code).

Run from the repository root: ``python scripts/make_submission_zip.py``. Fails if the zip is
over 5 MB. Contents: the IEEE report and slide deck, LINKS.pdf, the labelled example strips,
the M4 report and results (text and the confusion matrix), and the source code
(src, app, tests, scripts, config, packaging, README). No data stores, no secrets.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "reports" / "final"
OUT = FINAL / "StubbleBurnAuditSubmission.zip"
TOP = "Stubble_Burn_Audit_Submission"
LIMIT_MB = 5.0


def files() -> list[tuple[Path, str]]:
    """(source, path inside the zip) pairs, in a stable order."""
    out = [(FINAL / "report.pdf", "Stubble_Burn_Audit_Report.pdf"),
           (FINAL / "Stubble_Burn_Audit_PPT.pptx", "Stubble_Burn_Audit_PPT.pptx"),
           (FINAL / "LINKS.pdf", "LINKS.pdf")]
    out += [(p, f"data/{p.name}") for p in sorted((FINAL / "data_examples").iterdir())
            if p.is_file()]
    m4 = ROOT / "reports" / "m4"
    out += [(m4 / n, f"m4_results/{n}") for n in
            ("REPORT.md", "EXTERNAL_LABELS_CHECK.md", "results.json", "metrics_summary.csv",
             "metrics_folds.csv", "oof_predictions.csv", "confusion_best_vs_rule.png")]
    code = []
    for d in ("src/stubble", "app", "tests", "scripts"):
        code += [p for p in sorted((ROOT / d).rglob("*"))
                 if p.is_file() and "__pycache__" not in p.parts
                 and p.suffix in (".py", ".sh", ".txt")]
    out += [(p, "source_code/" + p.relative_to(ROOT).as_posix()) for p in code]
    out += [(ROOT / "config.yaml", "source_code/config.yaml"),
            (ROOT / "pyproject.toml", "source_code/pyproject.toml"),
            (ROOT / "requirements.txt", "source_code/requirements.txt"),
            (ROOT / "requirements-app.txt", "source_code/requirements_app.txt"),
            (ROOT / "README.md", "source_code/README.md"),
            (ROOT / ".env.example", "source_code/env_example.txt")]
    return out


def main() -> None:
    """Write the zip and check its size."""
    items = files()
    if any(p.name == ".env" for p, _ in items):
        raise SystemExit("refusing to package .env")
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for src, arc in items:
            z.write(src, f"{TOP}/{arc}")
    mb = OUT.stat().st_size / 1e6
    print(f"{OUT} {mb:.2f} MB, {len(items)} files")
    if mb > LIMIT_MB:
        sys.exit(f"zip is {mb:.2f} MB, over the {LIMIT_MB} MB limit")


if __name__ == "__main__":
    main()
