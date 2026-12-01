"""Inter- and intra-labeller agreement on the r3 re-test items.

Three label sets for the same items (the frozen r3 manifest, first showings, same display):

* ``labeller1_final``: the primary labeller's final label (after r1 / r2; the labels v1 value);
* ``labeller1_r3``: the primary labeller's blind r3 re-test label;
* ``<labeller>`` (default ``labeller2``): a second labeller's blind label, from that labeller's
  own store (``labels_<id>.sqlite``), saved in the same round.

For every pair: n, raw agreement, Cohen's kappa (3 classes) and burnt-vs-not kappa (pairs with
an unsure dropped), each with a 95 % percentile bootstrap interval over items, the confusion
table and the burnt rate of each set. Nothing here writes to a label store or to labels v1.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from stubble.config import Config
from stubble.labelling.blind import cohen_kappa
from stubble.labelling.review import manifest_path, round_rows
from stubble.labelling.store import check_labeller, latest_labels
from stubble.provenance import code_version


def _boot(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> list[float] | None:
    if len(a) < 5:
        return None
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        k = cohen_kappa(a[i].tolist(), b[i].tolist())
        if k is not None:
            ks.append(k)
    return ([round(float(np.percentile(ks, 2.5)), 3), round(float(np.percentile(ks, 97.5)), 3)]
            if ks else None)


def pair_stats(a: pd.Series, b: pd.Series) -> dict[str, Any]:
    """Agreement statistics for two aligned label series (NaN = not labelled, dropped)."""
    m = pd.DataFrame({"a": a, "b": b}).dropna()
    out: dict[str, Any] = {"n": len(m)}
    if m.empty:
        return out
    x, y = m.a.to_numpy(), m.b.to_numpy()
    k = cohen_kappa(x.tolist(), y.tolist())
    out.update({"agreement": round(float((x == y).mean()), 3),
                "kappa": None if k is None else round(k, 3), "kappa_ci95": _boot(x, y)})
    bn = m[(m.a != "unsure") & (m.b != "unsure")]
    xb, yb = (bn.a == "burnt").astype(str).to_numpy(), (bn.b == "burnt").astype(str).to_numpy()
    kb = cohen_kappa(xb.tolist(), yb.tolist()) if len(bn) else None
    out["burnt_vs_not"] = {"n": len(bn),
                           "agreement": round(float((xb == yb).mean()), 3) if len(bn) else None,
                           "kappa": None if kb is None else round(kb, 3),
                           "kappa_ci95": _boot(xb, yb)}
    out["confusion"] = pd.crosstab(m.a, m.b).to_dict(orient="index")
    return out


def labeller_agreement(cfg: Config, labeller: str = "labeller2") -> dict[str, Any]:
    """Pairwise agreement between labeller1-final, labeller1-r3 and ``labeller``."""
    lab = check_labeller(labeller)
    if lab is None:
        raise ValueError("give the id of a second labeller, e.g. labeller2")
    rnd = cfg.labelling.retest_rounds[-1]
    man = json.loads(manifest_path(cfg, rnd).read_text("utf-8"))
    ids = [e["sample_id"] for e in man["entries"] if int(e["pass"]) == 1]
    fin = latest_labels(cfg, 1).set_index("sample_id").label_3
    r1 = round_rows(cfg, rnd)
    r1 = r1[r1["pass"] == 1].set_index("sample_id").label_3
    r2 = round_rows(cfg, rnd, lab)
    r2 = r2[r2["pass"] == 1].set_index("sample_id").label_3 if len(r2) else pd.Series(
        dtype=object)
    sets = {"labeller1_final": fin.reindex(ids), "labeller1_r3": r1.reindex(ids),
            lab: r2.reindex(ids)}
    out: dict[str, Any] = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_version": code_version(), "round": rnd, "n_items": len(ids),
        "labelled": {k: int(v.notna().sum()) for k, v in sets.items()},
        "burnt_rate": {k: (round(float((v.dropna() == "burnt").mean()), 3)
                           if v.notna().any() else None) for k, v in sets.items()},
        "counts": {k: {c: int(n) for c, n in v.value_counts().items()} for k, v in sets.items()},
        "pairs": {f"{a} vs {b}": pair_stats(sets[a], sets[b])
                  for a, b in combinations(sets, 2)},
        "note": "labeller1_final vs labeller1_r3 is intra-labeller (same person, items seen up "
                "to 3 times before); the pairs with the second labeller are inter-labeller. "
                "95 % CIs: percentile bootstrap over items (2000 resamples).",
    }
    return out
