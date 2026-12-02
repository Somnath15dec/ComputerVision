"""A pydeck Deck whose JSON spec is built once and kept compact.

pydeck serialises with ``indent=2``: the map's 7.9 MB of polygons become a ~30 MB spec that is
re-serialised on every Streamlit rerun and sent to the browser. ``CompactDeck`` produces the same
JSON content (same keys, same values) without indentation, and remembers it, so a deck held in
``st.cache_resource`` is serialised once.
"""

from __future__ import annotations

import json

import pydeck as pdk
from pydeck.bindings.json_tools import default_serialize


class CompactDeck(pdk.Deck):
    """``pdk.Deck`` with a memoised, whitespace-free ``to_json``. Do not mutate after use."""

    def to_json(self) -> str:
        spec = getattr(self, "_compact_spec", None)
        if spec is None:
            spec = json.dumps(self, sort_keys=True, default=default_serialize,
                              separators=(",", ":"))
            self._compact_spec = spec
        return spec
