from __future__ import annotations

from app.engagement.service import _normalize_segment


def test_segment_normalization() -> None:
    assert _normalize_segment("Super-engaged 🔥") == "super_engaged"
    assert _normalize_segment("Hot 🟠") == "hot"
    assert _normalize_segment("Cold 🔵") == "cold"
