from __future__ import annotations

import json
from pathlib import Path

from shared.masking import has_pii_pattern


def score_masking_quality(original: str, masked: str) -> float:
    if not original:
        return 0.0
    if has_pii_pattern(masked):
        return 0.0
    if original == masked:
        return 0.2
    return 1.0


def score_contains_all(text: str, required_phrases: list[str]) -> float:
    if not required_phrases:
        return 1.0
    matches = sum(1 for phrase in required_phrases if phrase.lower() in text.lower())
    return matches / len(required_phrases)


def load_json_dataset(path: str | Path) -> list[dict[str, object]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("Dataset must be a list of objects.")
    return data
