from __future__ import annotations

from components.parts.masking import mask_text
from evals.judges.quality import score_masking_quality


def evaluate_privacy_masking(text: str) -> dict[str, object]:
    masked = mask_text(text)
    return {
        "original": text,
        "masked": masked,
        "score": score_masking_quality(text, masked),
    }
