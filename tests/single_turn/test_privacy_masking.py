from __future__ import annotations

from use_cases.privacy_masking import run_privacy_masking


def test_privacy_masking_masks_known_patterns() -> None:
    result = run_privacy_masking("Reach me at alice@example.com or 010-1234-5678.")

    assert "[EMAIL]" in result["masked_text"]
    assert "[PHONE]" in result["masked_text"]
