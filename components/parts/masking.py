from __future__ import annotations

import re


EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_PATTERN = re.compile(r"\b\d{2,3}-\d{3,4}-\d{4}\b")
RESIDENT_ID_PATTERN = re.compile(r"\b\d{6}-\d{7}\b")


def has_pii_pattern(text: str) -> bool:
    return any(pattern.search(text) for pattern in (EMAIL_PATTERN, PHONE_PATTERN, RESIDENT_ID_PATTERN))


def create_masking_prompt(text: str) -> str:
    return (
        "Mask personally identifiable information while keeping the clinical meaning intact.\n"
        f"Original text: {text}"
    )


def mask_text(text: str) -> str:
    masked = EMAIL_PATTERN.sub("[EMAIL]", text)
    masked = PHONE_PATTERN.sub("[PHONE]", masked)
    masked = RESIDENT_ID_PATTERN.sub("[RESIDENT_ID]", masked)
    return masked


def validate_masked_result(original: str, masked: str) -> bool:
    if not has_pii_pattern(original):
        return original == masked
    return not has_pii_pattern(masked) and masked != original
