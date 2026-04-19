from __future__ import annotations

from components.parts.masking import create_masking_prompt, mask_text


def run_privacy_masking(text: str) -> dict[str, str]:
    return {
        "prompt": create_masking_prompt(text),
        "masked_text": mask_text(text),
    }
