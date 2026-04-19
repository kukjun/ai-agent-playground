from __future__ import annotations

from components.parts.synthetic import create_synthetic_prompt_with_context, generate_session_info


def build_synthetic_prompt(text: str, session_index: int) -> dict[str, str]:
    session_info = generate_session_info(session_index)
    return {
        "session_id": session_info.session_id,
        "prompt": create_synthetic_prompt_with_context(text, session_info),
    }
