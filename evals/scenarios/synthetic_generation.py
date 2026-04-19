from __future__ import annotations

from components.parts.synthetic import create_synthetic_prompt_with_context, generate_session_info
from evals.judges.quality import score_contains_all


def evaluate_synthetic_prompt(text: str, session_index: int) -> dict[str, object]:
    session_info = generate_session_info(session_index)
    prompt = create_synthetic_prompt_with_context(text, session_info)
    score = score_contains_all(prompt, [session_info.session_id, session_info.condition, session_info.age_band])
    return {"prompt": prompt, "session": session_info, "score": score}
