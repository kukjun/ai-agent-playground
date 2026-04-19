from __future__ import annotations

from typing import Sequence

from runtime.contracts import ChatMessage


def route_health_topics(user_input: str) -> list[str]:
    text = user_input.lower()
    selected: list[str] = []
    if any(keyword in text for keyword in ("exercise", "workout", "run", "fitness")):
        selected.append("exercise")
    if any(keyword in text for keyword in ("diet", "meal", "nutrition", "food")):
        selected.append("diet")
    if any(keyword in text for keyword in ("sleep", "stress", "headache", "health", "pain")):
        selected.append("health")
    if not selected:
        selected.append("health")
    return selected


def exercise_specialist(user_input: str, history: Sequence[ChatMessage]) -> str:
    _ = history
    return (
        "Recommend 20-30 minutes of low-impact movement, warm-up first, "
        "and increase intensity only if symptoms do not worsen."
    )


def diet_specialist(user_input: str, history: Sequence[ChatMessage]) -> str:
    _ = user_input, history
    return "Prioritize hydration, balanced meals with protein and fiber, and avoid aggressive restriction."


def health_specialist(user_input: str, history: Sequence[ChatMessage]) -> str:
    prior_turns = len(history)
    return (
        "Watch for red-flag symptoms, pace recovery, and seek clinician advice if symptoms escalate. "
        f"Session context contained {prior_turns} prior messages."
    )
