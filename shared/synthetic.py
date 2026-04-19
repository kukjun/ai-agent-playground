from __future__ import annotations

from dataclasses import dataclass
from random import Random


@dataclass(slots=True)
class SessionSyntheticInfo:
    session_id: str
    visit_date: str
    condition: str
    age_band: str

    def to_prompt_str(self) -> str:
        return (
            f"session_id={self.session_id}, visit_date={self.visit_date}, "
            f"condition={self.condition}, age_band={self.age_band}"
        )


def generate_random_date(rng: Random) -> str:
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    return f"2025-{month:02d}-{day:02d}"


def generate_health_value(condition: str) -> str:
    values = {
        "hypertension": "blood pressure trending mildly elevated",
        "diabetes": "glucose readings stable with occasional spikes",
        "fatigue": "energy level improved after rest",
    }
    return values.get(condition, "general wellness check-in")


def generate_session_info(session_index: int, *, seed: int = 7) -> SessionSyntheticInfo:
    rng = Random(seed + session_index)
    conditions = ["hypertension", "diabetes", "fatigue"]
    age_bands = ["20s", "30s", "40s", "50s"]
    condition = conditions[session_index % len(conditions)]
    age_band = age_bands[session_index % len(age_bands)]
    return SessionSyntheticInfo(
        session_id=f"session-{session_index:03d}",
        visit_date=generate_random_date(rng),
        condition=condition,
        age_band=age_band,
    )


def create_synthetic_prompt_with_context(text: str, session_info: SessionSyntheticInfo) -> str:
    health_value = generate_health_value(session_info.condition)
    return (
        "Rewrite the text into synthetic clinical-style content while preserving task intent and session consistency.\n"
        f"Session context: {session_info.to_prompt_str()}\n"
        f"Reference health signal: {health_value}\n"
        f"Original text: {text}"
    )
