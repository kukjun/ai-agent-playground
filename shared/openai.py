from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class OpenAISettings:
    api_key: str | None
    model: str
    base_url: str | None = None
    embedding_model: str | None = None

    @classmethod
    def from_env(cls) -> "OpenAISettings":
        return cls(
            api_key=os.getenv("OPENAI_API_KEY"),
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            base_url=os.getenv("OPENAI_BASE_URL"),
            embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL"),
        )


def get_openai_client(settings: OpenAISettings | None = None) -> Any:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("The 'openai' package is required. Run `uv sync` first.") from exc

    resolved = settings or OpenAISettings.from_env()
    if not resolved.api_key:
        raise ValueError("OPENAI_API_KEY is required.")
    return OpenAI(api_key=resolved.api_key, base_url=resolved.base_url)
