from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(slots=True)
class OpenAIProviderConfig:
    api_key: str | None
    model: str
    base_url: str | None = None
    embedding_model: str | None = None

    @classmethod
    def from_env(cls) -> "OpenAIProviderConfig":
        return cls(
            api_key=os.getenv("OPENAI_API_KEY"),
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            base_url=os.getenv("OPENAI_BASE_URL"),
            embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL"),
        )

    def require_api_key(self) -> str:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required to create an OpenAI client.")
        return self.api_key
