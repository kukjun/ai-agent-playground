from __future__ import annotations

from collections import defaultdict

from runtime.contracts import ChatMessage


class InMemorySessionStore:
    def __init__(self) -> None:
        self._messages: dict[str, list[ChatMessage]] = defaultdict(list)

    def get(self, session_id: str) -> list[ChatMessage]:
        return list(self._messages[session_id])

    def append(self, session_id: str, *messages: ChatMessage) -> None:
        self._messages[session_id].extend(messages)

    def replace(self, session_id: str, messages: list[ChatMessage]) -> None:
        self._messages[session_id] = list(messages)

    def clear(self, session_id: str) -> None:
        self._messages.pop(session_id, None)
