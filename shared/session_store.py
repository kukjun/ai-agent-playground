from __future__ import annotations

from collections import defaultdict


class InMemorySessionStore:
    def __init__(self) -> None:
        self._messages: dict[str, list[dict[str, str]]] = defaultdict(list)

    def get(self, session_id: str) -> list[dict[str, str]]:
        return list(self._messages[session_id])

    def append(self, session_id: str, *messages: dict[str, str]) -> None:
        self._messages[session_id].extend(messages)

    def clear(self, session_id: str) -> None:
        self._messages.pop(session_id, None)
