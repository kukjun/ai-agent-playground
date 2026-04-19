from __future__ import annotations

from runtime.contracts import ChatMessage
from runtime.sessions import InMemorySessionStore


def test_session_store_appends_and_reads_messages() -> None:
    store = InMemorySessionStore()
    store.append("thread-1", ChatMessage(role="user", content="hello"))

    messages = store.get("thread-1")

    assert len(messages) == 1
    assert messages[0].content == "hello"
