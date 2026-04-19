from __future__ import annotations

from agents.multi.health_support_agent import HealthSupportMultiAgent
from runtime.sessions import InMemorySessionStore


def test_health_support_multi_turn_session_persists_history() -> None:
    sessions = InMemorySessionStore()
    agent = HealthSupportMultiAgent(sessions=sessions)

    first = agent.run("I have a headache and low energy.", session_id="user-1")
    second = agent.run("Now I also need diet advice.", session_id="user-1")

    assert first.session_id == "user-1"
    assert second.session_id == "user-1"
    assert len(sessions.get("user-1")) == 4
