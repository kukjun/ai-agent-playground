from __future__ import annotations

from agents.multi.health_support_agent import HealthSupportMultiAgent


def test_health_support_routes_to_relevant_specialists() -> None:
    agent = HealthSupportMultiAgent()

    response = agent.run("I need advice on exercise and diet while recovering from fatigue.")

    route = response.metadata["route"]
    assert "exercise" in route
    assert "diet" in route
