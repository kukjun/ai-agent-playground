from __future__ import annotations

from components.agents.multi_agent import RoutedMultiAgent
from components.parts.health import diet_specialist, exercise_specialist, health_specialist, route_health_topics
from runtime.contracts import ChatModel
from runtime.sessions import InMemorySessionStore


class HealthSupportMultiAgent(RoutedMultiAgent):
    def __init__(self, model: ChatModel | None = None, *, sessions: InMemorySessionStore | None = None) -> None:
        super().__init__(
            name="health_support_multi_agent",
            router=route_health_topics,
            specialists={
                "exercise": exercise_specialist,
                "diet": diet_specialist,
                "health": health_specialist,
            },
            model=model,
            sessions=sessions,
        )
