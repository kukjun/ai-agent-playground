from __future__ import annotations

from components.agents.tool_enabled import ToolEnabledAgent
from components.parts.tools import time_tool_definition, weather_tool_definition
from runtime.contracts import ChatModel
from runtime.sessions import InMemorySessionStore


class WeatherTimeAgent(ToolEnabledAgent):
    def __init__(self, model: ChatModel, *, sessions: InMemorySessionStore | None = None) -> None:
        super().__init__(
            name="weather_time_agent",
            system_prompt=(
                "You answer questions about time and weather. "
                "Always use tools for factual weather or time lookups."
            ),
            model=model,
            tools=[weather_tool_definition(), time_tool_definition()],
            sessions=sessions,
        )
