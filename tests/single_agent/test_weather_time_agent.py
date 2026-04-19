from __future__ import annotations

from agents.single.weather_time_agent import WeatherTimeAgent
from runtime.contracts import AssistantTurn, ToolCall


class FakeWeatherTimeModel:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages, *, tools=(), metadata=None):
        self.calls += 1
        if self.calls == 1:
            return AssistantTurn(
                content="",
                tool_calls=[ToolCall(name="get_weather", arguments={"city": "Seoul"}, call_id="call-weather")],
            )
        return AssistantTurn(content="The weather in Seoul is sunny, 23°C with light wind.")


def test_weather_time_agent_uses_weather_tool() -> None:
    agent = WeatherTimeAgent(FakeWeatherTimeModel())

    response = agent.run("What's the weather in Seoul?")

    assert "Seoul" in response.output_text
