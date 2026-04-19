from __future__ import annotations

from components.agents.tool_enabled import ToolEnabledAgent
from components.parts.tools import time_tool_definition
from runtime.contracts import AssistantTurn, ChatMessage, ToolCall


class FakeToolCallingModel:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages, *, tools=(), metadata=None):
        self.calls += 1
        if self.calls == 1:
            assert tools
            return AssistantTurn(
                content="",
                tool_calls=[ToolCall(name="get_current_time", arguments={"city": "Seoul"}, call_id="call-1")],
            )
        assert any(message.role == "tool" for message in messages)
        return AssistantTurn(content="The current time in Seoul was retrieved successfully.")


def test_tool_enabled_agent_executes_tool_calls() -> None:
    agent = ToolEnabledAgent(
        name="clock_agent",
        system_prompt="Use tools for time questions.",
        model=FakeToolCallingModel(),
        tools=[time_tool_definition()],
    )

    response = agent.run("What time is it in Seoul?")

    assert "retrieved successfully" in response.output_text
    assert len(response.turns) == 2
