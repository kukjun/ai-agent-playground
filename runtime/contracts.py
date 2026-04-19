from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence


Role = Literal["system", "user", "assistant", "tool"]


@dataclass(slots=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    call_id: str | None = None


@dataclass(slots=True)
class ChatMessage:
    role: Role
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass(slots=True)
class ToolDefinition:
    name: str
    description: str
    parameters_schema: dict[str, Any]
    handler: Callable[..., Any]


@dataclass(slots=True)
class AssistantTurn:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass(slots=True)
class AgentResponse:
    agent_name: str
    session_id: str | None
    output_text: str
    turns: list[AssistantTurn]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StreamEvent:
    event: str
    data: dict[str, Any] = field(default_factory=dict)


class ChatModel(Protocol):
    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolDefinition] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> AssistantTurn: ...
