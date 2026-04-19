from __future__ import annotations

from runtime.contracts import StreamEvent


def text_delta_event(agent_name: str, content: str) -> StreamEvent:
    return StreamEvent(event="text_delta", data={"agent": agent_name, "content": content})


def tool_call_event(agent_name: str, tool_name: str) -> StreamEvent:
    return StreamEvent(event="tool_call", data={"agent": agent_name, "tool": tool_name})


def completed_event(agent_name: str, output_text: str) -> StreamEvent:
    return StreamEvent(event="completed", data={"agent": agent_name, "output_text": output_text})
