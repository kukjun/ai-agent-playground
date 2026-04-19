from __future__ import annotations

import json
from typing import Sequence

from runtime.contracts import AgentResponse, AssistantTurn, ChatMessage, ChatModel, ToolDefinition
from runtime.sessions import InMemorySessionStore


class ToolEnabledAgent:
    def __init__(
        self,
        *,
        name: str,
        system_prompt: str,
        model: ChatModel,
        tools: Sequence[ToolDefinition],
        max_steps: int = 4,
        sessions: InMemorySessionStore | None = None,
    ) -> None:
        self.name = name
        self.system_prompt = system_prompt
        self.model = model
        self.tools = list(tools)
        self.max_steps = max_steps
        self.sessions = sessions

    def run(self, user_input: str, *, session_id: str | None = None) -> AgentResponse:
        messages: list[ChatMessage] = [ChatMessage(role="system", content=self.system_prompt)]
        if session_id and self.sessions:
            messages.extend(self.sessions.get(session_id))

        new_messages: list[ChatMessage] = [ChatMessage(role="user", content=user_input)]
        messages.extend(new_messages)
        turns: list[AssistantTurn] = []

        for _ in range(self.max_steps):
            assistant_turn = self.model.complete(
                messages,
                tools=self.tools,
                metadata={"agent": self.name, "session_id": session_id} if session_id else {"agent": self.name},
            )
            turns.append(assistant_turn)
            assistant_message = ChatMessage(
                role="assistant",
                content=assistant_turn.content,
                tool_calls=assistant_turn.tool_calls,
            )
            messages.append(assistant_message)
            new_messages.append(assistant_message)

            if not assistant_turn.tool_calls:
                if session_id and self.sessions:
                    self.sessions.append(session_id, *new_messages)
                return AgentResponse(
                    agent_name=self.name,
                    session_id=session_id,
                    output_text=assistant_turn.content,
                    turns=turns,
                )

            for tool_call in assistant_turn.tool_calls:
                tool = self._get_tool(tool_call.name)
                result = tool.handler(**tool_call.arguments)
                tool_message = ChatMessage(
                    role="tool",
                    name=tool.name,
                    tool_call_id=tool_call.call_id or tool.name,
                    content=json.dumps(result, ensure_ascii=False),
                )
                messages.append(tool_message)
                new_messages.append(tool_message)

        raise RuntimeError(f"Agent '{self.name}' exceeded max_steps={self.max_steps}.")

    def _get_tool(self, tool_name: str) -> ToolDefinition:
        for tool in self.tools:
            if tool.name == tool_name:
                return tool
        raise KeyError(f"Unknown tool requested: {tool_name}")
