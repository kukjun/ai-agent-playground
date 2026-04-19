from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from providers.openai.config import OpenAIProviderConfig
from runtime.contracts import AssistantTurn, ChatMessage, ToolCall, ToolDefinition


class OpenAIChatModel:
    def __init__(self, config: OpenAIProviderConfig | None = None) -> None:
        self.config = config or OpenAIProviderConfig.from_env()
        self._client: Any | None = None

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolDefinition] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> AssistantTurn:
        client = self._get_client()
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [self._serialize_message(message) for message in messages],
        }

        if metadata:
            payload["metadata"] = dict(metadata)

        if tools:
            payload["tools"] = [self._serialize_tool(tool) for tool in tools]

        response = client.chat.completions.create(**payload)
        message = response.choices[0].message
        tool_calls: list[ToolCall] = []
        for tool_call in message.tool_calls or []:
            raw_arguments = tool_call.function.arguments or "{}"
            tool_calls.append(
                ToolCall(
                    name=tool_call.function.name,
                    arguments=json.loads(raw_arguments),
                    call_id=tool_call.id,
                )
            )

        return AssistantTurn(content=message.content or "", tool_calls=tool_calls)

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ImportError(
                    "The 'openai' package is required. Run `uv sync` to install dependencies."
                ) from exc

            self._client = OpenAI(
                api_key=self.config.require_api_key(),
                base_url=self.config.base_url,
            )
        return self._client

    def _serialize_message(self, message: ChatMessage) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": message.role, "content": message.content}

        if message.role == "tool":
            payload["tool_call_id"] = message.tool_call_id
            if message.name:
                payload["name"] = message.name

        if message.role == "assistant" and message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": tool_call.call_id or tool_call.name,
                    "type": "function",
                    "function": {
                        "name": tool_call.name,
                        "arguments": json.dumps(tool_call.arguments),
                    },
                }
                for tool_call in message.tool_calls
            ]

        if message.name and message.role != "tool":
            payload["name"] = message.name

        return payload

    def _serialize_tool(self, tool: ToolDefinition) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters_schema,
            },
        }
