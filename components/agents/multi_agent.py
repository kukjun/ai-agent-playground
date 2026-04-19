from __future__ import annotations

from typing import Callable, Sequence

from runtime.contracts import AgentResponse, AssistantTurn, ChatMessage, ChatModel
from runtime.sessions import InMemorySessionStore


class RoutedMultiAgent:
    def __init__(
        self,
        *,
        name: str,
        router: Callable[[str], Sequence[str]],
        specialists: dict[str, Callable[[str, Sequence[ChatMessage]], str]],
        model: ChatModel | None = None,
        sessions: InMemorySessionStore | None = None,
    ) -> None:
        self.name = name
        self.router = router
        self.specialists = specialists
        self.model = model
        self.sessions = sessions

    def run(self, user_input: str, *, session_id: str | None = None) -> AgentResponse:
        history = self.sessions.get(session_id) if session_id and self.sessions else []
        selected = list(dict.fromkeys(self.router(user_input)))
        specialist_outputs = {
            name: self.specialists[name](user_input, history)
            for name in selected
            if name in self.specialists
        }

        if self.model:
            summary_prompt = self._build_summary_prompt(user_input, specialist_outputs)
            summary_turn = self.model.complete(
                [
                    ChatMessage(role="system", content="You synthesize specialist recommendations into one concise answer."),
                    ChatMessage(role="user", content=summary_prompt),
                ],
                metadata={"agent": self.name, "route": ",".join(selected)},
            )
        else:
            summary_turn = AssistantTurn(content=self._build_fallback_summary(specialist_outputs))

        if session_id and self.sessions:
            self.sessions.append(
                session_id,
                ChatMessage(role="user", content=user_input),
                ChatMessage(role="assistant", content=summary_turn.content),
            )

        return AgentResponse(
            agent_name=self.name,
            session_id=session_id,
            output_text=summary_turn.content,
            turns=[summary_turn],
            metadata={"route": selected, "specialist_outputs": specialist_outputs},
        )

    def _build_summary_prompt(self, user_input: str, outputs: dict[str, str]) -> str:
        bullet_lines = [f"- {name}: {text}" for name, text in outputs.items()]
        bullets = "\n".join(bullet_lines)
        return f"User request: {user_input}\n\nSpecialist notes:\n{bullets}\n\nProvide one integrated answer."

    def _build_fallback_summary(self, outputs: dict[str, str]) -> str:
        if not outputs:
            return "I could not identify the right specialist for that request yet."
        return "\n".join(f"[{name}] {text}" for name, text in outputs.items())
