"""Base class for all decision-making agents."""

from __future__ import annotations

from typing import Any, Type, TypeVar

from pydantic import BaseModel

from agents.llm import LLMClient
from core.schemas import RunState

T = TypeVar("T", bound=BaseModel)


class Agent:
    """Base agent providing safe structured LLM calls and state logging."""

    name: str = "Agent"

    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm

    def ask_llm(
        self,
        state: RunState,
        system_prompt: str,
        payload: dict[str, Any],
        schema: Type[T],
    ) -> T | None:
        if self.llm is None or not self.llm.available:
            state.used_llm[self.name] = False
            return None
        result = self.llm.call_structured(system_prompt, payload, schema)
        if result is None:
            state.used_llm[self.name] = False
            if self.llm.last_error:
                state.warnings.append(f"{self.name}: {self.llm.last_error}")
            return None
        state.used_llm[self.name] = True
        return result

    def log(self, state: RunState, decision: str, reason: str) -> None:
        state.log(agent=self.name, decision=decision, reason=reason)
