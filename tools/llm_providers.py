"""Small provider-neutral LLM adapter used by the grounded-answer runner.

The adapter deliberately does not hide provider-specific native search APIs.
Native search remains an LLM capability, while this common shape covers the two
operations all three model wrappers share: a grounded answer and a standard
function-tool chat turn.
"""

from dataclasses import dataclass
from typing import Callable

try:
    from .models import LlmAnswer
except ImportError:  # pragma: no cover - direct script execution compatibility
    from models import LlmAnswer


ChatCallable = Callable[..., dict]
AnswerCallable = Callable[[list], str]


@dataclass(frozen=True)
class LlmProvider:
    """Bound LLM operations used by provider-agnostic orchestration."""

    name: str
    model: str
    answer_messages: AnswerCallable
    chat_turn: ChatCallable
    supports_native_search: bool = False

    def answer(self, messages: list) -> LlmAnswer:
        """Return a normalized answer for ordinary or externally grounded chat."""
        return LlmAnswer(text=self.answer_messages(messages))

    def chat(self, messages: list, tools=None, tool_choice=None) -> dict:
        """Run one OpenAI-compatible function-tool chat turn."""
        return self.chat_turn(messages, tools=tools, tool_choice=tool_choice)