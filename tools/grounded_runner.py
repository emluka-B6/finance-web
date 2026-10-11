"""Provider-neutral orchestration for external web-search grounding.

The model wrappers configure their transport/authentication and bind an
``LlmProvider``.  This module owns the common search-first and LLM-driven
external-search flows, keeping those flows from drifting between GPT, GLM and
DeepSeek.
"""

try:
    from . import tool_call
    from .llm_providers import LlmProvider
    from .models import LlmAnswer, SearchResponse
except ImportError:  # pragma: no cover - direct script execution compatibility
    import tool_call
    from llm_providers import LlmProvider
    from models import LlmAnswer, SearchResponse


class GroundedAnswerRunner:
    """Run a bound LLM against a bound external web-search provider."""

    def __init__(self, llm: LlmProvider, search_provider):
        self.llm = llm
        self.search_provider = search_provider

    def search_first(self, prompt: str) -> LlmAnswer:
        """Search once, build grounded messages, then request the answer."""
        response: SearchResponse = self.search_provider.run_search_response(prompt)
        messages = self.search_provider.build_grounded_messages_from_response(
            prompt, response
        )
        return self.llm.answer(messages)

    def tool_call(self, prompt: str, max_searches: int = 1) -> LlmAnswer:
        """Let the LLM select search queries through the shared tool driver."""
        return LlmAnswer(
            text=tool_call.answer_with_tool_call(
                prompt,
                self.llm.chat,
                self.search_provider,
                max_searches=max_searches,
            )
        )

    def print_tool_call(self, prompt: str, max_searches: int = 1) -> LlmAnswer:
        """Run tool mode with the established CLI banner and answer format."""
        tool_call.print_tool_call_start(
            self.llm.name, self.llm.model, self.search_provider, max_searches
        )
        answer = self.tool_call(prompt, max_searches=max_searches)
        tool_call.print_tool_call_result(
            self.llm.name,
            answer.text,
        )
        return answer