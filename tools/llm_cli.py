#!/usr/bin/env python3
"""Shared CLI harness for the model comparison wrappers.

``tools/deepseek.py``, ``tools/glm.py`` and ``tools/gpt.py`` all expose the same
command line (``--prompt``, ``--web-provider``, ``--approach``, ``--tool-call``,
``--max-searches`` plus the shared search options) and run the same flows: a
wrapper-specific native/ungrounded mode, the search-first grounded answer, and
the model-driven tool-call exchange. Those flows used to be copied into each
wrapper; they live here once, driven by a declarative :class:`LlmCliSpec`.

A wrapper keeps only what is genuinely provider-specific:

* its transports (raw HTTP / SDK chat calls) and ``build_llm``,
* optional native/ungrounded handlers (Z.ai's ``web_search`` chat tool,
  OpenAI's Responses ``web_search`` tool / plain chat),
* one :class:`LlmCliSpec` describing the CLI.

Adding a new LLM provider wrapper therefore means writing the transport code and
one spec -- the argument parsing, approach dispatch, grounded answer and
tool-call plumbing come from here.
"""

import argparse
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from llm_research import grounded_runner, tool_call, web_search
from llm_research.llm_providers import LlmProvider

from . import common

#: ``--approach`` choices mapped to the transport key ``build_llm``/
#: ``web_search.bind_provider`` expect.
APPROACHES = {"requests-chat": "requests", "sdk-chat": "sdk"}


_model_override: ContextVar[str | None] = ContextVar("model_override", default=None)


def resolve_model(environment_key: str, default: str) -> str:
    """Resolve the CLI override before the provider configuration."""
    override = _model_override.get()
    if override is not None:
        return override
    return common.environment_value(environment_key, default)


@dataclass(frozen=True)
class LlmCliSpec:
    """Everything the shared harness needs to know about one model wrapper."""

    #: Display name used in the console output ("Asking DeepSeek (model)...").
    name: str
    #: The argparse description of the wrapper.
    description: str
    #: Resolve the model name lazily (credentials are read at run time).
    model: Callable[[], str]
    #: Bind a transport to the shared ``LlmProvider`` interface; the argument is
    #: the approach key ("requests" or "sdk") selected by ``--approach``.
    build_llm: Callable[[str], LlmProvider]
    #: ``--web-provider`` choices and default (external, native, none, ...).
    web_providers: tuple = ()
    default_web_provider: str = ""
    #: Longer help for ``--web-provider`` (defaults to a generic wording).
    web_provider_help: str = ""
    #: Handlers for the wrapper's own non-bound modes (native search, plain
    #: chat): ``(approach_key, prompt, web_provider_name) -> None``. Handlers
    #: print their own ``Approach: ...`` banner.
    native_handler: Callable[[str, str, str], None] | None = None
    #: Web providers served by ``native_handler`` without a bound provider.
    native_providers: tuple = ()
    #: ``--tool-call`` help (wrapper-specific wording).
    tool_call_help: str = ""
    #: Providers rejected with ``--tool-call`` plus the hint explaining why.
    tool_call_blocked: tuple = ()
    tool_call_hint: str = ""
    #: Whether the wrapper exposes ``--queries`` (Parallel-only keyword list).
    supports_queries: bool = False
    #: Extra argparse kwargs for ``--web-provider`` (e.g. ``metavar``).
    web_provider_kwargs: dict = field(default_factory=dict)



def parse_arguments(spec: LlmCliSpec) -> argparse.Namespace:
    """Build the shared parser from ``spec`` and parse ``sys.argv``."""
    parser = argparse.ArgumentParser(description=spec.description)
    prompt_options = parser.add_mutually_exclusive_group()
    prompt_options.add_argument(
        "--prompt",
        default=common.DEFAULT_PROMPT,
        help="Question to answer (default: %(default)r)",
    )
    prompt_options.add_argument(
        "--prompt-file",
        type=Path,
        help="Read the prompt from a UTF-8 file (relative to the working directory)",
    )
    parser.add_argument(
        "--model",
        help="Override the provider model for this invocation",
    )
    parser.add_argument(
        "--web-provider",
        choices=list(spec.web_providers),
        default=spec.default_web_provider,
        help=spec.web_provider_help or "Web-search provider (default: %(default)s)",
        **spec.web_provider_kwargs,
    )
    parser.add_argument(
        "--approach",
        choices=list(APPROACHES),
        default="requests-chat",
        help="Which implementation to exercise, for the model call and (with "
        "an external web provider) the web provider search (default: %(default)s)",
    )
    if spec.supports_queries:
        parser.add_argument(
            "--queries",
            default=None,
            help="Comma-separated keyword queries, used by the parallel web "
            "provider only (default: the prompt itself)",
        )
    parser.add_argument(
        "--tool-call",
        action="store_true",
        help=spec.tool_call_help
        or "Let the model call the web search itself via a web_search tool: "
        "the prompt goes straight to the model, which decides what to search "
        "(default: search first, then ground the answer)",
    )
    parser.add_argument(
        "--max-searches",
        type=int,
        default=1,
        help="With --tool-call, how many web provider searches the model may "
        "run before it must answer (default: %(default)s)",
    )
    web_search.add_search_option_arguments(parser)
    args = parser.parse_args()
    if args.prompt_file is not None:
        try:
            with args.prompt_file.open(encoding="utf-8", newline="") as prompt_file:
                args.prompt = prompt_file.read()
        except (OSError, UnicodeError, ValueError) as exc:
            parser.error(f"cannot read --prompt-file {str(args.prompt_file)!r}: {exc}")
    return args


def run_cli(spec: LlmCliSpec, args: argparse.Namespace) -> None:
    """Run one invocation without changing the provider's environment."""
    token = _model_override.set(getattr(args, "model", None))
    try:
        _dispatch(spec, args)
    finally:
        _model_override.reset(token)


def _dispatch(spec: LlmCliSpec, args: argparse.Namespace) -> None:
    """Dispatch one parsed command line through the shared flows.

    Order of resolution: the ``--tool-call`` guard first (so an unsupported
    provider fails before any search), then the wrapper's native/ungrounded
    handler, then the bound external provider for either the model-driven
    tool-call exchange or the search-first grounded answer.
    """
    approach_key = APPROACHES[args.approach]
    prompt = args.prompt
    web_provider_name = args.web_provider

    if args.tool_call:
        tool_call.require_external_provider(
            web_provider_name, spec.tool_call_blocked, spec.tool_call_hint
        )

    if not args.tool_call and web_provider_name in spec.native_providers:
        if spec.native_handler is None:
            raise ValueError(
                f"Web provider {web_provider_name!r} has no handler configured"
            )
        spec.native_handler(approach_key, prompt, web_provider_name)
        return

    web_provider = web_search.bind_provider(
        web_provider_name,
        approach=approach_key,
        queries=getattr(args, "queries", None),
        **web_search.search_option_values(args),
    )
    runner = grounded_runner.LlmSearchRunner(spec.build_llm(approach_key), web_provider)

    if args.tool_call:
        runner.print_tool_call(prompt, max_searches=args.max_searches)
        return

    print(f"\nAsking {spec.name} ({spec.model()})...")
    answer = runner.search_first(prompt)
    print(f"\n--- {spec.name} answer ---")
    print(answer.text)


def main(spec: LlmCliSpec) -> int:
    """Load the environment, parse the arguments and run the shared dispatch."""
    common.load_environment()
    args = parse_arguments(spec)
    run_cli(spec, args)
    return 0
