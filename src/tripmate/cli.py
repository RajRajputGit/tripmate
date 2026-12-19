"""Minimal CLI entry point for TripMate (--query, --verbose, interactive loop)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from typing import Sequence

from tripmate.agent.orchestrator import create_orchestrator
from tripmate.config import get_configured_secrets, load_settings
from tripmate.logging_utils import StructuredLogger
from tripmate.models import AgentResponse
from tripmate.services.rag_service import RAGEmbeddingError


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse TripMate CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="tripmate",
        description="TripMate — natural-language travel planning AI assistant.",
    )
    parser.add_argument(
        "-q",
        "--query",
        type=str,
        default=None,
        help="Run a single travel query and exit. Omit to enter interactive mode.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print the step-by-step agent reasoning trace alongside the answer.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Override TRIPMATE_LOG_LEVEL for structured stderr logs.",
    )
    return parser.parse_args(argv)


def format_trace(response: AgentResponse) -> str:
    """Format AgentResponse reasoning trace as readable multi-line text."""
    lines = [
        "--- Reasoning Trace ---",
        f"Status: {response.status}",
        f"Tools called: {response.tools_called or ['(none)']}",
    ]
    for step in response.trace:
        meta = [f"event={step.event_type}"]
        if step.tool_name:
            meta.append(f"tool={step.tool_name}")
        if step.duration_ms is not None:
            meta.append(f"duration={step.duration_ms:.2f}ms")
        lines.append(f"Step {step.step} [{', '.join(meta)}]")
        if step.arguments is not None:
            lines.append(f"  arguments: {json.dumps(step.arguments, ensure_ascii=False)}")
        if step.rationale:
            lines.append(f"  rationale: {step.rationale}")
        if step.result_summary is not None:
            summary_str = (
                json.dumps(step.result_summary, ensure_ascii=False)
                if isinstance(step.result_summary, (dict, list))
                else str(step.result_summary)
            )
            lines.append(f"  result: {summary_str}")
    lines.append("-----------------------")
    return "\n".join(lines)


def _print_response(response: AgentResponse, *, verbose: bool) -> None:
    print(f"\n{response.answer}\n")
    if verbose:
        print(format_trace(response))


def main(argv: Sequence[str] | None = None) -> int:
    """Run TripMate CLI in single-query or interactive single-turn mode."""
    args = parse_args(argv)

    try:
        settings = load_settings()
        if args.log_level:
            settings = replace(settings, log_level=args.log_level.upper())
        logger = StructuredLogger(
            level=settings.log_level,
            extra_secrets=get_configured_secrets(settings),
        )
        orchestrator = create_orchestrator(settings, logger=logger)
    except (ValueError, FileNotFoundError, RAGEmbeddingError) as exc:
        print(f"TripMate startup error: {exc}", file=sys.stderr)
        return 1

    if args.query is not None:
        response = orchestrator.run(args.query)
        _print_response(response, verbose=args.verbose)
        return 1 if response.status == "error" else 0

    print("TripMate interactive mode (Bangkok, Barcelona, Reykjavik, Tokyo).")
    print("Type your travel question, or 'quit' / 'exit' to stop.")
    while True:
        try:
            user_input = input("\nTripMate> ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0

        if user_input.strip().lower() in {"quit", "exit"}:
            print("Goodbye!")
            return 0

        response = orchestrator.run(user_input)
        _print_response(response, verbose=args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
