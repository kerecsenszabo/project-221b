"""Command-line entry point for cited Sherlock Holmes answers."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import httpx

from .pipeline import answer_question
from .retrieval import RetrievalIndexError


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Answer a Sherlock Holmes question from the fixed local corpus."
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="natural-language question to answer from the indexed corpus",
    )
    parser.add_argument(
        "--conversation-id",
        default="demo",
        help="identifier attached to the stored request trace (default: demo)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        response = answer_question(
            " ".join(args.question), conversation_id=args.conversation_id
        )
    except (FileNotFoundError, RetrievalIndexError, RuntimeError, ValueError, httpx.HTTPError) as exc:
        raise SystemExit(f"answer failed: {exc}") from exc
    print(response.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
