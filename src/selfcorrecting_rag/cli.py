"""Command-line interface.

    python -m selfcorrecting_rag.cli --question "How does the loop bound iterations?"
    python -m selfcorrecting_rag.cli            # interactive REPL
"""
from __future__ import annotations

import argparse
import json
import sys

from .config import settings
from .graph import SelfCorrectingRAG
from .vectorstore import VectorStore


def _answer_once(rag: SelfCorrectingRAG, question: str, as_json: bool) -> None:
    state = rag.answer(question)
    report = state["report"]
    if as_json:
        print(
            json.dumps(
                {
                    "question": question,
                    "answer": state["answer"],
                    "grounding_score": round(report.score, 4),
                    "grounded": report.is_grounded,
                    "iterations": len(state.get("trace", [])),
                    "trace": state.get("trace", []),
                },
                indent=2,
            )
        )
        return
    print(f"\nAnswer: {state['answer']}")
    print(f"Grounding: {report.score:.2f} ({'grounded' if report.is_grounded else 'weak'})")
    print(f"Iterations: {len(state.get('trace', []))}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Self-correcting RAG")
    parser.add_argument("--question", "-q", help="Ask a single question and exit")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    parser.add_argument("--corpus", default=settings.corpus_dir, help="Corpus directory")
    args = parser.parse_args(argv)

    store = VectorStore.from_directory(args.corpus)
    rag = SelfCorrectingRAG(store)

    if args.question:
        _answer_once(rag, args.question, args.json)
        return 0

    print("Self-correcting RAG REPL. Ctrl-D to exit.")
    try:
        while True:
            question = input("\n> ").strip()
            if question:
                _answer_once(rag, question, args.json)
    except (EOFError, KeyboardInterrupt):
        print("\nbye")
    return 0


if __name__ == "__main__":
    sys.exit(main())
