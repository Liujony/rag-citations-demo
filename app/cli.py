"""Command-line entrypoint: pick a retrieval and answerer mode, then serve.

    python -m app.cli                           # bm25 + extractive (same as `make dev`)
    python -m app.cli --retrieval pgvector      # needs Postgres + pgvector (make pgvector-demo)
    python -m app.cli --answerer anthropic      # needs ANTHROPIC_API_KEY + `pip install anthropic`
    python -m app.cli --retrieval pgvector --answerer openai

Modes are passed to the server through RAG_RETRIEVAL / RAG_ANSWERER / RAG_EMBEDDER so the
same ``app.main:app`` object serves every combination. An unavailable mode exits with a
message that names the missing piece; it never falls back to the default.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

from .modes import (
    ANSWERER_MODES,
    EMBEDDER_MODES,
    RETRIEVAL_MODES,
    parse_modes,
    skip_reason,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-citations-demo",
        description="PDF Q&A with page-level citations. Every citation is validated server-side.",
    )
    parser.add_argument(
        "--retrieval",
        choices=RETRIEVAL_MODES,
        default="bm25",
        help="bm25: in-memory lexical index (default). pgvector: embed chunks into Postgres + "
        "pgvector and hybrid-rank with BM25 (needs `make pgvector-demo` running).",
    )
    parser.add_argument(
        "--answerer",
        choices=ANSWERER_MODES,
        default="extractive",
        help="extractive: pick sentences from retrieved chunks (default). openai / anthropic: "
        "call the SDK; citations are validated against the retrieved pages.",
    )
    parser.add_argument(
        "--embedder",
        choices=EMBEDDER_MODES,
        default="local",
        help="local: deterministic hashed embeddings, no network (default). openai: "
        "text-embedding-3-small via OPENAI_API_KEY.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="auto-reload on code changes")
    return parser


def apply_env(retrieval: str, answerer: str, embedder: str) -> None:
    """Export the mode so `app.main`, which reads env at import, picks it up."""
    os.environ["RAG_RETRIEVAL"] = retrieval
    os.environ["RAG_ANSWERER"] = answerer
    os.environ["RAG_EMBEDDER"] = embedder


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = parse_modes(args.retrieval, args.answerer, args.embedder)
    except ValueError as exc:
        parser.error(str(exc))

    reason = skip_reason(config.retrieval, config.answerer, config.embedder)
    if reason:
        print(
            f"error: --retrieval {config.retrieval} --answerer {config.answerer} cannot run here: "
            f"{reason}\nThe demo never falls back silently; fix the above or pick another mode.",
            file=sys.stderr,
        )
        return 2

    apply_env(config.retrieval, config.answerer, config.embedder)

    import uvicorn

    print(f"rag-citations-demo  retrieval={config.retrieval}  answerer={config.answerer}  "
          f"embedder={config.embedder}")
    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
