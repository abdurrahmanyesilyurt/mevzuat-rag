"""Command line: ingest, search, ask, evaluate, serve."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from .config import Settings
from .search import MODES

if TYPE_CHECKING:
    from .service import Rag


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="mevzuat-rag")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="chunk, index and embed data/raw (only what changed)")

    p = sub.add_parser("search", help="retrieve chunks (no LLM call)")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--mode", choices=MODES, default="hybrid")

    p = sub.add_parser("ask", help="answer with Claude and cite the fıkras used")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=None)
    p.add_argument("--mode", choices=MODES, default="hybrid")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("eval-retrieval", help="hit@k / recall@k / MRR for each retrieval setup (free)")
    p.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    p.add_argument("--out", type=Path, default=Path("eval/results"))

    p = sub.add_parser("eval-answers", help="grounding and citation accuracy (calls Claude)")
    p.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    p.add_argument("--out", type=Path, default=Path("eval/results"))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--mode", choices=MODES, default="hybrid")

    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = Settings()

    if args.command == "serve":
        import uvicorn

        uvicorn.run("mevzuat_rag.api:app", host=args.host, port=args.port)
        return 0

    from .answer import ClaudeNotConfigured
    from .service import build_rag

    rag = build_rag(settings, with_answerer=args.command in ("ask", "eval-answers"))
    try:
        return _run(args, settings, rag)
    except ClaudeNotConfigured as exc:
        print(exc, file=sys.stderr)
        return 2
    finally:
        rag.close()


def _run(args: argparse.Namespace, settings: Settings, rag: Rag) -> int:
    from .evaluation import (
        answer_eval,
        load_golden,
        retrieval_eval,
        retrieval_markdown,
        retrieval_variants,
        write_json,
    )
    from .indexer import ingest

    if args.command == "ingest":
        stats = ingest(
            rag.store,
            rag.embedder,
            settings.data_dir,
            max_chars=settings.chunk_max_chars,
            progress=lambda done, total: print(f"  embedded {done}/{total}", end="\r"),
        )
        print(f"\n{stats}")
        print(rag.store.stats())
    elif args.command == "search":
        for i, h in enumerate(rag.retriever.search(args.query, args.k, args.mode), start=1):
            sim = f" sim={h.similarity:.3f}" if h.similarity is not None else ""
            print(f"{i}. {h.chunk.cite()}  score={h.score:.4f}{sim} ranks={h.ranks}")
            print(f"   {h.chunk.heading}")
            print(f"   {h.chunk.body[:220]}{'…' if len(h.chunk.body) > 220 else ''}\n")
    elif args.command == "ask":
        answer = rag.ask(args.question, args.k, args.mode)
        if args.json:
            print(json.dumps(answer.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(answer.text or "(no answer)", "\n")
            for c in answer.citations:
                print(f"[{c.n}] {c.label}: “{c.cited_text[:160]}”")
            print(f"\n{answer.model} · {answer.usage} · {answer.latency_ms} ms")
    elif args.command == "eval-retrieval":
        report = retrieval_eval(retrieval_variants(rag.store, rag.embedder), load_golden(args.golden))
        report["embedding_model"] = rag.embedder.name
        write_json(args.out / "retrieval.json", report)
        md = retrieval_markdown(report, rag.embedder.name)
        (args.out / "retrieval.md").write_text(md, encoding="utf-8")
        print(md)
    elif args.command == "eval-answers":
        items = load_golden(args.golden)[: args.limit]
        result = answer_eval(rag, items, mode=args.mode)
        write_json(args.out / "answers.json", result)
        print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
