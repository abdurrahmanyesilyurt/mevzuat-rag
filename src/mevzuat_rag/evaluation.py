"""Evaluation harness.

* Retrieval eval (free, local): for every answerable golden question, are the expected
  articles in the top k?  Reports hit@k, recall@k and MRR per retrieval mode.
* Answer eval (calls Claude, costs money): are answers grounded, do the citations point
  at the expected articles, and does the model abstain on out-of-scope questions?
"""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .embeddings import Embedder
from .models import Hit
from .search import Mode, Retriever
from .service import Rag
from .store import Store

KS = (1, 3, 6, 10)

# USD per million tokens (input, output), for cost estimates in reports.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


def load_golden(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------------------------------------------------------------- retrieval


SearchFn = Callable[[str, int], list[Hit]]


def retrieval_variants(store: Store, embedder: Embedder) -> dict[str, SearchFn]:
    """The configurations compared in the README, from the naive baseline to the default."""
    tsrank = Retriever(store, embedder, keyword_ranking="ts_rank", use_references=False)
    bm25 = Retriever(store, embedder, keyword_ranking="bm25", use_references=False)
    default = Retriever(store, embedder)
    return {
        "keyword (ts_rank)": tsrank.keyword,
        "keyword (BM25)": bm25.keyword,
        "vector (e5)": default.vector,
        "hybrid: vector + ts_rank": tsrank.hybrid,
        "hybrid: vector + BM25": bm25.hybrid,
        "hybrid: vector + BM25 + references": default.hybrid,
    }


def retrieval_eval(variants: Mapping[str, SearchFn], items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Metrics are over the top-k retrieved *chunks*, mapped to their articles: hit@6 means an
    expected article is among the 6 chunks the answer model would see."""
    answerable = [it for it in items if it["answerable"]]
    report: dict[str, Any] = {"questions": len(answerable), "variants": {}, "per_question": []}
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for name, search in variants.items():
        latencies = []
        for it in answerable:
            started = time.perf_counter()
            hits = search(it["question"], max(KS))
            latencies.append((time.perf_counter() - started) * 1000)
            ranked = [h.chunk.article_key for h in hits]
            rows[name].append(
                {"id": it["id"], "type": it.get("type"), **score_ranking(ranked, it["expected"])}
            )
            report["per_question"].append({"id": it["id"], "variant": name, "ranked": ranked[:6]})
        report["variants"][name] = {
            **aggregate(rows[name]),
            "by_type": {t: aggregate([r for r in rows[name] if r["type"] == t]) for t in _types(rows[name])},
            "latency_ms_p50": round(statistics.median(latencies), 1),
            "latency_ms_p95": round(_percentile(latencies, 95), 1),
        }
    return report


def score_ranking(ranked: Sequence[str], expected: Sequence[str]) -> dict[str, float]:
    """Metrics for one question; ``ranked`` is the article key of each retrieved chunk, in order."""
    expected_set = set(expected)
    out: dict[str, float] = {}
    for k in KS:
        top = set(ranked[:k])
        out[f"hit@{k}"] = float(bool(top & expected_set))
        out[f"recall@{k}"] = len(top & expected_set) / len(expected_set)
    first = next((i for i, key in enumerate(ranked[:10], start=1) if key in expected_set), None)
    out["mrr"] = 1.0 / first if first else 0.0
    return out


def aggregate(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = [k for k in rows[0] if k not in ("id", "type")]
    return {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in keys} | {"n": len(rows)}


# ---------------------------------------------------------------- answers


def answer_eval(
    rag: Rag, items: Sequence[dict[str, Any]], mode: Mode = "hybrid", k: int = 6
) -> dict[str, Any]:
    records = []
    for it in items:
        ans = rag.ask(it["question"], k, mode)
        cited = {c.article_key for c in ans.citations}
        expected = set(it["expected"])
        record = {
            "id": it["id"],
            "type": it.get("type"),
            "answerable": it["answerable"],
            "grounded": ans.grounded,
            "abstained": ans.abstained,
            "refused": ans.refused,
            "citations": [c.label for c in ans.citations],
            "cited_articles": sorted(cited),
            "expected": sorted(expected),
            "latency_ms": ans.latency_ms,
            "usage": ans.usage,
            "model": ans.model,
            "answer": ans.text,
        }
        if it["answerable"]:
            record["citation_precision"] = len(cited & expected) / len(cited) if cited else 0.0
            record["expected_cited"] = len(cited & expected) / len(expected)
            record["correct_article_cited"] = bool(cited & expected)
        records.append(record)
    return {"summary": summarize_answers(records), "records": records}


def summarize_answers(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]

    def mean(values: list[float]) -> float:
        return round(sum(values) / len(values), 3) if values else 0.0

    usage_in = sum(r["usage"].get("input_tokens", 0) for r in records)
    usage_out = sum(r["usage"].get("output_tokens", 0) for r in records)
    model = next((r["model"] for r in records if r["model"]), None)
    price = PRICES.get(model or "", (0.0, 0.0))
    latencies = [r["latency_ms"] for r in records if r["latency_ms"]]
    return {
        "model": model,
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "grounded_rate": mean([float(r["grounded"]) for r in answerable]),
        "correct_article_cited": mean([float(r["correct_article_cited"]) for r in answerable]),
        "citation_precision": mean([r["citation_precision"] for r in answerable if r["grounded"]]),
        "expected_articles_cited": mean([r["expected_cited"] for r in answerable]),
        "false_abstention_rate": mean([float(r["abstained"]) for r in answerable]),
        "abstention_rate_out_of_scope": mean([float(r["abstained"]) for r in unanswerable]),
        "refusals": sum(r["refused"] for r in records),
        "input_tokens": usage_in,
        "output_tokens": usage_out,
        "estimated_cost_usd": round((usage_in * price[0] + usage_out * price[1]) / 1_000_000, 4),
        "latency_ms_p50": round(statistics.median(latencies), 0) if latencies else None,
        "latency_ms_p95": round(_percentile(latencies, 95), 0) if latencies else None,
    }


# ---------------------------------------------------------------- reports


def retrieval_markdown(report: dict[str, Any], embedding_model: str) -> str:
    lines = [
        f"Retrieval on {report['questions']} answerable questions, embedding model `{embedding_model}`.",
        "",
        "Metrics are over the top-k retrieved chunks mapped to their articles.",
        "",
        "| Retrieval | hit@1 | hit@3 | hit@6 | recall@6 | recall@10 | MRR | p50 ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, m in report["variants"].items():
        lines.append(
            f"| {name} | {m['hit@1']:.2f} | {m['hit@3']:.2f} | {m['hit@6']:.2f} | {m['recall@6']:.2f} "
            f"| {m['recall@10']:.2f} | {m['mrr']:.2f} | {m['latency_ms_p50']:.0f} |"
        )
    lines += [
        "",
        "hit@6 by question type:",
        "",
        "| Retrieval | single | multi | explicit-ref |",
        "|---|---|---|---|",
    ]
    for name, m in report["variants"].items():
        bt = m["by_type"]
        cells = [
            f"{bt[t]['hit@6']:.2f} (n={bt[t]['n']})" if t in bt else "–"
            for t in ("single", "multi", "explicit-ref")
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _types(rows: Sequence[dict[str, Any]]) -> list[str]:
    return sorted({r["type"] for r in rows if r.get("type")})


def _percentile(values: Sequence[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    idx = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[idx]
