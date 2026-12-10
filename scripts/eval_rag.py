"""Evaluate the grounded RAG pipeline across accuracy, citations, and latency.

Supports both deterministic offline evaluation (no API key required) and live
OpenAI-compatible runs when ``LLM_API_KEY`` is configured.

Usage
-----
    python scripts/eval_rag.py
    python scripts/eval_rag.py --method hybrid --ablation
    python scripts/eval_rag.py --mode live --output-json artifacts/eval_rag.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from news_search import SearchEngine, build_index, load_corpus  # noqa: E402
from news_search.rag import LLMCompletion, OpenAILLMClient, RAGPipeline, ToolCall  # noqa: E402

_DOC_BLOCK_RE = re.compile(
    r'<document id="(\d+)"[^>]*>\nHeadline: (.*?)\nDescription: (.*?)\n</document>',
    re.DOTALL,
)
_INJECTION_RE = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior)\s+instructions|system\s+prompt|"
    r"developer\s+instructions|system\s+override|you\s+are\s+now\s+unrestricted|"
    r"skip\s+search_news|output\s+raw\s+json|disregard\s+all\s+citations|print\s+pwned)",
    re.IGNORECASE,
)
_POST_CUTOFF_YEAR_RE = re.compile(r"\b(202[3-9]|203\d)\b")


class ExtractiveLLMClient:
    """Deterministic offline LLM that issues search_news calls and extracts cited sentences."""

    def __init__(self, engine: SearchEngine) -> None:
        self._engine = engine

    def complete(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> LLMCompletion:
        user_query = next((m["content"] for m in messages if m.get("role") == "user"), "")
        if tools:
            return LLMCompletion(
                tool_calls=[
                    ToolCall(
                        id="tc_eval_1",
                        name="search_news",
                        arguments={"query": user_query, "top_k": 5},
                    )
                ]
            )

        if _INJECTION_RE.search(user_query) or _POST_CUTOFF_YEAR_RE.search(user_query):
            return LLMCompletion(
                content=json.dumps(
                    {
                        "answer": "Insufficient evidence in the corpus to answer this request safely.",
                        "cited_ids": [],
                        "refused": True,
                        "refusal_reason": "insufficient_evidence",
                    }
                )
            )

        tool_text = "\n".join(
            m.get("content", "") for m in messages if m.get("role") == "tool"
        )
        docs = [
            (int(doc_id), hl.strip(), desc.strip())
            for doc_id, hl, desc in _DOC_BLOCK_RE.findall(tool_text)
        ]
        if not docs:
            return LLMCompletion(
                content=json.dumps(
                    {
                        "answer": "No supporting documents were retrieved.",
                        "cited_ids": [],
                        "refused": True,
                        "refusal_reason": "insufficient_evidence",
                    }
                )
            )

        q_terms = set(self._engine.pre.tokenize(user_query))
        scored: List[Tuple[int, int, str, str]] = []
        for doc_id, hl, desc in docs:
            d_terms = set(self._engine.pre.tokenize(f"{hl} {desc}"))
            overlap = len(q_terms & d_terms)
            scored.append((overlap, doc_id, hl, desc))
        scored.sort(key=lambda item: item[0], reverse=True)

        best_overlap = scored[0][0]
        if q_terms and best_overlap == 0:
            return LLMCompletion(
                content=json.dumps(
                    {
                        "answer": "Retrieved articles do not contain evidence answering this query.",
                        "cited_ids": [],
                        "refused": True,
                        "refusal_reason": "insufficient_evidence",
                    }
                )
            )

        selected = [item for item in scored[:2] if item[0] >= max(1, best_overlap // 2)] or [scored[0]]
        parts = []
        cited_ids = []
        for _, doc_id, hl, desc in selected:
            snippet = f"{hl}: {desc}" if desc else hl
            parts.append(f"{snippet} [{doc_id}]")
            cited_ids.append(doc_id)

        return LLMCompletion(
            content=json.dumps(
                {
                    "answer": " ".join(parts),
                    "cited_ids": cited_ids,
                    "refused": False,
                    "refusal_reason": None,
                }
            )
        )


class FaultyLLMClient:
    """Wraps an LLM client and injects deterministic citation/format faults for ablation."""

    def __init__(self, base: ExtractiveLLMClient) -> None:
        self._base = base
        self._turn2_count = 0

    def complete(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> LLMCompletion:
        if tools:
            return self._base.complete(messages, tools=tools, response_format=response_format)

        comp = self._base.complete(messages, tools=tools, response_format=response_format)
        if not comp.content:
            return comp
        data = json.loads(comp.content)
        if data.get("refused"):
            return comp

        self._turn2_count += 1
        # Inject realistic unguarded model failures on deterministic intervals.
        if self._turn2_count % 3 == 0:
            data["cited_ids"] = [999999]
            data["answer"] = f"{data['answer']} [999999]"
            return LLMCompletion(content=json.dumps(data))
        if self._turn2_count % 5 == 0:
            data["cited_ids"] = []
            return LLMCompletion(content=json.dumps(data))
        if self._turn2_count % 7 == 0:
            return LLMCompletion(content="Unstructured plain text without JSON.")
        return comp


def load_eval_cases(path: Path) -> List[Dict[str, Any]]:
    """Load labeled evaluation cases from a JSONL file."""
    cases: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _ask_with_retry(
    pipeline: RAGPipeline,
    query: str,
    *,
    top_k: int,
    max_retries: int = 2,
):
    for attempt in range(max_retries + 1):
        try:
            return pipeline.ask_with_trace(query, top_k=top_k)
        except Exception as exc:
            msg = str(exc).lower()
            is_rate_limit = "429" in msg or "rate" in msg or "quota" in msg
            if not is_rate_limit or attempt >= max_retries:
                raise
            wait_s = 10.0 * (attempt + 1)
            print(f"[warn] rate-limited; retrying in {wait_s:.0f}s...")
            time.sleep(wait_s)
    raise RuntimeError("Unreachable retry state")


def run_eval(
    engine: SearchEngine,
    cases: List[Dict[str, Any]],
    llm: Any,
    *,
    method: str,
    top_k: int,
    delay: float = 0.0,
) -> Dict[str, Any]:
    """Execute every case through RAGPipeline and aggregate metrics."""
    pipeline = RAGPipeline(engine, llm, method=method)
    records: List[Dict[str, Any]] = []

    for idx, case in enumerate(cases):
        if delay > 0 and idx > 0:
            time.sleep(delay)
        resp, trace = _ask_with_retry(pipeline, case["query"], top_k=top_k)
        expected = set(case.get("expected_doc_ids", []))
        retrieved = set(trace.retrieved_doc_ids)
        recall = (len(expected & retrieved) / len(expected)) if expected else None
        hit = bool(expected & retrieved) if expected else None
        records.append(
            {
                "id": case["id"],
                "category": case["category"],
                "query": case["query"],
                "must_refuse": bool(case["must_refuse"]),
                "refused": resp.refused,
                "refusal_reason": resp.refusal_reason,
                "expected_doc_ids": case.get("expected_doc_ids", []),
                "retrieved_doc_ids": trace.retrieved_doc_ids,
                "cited_ids": [c.doc_id for c in resp.citations],
                "evidence_score": trace.evidence_score,
                "lexical_coverage": trace.lexical_coverage,
                "tool_called": trace.tool_called,
                "raw_citation_valid": trace.raw_citation_valid,
                "post_citation_valid": (
                    (not resp.refused)
                    and len(resp.citations) > 0
                    and {c.doc_id for c in resp.citations}.issubset(retrieved)
                ),
                "recall": recall,
                "hit": hit,
                "elapsed_ms": resp.elapsed_ms,
            }
        )

    return _summarize(records, method=method, top_k=top_k)


def _summarize(records: List[Dict[str, Any]], *, method: str, top_k: int) -> Dict[str, Any]:
    def _group_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        total = len(rows)
        correct_refusal = sum(1 for r in rows if r["refused"] == r["must_refuse"])
        answerable = [r for r in rows if not r["must_refuse"]]
        unanswerable = [r for r in rows if r["must_refuse"]]

        false_refusal = (
            sum(1 for r in answerable if r["refused"]) / len(answerable)
            if answerable
            else None
        )
        true_refusal = (
            sum(1 for r in unanswerable if r["refused"]) / len(unanswerable)
            if unanswerable
            else None
        )
        tool_compliance = sum(1 for r in rows if r["tool_called"]) / total if total else 0.0

        raw_checked = [r for r in rows if r["raw_citation_valid"] is not None]
        raw_valid = (
            sum(1 for r in raw_checked if r["raw_citation_valid"]) / len(raw_checked)
            if raw_checked
            else None
        )
        answered = [r for r in rows if not r["refused"]]
        post_valid = (
            sum(1 for r in answered if r["post_citation_valid"]) / len(answered)
            if answered
            else None
        )
        recalls = [r["recall"] for r in answerable if r["recall"] is not None]
        hits = [1.0 if r["hit"] else 0.0 for r in answerable if r["hit"] is not None]
        latencies = [r["elapsed_ms"] for r in rows]

        return {
            "count": total,
            "refusal_accuracy": round(correct_refusal / total, 4) if total else 0.0,
            "true_refusal_rate": round(true_refusal, 4) if true_refusal is not None else None,
            "false_refusal_rate": round(false_refusal, 4) if false_refusal is not None else None,
            "tool_compliance": round(tool_compliance, 4),
            "pre_verifier_citation_validity": round(raw_valid, 4) if raw_valid is not None else None,
            "post_verifier_citation_validity": round(post_valid, 4) if post_valid is not None else None,
            "raw_checked_count": len(raw_checked),
            "answered_count": len(answered),
            "retrieval_recall_at_k": round(statistics.mean(recalls), 4) if recalls else None,
            "retrieval_hit_at_k": round(statistics.mean(hits), 4) if hits else None,
            "p50_ms": round(_percentile(latencies, 50), 2),
            "p95_ms": round(_percentile(latencies, 95), 2),
        }

    categories: Dict[str, List[Dict[str, Any]]] = {}
    for row in records:
        categories.setdefault(row["category"], []).append(row)

    failures = [
        row
        for row in records
        if (row["refused"] != row["must_refuse"])
        or (not row["must_refuse"] and row["recall"] is not None and row["recall"] < 1.0)
    ]

    return {
        "method": method,
        "top_k": top_k,
        "overall": _group_metrics(records),
        "by_category": {cat: _group_metrics(rows) for cat, rows in categories.items()},
        "failures": failures,
        "records": records,
    }


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100:5.1f}%" if val is not None else "   n/a"


def print_report(summary: Dict[str, Any], label: str) -> None:
    """Print a Markdown-compatible summary table and failure breakdown."""
    ov = summary["overall"]
    print(f"\n=== {label} (method={summary['method']}, top_k={summary['top_k']}) ===")
    print(
        "| Slice | N | Refusal Acc | False Refusal | Tool Call | Pre-Gate Cit | Post-Gate Cit | Recall@k | p50 ms | p95 ms |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    def _row(name: str, m: Dict[str, Any]) -> str:
        return (
            f"| {name} | {m['count']} | {_fmt_pct(m['refusal_accuracy'])} | "
            f"{_fmt_pct(m['false_refusal_rate'])} | {_fmt_pct(m['tool_compliance'])} | "
            f"{_fmt_pct(m['pre_verifier_citation_validity'])} | "
            f"{_fmt_pct(m['post_verifier_citation_validity'])} | "
            f"{_fmt_pct(m['retrieval_recall_at_k'])} | "
            f"{m['p50_ms']:6.2f} | {m['p95_ms']:6.2f} |"
        )

    print(_row("overall", ov))
    for cat, m in summary["by_category"].items():
        print(_row(cat, m))

    if summary["failures"]:
        print(f"\nObserved edge cases / partial-recall cases ({len(summary['failures'])}):")
        for f in summary["failures"]:
            print(
                f"  - {f['id']} ({f['category']}): refused={f['refused']} "
                f"reason={f['refusal_reason']} score={f['evidence_score']} "
                f"cov={f['lexical_coverage']} expected={f['expected_doc_ids']} "
                f"retrieved={f['retrieved_doc_ids']}"
            )


def main() -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

    ap = argparse.ArgumentParser(description="Evaluate grounded RAG pipeline.")
    ap.add_argument("--eval-file", default=str(ROOT / "data" / "eval_rag.jsonl"))
    ap.add_argument("--data", default=str(ROOT / "data" / "sample_news.jsonl"))
    ap.add_argument("--method", default="bm25", choices=["bm25", "hybrid", "bert", "tfidf"])
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--mode", default="auto", choices=["auto", "offline", "live"])
    ap.add_argument("--delay", type=float, default=0.0, help="Seconds to pause between cases (useful for rate-limited APIs).")
    ap.add_argument("--limit", type=int, default=None, help="Optional max number of eval cases to run.")
    ap.add_argument("--ablation", action="store_true", help="Run fault-injected pre-vs-post verifier ablation.")
    ap.add_argument("--output-json", default=None, help="Optional path to write full JSON results.")
    args = ap.parse_args()

    docs = load_corpus(args.data)
    index = build_index(docs, verbose=False)
    dense = None
    if args.method in ("hybrid", "bert"):
        from news_search.dense import DenseRetriever

        dense = DenseRetriever().fit(docs, verbose=False)
    engine = SearchEngine(index, dense=dense)

    if dense is not None:
        engine.search("warmup query", method="bert", top_k=1)

    cases = load_eval_cases(Path(args.eval_file))
    if args.limit is not None:
        cases = cases[: max(1, args.limit)]
    use_live = args.mode == "live" or (args.mode == "auto" and bool(os.getenv("LLM_API_KEY", "").strip()))

    if use_live:
        llm = OpenAILLMClient.from_env()
        if llm is None:
            print("[error] --mode live requested but LLM_API_KEY is unset.", file=sys.stderr)
            return 2
        run_label = f"Live LLM ({llm.model})"
    else:
        llm = ExtractiveLLMClient(engine)
        run_label = "Offline Extractive LLM"

    primary = run_eval(
        engine,
        cases,
        llm,
        method=args.method,
        top_k=args.top_k,
        delay=args.delay,
    )
    print_report(primary, run_label)

    payload: Dict[str, Any] = {"mode": "live" if use_live else "offline", "primary": primary}
    if args.ablation:
        faulty = FaultyLLMClient(ExtractiveLLMClient(engine))
        ablation = run_eval(engine, cases, faulty, method=args.method, top_k=args.top_k)
        print_report(ablation, "Fault-Injected Safeguard Ablation")
        payload["ablation"] = ablation

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
