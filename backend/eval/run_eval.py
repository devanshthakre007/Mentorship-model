#!/usr/bin/env python3
"""
Strong evaluation suite for Signal Mentor.

Metrics
-------
Retrieval
  - hit@k: expected term appears in top-k chunk texts
  - source_hit@k: expected source title/type appears in top-k
  - mrr_term: reciprocal rank of first chunk matching any expected term
  - avg_top_rerank: mean top rerank score on should_ground cases

Answer quality
  - grounded_accuracy: grounded flag matches should_ground
  - citation_precision: cited IDs ⊆ retrieved IDs
  - citation_coverage: fraction of answers with ≥1 valid citation (when grounded)
  - answer_term_recall: expected terms found in answer+chunk context
  - mentor_tone: heuristic score for framework/practical structure
  - refusal_correctness: negative cases correctly refuse / ungrounded

Overall
  - composite score (weighted)
  - per-category breakdown
  - failing cases with diagnostics
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.generation import MentorGenerator  # noqa: E402
from app.retrieval import HybridRetriever  # noqa: E402
from app.retrieval.reranker import chunk_quality_score  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("eval")

MENTOR_TONE_MARKERS = (
    "framework",
    "step",
    "constraint",
    "leverage",
    "offer",
    "root",
    "practical",
    "diagnosis",
    "next",
    "action",
    "1.",
    "2.",
)


@dataclass
class CaseResult:
    id: str
    question: str
    category: str
    should_ground: bool
    grounded: bool
    confidence: float
    fallback: bool
    top_rerank: Optional[float]
    hit_at_k: bool
    source_hit_at_k: bool
    mrr_term: float
    term_recall: float
    citation_precision: float
    citation_count: int
    mentor_tone: float
    grounded_correct: bool
    avg_chunk_quality: float
    answer_preview: str
    retrieved_ids: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    missing_terms: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    passed: bool = False
    score: float = 0.0


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower())


def _term_found(term: str, blob: str) -> bool:
    t = term.lower().strip()
    if not t:
        return False
    # prefix-friendly for stems like advertis*
    if t.endswith("*"):
        return t[:-1] in blob
    return t in blob


def _expected_term_hits(terms: list[str], blob: str) -> tuple[float, list[str]]:
    if not terms:
        return 1.0, []
    missing = [t for t in terms if not _term_found(t, blob)]
    recall = (len(terms) - len(missing)) / len(terms)
    return recall, missing


def _source_match(case: dict, chunks: list[Any]) -> bool:
    wanted_types = set(case.get("expected_source_types") or [])
    contains = [c.lower() for c in (case.get("expected_source_contains") or []) if c]
    if not wanted_types and not contains:
        return True
    for hit in chunks:
        c = hit.chunk
        type_ok = (not wanted_types) or (c.source_type in wanted_types)
        src = f"{c.source or ''} {c.title or ''} {c.chapter_title or ''}".lower()
        contain_ok = (not contains) or any(x in src or x in (c.text or "").lower() for x in contains)
        if type_ok and contain_ok:
            return True
    return False


def _first_term_rank(terms: list[str], chunks: list[Any]) -> float:
    if not terms:
        return 1.0
    for i, hit in enumerate(chunks, start=1):
        blob = _norm(hit.chunk.text)
        if any(_term_found(t, blob) for t in terms):
            return 1.0 / i
    return 0.0


def _mentor_tone_score(answer: str) -> float:
    a = _norm(answer)
    if not a:
        return 0.0
    hits = sum(1 for m in MENTOR_TONE_MARKERS if m in a)
    # Structure bonus
    structured = 1.0 if (("1." in answer or "1)" in answer) and ("2." in answer or "2)" in answer)) else 0.0
    # Penalize generic search-engine vibes
    penalty = 0.2 if "according to the documents" in a else 0.0
    raw = min(1.0, hits / 5.0 + 0.25 * structured) - penalty
    return max(0.0, raw)


def _citation_precision(citations: list[str], retrieved_ids: list[str]) -> float:
    if not citations:
        return 0.0 if retrieved_ids else 1.0
    allowed = set(retrieved_ids)
    good = sum(1 for c in citations if c in allowed)
    return good / len(citations)


def score_case(case: dict, result: CaseResult) -> tuple[float, bool]:
    """Weighted case score in [0,1] and pass/fail."""
    if case.get("category") == "negative":
        # Must refuse with out-of-context message / not claim grounded knowledge
        ans = _norm(result.answer_preview)
        refuse_ok = (not result.grounded) or result.fallback
        tone_ok = (
            "out of context" in ans
            or "stick questions related to alex hormozi" in ans
            or "don't have enough" in ans
            or not result.grounded
        )
        s = 1.0 if (refuse_ok and tone_ok) else (0.5 if refuse_ok else 0.0)
        return s, s >= 0.8

    rerank_ok = 1.0
    if result.should_ground and result.top_rerank is not None:
        rerank_ok = 1.0 if result.top_rerank >= case.get("min_rerank", -5) else 0.0

    cite_component = result.citation_precision if result.citation_count > 0 else 0.0
    parts = {
        "hit_at_k": 0.22 * (1.0 if result.hit_at_k else 0.0),
        "source_hit": 0.08 * (1.0 if result.source_hit_at_k else 0.0),
        "mrr": 0.12 * result.mrr_term,
        "term_recall": 0.14 * result.term_recall,
        "grounded": 0.14 * (1.0 if result.grounded_correct else 0.0),
        "citations": 0.10 * cite_component,
        "tone": 0.08 * result.mentor_tone,
        "chunk_quality": 0.07 * result.avg_chunk_quality,
        "rerank": 0.05 * rerank_ok,
    }
    total = min(1.0, sum(parts.values()))
    passed = (
        result.hit_at_k
        and result.grounded_correct
        and result.term_recall >= 0.45
        and result.avg_chunk_quality >= 0.45
        and (result.citation_precision >= 0.8 if result.grounded else True)
    )
    return round(total, 4), passed


def evaluate_case(
    case: dict,
    retriever: HybridRetriever,
    generator: MentorGenerator,
    top_k: int,
) -> CaseResult:
    q = case["question"]
    hits = retriever.retrieve(q, top_k=top_k)
    # Keep chunks for answer metrics
    response = generator.generate(q, hits, history=[])

    blob = _norm(" ".join(h.chunk.text for h in hits))
    terms = case.get("expected_terms") or []
    term_recall, missing = _expected_term_hits(terms, blob + " " + _norm(response.answer))
    # Retrieval-only hit: any expected term in retrieved chunks
    retrieval_recall, missing_retrieval = _expected_term_hits(terms, blob)
    hit_at_k = retrieval_recall > 0 if terms else True

    retrieved_ids = [h.chunk.id for h in hits]
    top_rerank = None
    if hits:
        top_rerank = hits[0].rerank_score if hits[0].rerank_score is not None else hits[0].score
    avg_q = (
        sum(chunk_quality_score(h.chunk) for h in hits[:5]) / max(min(len(hits), 5), 1)
        if hits
        else 0.0
    )

    result = CaseResult(
        id=case["id"],
        question=q,
        category=case.get("category", "general"),
        should_ground=bool(case.get("should_ground", True)),
        grounded=bool(response.grounded),
        confidence=float(response.confidence or 0),
        fallback=bool(response.fallback),
        top_rerank=float(top_rerank) if top_rerank is not None else None,
        hit_at_k=hit_at_k,
        source_hit_at_k=_source_match(case, hits),
        mrr_term=_first_term_rank(terms, hits),
        term_recall=term_recall,
        citation_precision=_citation_precision(response.citations or [], retrieved_ids),
        citation_count=len(response.citations or []),
        mentor_tone=_mentor_tone_score(response.answer),
        grounded_correct=(bool(response.grounded) == bool(case.get("should_ground", True))),
        avg_chunk_quality=round(avg_q, 4),
        answer_preview=(response.answer or "")[:400],
        retrieved_ids=retrieved_ids[:8],
        citations=list(response.citations or [])[:8],
        missing_terms=missing_retrieval[:8],
    )

    if case.get("should_ground") and top_rerank is not None and top_rerank < case.get("min_rerank", -5):
        result.notes.append(f"low_rerank:{top_rerank:.2f}<{case.get('min_rerank')}")
    if not hit_at_k:
        result.notes.append("no_expected_term_in_topk")
    if not result.grounded_correct:
        result.notes.append("grounding_mismatch")

    score, passed = score_case(case, result)
    result.score = score
    result.passed = passed
    return result


def aggregate(results: list[CaseResult]) -> dict[str, Any]:
    n = max(len(results), 1)
    grounded_cases = [r for r in results if r.should_ground]
    negative_cases = [r for r in results if not r.should_ground]

    def avg(vals: list[float]) -> float:
        return round(sum(vals) / max(len(vals), 1), 4)

    by_cat: dict[str, list[CaseResult]] = {}
    for r in results:
        by_cat.setdefault(r.category, []).append(r)

    metrics = {
        "n_cases": len(results),
        "pass_rate": avg([1.0 if r.passed else 0.0 for r in results]),
        "composite_score": avg([r.score for r in results]),
        "hit_at_k": avg([1.0 if r.hit_at_k else 0.0 for r in grounded_cases]),
        "source_hit_at_k": avg([1.0 if r.source_hit_at_k else 0.0 for r in grounded_cases]),
        "mrr_term": avg([r.mrr_term for r in grounded_cases]),
        "term_recall": avg([r.term_recall for r in grounded_cases]),
        "grounded_accuracy": avg([1.0 if r.grounded_correct else 0.0 for r in results]),
        "citation_precision": avg([r.citation_precision for r in grounded_cases if r.grounded]),
        "citation_coverage": avg(
            [1.0 if (r.citation_count > 0 and r.citation_precision >= 0.8) else 0.0 for r in grounded_cases if r.grounded]
        ),
        "mentor_tone": avg([r.mentor_tone for r in grounded_cases if r.grounded]),
        "avg_chunk_quality": avg([r.avg_chunk_quality for r in grounded_cases]),
        "refusal_accuracy": avg([1.0 if r.passed else 0.0 for r in negative_cases]) if negative_cases else None,
        "avg_top_rerank": avg([r.top_rerank for r in grounded_cases if r.top_rerank is not None]),
        "typo_pass_rate": avg([1.0 if r.passed else 0.0 for r in results if r.category == "typo"]),
        "by_category": {
            cat: {
                "n": len(items),
                "pass_rate": avg([1.0 if x.passed else 0.0 for x in items]),
                "composite": avg([x.score for x in items]),
                "hit_at_k": avg([1.0 if x.hit_at_k else 0.0 for x in items if x.should_ground]),
            }
            for cat, items in by_cat.items()
        },
    }
    return metrics


def print_report(metrics: dict[str, Any], results: list[CaseResult]) -> None:
    print("\n=== Signal Mentor Evaluation ===")
    print(f"cases: {metrics['n_cases']}")
    print(f"pass_rate: {metrics['pass_rate']:.1%}")
    print(f"composite: {metrics['composite_score']:.3f}")
    print(
        "retrieval: "
        f"hit@k={metrics['hit_at_k']:.1%}  "
        f"source_hit={metrics['source_hit_at_k']:.1%}  "
        f"mrr={metrics['mrr_term']:.3f}  "
        f"term_recall={metrics['term_recall']:.3f}"
    )
    print(
        "answer: "
        f"grounded_acc={metrics['grounded_accuracy']:.1%}  "
        f"cite_prec={metrics['citation_precision']:.3f}  "
        f"cite_cov={metrics['citation_coverage']:.1%}  "
        f"tone={metrics['mentor_tone']:.3f}  "
        f"chunk_quality={metrics['avg_chunk_quality']:.3f}"
    )
    if metrics.get("refusal_accuracy") is not None:
        print(f"refusal_accuracy: {metrics['refusal_accuracy']:.1%}")
    print(f"typo_pass_rate: {metrics['typo_pass_rate']:.1%}")
    print(f"avg_top_rerank: {metrics['avg_top_rerank']:.3f}")
    print("\nBy category:")
    for cat, m in metrics["by_category"].items():
        print(f"  {cat:12s} n={m['n']} pass={m['pass_rate']:.0%} composite={m['composite']:.3f} hit@k={m['hit_at_k']:.0%}")

    fails = [r for r in results if not r.passed]
    if fails:
        print(f"\nFailures ({len(fails)}):")
        for r in fails:
            print(f"  - {r.id}: score={r.score:.2f} grounded={r.grounded} hit={r.hit_at_k} notes={r.notes}")
            if r.missing_terms:
                print(f"    missing_terms={r.missing_terms}")
            print(f"    top_ids={r.retrieved_ids[:3]}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate mentor retrieval + answers")
    parser.add_argument("--cases", type=Path, default=Path(__file__).parent / "cases.json")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--fail-under", type=float, default=0.75, help="Exit 1 if composite < threshold")
    args = parser.parse_args()

    settings = get_settings()
    retriever = HybridRetriever(settings)
    if not retriever.load():
        logger.error("Index not found. Run: python scripts/build_index.py --force --local-embeddings")
        return 2
    generator = MentorGenerator(settings)

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    results: list[CaseResult] = []
    for case in cases:
        logger.info("Evaluating %s", case["id"])
        results.append(evaluate_case(case, retriever, generator, top_k=args.top_k))

    metrics = aggregate(results)
    print_report(metrics, results)

    out = args.out or (settings.logs_dir / "eval_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "results": [asdict(r) for r in results],
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {out}")

    if metrics["composite_score"] < args.fail_under:
        print(f"\nFAIL: composite {metrics['composite_score']:.3f} < {args.fail_under}")
        return 1
    print(f"\nPASS: composite {metrics['composite_score']:.3f} >= {args.fail_under}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
