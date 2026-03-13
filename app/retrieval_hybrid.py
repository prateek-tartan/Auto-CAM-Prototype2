"""Hybrid retrieval: lexical + semantic fusion with lightweight reranking."""

from __future__ import annotations

import logging
from collections import defaultdict

from app.config import settings
from app.models import Chunk, NumericFact, SectionEvidence
from app.query_builder import SectionQuery
from app.retrieval_lexical import LexicalIndex, score_lexical_candidates, tokenize
from app.retrieval_semantic import SemanticIndex, score_semantic_candidates

logger = logging.getLogger(__name__)


def _reciprocal_rank_fusion(
    lexical: list[tuple[int, float]],
    semantic: list[tuple[int, float]],
    rrf_k: int,
) -> dict[int, float]:
    fused: dict[int, float] = defaultdict(float)
    for rank, (idx, _) in enumerate(lexical, start=1):
        fused[idx] += 1.0 / (rrf_k + rank)
    for rank, (idx, _) in enumerate(semantic, start=1):
        fused[idx] += 1.0 / (rrf_k + rank)
    return fused


def _entity_overlap_score(chunk: Chunk, required_entity_hints: list[str]) -> float:
    if not required_entity_hints:
        return 0.0
    haystack = chunk.text.lower()
    matches = sum(1 for hint in required_entity_hints if hint.lower() in haystack)
    if matches == 0:
        return 0.0
    return min(1.0, matches / max(1, len(required_entity_hints)))


def _lexical_overlap_score(chunk: Chunk, query: str) -> float:
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return 0.0
    chunk_tokens = set(tokenize(chunk.text))
    overlap = len(query_tokens & chunk_tokens)
    return overlap / max(1, len(query_tokens))


def _numeric_boost_score(chunk: Chunk, numeric_facts: list[NumericFact]) -> float:
    if not numeric_facts:
        return 0.0
    metric_tokens = {fact.metric_name.lower() for fact in numeric_facts}
    text = chunk.text.lower()
    hits = sum(1 for token in metric_tokens if token in text)
    return min(1.0, hits / max(1, len(metric_tokens)))


def retrieve_section_evidence_hybrid(
    *,
    section: str,
    section_query: SectionQuery,
    lexical_index: LexicalIndex,
    semantic_index: SemanticIndex | None,
    numeric_facts: list[NumericFact],
    max_tokens: int,
) -> tuple[SectionEvidence, dict[str, float | int]]:
    lexical_ranked = score_lexical_candidates(lexical_index, section_query.query_text)[: settings.retrieval_lexical_top_k]
    semantic_ranked: list[tuple[int, float]] = []
    if semantic_index is not None and semantic_index.enabled:
        semantic_ranked = score_semantic_candidates(semantic_index, section_query.query_text)[
            : settings.retrieval_semantic_top_k
        ]

    if semantic_ranked:
        fused = _reciprocal_rank_fusion(lexical_ranked, semantic_ranked, rrf_k=settings.retrieval_rrf_k)
    else:
        fused = {idx: score for idx, score in lexical_ranked}

    reranked: list[tuple[int, float]] = []
    for idx, fused_score in fused.items():
        chunk = lexical_index.chunks[idx]
        score = fused_score
        if settings.retrieval_enable_rerank:
            score += _lexical_overlap_score(chunk, section_query.query_text) * 0.3
            score += _entity_overlap_score(chunk, section_query.required_entity_hints) * settings.retrieval_entity_boost
            if section_query.is_numeric_section:
                score += _numeric_boost_score(chunk, numeric_facts) * settings.retrieval_numeric_boost
        reranked.append((idx, score))
    reranked.sort(key=lambda item: item[1], reverse=True)

    selected: list[Chunk] = []
    token_budget = 0
    score_sum = 0.0
    for idx, score in reranked:
        if len(selected) >= settings.retrieval_final_top_k:
            break
        chunk = lexical_index.chunks[idx]
        if chunk.token_estimate > max_tokens:
            continue
        if token_budget + chunk.token_estimate > max_tokens:
            continue
        selected.append(chunk)
        token_budget += chunk.token_estimate
        score_sum += score

    avg_score = score_sum / len(selected) if selected else 0.0
    evidence = SectionEvidence(section=section, query=section_query.query_text, chunks=selected)
    metrics: dict[str, float | int] = {
        "lexical_candidates": len(lexical_ranked),
        "semantic_candidates": len(semantic_ranked),
        "reranked_candidates": len(reranked),
        "selected_candidates": len(selected),
        "avg_candidate_score": avg_score,
    }
    return evidence, metrics
