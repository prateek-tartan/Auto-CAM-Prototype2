"""Semantic retrieval using embedding vectors with graceful fallback."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any

from app.config import settings
from app.models import Chunk

logger = logging.getLogger(__name__)


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vec)) or 1.0
    return [value / norm for value in vec]


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    size = min(len(left), len(right))
    return sum(left[idx] * right[idx] for idx in range(size))


def _fallback_embed(text: str, dim: int = 192) -> list[float]:
    # Deterministic no-network fallback for tests/offline mode.
    vec = [0.0] * dim
    for token in text.lower().split():
        slot = hash(token) % dim
        vec[slot] += 1.0
    return _normalize(vec)


def _resolve_embeddings_provider() -> str:
    configured = settings.embeddings_provider
    if configured == "openai":
        return configured
    return "openai"


def _create_embedder() -> Any | None:
    provider = _resolve_embeddings_provider()
    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            return None
        try:
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(model=settings.embeddings_model)
        except Exception as exc:  # pragma: no cover - optional runtime path
            logger.warning("semantic_embedder_openai_unavailable error=%s", exc)
            return None
    return None


@dataclass
class SemanticIndex:
    chunks: list[Chunk]
    vectors: list[list[float]]
    enabled: bool
    embedder: Any | None = None

    def score(self, query_vector: list[float], chunk_idx: int) -> float:
        if not self.enabled:
            return 0.0
        return _cosine(query_vector, self.vectors[chunk_idx])


def build_semantic_index(chunks: list[Chunk]) -> SemanticIndex:
    embedder = _create_embedder()
    if embedder is None:
        logger.warning("semantic_retrieval_disabled reason=embedder_unavailable fallback=lexical")
        return SemanticIndex(
            chunks=chunks,
            vectors=[_fallback_embed(chunk.text) for chunk in chunks],
            enabled=False,
            embedder=None,
        )

    try:
        vectors = embedder.embed_documents([chunk.text for chunk in chunks])
        norm_vectors = [_normalize([float(value) for value in vector]) for vector in vectors]
        return SemanticIndex(chunks=chunks, vectors=norm_vectors, enabled=True, embedder=embedder)
    except Exception as exc:  # pragma: no cover - provider/runtime path
        logger.warning("semantic_retrieval_failed fallback=lexical error=%s", exc)
        return SemanticIndex(
            chunks=chunks,
            vectors=[_fallback_embed(chunk.text) for chunk in chunks],
            enabled=False,
            embedder=None,
        )


def embed_query(index: SemanticIndex, query: str) -> list[float]:
    embedder = index.embedder
    if not index.enabled or embedder is None:
        return _fallback_embed(query)
    try:
        vector = embedder.embed_query(query)
        return _normalize([float(value) for value in vector])
    except Exception as exc:  # pragma: no cover - provider/runtime path
        logger.warning("semantic_query_embed_failed fallback=lexical error=%s", exc)
        return _fallback_embed(query)


def score_semantic_candidates(
    index: SemanticIndex,
    query: str,
) -> list[tuple[int, float]]:
    if not index.chunks:
        return []
    query_vector = embed_query(index, query)
    ranked = sorted(
        ((idx, index.score(query_vector, idx)) for idx in range(len(index.chunks))),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked
