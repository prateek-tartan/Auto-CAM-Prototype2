"""Lexical retrieval over chunks (BM25-style)."""

from __future__ import annotations

import math
import re
from collections import Counter

from app.models import Chunk, SectionEvidence
from app.prompts.sections import SECTION_RETRIEVAL_QUERIES

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in TOKEN_RE.findall(text)]


class LexicalIndex:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.doc_term_freqs = [Counter(tokenize(chunk.text)) for chunk in chunks]
        self.doc_lengths = [sum(freq.values()) for freq in self.doc_term_freqs]
        self.avg_len = (sum(self.doc_lengths) / len(self.doc_lengths)) if self.doc_lengths else 1.0
        df: Counter[str] = Counter()
        for freq in self.doc_term_freqs:
            df.update(freq.keys())
        n_docs = max(1, len(chunks))
        self.idf = {
            term: math.log((n_docs - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in df.items()
        }

    def score(self, query: str, chunk_idx: int) -> float:
        terms = tokenize(query)
        if not terms:
            return 0.0
        freq = self.doc_term_freqs[chunk_idx]
        doc_len = self.doc_lengths[chunk_idx] or 1
        k1 = 1.2
        b = 0.75
        score = 0.0
        for term in terms:
            tf = freq.get(term, 0)
            if tf == 0:
                continue
            idf = self.idf.get(term, 0.0)
            norm = k1 * (1 - b + b * doc_len / self.avg_len)
            score += idf * (tf * (k1 + 1) / (tf + norm))
        return score


def build_lexical_index(chunks: list[Chunk]) -> LexicalIndex:
    return LexicalIndex(chunks)


def score_lexical_candidates(index: LexicalIndex, query: str) -> list[tuple[int, float]]:
    ranked = sorted(
        ((idx, index.score(query, idx)) for idx in range(len(index.chunks))),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked


def retrieve_section_evidence(
    index: LexicalIndex,
    section: str,
    top_k: int,
    max_tokens: int,
    query_override: str | None = None,
) -> SectionEvidence:
    query = (query_override or SECTION_RETRIEVAL_QUERIES.get(section, section.lower())).strip()
    ranked = score_lexical_candidates(index, query)
    selected: list[Chunk] = []
    token_budget = 0
    for idx, score in ranked:
        if score <= 0 and selected:
            break
        chunk = index.chunks[idx]
        if len(selected) >= top_k:
            break
        if chunk.token_estimate > max_tokens:
            continue
        if token_budget + chunk.token_estimate > max_tokens:
            continue
        selected.append(chunk)
        token_budget += chunk.token_estimate

    return SectionEvidence(section=section, query=query, chunks=selected)
