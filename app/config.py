"""Runtime settings for the Auto-CAM backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _optional_env(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


@dataclass(frozen=True)
class Settings:
    max_docx_bytes: int = int(os.getenv("MAX_DOCX_BYTES", "10485760"))
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    openai_temperature: float = float(os.getenv("OPENAI_TEMPERATURE", "0"))
    openai_reasoning_effort: str | None = field(default_factory=lambda: _optional_env("OPENAI_REASONING_EFFORT"))
    openai_reasoning_summary: str | None = field(default_factory=lambda: _optional_env("OPENAI_REASONING_SUMMARY"))
    openai_output_version: str | None = field(default_factory=lambda: _optional_env("OPENAI_OUTPUT_VERSION"))
    default_generation_mode: str = os.getenv("CAM_GENERATION_MODE", "parallel_retrieval")
    output_filename: str = os.getenv("CAM_OUTPUT_FILENAME", "CAM.md")
    outputs_dir: str = os.getenv("CAM_OUTPUTS_DIR", "outputs")
    outputs_keep_recent_md: int = int(os.getenv("CAM_OUTPUTS_KEEP_RECENT_MD", "5"))
    webhook_timeout_seconds: int = int(os.getenv("WEBHOOK_TIMEOUT_SECONDS", "15"))
    max_chunk_tokens: int = int(os.getenv("MAX_CHUNK_TOKENS", "900"))
    chunk_overlap_units: int = int(os.getenv("CHUNK_OVERLAP_UNITS", "2"))
    dense_chunk_reduction_factor: float = float(os.getenv("DENSE_CHUNK_REDUCTION_FACTOR", "0.6"))
    max_chunks: int = int(os.getenv("MAX_CHUNKS", "800"))
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "6"))
    max_retrieval_tokens_per_section: int = int(os.getenv("MAX_RETRIEVAL_TOKENS_PER_SECTION", "2600"))
    retrieval_mode: str = os.getenv("RETRIEVAL_MODE", "hybrid").strip().lower()
    retrieval_lexical_top_k: int = int(os.getenv("RETRIEVAL_LEXICAL_TOP_K", "20"))
    retrieval_semantic_top_k: int = int(os.getenv("RETRIEVAL_SEMANTIC_TOP_K", "20"))
    retrieval_final_top_k: int = int(os.getenv("RETRIEVAL_FINAL_TOP_K", "8"))
    retrieval_rrf_k: int = int(os.getenv("RETRIEVAL_RRF_K", "60"))
    retrieval_enable_rerank: bool = os.getenv("RETRIEVAL_ENABLE_RERANK", "true").strip().lower() == "true"
    retrieval_numeric_boost: float = float(os.getenv("RETRIEVAL_NUMERIC_BOOST", "0.2"))
    retrieval_entity_boost: float = float(os.getenv("RETRIEVAL_ENTITY_BOOST", "0.2"))
    embeddings_provider: str = os.getenv("EMBEDDINGS_PROVIDER", "auto").strip().lower()
    embeddings_model: str = os.getenv("EMBEDDINGS_MODEL", "text-embedding-3-small")
    tokenizer_mode: str = os.getenv("TOKENIZER_MODE", "provider").strip().lower()
    max_total_model_calls: int = int(os.getenv("MAX_TOTAL_MODEL_CALLS", "20"))
    max_parallel_sections: int = int(os.getenv("MAX_PARALLEL_SECTIONS", "4"))
    section_retry_attempts: int = int(os.getenv("SECTION_RETRY_ATTEMPTS", "0"))
    default_structure_profile: str = os.getenv("STRUCTURE_PROFILE", "system_prompt_adaptive")
    default_numeric_strictness: str = os.getenv("NUMERIC_STRICTNESS", "trust_input")
    default_execution_mode: str = os.getenv("EXECUTION_MODE", "serial")
    default_progress_verbose: bool = os.getenv("PROGRESS_VERBOSE", "true").strip().lower() == "true"
    enable_final_verifier: bool = os.getenv("ENABLE_FINAL_VERIFIER", "false").strip().lower() == "true"
    final_verifier_max_rewrite_rounds: int = int(os.getenv("FINAL_VERIFIER_MAX_REWRITE_ROUNDS", "0"))
    enable_final_reformulator: bool = os.getenv("ENABLE_FINAL_REFORMULATOR", "false").strip().lower() == "true"
    log_level: str = os.getenv("CAM_LOG_LEVEL", "INFO").upper()
    log_format: str = os.getenv(
        "CAM_LOG_FORMAT",
        "%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


settings = Settings()
