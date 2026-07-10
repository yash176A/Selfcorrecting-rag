"""Central configuration.

Every tunable lives here or is overridable via environment variables, so nothing
operationally relevant is hardcoded in the pipeline logic. See docs/adr-002 for why
we default to a fully-offline stack.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None else default


@dataclass(frozen=True)
class Settings:
    # Retrieval. Initial k is deliberately tight; the self-correction loop widens it
    # when the first attempt does not adequately address the question.
    embedding_dim: int = _env_int("SCRAG_EMBED_DIM", 512)
    top_k: int = _env_int("SCRAG_TOP_K", 2)
    top_k_expanded: int = _env_int("SCRAG_TOP_K_EXPANDED", 8)

    # Self-correction loop
    max_iterations: int = _env_int("SCRAG_MAX_ITERS", 3)
    grounding_threshold: float = _env_float("SCRAG_GROUNDING_THRESHOLD", 0.60)
    relevance_threshold: float = _env_float("SCRAG_RELEVANCE_THRESHOLD", 0.42)

    # Backends: "offline" (deterministic, no keys) or "openai"
    embedding_backend: str = os.getenv("SCRAG_EMBED_BACKEND", "offline")
    llm_backend: str = os.getenv("SCRAG_LLM_BACKEND", "offline")
    openai_model: str = os.getenv("SCRAG_OPENAI_MODEL", "gpt-4o-mini")

    corpus_dir: str = os.getenv("SCRAG_CORPUS_DIR", "data/corpus")


settings = Settings()
