"""Grounding + relevance evaluator (the 'critic' agent).

Two independent grades drive the self-correction loop, mirroring how corrective-RAG
systems separate faithfulness from retrieval quality:

  1. GROUNDING (faithfulness): is the answer supported by the retrieved context?
     Combines semantic alignment (answer vs context embedding cosine) with lexical
     support (fraction of the answer's content tokens present in the context).
     Catches fabrication.

  2. RELEVANCE (answer quality): does the answer actually address the question?
     Semantic alignment between the question and the answer. Catches the case where
     retrieval surfaced the wrong passages, so the answer is faithful to context but
     off-topic for the question.

An answer is accepted only when BOTH grades clear their thresholds. Otherwise the
graph routes to refinement (query expansion + wider retrieval) and retries. Both
grades are embedding-based, so evaluation runs offline and deterministically.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .config import settings
from .embeddings import Embeddings, get_embeddings

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are",
    "was", "were", "be", "with", "that", "this", "it", "as", "by", "at", "from",
    "i", "you", "we", "they", "have", "has", "not", "enough", "grounded", "context",
    "answer", "dont", "don", "what", "how", "does", "do", "when", "which", "why",
}


def _content_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP and len(t) > 2]


@dataclass
class GroundingReport:
    score: float
    grounding: float
    relevance: float
    lexical_support: float
    is_grounded: bool
    reason: str


class GroundingEvaluator:
    def __init__(
        self,
        embeddings: Embeddings | None = None,
        grounding_threshold: float | None = None,
        relevance_threshold: float | None = None,
    ) -> None:
        self.embeddings = embeddings or get_embeddings()
        self.grounding_threshold = (
            grounding_threshold if grounding_threshold is not None else settings.grounding_threshold
        )
        self.relevance_threshold = (
            relevance_threshold if relevance_threshold is not None else settings.relevance_threshold
        )

    def _cosine(self, a: str, b: str) -> float:
        vecs = self.embeddings.embed([a, b])
        return float(np.clip(np.dot(vecs[0], vecs[1]), 0.0, 1.0))

    def _lexical_support(self, answer: str, context: str) -> float:
        ans_tokens = _content_tokens(answer)
        if not ans_tokens:
            return 0.0
        ctx_tokens = set(_content_tokens(context))
        return sum(1 for t in ans_tokens if t in ctx_tokens) / len(ans_tokens)

    def evaluate(self, question: str, answer: str, context: str) -> GroundingReport:
        refusal = "don't have enough grounded context" in answer.lower()
        semantic = self._cosine(answer, context)
        lexical = self._lexical_support(answer, context)
        grounding = 0.5 * semantic + 0.5 * lexical
        relevance = 0.0 if refusal else self._cosine(question, answer)
        score = 0.5 * grounding + 0.5 * relevance

        grounded_ok = (not refusal) and grounding >= self.grounding_threshold
        relevant_ok = relevance >= self.relevance_threshold
        is_grounded = grounded_ok and relevant_ok

        if refusal:
            reason = "Model abstained: retrieved context did not support an answer."
        elif not grounded_ok:
            reason = f"Weak grounding ({grounding:.2f} < {self.grounding_threshold:.2f}); possible fabrication."
        elif not relevant_ok:
            reason = f"Off-topic ({relevance:.2f} < {self.relevance_threshold:.2f}); retrieval likely missed the answer."
        else:
            reason = "Answer is faithful to context and addresses the question."
        return GroundingReport(score, grounding, relevance, lexical, is_grounded, reason)
