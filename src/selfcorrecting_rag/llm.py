"""LLM generation layer.

`OfflineLLM` is a deterministic, context-grounded extractive generator. It exists so
the whole pipeline runs and is measurable with zero external calls: it can only
answer from retrieved context, which makes the grounding evaluator and the
self-correction loop behave meaningfully in tests and CI. `OpenAILLM` is the
production path.
"""
from __future__ import annotations

import re
from typing import Protocol

from .config import settings

_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class LLM(Protocol):
    def generate(self, question: str, context: str) -> str: ...


class OfflineLLM:
    """Extractive, grounded generator.

    Scores each context sentence by lexical overlap with the question and returns the
    best-supported sentences. When retrieved context is weak, the answer is
    deliberately thin, which is exactly what the evaluator should catch and correct.
    """

    def __init__(self, max_sentences: int = 2) -> None:
        self.max_sentences = max_sentences

    def generate(self, question: str, context: str) -> str:
        q_tokens = _tokens(question)
        # strip retrieval tags like "[doc#3]" before sentence splitting
        clean = re.sub(r"\[[^\]]+\]", "", context)
        sentences = [s.strip() for s in _SENT_RE.split(clean) if s.strip()]
        if not sentences:
            return "I don't have enough grounded context to answer that."
        scored = []
        for sent in sentences:
            overlap = len(q_tokens & _tokens(sent))
            if overlap:
                scored.append((overlap, sent))
        if not scored:
            return "I don't have enough grounded context to answer that."
        scored.sort(key=lambda x: (-x[0], len(x[1])))
        chosen = [s for _, s in scored[: self.max_sentences]]
        return " ".join(chosen)


class OpenAILLM:
    def __init__(self, model: str | None = None) -> None:
        from openai import OpenAI

        self._client = OpenAI()
        self._model = model or settings.openai_model

    def generate(self, question: str, context: str) -> str:
        system = (
            "You are a retrieval-grounded assistant. Answer ONLY using the provided "
            "context. If the context is insufficient, say so explicitly. Never invent facts."
        )
        user = f"Context:\n{context}\n\nQuestion: {question}\n\nGrounded answer:"
        resp = self._client.chat.completions.create(
            model=self._model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return (resp.choices[0].message.content or "").strip()


def get_llm() -> LLM:
    if settings.llm_backend == "openai":
        return OpenAILLM()
    return OfflineLLM()
