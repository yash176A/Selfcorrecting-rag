"""FAISS-backed vector store.

Uses an inner-product index over L2-normalized embeddings, which is equivalent to
cosine similarity. Documents are chunked on paragraph boundaries with a soft token
cap so retrieval returns focused, citable passages rather than whole files.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import faiss

from .embeddings import Embeddings, get_embeddings


@dataclass
class Chunk:
    doc_id: str
    chunk_id: int
    text: str
    score: float = 0.0


@dataclass
class RetrievalResult:
    query: str
    chunks: List[Chunk] = field(default_factory=list)

    @property
    def context(self) -> str:
        return "\n\n".join(f"[{c.doc_id}#{c.chunk_id}] {c.text}" for c in self.chunks)


def _chunk_text(text: str, max_words: int = 90) -> List[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[str] = []
    for para in paragraphs:
        words = para.split()
        if len(words) <= max_words:
            chunks.append(para)
        else:
            for i in range(0, len(words), max_words):
                chunks.append(" ".join(words[i : i + max_words]))
    return chunks


class VectorStore:
    def __init__(self, embeddings: Embeddings | None = None) -> None:
        self.embeddings = embeddings or get_embeddings()
        self.index = faiss.IndexFlatIP(self.embeddings.dim)
        self.chunks: List[Chunk] = []

    def add_documents(self, docs: dict[str, str]) -> int:
        texts: List[str] = []
        for doc_id, content in docs.items():
            for i, chunk_text in enumerate(_chunk_text(content)):
                self.chunks.append(Chunk(doc_id=doc_id, chunk_id=i, text=chunk_text))
                texts.append(chunk_text)
        if texts:
            vectors = self.embeddings.embed(texts)
            self.index.add(vectors)
        return len(texts)

    @classmethod
    def from_directory(cls, corpus_dir: str, embeddings: Embeddings | None = None) -> "VectorStore":
        store = cls(embeddings=embeddings)
        docs: dict[str, str] = {}
        for path in sorted(Path(corpus_dir).glob("*.md")):
            docs[path.stem] = path.read_text(encoding="utf-8")
        if not docs:
            raise FileNotFoundError(f"No .md documents found in {corpus_dir!r}")
        store.add_documents(docs)
        return store

    def search(self, query: str, k: int) -> RetrievalResult:
        if self.index.ntotal == 0:
            return RetrievalResult(query=query, chunks=[])
        qvec = self.embeddings.embed([query])
        k = min(k, self.index.ntotal)
        scores, idxs = self.index.search(qvec, k)
        chunks: List[Chunk] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            base = self.chunks[idx]
            chunks.append(Chunk(base.doc_id, base.chunk_id, base.text, float(score)))
        return RetrievalResult(query=query, chunks=chunks)
