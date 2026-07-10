"""Self-correcting RAG graph.

    ┌──────────┐   ┌──────────┐   ┌───────────┐
    │ retrieve │──▶│ generate │──▶│ evaluate  │
    └──────────┘   └──────────┘   └─────┬─────┘
         ▲                               │
         │        grounded? no           │ grounded? yes
         │   (within iteration budget)   ▼
    ┌──────────┐                     ┌───────┐
    │  refine  │◀────────────────────│  END  │
    └──────────┘                     └───────┘

`refine` performs query expansion using salient terms from the retrieved context and
widens `k`, then loops back into `retrieve`. The loop is bounded by
`settings.max_iterations`, after which the best-scoring attempt is returned.
"""
from __future__ import annotations

import re
from typing import List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from .config import settings
from .evaluator import GroundingEvaluator, GroundingReport
from .llm import LLM, get_llm
from .vectorstore import VectorStore

_TOKEN_RE = re.compile(r"[a-z0-9]{4,}")


class RAGState(TypedDict, total=False):
    question: str
    query: str
    iteration: int
    context: str
    answer: str
    report: GroundingReport
    best_answer: str
    best_score: float
    best_report: GroundingReport
    abstained: bool
    trace: List[dict]


class SelfCorrectingRAG:
    def __init__(
        self,
        store: VectorStore,
        llm: Optional[LLM] = None,
        evaluator: Optional[GroundingEvaluator] = None,
    ) -> None:
        self.store = store
        self.llm = llm or get_llm()
        self.evaluator = evaluator or GroundingEvaluator(embeddings=store.embeddings)
        self.app = self._build()

    # ---- nodes -----------------------------------------------------------------
    def _retrieve(self, state: RAGState) -> RAGState:
        # Recall widens with each refinement pass: tight first, then progressively
        # broader so a missed answer passage gets a chance to surface.
        iteration = state.get("iteration", 0)
        if iteration == 0:
            k = settings.top_k
        else:
            step = settings.top_k_expanded - settings.top_k
            k = settings.top_k + step * iteration
        result = self.store.search(state["query"], k=k)
        return {"context": result.context}

    def _generate(self, state: RAGState) -> RAGState:
        answer = self.llm.generate(state["question"], state["context"])
        return {"answer": answer}

    def _evaluate(self, state: RAGState) -> RAGState:
        report = self.evaluator.evaluate(state["question"], state["answer"], state["context"])
        trace = state.get("trace", [])
        trace = trace + [
            {
                "iteration": state.get("iteration", 0),
                "query": state["query"],
                "score": round(report.score, 4),
                "grounded": report.is_grounded,
            }
        ]
        best_score = state.get("best_score", -1.0)
        update: RAGState = {"report": report, "trace": trace}
        if report.score > best_score:
            update["best_score"] = report.score
            update["best_answer"] = state["answer"]
            update["best_report"] = report
        return update

    def _refine(self, state: RAGState) -> RAGState:
        """Advance the correction loop.

        Primary lever is widening recall (handled in `_retrieve` via the iteration
        counter). As a second-stage escalation only, once recall has already been
        widened at least once, we also augment the query with salient context terms
        to nudge retrieval toward a different neighborhood.
        """
        iteration = state.get("iteration", 0) + 1
        query = state["question"]
        if iteration >= 2:
            context_terms = _TOKEN_RE.findall(state.get("context", "").lower())
            question_terms = set(_TOKEN_RE.findall(state["question"].lower()))
            freq: dict[str, int] = {}
            for term in context_terms:
                if term not in question_terms:
                    freq[term] = freq.get(term, 0) + 1
            extra = sorted(freq, key=freq.get, reverse=True)[:3]
            query = (state["question"] + " " + " ".join(extra)).strip()
        return {"query": query, "iteration": iteration}

    # ---- routing ---------------------------------------------------------------
    def _route(self, state: RAGState) -> str:
        report: GroundingReport = state["report"]
        if report.is_grounded:
            return "accept"
        if state.get("iteration", 0) + 1 >= settings.max_iterations:
            return "accept"  # budget exhausted; return best attempt so far
        return "refine"

    def _build(self):
        g = StateGraph(RAGState)
        g.add_node("retrieve", self._retrieve)
        g.add_node("generate", self._generate)
        g.add_node("evaluate", self._evaluate)
        g.add_node("refine", self._refine)
        g.set_entry_point("retrieve")
        g.add_edge("retrieve", "generate")
        g.add_edge("generate", "evaluate")
        g.add_conditional_edges("evaluate", self._route, {"accept": END, "refine": "refine"})
        g.add_edge("refine", "retrieve")
        return g.compile()

    # ---- public API ------------------------------------------------------------
    ABSTENTION = (
        "I don't have enough grounded context to answer that confidently. "
        "(low-confidence abstention)"
    )

    def answer(self, question: str) -> RAGState:
        initial: RAGState = {"question": question, "query": question, "iteration": 0}
        final = self.app.invoke(initial, config={"recursion_limit": 50})
        # prefer the best-scoring attempt across iterations
        if final.get("best_answer") and final["best_answer"] != final.get("answer"):
            final["answer"] = final["best_answer"]
        # Fail closed: if the best attempt is still not grounded, abstain rather than
        # emit an unsupported answer. This is the safe behavior for hallucination
        # control (see docs/adr-001 and data/corpus/operations.md).
        report = final.get("best_report") or final.get("report")
        final["report"] = report
        if report is not None and not report.is_grounded:
            final["answer"] = self.ABSTENTION
            final["abstained"] = True
        else:
            final["abstained"] = False
        return final
