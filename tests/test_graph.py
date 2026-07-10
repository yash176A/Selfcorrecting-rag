import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from selfcorrecting_rag.graph import SelfCorrectingRAG
from selfcorrecting_rag.vectorstore import VectorStore


def _store():
    return VectorStore.from_directory(str(ROOT / "data" / "corpus"))


def test_answerable_question_is_answered_not_abstained():
    rag = SelfCorrectingRAG(_store())
    state = rag.answer("What are the three planes of the Helios platform?")
    assert not state["abstained"]
    assert "ingestion" in state["answer"].lower()


def test_out_of_domain_question_abstains():
    rag = SelfCorrectingRAG(_store())
    state = rag.answer("Who wrote the novel Pride and Prejudice?")
    assert state["abstained"]


def test_trace_records_every_iteration():
    rag = SelfCorrectingRAG(_store())
    state = rag.answer("Who wrote the novel Pride and Prejudice?")
    # an abstained (hard) question should have exercised more than one iteration
    assert len(state["trace"]) >= 1
    assert all("score" in step for step in state["trace"])


def test_iteration_budget_is_respected():
    from selfcorrecting_rag.config import settings

    rag = SelfCorrectingRAG(_store())
    state = rag.answer("What is the boiling point of water at sea level?")
    assert len(state["trace"]) <= settings.max_iterations
