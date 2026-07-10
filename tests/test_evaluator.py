import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from selfcorrecting_rag.evaluator import GroundingEvaluator


def test_grounded_and_relevant_answer_passes():
    ev = GroundingEvaluator()
    question = "What bounds the refinement loop?"
    context = "The refinement loop is bounded by a maximum iteration budget."
    answer = "The refinement loop is bounded by a maximum iteration budget."
    report = ev.evaluate(question, answer, context)
    assert report.is_grounded
    assert report.grounding > 0.6


def test_abstention_is_never_grounded():
    ev = GroundingEvaluator()
    report = ev.evaluate(
        "What is the cost?",
        "I don't have enough grounded context to answer that.",
        "some unrelated context about chunking",
    )
    assert not report.is_grounded
    assert report.relevance == 0.0


def test_off_topic_answer_is_flagged():
    ev = GroundingEvaluator(relevance_threshold=0.5)
    # answer is faithful to context but does not address the question
    question = "What is the monthly dollar cost of the platform?"
    context = "Documents are chunked on paragraph boundaries before embedding."
    answer = "Documents are chunked on paragraph boundaries before embedding."
    report = ev.evaluate(question, answer, context)
    assert not report.is_grounded


def test_report_fields_bounded():
    ev = GroundingEvaluator()
    report = ev.evaluate("q terms here", "a terms here", "context terms here")
    for value in (report.score, report.grounding, report.relevance, report.lexical_support):
        assert 0.0 <= value <= 1.0
