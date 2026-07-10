import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from selfcorrecting_rag.vectorstore import VectorStore, _chunk_text


def test_chunking_splits_long_paragraphs():
    text = " ".join(f"word{i}" for i in range(200))
    chunks = _chunk_text(text, max_words=90)
    assert len(chunks) == 3
    assert all(len(c.split()) <= 90 for c in chunks)


def test_add_and_search_returns_relevant_chunk():
    store = VectorStore()
    store.add_documents(
        {
            "doc_a": "The refinement loop is bounded by a maximum iteration budget.",
            "doc_b": "Documents are chunked on paragraph boundaries before embedding.",
        }
    )
    result = store.search("What bounds the refinement loop?", k=1)
    assert len(result.chunks) == 1
    assert result.chunks[0].doc_id == "doc_a"


def test_search_on_empty_index_is_safe():
    store = VectorStore()
    result = store.search("anything", k=3)
    assert result.chunks == []


def test_context_includes_citations():
    store = VectorStore()
    store.add_documents({"doc_a": "Alpha beta gamma delta."})
    ctx = store.search("alpha", k=1).context
    assert "[doc_a#0]" in ctx
