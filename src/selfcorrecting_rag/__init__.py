"""Self-correcting multi-agent RAG pipeline."""
from .config import settings
from .evaluator import GroundingEvaluator, GroundingReport
from .graph import SelfCorrectingRAG
from .vectorstore import VectorStore

__all__ = [
    "settings",
    "SelfCorrectingRAG",
    "VectorStore",
    "GroundingEvaluator",
    "GroundingReport",
]
__version__ = "0.1.0"
