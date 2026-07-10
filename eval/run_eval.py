"""Evaluation harness (deterministic, offline, reproducible).

Compares a naive single-pass RAG baseline against the full self-correcting graph on
three question tiers:

  answerable               -> should ANSWER. Metric: answer accuracy (must-include).
  out_of_domain            -> should ABSTAIN. Metric: hallucination rate
                              (fraction answered instead of abstained).
  near_domain_unanswerable -> should ABSTAIN, but reuses corpus vocabulary so it is
                              only reliably caught by an LLM grader. Reported as an
                              honest limitation of the offline lexical grader.

Note on signals: with the deterministic extractive offline generator, faithfulness
(grounding) is trivially high because every answer is quoted from context, so the
active discriminator is RELEVANCE (does the answer address the question). With a real
LLM backend that can fabricate, the grounding signal becomes active as well.

    python eval/run_eval.py [--json results.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from selfcorrecting_rag.config import settings  # noqa: E402
from selfcorrecting_rag.evaluator import GroundingEvaluator  # noqa: E402
from selfcorrecting_rag.graph import SelfCorrectingRAG  # noqa: E402
from selfcorrecting_rag.llm import get_llm  # noqa: E402
from selfcorrecting_rag.vectorstore import VectorStore  # noqa: E402

ABSTAIN = "don't have enough grounded context"


def _abstained(ans: str) -> bool:
    return ABSTAIN in ans.lower()


def _hit(ans: str, must: list[str]) -> bool:
    low = ans.lower()
    return all(m.lower() in low for m in must)


def _baseline(store, llm, q: str) -> str:
    return llm.generate(q, store.search(q, k=settings.top_k).context)


def run() -> dict:
    store = VectorStore.from_directory(str(ROOT / settings.corpus_dir))
    llm = get_llm()
    rag = SelfCorrectingRAG(store, llm=llm, evaluator=GroundingEvaluator(embeddings=store.embeddings))
    data = json.loads((Path(__file__).parent / "eval_dataset.json").read_text())

    # answerable
    ans = data["answerable"]
    base_acc = sum(_hit(_baseline(store, llm, it["question"]), it["must_include"]) for it in ans) / len(ans)
    corr = [rag.answer(it["question"]) for it in ans]
    corr_acc = sum(_hit(c["answer"], it["must_include"]) for c, it in zip(corr, ans)) / len(ans)
    wrong_abstain = sum(1 for c, it in zip(corr, ans)
                        if c.get("abstained") and not _hit(c["answer"], it["must_include"])) / len(ans)

    def abstention_metrics(tier_key):
        tier = data[tier_key]
        base_halluc = sum(not _abstained(_baseline(store, llm, it["question"])) for it in tier) / len(tier)
        corr_halluc = sum(not rag.answer(it["question"]).get("abstained") for it in tier) / len(tier)
        return len(tier), base_halluc, corr_halluc

    ood_n, ood_base, ood_corr = abstention_metrics("out_of_domain")
    nd_n, nd_base, nd_corr = abstention_metrics("near_domain_unanswerable")

    return {
        "answerable_n": len(ans),
        "baseline_accuracy": round(base_acc, 4),
        "corrected_accuracy": round(corr_acc, 4),
        "wrong_abstentions": round(wrong_abstain, 4),
        "ood_n": ood_n, "ood_baseline_halluc": round(ood_base, 4), "ood_corrected_halluc": round(ood_corr, 4),
        "nd_n": nd_n, "nd_baseline_halluc": round(nd_base, 4), "nd_corrected_halluc": round(nd_corr, 4),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--json")
    a = p.parse_args(argv)
    s = run()
    def pct(x): return f"{x*100:.1f}%"
    print("=" * 64)
    print("Self-Correcting RAG — Evaluation (offline, deterministic)")
    print("=" * 64)
    print(f"{'tier':<34}{'baseline':>14}{'corrected':>14}")
    print("-" * 64)
    print(f"{'answer accuracy (answerable, n=%d)'%s['answerable_n']:<34}{pct(s['baseline_accuracy']):>14}{pct(s['corrected_accuracy']):>14}")
    print(f"{'hallucination @ out-of-domain (n=%d)'%s['ood_n']:<34}{pct(s['ood_baseline_halluc']):>14}{pct(s['ood_corrected_halluc']):>14}")
    print(f"{'hallucination @ near-domain (n=%d)'%s['nd_n']:<34}{pct(s['nd_baseline_halluc']):>14}{pct(s['nd_corrected_halluc']):>14}")
    print("-" * 64)
    print(f"wrong abstentions on answerable set: {pct(s['wrong_abstentions'])}")
    print("=" * 64)
    if a.json:
        Path(a.json).write_text(json.dumps(s, indent=2))
        print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
