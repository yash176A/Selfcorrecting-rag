# Grounding and Hallucination Control

A grounded answer is one whose claims are supported by the retrieved context. Helios
computes a grounding score between zero and one for every answer. The score combines
semantic alignment between the answer and the context with lexical support, which is
the fraction of the answer's content words that appear in the retrieved context.

When the grounding score falls below the configured threshold, the answer is treated
as a likely hallucination. Instead of returning it, the serving plane triggers a
refinement step. Refinement expands the original query with salient terms drawn from
the retrieved context and widens the number of neighbors requested, then retries.

The refinement loop is bounded by a maximum iteration budget. If the budget is
exhausted without reaching the threshold, Helios returns the highest-scoring attempt
and flags it as low confidence rather than silently emitting an ungrounded answer.
