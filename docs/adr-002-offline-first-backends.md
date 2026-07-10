# ADR 002: Offline-first, deterministic default backends

## Status
Accepted

## Context
Two audiences run this repo: a reviewer who wants to clone it and see it work in under
a minute with no accounts or keys, and an operator who wants to run it against a real
LLM and embedding model. A hard dependency on a paid API for the default path would
fail the first audience and make the test suite and CI non-deterministic.

## Decision
Every external dependency sits behind a small interface with two implementations:

| Component   | Offline default (no keys)                    | Production backend        |
|-------------|----------------------------------------------|---------------------------|
| Embeddings  | hashed word + char-trigram vectors           | OpenAI embeddings         |
| Generation  | deterministic extractive, context-grounded   | OpenAI chat completion    |
| Evaluator   | embedding cosine + lexical support           | (same, or an LLM grader)  |

The backend is selected by environment variable (`SCRAG_LLM_BACKEND`,
`SCRAG_EMBED_BACKEND`). The default is fully offline, so `pytest` and the eval harness
produce identical numbers on every machine and in CI.

## Consequences and honest limitations
The offline extractive generator *cannot fabricate*: it only ever quotes retrieved
context. That makes faithfulness trivially high, so in offline mode the active quality
signal is **relevance** (does the answer address the question), not grounding. This has
a concrete measurable effect, documented in the README eval:

- The loop cleanly abstains on **out-of-domain** questions (naive baseline hallucinates
  100% of the time; the self-correcting loop abstains 100% of the time).
- It does **not** reliably catch **near-domain unanswerable** questions that reuse
  corpus vocabulary, because a lexical grader lacks the semantics to notice that the
  specific fact asked for (a price, a year, a name) is absent. Catching those reliably
  requires an LLM grader, which is the intended production configuration.

We accept this limitation deliberately: a reproducible, zero-setup default that is
honest about what it can and cannot detect is more useful for a reviewer than an
impressive-looking number that cannot be reproduced without a paid key.
