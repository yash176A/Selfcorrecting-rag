# Operations and Failure Modes

If the vector index is unavailable, retrieval returns an empty context and the
serving plane returns an explicit low-confidence abstention rather than fabricating an
answer. This fail-closed behavior is deliberate: an empty answer is safer than a
confident but ungrounded one.

Observability is built in. Every answer emits a structured log record containing the
grounding score, the number of refinement iterations, and the final query used. These
records make it possible to monitor hallucination rates and refinement frequency over
time.

Secrets such as model API keys are read from environment variables and never written
to logs. The platform runs the same code in local development and in production; only
the backend configuration changes.
