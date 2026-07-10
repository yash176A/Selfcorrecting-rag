# ADR 001: Model the pipeline as a LangGraph state machine, not a linear chain

## Status
Accepted

## Context
The core requirement is *self-correction*: an answer that fails a quality check must
be able to send control back to retrieval with modified parameters, and this must be
bounded so it always terminates. A plain sequential chain (`retrieve -> generate ->
return`) cannot express a bounded loop with a conditional back-edge without ad-hoc
control flow scattered through the code.

## Decision
We model the pipeline as an explicit graph with typed state:

    retrieve -> generate -> evaluate -> (accept | refine -> retrieve)

Nodes are pure functions of the state; the only conditional edge lives at `evaluate`,
which routes on the evaluator's verdict and the iteration counter. LangGraph gives us:

- A single place (`_route`) where the accept/refine/terminate decision lives.
- A hard `recursion_limit` and an explicit `max_iterations` budget, so the loop is
  guaranteed to terminate and return the best attempt seen so far.
- A serializable state object that doubles as an execution trace for observability.

## Alternatives considered
- **Imperative while-loop in a service function.** Works, but the control flow and the
  business logic become entangled, retries are hard to test in isolation, and the
  trace has to be assembled by hand. Rejected for maintainability.
- **A heavier agent framework with autonomous tool-calling.** Overkill: our control
  flow is small and fixed. A deterministic graph is easier to reason about, test, and
  bound than an open-ended agent, and it removes a large class of nondeterminism.

## Consequences
The refinement policy is isolated in two small nodes (`_refine`, `_route`) and can be
changed without touching retrieval or generation. The cost is a dependency on
LangGraph and the discipline of expressing everything as state transitions.
