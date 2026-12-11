# ADR 0001: Deterministic code computes; a language model may only propose

**Status:** accepted (Phases 0-2 ship with no language model at all)

**Context.** ATLAS's claims (a feature leaks, a model beats its baseline, a result reproduces) must be checkable by
someone who does not trust the system. A language model is useful for turning a vague goal into a draft contract
or explaining a finding, but its output is not evidence and it can be steered by text inside the data.

**Decision.** Profiling, leakage screens, splits, training, metrics, uncertainty and gates are deterministic Python
with recorded seeds. Plans come from a template today and pass `validate_plan` (allowlisted adapters, parameter
schemas, budget ceilings, a required baseline, an acyclic DAG, no planned access to the holdout). In Phase 4 an
LLM proposal will enter through the same validator, as a typed object, with no tool that reads raw rows.

**Consequences.** Everything in Phases 0-2 works offline with no API key, and the demo is bit-for-bit repeatable.
The cost is that ambiguous objectives need a human to fill in the contract; the template covers the flagship
binary-classification mission only.
