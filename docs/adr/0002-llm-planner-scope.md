# ADR 0002: The LLM plans; it never executes, and it never sees records

**Status:** accepted

**Context.** LLMs are good at turning a loosely worded goal into steps. They are a liability for joins, eligibility rules and scoring, which must be deterministic, and they are vulnerable to instructions hidden in data.

**Decision.** The planner (template by default, Claude optionally) only selects tasks from a fixed catalog. Every plan passes `validate_plan`: allowlisted tools only, no forbidden actions, dependencies only on earlier tasks, `request_approval` before any outward action, `verifier` before any export. Database records are never included in planner prompts.

**Consequences.** Prompt injection in records has nowhere to act (6 of 6 evaluation scenarios), and a compromised planner's plan is rejected before any tool runs (5 of 5). The trade-off is less flexibility: new kinds of work need a new catalog entry, which is a deliberate review point.
