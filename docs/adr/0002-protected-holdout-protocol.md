# ADR 0002: The holdout opens once, under a lock, for a final-test task only

**Status:** accepted

**Context.** Looking at test-set scores while choosing models turns the "unbiased" estimate into another
validation score. A convention ("please don't look") does not survive automation or a curious user.

**Decision.** The split writes holdout indices to a separate artifact marked `protected`. `open_holdout` is the only
code path that reads it, and it refuses unless (1) the requester is a `final_test` task, (2) the run has a
selection lock, and (3) that lock has not been evaluated before. The lock freezes candidate, baseline, seeds,
feature plan, split and metric definitions and stores their hash. Every refusal is written as a denied decision
plus an `access.denied` event. The final test refits on train+validation as the protocol says, scores once, and
records the result even when it is disappointing.

**Consequences.** The demo shows two refusals (a trial-task read and a second look). Reopening development after a
final test needs a new holdout; the run says so rather than pretending the old one is still unseen. Label-based
leakage screens also skip holdout rows (scope `pre_holdout`) so investigation cannot learn from them either.
