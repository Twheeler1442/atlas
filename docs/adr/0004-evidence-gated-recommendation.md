# ADR 0004: Recommend a candidate only when its paired interval clears the baseline

**Status:** accepted

**Context.** With a 4% positive rate, small validation windows and several candidates, the top of a leaderboard is
partly noise. Rows of the same subscriber are correlated, so a row-level bootstrap would understate uncertainty.

**Decision.** Every candidate and the baseline are scored on the identical validation rows. Uncertainty comes from
an entity-level bootstrap (whole subscribers resampled), and the comparison is paired: the same resamples are applied
to candidate and baseline, and the recommendation requires the lower bound of the paired improvement to exceed the
mission's `min_improvement`. Otherwise the result is "no candidate demonstrated sufficient improvement", which is a
legitimate outcome. Metrics carry a written definition (average precision is sklearn's step-wise AP, not a
trapezoidal PR-AUC) and undefined values are stored as null, never 0.

**Consequences.** Expanding-window CV folds are reported for stability but labeled as overlapping, not independent
replicates. Comparing several candidates still introduces selection bias, which is why the locked holdout result
(ADR 0002) is the number to quote.
