# ADR 0003: Every side effect is idempotent, and external ones carry a key

**Status:** accepted

**Context.** With retries and crash recovery, an action can run more than once. The dangerous window is after the external system accepted a request but before we recorded that it did.

**Decision.** Staging is an upsert keyed on `(run_id, address_id)`. The CRM call carries an idempotency key built from the workflow key and the approved payload hash; the CRM returns the original result for a repeated key and rejects a reused key with a different payload. Approval records the payload hash, and the export refuses to run if the payload changed.

**Consequences.** Zero duplicate deliveries across 31 crash scenarios. The ablation without the key produced 447 duplicate deliveries in 4 runs, which is the evidence for this decision.
