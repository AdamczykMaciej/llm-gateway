# Task-aware router (phase 1)

`llm_gateway.task_router` picks the best `provider/model` for a task instead of
walking a fixed chain, and explains every choice. Phase 1 is deterministic: no
network, no learning unless the app turns it on.

## Flow

1. Hard filters (existing modules, not re-implemented): retired models, merged
   policy and operator-asserted region, required features, `allowed_models`,
   `min_context_tokens`, open circuit breakers.
2. Score of each survivor: `wq*quality + wc*cost + wl*latency`, each part in
   [0, 1], weights from the `TaskProfile` normalised to sum to 1.
3. Order by score, then cheaper, then `provider/model` alphabetically. The
   result does not depend on the order candidates were passed in.
4. `RoutingDecision` holds the chain and one report per candidate (filter
   reasons, or score parts and notes where a neutral prior was used).

`shadow_route()` runs the same decision next to the chain the app really uses
and records it on the span (`llm_gateway.router.*`); it never changes the
chain and never raises. With no `TaskProfile`, `resolve_chain()` returns the
app's chain untouched. If a profile is given and every candidate is filtered,
`resolve_chain()` raises `PolicyViolationError` (with `exclusions`); it never
returns a model a hard filter excluded. If the router itself fails in shadow
mode, `ShadowResult.error` is set and `differs` is False.

## Determinism table

| Decision | Code decides | Data decides | A future learned component would decide |
|---|---|---|---|
| Is a model allowed at all (policy, region, retired) | Yes | Operator-asserted metadata, lifecycle table | Never: safety and compliance stay in code |
| Does it support the required features / context | Yes | Capability table, `Candidate.context_tokens` | Never |
| Is the breaker open | Yes | Live breaker state | Never |
| Weights of quality, cost, latency | Normalisation and validation | `TaskProfile` values the app writes | Possibly tuning weights per task from outcomes, within bounds |
| Quality of a model for a task | Neutral 0.5 when missing | `QualityTable` (value, samples, source) | Updating the estimate from outcomes (Beta update, `InMemoryLearner`, opt-in) |
| Cost part | Min-max over the survivors | Price table (`pricing.py`) | Nothing |
| Latency part | Min-max, EWMA arithmetic | Priors in `LatencyBook` | Observed latency (EWMA via the latency signal) |
| Tie-break | Score, price, key | Nothing | Nothing: stays deterministic |
| Order of the final chain | Yes | Inputs above | Only through the quality and latency numbers it updates |
| Turning learning on | Off by default, never auto | App sets `enabled=True` | Nothing |

## What the library does not hold

No app names, keys or prompts. Task names, weights, quality numbers and
latency priors come from the app (a dict or JSON file via
`QualityTable.from_json`). A missing quality entry is neutral (0.5), so an
empty table still routes by cost and latency.

## Phase 2

The app logs shadow decisions behind a flag, compares them with what it
used, feeds `record_outcome(task, model, Signal(...))` from real outcomes
(success, schema fail, retry, latency, thumbs), and only then decides
whether to let the router choose the chain.
