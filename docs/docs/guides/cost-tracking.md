# Cost & Token Tracking

GEPA tracks cumulative cost and token usage on the reflection LM automatically. No configuration needed — every call through the LM accumulates metrics that you can read at any time.

---

## Reading cost and tokens

After optimization, read directly from the LM instance:

```python
import gepa
from gepa.lm import LM

reflection_lm = LM("openai/gpt-6.1-sol")

result = gepa.optimize(
    seed_candidate={"instructions": "..."},
    trainset=trainset,
    reflection_lm=reflection_lm,
    max_metric_calls=500,
)

print(f"Total cost: ${reflection_lm.total_cost:.4f}")
print(f"Tokens in:  {reflection_lm.total_tokens_in:,}")
print(f"Tokens out: {reflection_lm.total_tokens_out:,}")
```

The same works with `optimize_anything`:

```python
import gepa.optimize_anything as oa
from gepa.lm import LM

lm = LM("openai/gpt-6.1-sol")

result = oa.optimize_anything(
    seed_candidate="...",
    evaluator=my_evaluator,
    config=oa.GEPAConfig(
        reflection=oa.ReflectionConfig(reflection_lm=lm),
    ),
)

print(f"Total cost: ${lm.total_cost:.4f}")
```

---

## What gets tracked

| LM type | `total_cost` | `total_tokens_in` | `total_tokens_out` |
|---|---|---|---|
| String model name (e.g. `"openai/gpt-6.1-sol"`) | Calculated by `litellm.completion_cost` | Exact from API usage | Exact from API usage |
| `LM` instance passed directly | Calculated by `litellm.completion_cost` | Exact from API usage | Exact from API usage |
| Plain callable (e.g. `lambda p: ...`) | `0.0` | Estimated (~4 chars/token) | Estimated (~4 chars/token) |

When you pass a string model name, GEPA creates an `LM` instance internally. When you pass a plain callable, GEPA wraps it in a `TrackingLM` that estimates tokens from string length. In both cases, the tracking attributes are available on the object GEPA actually uses.

!!! warning "Check pricing data before relying on a cost budget"
    If LiteLLM lacks pricing for a model, GEPA can record `0.0` even when the API reports token usage.
    This can happen with a new model and an older bundled price list. Check the cost of a small call
    before starting a run, and set an independent limit such as `max_metric_calls`.

!!! tip "Keep a reference to the LM"
    If you pass a string like `reflection_lm="openai/gpt-6.1-sol"`, GEPA creates the `LM` internally and you won't have a reference to read cost from. To access cost after optimization, create the `LM` yourself and pass the instance.

---

## Per-proposal usage

The default reflector and `ComBEEReflectionLM` include `reflection_usage` in
`ReflectionProposal.metadata`. It contains `cost_usd`, `tokens_in`, `tokens_out`,
`calls`, and `estimated`, plus a `components` dictionary with the same counters
for each updated component. ComBEE includes its map and reduce calls. Outputs
rejected during parsing are included in usage, and completed calls reused by a
ComBEE retry are attributed once to the resulting proposal.

GEPA forwards this metadata to `on_proposal_end`, candidate metadata, and the
`proposal_reflection_metadata` experiment table. For example, a callback can read
`event["metadata"]["reflection_usage"]["cost_usd"]` to compare reflection spend
across proposals. A reflection with no text updates is skipped by the engine;
its spend remains in the LM's cumulative counters.

Usage is attached to individual `LMOutput` responses, so concurrent proposals
sharing an LM and batched proposals retain separate accounting. A missing price
or counter is `None`; if any call has an unknown field, the corresponding proposal
total is also `None`. `TrackingLM` marks its token estimates with `estimated=True`
and leaves cost unknown. Custom callables can report usage explicitly:

```python
from gepa.lm import LMOutput, LMUsage

output = LMOutput(
    "```\nUpdated instruction\n```",
    usage=LMUsage(cost_usd=0.002, tokens_in=200, tokens_out=40),
)
```

## Stopping on cost budget

Use `max_reflection_cost` to stop optimization when the reflection LM's cumulative cost reaches a USD budget:

```python
result = gepa.optimize(
    ...,
    reflection_lm="openai/gpt-6.1-sol",
    max_reflection_cost=5.00,  # stop after $5 of reflection calls
)
```

Or in `optimize_anything`:

```python
config = oa.GEPAConfig(
    engine=oa.EngineConfig(
        max_reflection_cost=10.00,
    ),
)
```

This reads `lm.total_cost` at each iteration. For plain callables (which report cost as `0.0`), the stopper never triggers — it only stops on costs the LM actually reports.

`max_reflection_cost` can be combined with `max_metric_calls` — optimization stops when either budget is reached first.
