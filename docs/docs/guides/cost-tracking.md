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

This reads `lm.total_cost` at each iteration. When a `custom_candidate_proposer` in `gepa.optimize()` reports a
real-valued `total_cost` from the start, the budget uses the proposer's spend. Otherwise it uses the reflection LM's counter.
A plain callable that always reports `0.0` cannot trigger a positive budget on its own.

For `Decimal` or `Fraction` counters, reaching either the float limit or its decimal spelling stops the run.
For example, two charges of `Decimal("0.05")` reach a `0.1` budget. The check runs between iterations,
so a single proposal can still take the total over the limit.

`max_reflection_cost` can be combined with `max_metric_calls` — optimization stops when either budget is reached first.
