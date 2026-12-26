# Changelog

## [0.3.0] - 2026-12-26

This release lets callbacks follow full validation set evaluations and merge evaluations, and attributes each result to the iteration that produced the candidate.

**Callbacks:**

* New `on_full_evaluation_start` callback with a `FullEvaluationStartEvent` (`iteration`, `parent_ids`, `source`), fired before an accepted reflective proposal or merge is evaluated on the validation set, in the thread that runs the evaluation.
* `EvaluationStartEvent` and `EvaluationEndEvent` have an optional `purpose` field: `merge_subsample` for a merged candidate evaluated on the validation subsample its parents share. When absent, it means `minibatch`.

**Optimization engine:**

* With `num_parallel_proposals > 1`, `on_valset_evaluated`, `on_pareto_front_updated`, the "Found a better program" log line and the tracked `candidates` table now report the iteration that produced the candidate instead of the current one.
