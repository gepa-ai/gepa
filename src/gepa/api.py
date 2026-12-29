# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

import os
import random
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from gepa.core.callbacks import GEPACallback

from gepa.adapters.default_adapter.default_adapter import (
    ChatCompletionCallable,
    DefaultAdapter,
    Evaluator,
)
from gepa.core.adapter import (
    DataInst,
    GEPAAdapter,
    ProposalFn,
    ReflectiveDatasetEnricher,
    RolloutOutput,
    Trajectory,
)
from gepa.core.data_loader import DataId, DataLoader, ensure_loader
from gepa.core.engine import GEPAEngine
from gepa.core.result import GEPAResult
from gepa.core.state import EvaluationCache, FrontierType
from gepa.lm import LM
from gepa.logging.experiment_tracker import create_experiment_tracker
from gepa.logging.logger import Logger, LoggerProtocol, StdOutLogger
from gepa.proposer.merge import MergeProposer
from gepa.proposer.reflective_mutation.base import CandidateSelector, LanguageModel, ReflectionComponentSelector
from gepa.proposer.reflective_mutation.reflection_lm import ReflectionLM
from gepa.proposer.reflective_mutation.reflective_mutation import ReflectiveMutationProposer
from gepa.strategies.acceptance import AcceptanceCriterion, ImprovementOrEqualAcceptance, StrictImprovementAcceptance
from gepa.strategies.batch_sampler import BatchSampler, EpochShuffledBatchSampler
from gepa.strategies.candidate_selector import (
    CurrentBestCandidateSelector,
    EpsilonGreedyCandidateSelector,
    ParetoCandidateSelector,
    TopKParetoCandidateSelector,
)
from gepa.strategies.component_selector import (
    AllReflectionComponentSelector,
    RoundRobinReflectionComponentSelector,
)
from gepa.strategies.eval_policy import EvaluationPolicy, FullEvaluationPolicy
from gepa.strategies.proposal_sampling import SamplingStrategy
from gepa.strategies.proposal_selection import SelectionStrategy
from gepa.utils import FileStopper, StopperProtocol

# Recommended floor: GEPA needs at least ~15 proposal attempts for meaningful
# evolutionary search. Below this, the reflection-mutate-evaluate loop produces
# a degenerate short trajectory that looks like optimization but is not. See
# https://github.com/gepa-ai/gepa/issues/375 for the originating incident.
_MIN_RECOMMENDED_PROPOSALS = 15

# Post-run threshold: not every proposal gets accepted into the candidate pool,
# so the "did anything happen at all" check uses a much smaller threshold than
# the pre-flight budget floor.
_MIN_ACCEPTED_PROPOSALS_NO_WARN = 3


class GEPABudgetWarning(UserWarning):
    """Raised when ``max_metric_calls`` is below the recommended floor or when
    a finished run accepted too few candidates to count as meaningful
    optimization. Subclasses :class:`UserWarning` so callers can silence with
    ``warnings.filterwarnings("ignore", category=GEPABudgetWarning)``.
    """


def _safe_loader_len(loader: object) -> int | None:
    """Return ``len(loader)`` if available, else ``None``.

    ``DataLoader`` implementations expose ``__len__`` for finite datasets but
    callers may pass streaming loaders that don't. We never fail the run on
    this — a missing length just means we can't compute the budget floor.
    """
    try:
        return len(loader)  # type: ignore[arg-type]
    except (TypeError, AttributeError):
        return None


def _budget_floor(
    valset_len: int,
    reflection_minibatch_size: int | None,
    min_proposals: int = _MIN_RECOMMENDED_PROPOSALS,
) -> int:
    """Compute the minimum sensible ``max_metric_calls`` for the given setup.

    Exact formula: ``baseline_eval + min_proposals * (minibatch + valset_full_eval)``

    A useful approximation when ``minibatch << valset_len`` is
    ``(min_proposals + 1) * valset_len`` — for the default 15-proposal floor
    that simplifies to the ``~16 * len(valset)`` rule of thumb in the docs.
    """
    mb = reflection_minibatch_size if reflection_minibatch_size is not None else 3
    return valset_len + min_proposals * (mb + valset_len)


def _warn_if_budget_under_floor(
    max_metric_calls: int | None,
    val_loader: object,
    reflection_minibatch_size: int | None,
) -> None:
    """Emit :class:`GEPABudgetWarning` if the provided budget is below the floor.

    Skipped silently when (a) no budget is set (user uses custom stop_callbacks
    only), or (b) the validation loader's length is unknown.
    """
    if max_metric_calls is None:
        return
    val_len = _safe_loader_len(val_loader)
    if val_len is None or val_len == 0:
        return
    floor = _budget_floor(val_len, reflection_minibatch_size)
    if max_metric_calls < floor:
        mb = reflection_minibatch_size if reflection_minibatch_size is not None else 3
        warnings.warn(
            f"max_metric_calls={max_metric_calls} is below the recommended floor of {floor} "
            f"for valset of size {val_len} and reflection_minibatch_size={mb}. "
            f"At this budget GEPA can attempt at most "
            f"~{max(0, (max_metric_calls - val_len) // (mb + val_len))} proposal step(s), "
            f"which typically produces a short trajectory rather than real optimization. "
            f"Recommended: set max_metric_calls to at least {floor} (gives ~{_MIN_RECOMMENDED_PROPOSALS} proposal attempts). "
            f"Rule of thumb: ~{_MIN_RECOMMENDED_PROPOSALS + 1} x len(valset). "
            f"See https://gepa-ai.github.io/gepa/guides/budget/ for details.",
            GEPABudgetWarning,
            stacklevel=3,
        )


def _warn_if_too_few_accepted(
    result: GEPAResult[Any, Any], logger: LoggerProtocol | None
) -> None:
    """Log a final summary and warn if the run accepted too few candidates.

    The candidate count includes the seed baseline, so ``num_candidates <= 2``
    means at most one proposal was accepted across the whole run. The
    post-run threshold (``_MIN_ACCEPTED_PROPOSALS_NO_WARN``) is intentionally
    smaller than the pre-flight floor — not every proposal attempt gets
    accepted into the pool, so we only flag the "almost nothing happened"
    case here. The pre-flight check is what enforces a budget large enough
    for the recommended ~15 attempts.
    """
    n_candidates = result.num_candidates
    n_proposed = max(0, n_candidates - 1)  # baseline doesn't count as a proposal
    metric_calls = result.total_metric_calls or 0
    summary = (
        f"GEPA finished: {n_proposed} proposal(s) accepted over {metric_calls} metric call(s); "
        f"final candidate pool size = {n_candidates}."
    )
    if logger is not None:
        try:
            logger.log(summary)
        except Exception:
            pass
    if n_proposed < _MIN_ACCEPTED_PROPOSALS_NO_WARN:
        warnings.warn(
            f"GEPA finished with only {n_proposed} accepted proposal(s) "
            f"(candidate pool = {n_candidates}). The optimizer didn't get enough "
            f"iterations to do meaningful search. Either raise max_metric_calls "
            f"(recommended > {_MIN_RECOMMENDED_PROPOSALS} x len(valset)), or "
            f"loosen whichever stopper fired first (e.g., increase "
            f"NoImprovementStopper.max_iterations_without_improvement). "
            f"See https://gepa-ai.github.io/gepa/guides/budget/.",
            GEPABudgetWarning,
            stacklevel=3,
        )


def optimize(
    seed_candidate: dict[str, str],
    trainset: list[DataInst] | DataLoader[DataId, DataInst],
    valset: list[DataInst] | DataLoader[DataId, DataInst] | None = None,
    adapter: GEPAAdapter[DataInst, Trajectory, RolloutOutput] | None = None,
    task_lm: str | LM | ChatCompletionCallable | None = None,
    evaluator: Evaluator | None = None,
    # Reflection-based configuration
    reflection_lm: LanguageModel | str | None = None,
    reflection_lm_kwargs: dict[str, Any] | None = None,
    candidate_selection_strategy: CandidateSelector
    | Literal["pareto", "current_best", "epsilon_greedy", "top_k_pareto"] = "pareto",
    frontier_type: FrontierType = "instance",
    skip_perfect_score: bool = True,
    batch_sampler: BatchSampler | Literal["epoch_shuffled"] = "epoch_shuffled",
    reflection_minibatch_size: int | None = None,
    perfect_score: float = 1.0,
    reflection_prompt_template: str | dict[str, str] | None = None,
    custom_candidate_proposer: ProposalFn | None = None,
    # Component selection configuration
    module_selector: ReflectionComponentSelector | str = "round_robin",
    # Merge-based configuration
    use_merge: bool = False,
    max_merge_invocations: int = 5,
    merge_val_overlap_floor: int = 5,
    # Budget and Stop Condition
    max_metric_calls: int | None = None,
    max_reflection_cost: float | None = None,
    stop_callbacks: StopperProtocol | Sequence[StopperProtocol] | None = None,
    # Logging and Callbacks
    logger: LoggerProtocol | None = None,
    run_dir: str | None = None,
    callbacks: "list[GEPACallback] | None" = None,
    use_wandb: bool = False,
    wandb_api_key: str | None = None,
    wandb_init_kwargs: dict[str, Any] | None = None,
    wandb_attach_existing: bool = False,
    use_mlflow: bool = False,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str | None = None,
    mlflow_attach_existing: bool = False,
    tracking_key_prefix: str = "",
    track_best_outputs: bool = True,
    display_progress_bar: bool = False,
    use_cloudpickle: bool = False,
    # Evaluation caching
    cache_evaluation: bool = False,
    # Reproducibility
    seed: int = 0,
    raise_on_exception: bool = True,
    val_evaluation_policy: EvaluationPolicy[DataId, DataInst] | Literal["full_eval"] | None = None,
    acceptance_criterion: AcceptanceCriterion
    | Literal["strict_improvement", "improvement_or_equal"] = "strict_improvement",
    # Proposal strategies (default: 1 parent, 1 mutation per iteration)
    sampling_strategy: SamplingStrategy | None = None,
    selection_strategy: SelectionStrategy | None = None,
    reflection_strategy: ReflectionLM | None = None,
    *,
    # Added after the positional parameters so existing positional calls keep their meaning.
    write_agent_state: bool = False,
    reflective_dataset_enricher: ReflectiveDatasetEnricher[Trajectory, RolloutOutput] | None = None,
) -> GEPAResult[RolloutOutput, DataId]:
    """
    GEPA is an evolutionary optimizer that evolves (multiple) text components of a complex system to optimize them towards a given metric.
    GEPA can also leverage rich textual feedback obtained from the system's execution environment, evaluation,
    and the system's own execution traces to iteratively improve the system's performance.

    Concepts:
    - System: A harness that uses text components to perform a task. Each text component of the system to be optimized is a named component of the system.
    - Candidate: A mapping from component names to component text. A concrete instantiation of the system is realized by setting the text of each system component
      to the text provided by the candidate mapping.
    - `DataInst`: An (uninterpreted) data type over which the system operates.
    - `RolloutOutput`: The output of the system on a `DataInst`.

    Each execution of the system produces a `RolloutOutput`, which can be evaluated to produce a score. The execution of the system also produces a trajectory,
    which consists of the operations performed by different components of the system, including the text of the components that were executed.

    GEPA can be applied to optimize any system that uses text components (e.g., prompts in a AI system, code snippets/code files/functions/classes in a codebase, etc.).
    In order for GEPA to plug into your system's environment, GEPA requires an adapter, `GEPAAdapter` to be implemented. The adapter is responsible for:
    1. Evaluating a proposed candidate on a batch of inputs.
       - The adapter receives a candidate proposed by GEPA, along with a batch of inputs selected from the training/validation set.
       - The adapter instantiates the system with the texts proposed in the candidate.
       - The adapter then evaluates the candidate on the batch of inputs, and returns the scores.
       - The adapter should also capture relevant information from the execution of the candidate, like system and evaluation traces.
    2. Identifying textual information relevant to a component of the candidate
       - Given the trajectories captured during the execution of the candidate, GEPA selects a component of the candidate to update.
       - The adapter receives the candidate, the batch of inputs, and the trajectories captured during the execution of the candidate.
       - The adapter is responsible for identifying the textual information relevant to the component to update.
       - This information is used by GEPA to reflect on the performnace of the component, and propose new component texts.

    At each iteration, GEPA proposes a new candidate using one of the following strategies:
    1. Reflective mutation: GEPA proposes a new candidate by mutating the current candidate, leveraging rich textual feedback.
    2. Merge: GEPA proposes a new candidate by merging 2 candidates that are on the Pareto frontier.

    GEPA also tracks the Pareto frontier of performance achieved by different candidates on the validation set. This way, it can leverage candidates that
    work well on a subset of inputs to improve the system's performance on the entire validation set, by evolving from the Pareto frontier.

    Parameters:
    - seed_candidate: The initial candidate to start with.
    - trainset: Training data supplied as an in-memory sequence or a `DataLoader` yielding batches for reflective updates.
    - valset: Validation data source (sequence or `DataLoader`) used for tracking Pareto scores. If not provided, GEPA reuses the trainset.
    - adapter: A `GEPAAdapter` instance that implements the adapter interface. This allows GEPA to plug into your system's environment. If not provided, GEPA will use a default adapter: `gepa.adapters.default_adapter.default_adapter.DefaultAdapter`, with model defined by `task_lm`.
    - task_lm: Optional. The model to use for the task. This is only used if `adapter` is not provided, and is used to initialize the default adapter.
    - evaluator: Optional. A custom evaluator to use for evaluating the candidate program. If not provided, GEPA will use the default evaluator: `gepa.adapters.default_adapter.default_adapter.ContainsAnswerEvaluator`. Only used if `adapter` is not provided.

    # Reflection-based configuration
    - reflection_lm: A `LanguageModel` instance that is used to reflect on the performance of the candidate program.
    - sampling_strategy: Controls how many (parent, minibatch) proposal tasks are sampled per iteration. One of `SingleMutationSampling` (default; 1 parent, 1 mutation — identical to classic GEPA), `SameParentSampling(n)`, `IndependentSampling(n)`, or `PxNSampling(p, n)`, or any custom `SamplingStrategy`.
    - selection_strategy: Controls which of an iteration's improving proposals enter the candidate pool. One of `AllImprovements` (default), `BestImprovement`, or `TopKImprovements(k)`, or any custom `SelectionStrategy`.
    - reflection_strategy: Advanced: a `ReflectionLM` implementation that owns how reflective mutation calls the reflection model (e.g. stateful sessions or aggregating reflectors). Defaults to the stateless single-call reflector built from `reflection_lm`. Implementations may provide `reflect_many` for batched reflection; otherwise `reflect` is called once per task.
    - candidate_selection_strategy: The strategy to use for selecting the candidate to update. Supported strategies: 'pareto', 'current_best', 'epsilon_greedy'. Defaults to 'pareto'.
    - frontier_type: Strategy for tracking Pareto frontiers. 'instance' tracks per validation example, 'objective' tracks per objective metric, 'hybrid' combines both, 'cartesian' tracks per (example, objective) pair. Defaults to 'instance'.
    - skip_perfect_score: Whether to skip updating the candidate if it achieves a perfect score on the minibatch.
    - batch_sampler: Strategy for selecting training examples. Can be a [BatchSampler](src/gepa/strategies/batch_sampler.py) instance or a string for a predefined strategy from ['epoch_shuffled']. Defaults to 'epoch_shuffled', which creates an [EpochShuffledBatchSampler](src/gepa/strategies/batch_sampler.py).
    - reflection_minibatch_size: The number of examples to use for reflection in each proposal step. Accepted only with batch_sampler='epoch_shuffled' (the default), where it defaults to 3. A custom sampler controls its own minibatch size.
    - perfect_score: The perfect score to achieve.
    - reflection_prompt_template: The prompt template to use for reflection. Can be either a string (applied to all components) or a dict mapping component names to their specific templates. If not provided, GEPA will use the default prompt template (see [InstructionProposalSignature](src/gepa/strategies/instruction_proposal.py)). Each prompt template must contain the following placeholders, which will be replaced with actual values: `<curr_param>` (will be replaced by the instructions/component to evolve) and `<side_info>` (replaced with the inputs, outputs, and feedback generated with current instruction). When using a dict, components without a specified template will use the default template. This will be ignored if the adapter provides its own `propose_new_texts` method.
    - custom_candidate_proposer: Optional custom function for proposing new candidates. If provided, this will be used instead of the default LLM-based reflection approach. Cannot be used if adapter provides `propose_new_texts`. Signature: `(candidate, reflective_dataset, components_to_update) -> dict[str, str]`. The proposer may optionally accept a keyword argument `metadata` (an open context dict from the reflective proposer, e.g. iteration info); it is passed only if the signature accepts it, and the plain 3-arg form remains fully supported.
    - reflective_dataset_enricher: Optional optimizer-side hook that receives the current evaluation batch and the adapter's normal reflective dataset, then returns an enriched dataset immediately before proposal. This is useful for independent trace reviewers and other additive feedback that should work across adapters without wrapping them. Keyword-only.

    # Component selection configuration
    - module_selector: Component selection strategy. Can be a ReflectionComponentSelector instance or a string ('round_robin', 'all'). Defaults to 'round_robin'. The 'round_robin' strategy cycles through components in order. The 'all' strategy selects all components for modification in every GEPA iteration.

    # Merge-based configuration
    - use_merge: Whether to use the merge strategy.
    - max_merge_invocations: The maximum number of merge invocations to perform.
    - merge_val_overlap_floor: Minimum number of shared validation ids required between parents before attempting a merge subsample. Only relevant when using `val_evaluation_policy` other than `full_eval`.

    # Budget and Stop Condition
    - max_metric_calls: Optional upper bound on the metric-call budget.
        You can also omit this entirely and pass a substantive stopper via
        ``stop_callbacks`` instead (``NoImprovementStopper``,
        ``ScoreThresholdStopper``, ``TimeoutStopCondition``, …), in which
        case GEPA runs until the actual condition you care about — e.g.,
        no improvement for N iterations — and you don't have to predict the
        budget upfront. If you provide both, the run stops as soon as any
        stopper fires.
        If you do set ``max_metric_calls`` (and don't pair it with a
        substantive stopper), make it large enough not to cap the optimizer
        prematurely: the recommended budget is
        ``max_metric_calls > 15 * len(valset)`` — gives room for ~15
        proposal attempts. The budget pays for (a) baseline full-validation
        = ``len(valset)`` calls and (b) each proposal cycle =
        ``reflection_minibatch_size + len(valset)`` calls. Many real
        workloads use 200-2000+ total calls. Setting it too low silently
        produces a short trajectory that looks like optimization but is just
        baseline plus one or two accepted candidates — ``gepa.optimize``
        warns at the start of the run if the budget you set is below this
        floor and again at the end if fewer than 3 candidates were accepted.
        See the [budget guide](../guides/budget.md) for the full formula.
        At least one of ``max_metric_calls``, ``stop_callbacks``, or
        ``max_reflection_cost`` must be provided.
    - stop_callbacks: Optional stopper(s) that return True when optimization should stop. Can be a single StopperProtocol or a list or tuple of StopperProtocol instances. Examples: FileStopper, TimeoutStopCondition, SignalStopper, NoImprovementStopper, or custom stopping logic. If not provided, max_metric_calls must be provided.

    # Logging and Callbacks
    - logger: A `LoggerProtocol` instance that is used to log the progress of the optimization.
    - callbacks: Optional list of callback objects for observing optimization progress. Callbacks receive events like on_optimization_start, on_iteration_start, on_candidate_accepted, etc. See `gepa.core.callbacks.GEPACallback` for the full protocol.
    - run_dir: The directory to save the results to. Optimization state and results will be saved to this directory. If the directory already contains ``gepa_state.bin``, GEPA resumes from that state: the saved seed is not re-evaluated on the valset. A ``seed_candidate`` that is not already in the saved pool is full-valset-evaluated and added as a child of the saved seed (like an accepted proposal); an identical seed does no extra seed eval. If provided, a FileStopper is automatically created which checks for the presence of "gepa.stop" in this directory, allowing graceful stopping of the optimization process upon its presence.
    - use_wandb: Whether to use Weights and Biases to log the progress of the optimization.
    - wandb_api_key: The API key to use for Weights and Biases.
    - wandb_init_kwargs: Additional keyword arguments to pass to the Weights and Biases initialization.
    - wandb_attach_existing: When True, log into the already-active W&B run without calling wandb.init() or wandb.finish(). Use when GEPA is embedded in a training loop that owns the run.
    - mlflow_attach_existing: When True, log into the already-active MLflow run without calling mlflow.start_run() or mlflow.end_run(). Use when GEPA is embedded in a training loop that owns the run.
    - use_mlflow: Whether to use MLflow to log the progress of the optimization.
      Both wandb and mlflow can be used simultaneously if desired.
    - mlflow_tracking_uri: The tracking URI to use for MLflow.
    - mlflow_experiment_name: The experiment name to use for MLflow.
    - track_best_outputs: Whether to track the best outputs on the validation set. If True, GEPAResult will contain the best outputs obtained for each task in the validation set.
    - display_progress_bar: Show a tqdm progress bar over metric calls when enabled.
    - use_cloudpickle: Use cloudpickle instead of pickle. This can be helpful when the serialized state contains dynamically generated DSPy signatures.
    - write_agent_state: When True, write an agent-readable directory tree under `run_dir` alongside `gepa_state.bin` (`iterations/<id>/` + `pareto/`). Each loop iteration gets its own subdir (accepted or rejected) with `meta.json`, `components/`, `trace.json` (before/after scores + trajectories); accepted ones also get `val_scores.json`, `outputs/`, `trajectories/`. Seed is `iterations/seed/`. Default False; turn on when an agent (e.g. Claude Code) will read the run directory.

    # Evaluation caching
    - cache_evaluation: Whether to cache the (score, output, objective_scores) of
      (candidate, split, example) triples. If True and a cache entry exists, GEPA skips the
      fitness evaluation. Trainset minibatches and valset evaluation share the cache only when
      they use the same DataLoader instance (valset=None, or the same dataset object passed as
      both trainset and valset). A distinct valset is a separate namespace, so held-out scores
      cannot be served from trainset rollouts at the same list index. Defaults to False.
      Resuming a run_dir whose cache was written before this namespacing existed drops those
      entries; already-recorded valset scores in the pickled state are left as they are.

    # Reproducibility
    - seed: The seed to use for the random number generator.
    - val_evaluation_policy: Strategy controlling which validation ids to score each iteration and which candidate is currently best. Supported strings: "full_eval" (evaluate every id each time) Passing None defaults to "full_eval".
    - raise_on_exception: Whether to propagate proposer/evaluator exceptions. False suppresses failures only after
      an iteration consumes metric budget; zero-progress failures still propagate.
    """
    # Validate seed_candidate is not None or empty
    if seed_candidate is None or not seed_candidate:
        raise ValueError("seed_candidate must contain at least one component text.")

    active_adapter: GEPAAdapter[DataInst, Trajectory, RolloutOutput] | None = None
    if adapter is None:
        assert task_lm is not None, (
            "Since no adapter is provided, GEPA requires a task LM to be provided. Please set the `task_lm` parameter."
        )
        active_adapter = cast(
            GEPAAdapter[DataInst, Trajectory, RolloutOutput], DefaultAdapter(model=task_lm, evaluator=evaluator)
        )
    else:
        assert task_lm is None, (
            "Since an adapter is provided, GEPA does not require a task LM to be provided. Please set the `task_lm` parameter to None."
        )
        assert evaluator is None, (
            "Since an adapter is provided, GEPA does not require an evaluator to be provided. Please set the `evaluator` parameter to None."
        )
        active_adapter = adapter

    # Normalize datasets to DataLoader instances
    train_loader = ensure_loader(trainset)
    val_loader = train_loader if valset is None or valset is trainset else ensure_loader(valset)

    _warn_if_budget_under_floor(
        max_metric_calls=max_metric_calls,
        val_loader=val_loader,
        reflection_minibatch_size=reflection_minibatch_size,
    )

    # Validate that only one custom proposal method is provided
    adapter_has_propose = hasattr(active_adapter, "propose_new_texts") and active_adapter.propose_new_texts is not None
    if adapter_has_propose and custom_candidate_proposer is not None:
        raise ValueError(
            "Cannot provide both adapter.propose_new_texts and custom_candidate_proposer. "
            "Please use only one custom proposal method."
        )

    if not adapter_has_propose and custom_candidate_proposer is None:
        assert reflection_lm is not None or reflection_strategy is not None, (
            f"reflection_lm was not provided. The adapter used '{active_adapter!s}' does not provide a propose_new_texts method, "
            + "and custom_candidate_proposer was not provided. "
            + "GEPA will use the default proposer, which requires a reflection_lm (or a "
            + "reflection_strategy) to be specified."
        )

    # Resolve reflection LM before building stoppers so cost stopper can reference it
    reflection_lm_callable: LanguageModel | None = None
    if isinstance(reflection_lm, str):
        reflection_lm_callable = LM(reflection_lm, **(reflection_lm_kwargs or {}))
    elif reflection_lm is not None:
        from gepa.lm import TrackingLM

        reflection_lm_callable = (
            TrackingLM(reflection_lm) if not hasattr(reflection_lm, "total_cost") else reflection_lm
        )
    else:
        reflection_lm_callable = None

    # --- Build stoppers (all in one place, after LM conversion) ---
    stop_callbacks_list: list[StopperProtocol] = []
    if stop_callbacks is not None:
        if isinstance(stop_callbacks, Sequence):
            stop_callbacks_list.extend(stop_callbacks)
        else:
            stop_callbacks_list.append(stop_callbacks)

    if run_dir is not None:
        stop_callbacks_list.append(FileStopper(os.path.join(run_dir, "gepa.stop")))

    if max_metric_calls is not None:
        from gepa.utils import MaxMetricCallsStopper

        stop_callbacks_list.append(MaxMetricCallsStopper(max_metric_calls))

    if max_reflection_cost is not None:
        from gepa.utils import MaxReflectionCostStopper

        if reflection_strategy is not None:
            if not hasattr(reflection_strategy, "total_cost"):
                raise ValueError(
                    "max_reflection_cost is set but reflection_strategy does not expose total_cost — "
                    "the cost stopper would silently never fire (unbounded reflection spend). Expose a "
                    "total_cost property on the strategy, or remove max_reflection_cost."
                )
            _supports_cost_tracking = getattr(reflection_strategy, "supports_cost_tracking", None)
            if callable(_supports_cost_tracking) and not _supports_cost_tracking():
                raise ValueError(
                    "max_reflection_cost requires a reflection strategy backed by a cost-tracking LM. "
                    "ComBEE plain callables use TrackingLM token estimates and cannot report provider spend; "
                    "pass gepa.lm.LM (or another callable with real total_cost), or remove max_reflection_cost."
                )
            stop_callbacks_list.append(MaxReflectionCostStopper(max_reflection_cost, reflection_lm=reflection_strategy))
        else:
            stop_callbacks_list.append(
                MaxReflectionCostStopper(max_reflection_cost, reflection_lm=reflection_lm_callable)
            )

    if not stop_callbacks_list:
        raise ValueError(
            "The user must provide at least one of stop_callbacks, max_metric_calls, or max_reflection_cost to specify a stopping condition."
        )

    stop_callback: StopperProtocol
    if len(stop_callbacks_list) == 1:
        stop_callback = stop_callbacks_list[0]
    else:
        from gepa.utils import CompositeStopper

        stop_callback = CompositeStopper(*stop_callbacks_list)

    if logger is None:
        if run_dir is not None:
            os.makedirs(run_dir, exist_ok=True)
            logger = Logger(os.path.join(run_dir, "run_log.txt"))
        else:
            logger = StdOutLogger()

    rng = random.Random(seed)

    candidate_selector: CandidateSelector
    if isinstance(candidate_selection_strategy, str):
        factories = {
            "pareto": lambda: ParetoCandidateSelector(rng=rng),
            "current_best": lambda: CurrentBestCandidateSelector(),
            "epsilon_greedy": lambda: EpsilonGreedyCandidateSelector(epsilon=0.1, rng=rng),
            "top_k_pareto": lambda: TopKParetoCandidateSelector(k=5, rng=rng),
        }

        try:
            candidate_selector = factories[candidate_selection_strategy]()
        except KeyError as exc:
            raise ValueError(
                f"Unknown candidate_selector strategy: {candidate_selection_strategy}. "
                "Supported strategies: 'pareto', 'current_best', 'epsilon_greedy', 'top_k_pareto'"
            ) from exc
    elif isinstance(candidate_selection_strategy, CandidateSelector):
        candidate_selector = candidate_selection_strategy
    else:
        raise TypeError(
            "candidate_selection_strategy must be a supported string strategy or an instance of CandidateSelector."
        )

    if val_evaluation_policy is None or val_evaluation_policy == "full_eval":
        val_evaluation_policy = FullEvaluationPolicy()
    elif not isinstance(val_evaluation_policy, EvaluationPolicy):
        raise ValueError(
            f"val_evaluation_policy should be one of 'full_eval' or an instance of EvaluationPolicy, but got {type(val_evaluation_policy)}"
        )

    if isinstance(module_selector, str):
        module_selector_cls = {
            "round_robin": RoundRobinReflectionComponentSelector,
            "all": AllReflectionComponentSelector,
        }.get(module_selector)

        assert module_selector_cls is not None, (
            f"Unknown module_selector strategy: {module_selector}. Supported strategies: 'round_robin', 'all'"
        )

        module_selector_instance: ReflectionComponentSelector = module_selector_cls()
    else:
        module_selector_instance = module_selector

    if batch_sampler == "epoch_shuffled":
        batch_sampler = EpochShuffledBatchSampler(
            minibatch_size=3 if reflection_minibatch_size is None else reflection_minibatch_size, rng=rng
        )
    else:
        assert reflection_minibatch_size is None, (
            "reflection_minibatch_size only accepted if batch_sampler is 'epoch_shuffled'"
        )

    acceptance_criterion_instance: AcceptanceCriterion
    if isinstance(acceptance_criterion, str):
        acceptance_factories: dict[str, type[AcceptanceCriterion]] = {
            "strict_improvement": StrictImprovementAcceptance,
            "improvement_or_equal": ImprovementOrEqualAcceptance,
        }
        try:
            acceptance_criterion_instance = acceptance_factories[acceptance_criterion]()
        except KeyError as exc:
            raise ValueError(
                f"Unknown acceptance_criterion: {acceptance_criterion}. "
                "Supported strategies: 'strict_improvement', 'improvement_or_equal'"
            ) from exc
    elif isinstance(acceptance_criterion, AcceptanceCriterion):
        acceptance_criterion_instance = acceptance_criterion
    else:
        raise TypeError(
            "acceptance_criterion must be a supported string strategy or an instance of AcceptanceCriterion."
        )

    experiment_tracker = create_experiment_tracker(
        use_wandb=use_wandb,
        wandb_api_key=wandb_api_key,
        wandb_init_kwargs=wandb_init_kwargs,
        wandb_attach_existing=wandb_attach_existing,
        use_mlflow=use_mlflow,
        mlflow_tracking_uri=mlflow_tracking_uri,
        mlflow_experiment_name=mlflow_experiment_name,
        mlflow_attach_existing=mlflow_attach_existing,
        key_prefix=tracking_key_prefix,
    )

    if reflection_prompt_template is not None:
        assert not (adapter is not None and getattr(adapter, "propose_new_texts", None) is not None), (
            f"Adapter {adapter!s} provides its own propose_new_texts method; reflection_prompt_template will be ignored. "
            "Set reflection_prompt_template to None."
        )

    # Create evaluation cache if enabled
    evaluation_cache: EvaluationCache[RolloutOutput, DataId] | None = None
    if cache_evaluation:
        evaluation_cache = EvaluationCache[RolloutOutput, DataId]()

    if reflection_strategy is not None:
        _bind_rng = getattr(reflection_strategy, "bind_rng", None)
        if callable(_bind_rng):
            # Preserve #307's shared-stream semantics for ComBEE and any other
            # strategy that opts into SeedableReflectionLM. An explicit
            # strategy RNG remains the opt-in isolation mechanism.
            _bind_rng(rng)
        _bind_logger = getattr(reflection_strategy, "bind_logger", None)
        if callable(_bind_logger):
            _bind_logger(logger)
        _bind_lm_kwargs = getattr(reflection_strategy, "bind_lm_kwargs", None)
        if callable(_bind_lm_kwargs):
            _bind_lm_kwargs(reflection_lm_kwargs)

    reflective_proposer = ReflectiveMutationProposer(
        logger=logger,
        trainset=train_loader,
        adapter=active_adapter,
        candidate_selector=candidate_selector,
        module_selector=module_selector_instance,
        batch_sampler=batch_sampler,
        perfect_score=perfect_score,
        skip_perfect_score=skip_perfect_score,
        experiment_tracker=experiment_tracker,
        reflection_lm=reflection_lm_callable,
        reflection_prompt_template=reflection_prompt_template,
        custom_candidate_proposer=custom_candidate_proposer,
        callbacks=callbacks,
        sampling_strategy=sampling_strategy,
        reflection_strategy=reflection_strategy,
        reflective_dataset_enricher=reflective_dataset_enricher,
    )

    def evaluator_fn(
        inputs: list[DataInst], prog: dict[str, str]
    ) -> tuple[list[RolloutOutput], list[float], Sequence[dict[str, float]] | None]:
        eval_out = active_adapter.evaluate(inputs, prog, capture_traces=False)
        return eval_out.outputs, eval_out.scores, eval_out.objective_scores

    merge_proposer: MergeProposer | None = None
    if use_merge:
        merge_proposer = MergeProposer(
            logger=logger,
            valset=val_loader,
            evaluator=evaluator_fn,
            use_merge=use_merge,
            max_merge_invocations=max_merge_invocations,
            rng=rng,
            val_overlap_floor=merge_val_overlap_floor,
            callbacks=callbacks,
        )

    engine = GEPAEngine(
        adapter=active_adapter,
        run_dir=run_dir,
        valset=val_loader,
        seed_candidate=seed_candidate,
        perfect_score=perfect_score,
        seed=seed,
        reflective_proposer=reflective_proposer,
        merge_proposer=merge_proposer,
        frontier_type=frontier_type,
        logger=logger,
        experiment_tracker=experiment_tracker,
        callbacks=callbacks,
        track_best_outputs=track_best_outputs,
        display_progress_bar=display_progress_bar,
        raise_on_exception=raise_on_exception,
        stop_callback=stop_callback,
        val_evaluation_policy=val_evaluation_policy,
        acceptance_criterion=acceptance_criterion_instance,
        selection_strategy=selection_strategy,
        use_cloudpickle=use_cloudpickle,
        write_agent_state=write_agent_state,
        evaluation_cache=evaluation_cache,
    )

    with experiment_tracker:
        if isinstance(logger, Logger):
            with logger:
                state = engine.run()
        else:
            state = engine.run()

    result = GEPAResult.from_state(state, run_dir=run_dir, seed=seed)
    _warn_if_too_few_accepted(result, logger)
    return result
