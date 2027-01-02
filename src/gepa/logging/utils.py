# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa


from gepa.core.adapter import DataInst
from gepa.core.data_loader import DataId
from gepa.core.state import GEPAState, ValsetEvaluation
from gepa.strategies.eval_policy import EvaluationPolicy, FullEvaluationPolicy


def log_detailed_metrics_after_discovering_new_program(
    logger,
    gepa_state: GEPAState,
    new_program_idx,
    valset_evaluation: ValsetEvaluation,
    objective_scores,
    experiment_tracker,
    linear_pareto_front_program_idx,
    valset_size: int,
    val_evaluation_policy: EvaluationPolicy[DataId, DataInst],
):
    iteration = gepa_state.i + 1

    # best_prog_per_agg_val_score = idxmax(gepa_state.program_full_scores_val_set)
    best_prog_per_agg_val_score = val_evaluation_policy.get_best_program(gepa_state)
    best_score_on_valset = val_evaluation_policy.get_valset_score(best_prog_per_agg_val_score, gepa_state)

    # avg, coverage = gepa_state.get_program_average_val_subset(new_program_idx)
    valset_score = val_evaluation_policy.get_valset_score(new_program_idx, gepa_state)
    valset_scores = valset_evaluation.scores_by_val_id
    coverage = len(valset_scores)
    logger.log(
        f"Iteration {iteration}: Valset score for new program: {valset_score} (coverage {coverage} / {valset_size})"
    )

    logger.log(f"Iteration {iteration}: Val aggregate for new program: {valset_score}")
    logger.log(f"Iteration {iteration}: Individual valset scores for new program: {valset_scores}")
    if objective_scores:
        logger.log(f"Iteration {iteration}: Objective aggregate scores for new program: {objective_scores}")
    pareto_front_valset = gepa_state.pareto_front_valset
    logger.log(f"Iteration {iteration}: New valset pareto front scores: {pareto_front_valset}")
    if gepa_state.objective_pareto_front:
        logger.log(f"Iteration {iteration}: Objective pareto front scores: {gepa_state.objective_pareto_front}")

    pareto_count = len(pareto_front_valset)
    assert pareto_count > 0
    pareto_values = pareto_front_valset.values()
    pareto_avg = sum(pareto_values) / pareto_count
    # Any NaN poisons pareto_avg (pareto_avg != pareto_avg); any -inf fails min(...) > -inf.
    assert pareto_avg == pareto_avg and min(pareto_values) > float("-inf"), (
        "Should have at least one valid score per validation example"
    )

    logger.log(f"Iteration {iteration}: Valset pareto front aggregate score: {pareto_avg}")
    program_at_pareto_front_valset = gepa_state.program_at_pareto_front_valset
    logger.log(f"Iteration {iteration}: Updated valset pareto front programs: {program_at_pareto_front_valset}")
    program_at_pareto_front_objectives = gepa_state.program_at_pareto_front_objectives
    if program_at_pareto_front_objectives:
        logger.log(
            f"Iteration {iteration}: Updated objective pareto front programs: {program_at_pareto_front_objectives}"
        )

    # For exact FullEvaluationPolicy, best_score_on_valset was already computed by get_best_program
    # + get_valset_score and equals max(program_full_scores_val_set), avoiding a second O(P * V) pass.
    if type(val_evaluation_policy) is FullEvaluationPolicy and best_prog_per_agg_val_score >= 0:
        best_valset_agg_so_far = best_score_on_valset
    else:
        best_valset_agg_so_far = max(gepa_state.program_full_scores_val_set)

    logger.log(f"Iteration {iteration}: Best valset aggregate score so far: {best_valset_agg_so_far}")
    logger.log(f"Iteration {iteration}: Best program as per aggregate score on valset: {best_prog_per_agg_val_score}")
    logger.log(f"Iteration {iteration}: Best score on valset: {best_score_on_valset}")
    logger.log(f"Iteration {iteration}: Linear pareto front program index: {linear_pareto_front_program_idx}")
    logger.log(f"Iteration {iteration}: New program candidate index: {new_program_idx}")

    # Scalar metrics go to log_metrics (creates wandb/mlflow line charts)
    metrics = {
        "iteration": iteration,
        "new_program_idx": new_program_idx,
        "valset_pareto_front_agg": pareto_avg,
        "best_score_on_valset": best_score_on_valset,
        "linear_pareto_front_program_idx": linear_pareto_front_program_idx,
        "best_program_as_per_agg_score_valset": best_prog_per_agg_val_score,
        "val_evaluated_count_new_program": coverage,
        "val_total_count": valset_size,
        "val_program_average": valset_score,
        "total_metric_calls": gepa_state.total_num_evals,
    }
    if objective_scores:
        for obj_name, obj_val in objective_scores.items():
            if isinstance(obj_val, int | float):
                metrics[f"objective/{obj_name}"] = obj_val
    experiment_tracker.log_metrics(metrics, step=iteration)

    # Skip table sorting and row materialization when no tracking backend is enabled.
    # Default to True for duck-typed trackers that do not expose use_wandb/use_mlflow flags.
    tracks_tables = getattr(experiment_tracker, "use_wandb", True) or getattr(experiment_tracker, "use_mlflow", True)
    if not tracks_tables:
        return

    # Structured data goes to log_table (creates wandb Tables / mlflow artifacts)
    # instead of log_metrics, which would flatten nested dicts into hundreds of charts.
    # Only log the new candidate's row to avoid O(candidates * valset) repeated uploads.
    all_val_ids = sorted(pareto_front_valset.keys(), key=str)
    val_columns = ["candidate_idx", "parent_ids", *map(str, all_val_ids)]
    new_scores_dict = gepa_state.prog_candidate_val_subscores[new_program_idx]
    new_parent = gepa_state.parent_program_for_candidate[new_program_idx]
    val_row = [new_program_idx, str(new_parent)]
    val_row.extend(map(new_scores_dict.get, all_val_ids))
    experiment_tracker.log_table("valset_scores", columns=val_columns, data=[val_row])

    # Valset pareto front: which programs are best for which val examples
    pareto_front_rows = [
        [str(val_id), score, str(sorted(program_at_pareto_front_valset[val_id]))]
        for val_id, score in pareto_front_valset.items()
    ]
    if pareto_front_rows:
        experiment_tracker.log_table(
            "valset_pareto_front",
            columns=["val_id", "best_score", "program_ids"],
            data=pareto_front_rows,
        )

    # Objective scores for the new candidate only
    new_obj_scores = gepa_state.prog_candidate_objective_scores[new_program_idx]
    if new_obj_scores:
        all_objectives = sorted(new_obj_scores.keys(), key=str)
        obj_columns = ["candidate_idx", "parent_ids", *map(str, all_objectives)]
        obj_row = [new_program_idx, str(new_parent), *map(new_obj_scores.get, all_objectives)]
        experiment_tracker.log_table("objective_scores", columns=obj_columns, data=[obj_row])

    # Objective pareto front
    if gepa_state.objective_pareto_front:
        obj_pareto_rows = [
            [str(obj), float(score), str(sorted(program_at_pareto_front_objectives[obj]))]
            for obj, score in gepa_state.objective_pareto_front.items()
        ]
        experiment_tracker.log_table(
            "objective_pareto_front",
            columns=["objective", "best_score", "program_ids"],
            data=obj_pareto_rows,
        )
