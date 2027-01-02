# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

import math
import random
from collections.abc import Callable, Iterable, Sequence
from copy import deepcopy

from gepa.core.adapter import Candidate, DataInst, RolloutOutput
from gepa.core.callbacks import (
    EvaluationEndEvent,
    EvaluationStartEvent,
    GEPACallback,
    notify_callbacks,
)
from gepa.core.data_loader import DataId, DataLoader
from gepa.core.state import VALSET_CACHE_SPLIT, GEPAState, ObjectiveScores, ProgramIdx
from gepa.gepa_utils import find_dominator_programs
from gepa.logging.logger import LoggerProtocol
from gepa.proposer.base import CandidateProposal, ProposeNewCandidate

AncestorLog = tuple[int, int, int]
MergeDescription = tuple[int, int, tuple[int, ...]]
MergeAttempt = tuple[Candidate, ProgramIdx, ProgramIdx, ProgramIdx] | None

# Lookup table mapping each byte (0..255) to the offsets of its set bits (0..7).
_BYTE_SET_BITS: tuple[tuple[int, ...], ...] = tuple(
    tuple(bit for bit in range(8) if byte & (1 << bit)) for byte in range(256)
)


def does_triplet_have_desirable_predictors(
    program_candidates: Sequence[Candidate],
    ancestor: ProgramIdx,
    id1: ProgramIdx,
    id2: ProgramIdx,
) -> bool:
    cand_ancestor = program_candidates[ancestor]
    cand_id1 = program_candidates[id1]
    cand_id2 = program_candidates[id2]
    for pred_name, pred_anc in cand_ancestor.items():
        pred_id1 = cand_id1[pred_name]
        pred_id2 = cand_id2[pred_name]
        if pred_id1 != pred_id2 and (pred_anc == pred_id1 or pred_anc == pred_id2):
            return True

    return False


def filter_ancestors(
    i: ProgramIdx,
    j: ProgramIdx,
    common_ancestors: Iterable[ProgramIdx],
    merges_performed: tuple[list[AncestorLog], list[MergeDescription]],
    agg_scores: Sequence[float],
    program_candidates: Sequence[Candidate],
) -> list[ProgramIdx]:
    performed = merges_performed[0]
    performed_lookup: set[AncestorLog] | list[AncestorLog] = set(performed) if len(performed) > 4 else performed
    score_i = agg_scores[i]
    score_j = agg_scores[j]
    filtered_ancestors: list[ProgramIdx] = []
    for ancestor in common_ancestors:
        if (i, j, ancestor) in performed_lookup:
            continue

        score_anc = agg_scores[ancestor]
        if score_anc > score_i or score_anc > score_j:
            continue

        if not does_triplet_have_desirable_predictors(program_candidates, ancestor, i, j):
            continue

        filtered_ancestors.append(ancestor)
    return filtered_ancestors


def find_common_ancestor_pair(
    rng: random.Random,
    parent_list: Sequence[Sequence[int | None]],
    program_indexes: Sequence[int],
    merges_performed: tuple[list[AncestorLog], list[MergeDescription]],
    agg_scores: Sequence[float],
    program_candidates: Sequence[Candidate],
    max_attempts: int = 10,
) -> tuple[int, int, int] | None:
    if len(program_indexes) < 2:
        return None

    prog_seq = program_indexes if isinstance(program_indexes, (list, tuple)) else list(program_indexes)
    performed_list = merges_performed[0]
    performed_lookup: set[AncestorLog] | list[AncestorLog] = (
        set(performed_list) if len(performed_list) > 4 else performed_list
    )

    # Lazily compute per-node ancestor bitmasks across attempts within this call.
    # Bit k is 1 iff program k is a strict ancestor of the node. Iterative
    # post-order DFS handles arbitrarily deep lineages without recursion limits
    # and terminates cleanly even on malformed cyclic inputs.
    ancestor_masks: dict[int, int] = {}

    def get_ancestor_mask(node: int) -> int:
        cached = ancestor_masks.get(node)
        if cached is not None:
            return cached
        parents = parent_list[node]
        if len(parents) == 1:
            parent = parents[0]
            if parent is None:
                ancestor_masks[node] = 0
                return 0
            cached_parent = ancestor_masks.get(parent)
            if cached_parent is not None:
                mask = cached_parent | (1 << parent)
                ancestor_masks[node] = mask
                return mask
        stack: list[tuple[int, int]] = [(node, 0)]
        visiting = {node}
        while stack:
            u, idx = stack[-1]
            parents_u = parent_list[u]
            if idx < len(parents_u):
                stack[-1] = (u, idx + 1)
                parent = parents_u[idx]
                if parent is not None and parent not in ancestor_masks and parent not in visiting:
                    visiting.add(parent)
                    stack.append((parent, 0))
            else:
                stack.pop()
                visiting.discard(u)
                mask = 0
                for parent in parents_u:
                    if parent is not None:
                        mask |= (1 << parent) | ancestor_masks.get(parent, 0)
                ancestor_masks[u] = mask
        return ancestor_masks[node]

    for _ in range(max_attempts):
        if len(prog_seq) < 2:
            return None
        i, j = rng.sample(prog_seq, 2)
        if i == j:
            continue

        if j < i:
            i, j = j, i

        cand_i = program_candidates[i]
        cand_j = program_candidates[j]
        # If both descendants are identical, no ancestor can have desirable predictors.
        if cand_i == cand_j:
            continue

        mask_i = get_ancestor_mask(i)
        mask_j = get_ancestor_mask(j)

        if ((mask_i >> j) & 1) or ((mask_j >> i) & 1):
            # If one is an ancestor of the other, we cannot merge them
            continue

        common_mask = mask_i & mask_j
        if not common_mask:
            continue

        diff_preds = [(k, v1, cand_j[k]) for k, v1 in cand_i.items() if v1 != cand_j[k]]
        if not diff_preds:
            continue

        score_i = agg_scores[i]
        score_j = agg_scores[j]
        score_limit = score_i if score_i <= score_j else score_j
        non_nan = (score_i == score_i) and (score_j == score_j)

        common_ancestors: list[int] = []
        weights: list[float] = []
        all_nonneg = True
        any_pos = False

        if common_mask.bit_count() <= 32:
            m = common_mask
            while m:
                lsb = m & -m
                ancestor = lsb.bit_length() - 1
                m ^= lsb
                if (i, j, ancestor) in performed_lookup:
                    continue
                score_anc = agg_scores[ancestor]
                if (score_anc > score_limit) if non_nan else (score_anc > score_i or score_anc > score_j):
                    continue
                cand_anc = program_candidates[ancestor]
                for pred_name, pred_i, pred_j in diff_preds:
                    pred_anc = cand_anc[pred_name]
                    if pred_anc == pred_i or pred_anc == pred_j:
                        common_ancestors.append(ancestor)
                        weights.append(score_anc)
                        if score_anc > 0:
                            any_pos = True
                        elif not (score_anc >= 0):
                            all_nonneg = False
                        break
        else:
            raw = common_mask.to_bytes((common_mask.bit_length() + 7) >> 3, "little")
            for byte_idx, byte_val in enumerate(raw):
                if not byte_val:
                    continue
                base_bit = byte_idx << 3
                for bit in _BYTE_SET_BITS[byte_val]:
                    ancestor = base_bit + bit
                    if (i, j, ancestor) in performed_lookup:
                        continue
                    score_anc = agg_scores[ancestor]
                    if (score_anc > score_limit) if non_nan else (score_anc > score_i or score_anc > score_j):
                        continue
                    cand_anc = program_candidates[ancestor]
                    for pred_name, pred_i, pred_j in diff_preds:
                        pred_anc = cand_anc[pred_name]
                        if pred_anc == pred_i or pred_anc == pred_j:
                            common_ancestors.append(ancestor)
                            weights.append(score_anc)
                            if score_anc > 0:
                                any_pos = True
                            elif not (score_anc >= 0):
                                all_nonneg = False
                            break

        if common_ancestors:
            # Negative rewards cannot serve as sampling weights, but their ancestors
            # remain valid merge bases. Keep weighted sampling for nonnegative scores.
            use_weights = any_pos and all_nonneg
            common_ancestor = rng.choices(
                common_ancestors,
                k=1,
                weights=weights if use_weights else None,
            )[0]
            return (i, j, common_ancestor)

    return None


def sample_and_attempt_merge_programs_by_common_predictors(
    agg_scores: Sequence[float],
    rng: random.Random,
    merge_candidates: Sequence[int],
    merges_performed: tuple[list[AncestorLog], list[MergeDescription]],
    program_candidates: Sequence[Candidate],
    parent_program_for_candidate: Sequence[Sequence[int | None]],
    has_val_support_overlap: Callable[[ProgramIdx, ProgramIdx], bool] | None = None,
    max_attempts: int = 10,
) -> MergeAttempt:
    if len(merge_candidates) < 2:
        return None
    if len(parent_program_for_candidate) < 3:
        return None

    for _ in range(max_attempts):
        ids_to_merge = find_common_ancestor_pair(
            rng,
            parent_program_for_candidate,
            list(merge_candidates),
            merges_performed=merges_performed,
            agg_scores=agg_scores,
            program_candidates=program_candidates,
            max_attempts=max_attempts,
        )
        if ids_to_merge is None:
            continue
        id1, id2, ancestor = ids_to_merge

        if (id1, id2, ancestor) in merges_performed[0]:
            continue
        assert agg_scores[ancestor] <= agg_scores[id1], "Ancestor should not be better than its descendants"
        assert agg_scores[ancestor] <= agg_scores[id2], "Ancestor should not be better than its descendants"
        assert id1 != id2, "Cannot merge the same program"

        # Now we have a common ancestor, which is outperformed by both its descendants

        new_program: Candidate = deepcopy(program_candidates[ancestor])

        new_prog_desc: tuple[ProgramIdx, ...] = ()

        pred_names = set(program_candidates[ancestor].keys())
        assert pred_names == set(program_candidates[id1].keys()) == set(program_candidates[id2].keys()), (
            "Predictors should be the same across all programs"
        )
        for pred_name in pred_names:
            pred_anc = program_candidates[ancestor][pred_name]
            pred_id1 = program_candidates[id1][pred_name]
            pred_id2 = program_candidates[id2][pred_name]
            if (pred_anc == pred_id1 or pred_anc == pred_id2) and pred_id1 != pred_id2:
                # We have a predictor that is the same as one of its ancestors, so we can update it with the other
                same_as_ancestor_id = 1 if pred_anc == pred_id1 else 2
                new_value_idx = id2 if same_as_ancestor_id == 1 else id1
                new_program[pred_name] = program_candidates[new_value_idx][pred_name]
                new_prog_desc = (*new_prog_desc, new_value_idx)
            elif pred_anc != pred_id1 and pred_anc != pred_id2:
                # Both predictors are different from  the ancestor, and it is difficult to decide which one gives the benefits
                # We randomly select one of the descendants to update the predictor
                # The probability of selecting is proportional to the agg_scores of the descendants
                # prog_to_get_instruction_from = id1 if (rng.random() < (agg_scores[id1] / (agg_scores[id1] + agg_scores[id2]))) else id2
                prog_to_get_instruction_from = (
                    id1
                    if agg_scores[id1] > agg_scores[id2]
                    else (id2 if agg_scores[id2] > agg_scores[id1] else rng.choice([id1, id2]))
                )
                new_program[pred_name] = program_candidates[prog_to_get_instruction_from][pred_name]
                new_prog_desc = (*new_prog_desc, prog_to_get_instruction_from)
            elif pred_id1 == pred_id2:
                # Either both predictors are the same, or both are different from the ancestor
                # If both are different from the ancestor, we should use the new predictor, so selecting either one of the descendants is fine
                # If both are same as the ancesor, again selecting any one of the descendants is fine
                # So let's select id1
                new_program[pred_name] = program_candidates[id1][pred_name]
                new_prog_desc = (*new_prog_desc, id1)
            else:  # pragma: no cover - defensive
                raise AssertionError("Unexpected case in predictor merging logic")

        if (id1, id2, new_prog_desc) in merges_performed[1]:
            # This triplet has already been merged, so we skip it
            continue

        if has_val_support_overlap and not has_val_support_overlap(id1, id2):
            # Not enough overlapping validation support for candidates
            continue

        merges_performed[1].append((id1, id2, new_prog_desc))
        if any(new_program == candidate for candidate in program_candidates):
            # The merge reproduces an existing candidate (e.g. one of its parents), so we skip it
            continue

        return new_program, id1, id2, ancestor

    return None


class MergeProposer(ProposeNewCandidate[DataId]):
    """
    Implements merge flow that combines compatible descendants of a common ancestor.

    - Find merge candidates among Pareto front dominators
    - Attempt a merge via sample_and_attempt_merge_programs_by_common_predictors
    - Subsample eval on valset-driven selected indices
    - Return proposal if merge's subsample score >= max(parents)
    The engine handles full eval + adding to state.
    """

    def __init__(
        self,
        logger: LoggerProtocol,
        valset: DataLoader[DataId, DataInst],
        evaluator: Callable[
            [list[DataInst], dict[str, str]],
            tuple[list[RolloutOutput], list[float], Sequence[ObjectiveScores] | None],
        ],
        use_merge: bool,
        max_merge_invocations: int,
        val_overlap_floor: int = 5,
        rng: random.Random | None = None,
        callbacks: list[GEPACallback] | None = None,
    ):
        self.logger = logger
        self.valset = valset
        self.valset_cache_split = VALSET_CACHE_SPLIT
        self.evaluator = evaluator
        self.use_merge = use_merge
        self.max_merge_invocations = max_merge_invocations
        self.rng = rng if rng is not None else random.Random(0)
        self.callbacks = callbacks

        if val_overlap_floor <= 0:
            raise ValueError("val_overlap_floor should be a positive integer")
        self.val_overlap_floor = val_overlap_floor
        # Internal counters matching original behavior
        self.merges_due = 0
        self.total_merges_tested = 0
        self.merges_performed: tuple[list[AncestorLog], list[MergeDescription]] = ([], [])

        # Toggle controlled by engine: set True when last iter found new program
        self.last_iter_found_new_program = False

    def schedule_if_needed(self) -> None:
        if self.use_merge and self.total_merges_tested < self.max_merge_invocations:
            self.merges_due += 1

    def select_eval_subsample_for_merged_program(
        self,
        scores1: dict[DataId, float],
        scores2: dict[DataId, float],
        num_subsample_ids: int = 5,
    ) -> list[DataId]:
        common_ids = list(set(scores1.keys()) & set(scores2.keys()))

        p1 = [idx for idx in common_ids if scores1[idx] > scores2[idx]]
        p2 = [idx for idx in common_ids if scores2[idx] > scores1[idx]]
        p3 = [idx for idx in common_ids if idx not in p1 and idx not in p2]

        n_each = max(1, math.ceil(num_subsample_ids / 3))
        selected: list[DataId] = []
        for bucket in (p1, p2, p3):
            if len(selected) >= num_subsample_ids:
                break
            available = [idx for idx in bucket if idx not in selected]
            take = min(len(available), n_each, num_subsample_ids - len(selected))
            if take > 0:
                selected += self.rng.sample(available, k=take)

        remaining = num_subsample_ids - len(selected)
        if remaining > 0:
            unused = [idx for idx in common_ids if idx not in selected]
            if len(unused) >= remaining:
                selected += self.rng.sample(unused, k=remaining)
            elif common_ids:
                selected += self.rng.choices(common_ids, k=remaining)

        return selected[:num_subsample_ids]

    def propose(self, state: GEPAState[RolloutOutput, DataId]) -> CandidateProposal[DataId] | None:
        i = state.i + 1
        state.full_program_trace[-1]["invoked_merge"] = True

        # Only attempt when scheduled by engine and after a new program in last iteration
        if not (self.use_merge and self.last_iter_found_new_program and self.merges_due > 0):
            self.logger.log(f"Iteration {i}: No merge candidates scheduled")
            return None

        pareto_front_programs = state.get_pareto_front_mapping()

        tracked_scores: Sequence[float] = getattr(
            state, "per_program_tracked_scores", state.program_full_scores_val_set
        )
        merge_candidates = find_dominator_programs(pareto_front_programs, list(tracked_scores))

        def has_val_support_overlap(id1: ProgramIdx, id2: ProgramIdx) -> bool:
            common_ids = set(state.prog_candidate_val_subscores[id1].keys()) & set(
                state.prog_candidate_val_subscores[id2].keys()
            )
            return len(common_ids) >= self.val_overlap_floor

        merge_output = sample_and_attempt_merge_programs_by_common_predictors(
            agg_scores=list(tracked_scores),
            rng=self.rng,
            merge_candidates=merge_candidates,
            merges_performed=self.merges_performed,
            program_candidates=state.program_candidates,
            parent_program_for_candidate=state.parent_program_for_candidate,
            has_val_support_overlap=has_val_support_overlap,
        )

        if merge_output is None:
            self.logger.log(f"Iteration {i}: No merge candidates found")
            return None

        new_program, id1, id2, ancestor = merge_output
        state.full_program_trace[-1]["merged"] = True
        state.full_program_trace[-1]["merged_entities"] = (id1, id2, ancestor)
        self.merges_performed[0].append((id1, id2, ancestor))
        self.logger.log(f"Iteration {i}: Merged programs {id1} and {id2} via ancestor {ancestor}")

        subsample_ids = self.select_eval_subsample_for_merged_program(
            state.prog_candidate_val_subscores[id1],
            state.prog_candidate_val_subscores[id2],
        )
        if not subsample_ids:
            self.logger.log(
                f"Iteration {i}: Skipping merge of {id1} and {id2} due to insufficient overlapping val coverage"
            )
            return None

        assert set(subsample_ids).issubset(state.prog_candidate_val_subscores[id1].keys())
        assert set(subsample_ids).issubset(state.prog_candidate_val_subscores[id2].keys())
        id1_sub_scores = [state.prog_candidate_val_subscores[id1][k] for k in subsample_ids]
        id2_sub_scores = [state.prog_candidate_val_subscores[id2][k] for k in subsample_ids]
        state.full_program_trace[-1]["subsample_ids"] = subsample_ids

        mini_devset = self.valset.fetch(subsample_ids)

        # Notify evaluation start for merged candidate
        notify_callbacks(
            self.callbacks,
            "on_evaluation_start",
            EvaluationStartEvent(
                iteration=i,
                candidate_idx=None,
                batch_size=len(mini_devset),
                capture_traces=False,
                parent_ids=[id1, id2],
                inputs=mini_devset,
                is_seed_candidate=False,
            ),
        )

        outputs_by_id, scores_by_id, objective_by_id, actual_evals_count = state.cached_evaluate_full(
            new_program, subsample_ids, self.valset.fetch, self.evaluator, split=self.valset_cache_split
        )
        new_sub_scores = [scores_by_id[eid] for eid in subsample_ids]
        outputs = [outputs_by_id[eid] for eid in subsample_ids]

        notify_callbacks(
            self.callbacks,
            "on_evaluation_end",
            EvaluationEndEvent(
                iteration=i,
                candidate_idx=None,
                scores=new_sub_scores,
                has_trajectories=False,
                parent_ids=[id1, id2],
                outputs=outputs,
                trajectories=None,
                objective_scores=[objective_by_id[eid] for eid in subsample_ids] if objective_by_id else None,
                is_seed_candidate=False,
            ),
        )

        state.full_program_trace[-1]["id1_subsample_scores"] = id1_sub_scores
        state.full_program_trace[-1]["id2_subsample_scores"] = id2_sub_scores
        state.full_program_trace[-1]["new_program_subsample_scores"] = new_sub_scores

        # Count evals via hook mechanism
        state.increment_evals(actual_evals_count)

        # Acceptance will be evaluated by engine (>= max(parents))
        return CandidateProposal(
            candidate=new_program,
            parent_program_ids=[id1, id2],
            subsample_indices=subsample_ids,
            subsample_scores_before=[sum(id1_sub_scores), sum(id2_sub_scores)],
            subsample_scores_after=new_sub_scores,
            tag="merge",
            metadata={"ancestor": ancestor},
        )
