# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

import heapq
import random

from gepa.core.state import GEPAState
from gepa.gepa_utils import idxmax, select_program_candidate_from_pareto_front
from gepa.proposer.reflective_mutation.base import CandidateSelector


class ParetoCandidateSelector(CandidateSelector):
    def __init__(self, rng: random.Random | None):
        if rng is None:
            self.rng = random.Random(0)
        else:
            self.rng = rng

    def select_candidate_idx(self, state: GEPAState) -> int:
        assert len(state.prog_candidate_val_subscores) == len(state.program_candidates)
        return select_program_candidate_from_pareto_front(
            state.get_pareto_front_mapping(),
            state.per_program_tracked_scores,
            self.rng,
        )


class CurrentBestCandidateSelector(CandidateSelector):
    def __init__(self):
        pass

    def select_candidate_idx(self, state: GEPAState) -> int:
        scores = state.program_full_scores_val_set
        assert len(scores) == len(state.program_candidates)
        return idxmax(scores)


class EpsilonGreedyCandidateSelector(CandidateSelector):
    def __init__(self, epsilon: float, rng: random.Random | None):
        assert 0.0 <= epsilon <= 1.0
        self.epsilon = epsilon
        if rng is None:
            self.rng = random.Random(0)
        else:
            self.rng = rng

    def select_candidate_idx(self, state: GEPAState) -> int:
        if self.rng.random() < self.epsilon:
            assert len(state.prog_candidate_val_subscores) == len(state.program_candidates)
            return self.rng.randint(0, len(state.program_candidates) - 1)
        else:
            scores = state.program_full_scores_val_set
            assert len(scores) == len(state.program_candidates)
            return idxmax(scores)


class TopKParetoCandidateSelector(CandidateSelector):
    """Pareto selection restricted to the top K programs by aggregate score."""

    def __init__(self, k: int, rng: random.Random | None):
        assert k > 0
        self.k = k
        if rng is None:
            self.rng = random.Random(0)
        else:
            self.rng = rng

    def select_candidate_idx(self, state: GEPAState) -> int:
        assert len(state.prog_candidate_val_subscores) == len(state.program_candidates)
        # Get top K program indices by aggregate score in O(P log k) without a full sort.
        scores = state.per_program_tracked_scores
        top_k_indices = set(heapq.nlargest(self.k, range(len(scores)), key=scores.__getitem__))

        # Filter pareto front mapping to only include top K programs, skipping
        # disjoint fronts in C before allocating any intersection set.
        pareto_mapping = state.get_pareto_front_mapping()
        isdisjoint = set.isdisjoint
        filtered_mapping = {
            key: prog_set & top_k_indices
            for key, prog_set in pareto_mapping.items()
            if not isdisjoint(prog_set, top_k_indices)
        }

        if not filtered_mapping:
            # Fallback: pick the best program overall
            return idxmax(scores)

        return select_program_candidate_from_pareto_front(filtered_mapping, scores, self.rng)
