# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""Selection strategies for filtering proposals after evaluation."""

from collections.abc import Hashable
from math import isfinite
from typing import Protocol

from gepa.core.state import GEPAState
from gepa.proposer.base import CandidateProposal
from gepa.strategies.acceptance import AcceptanceCriterion


class SelectionStrategy(Protocol):
    """Filters proposals after subsample evaluation.

    The default (``AllImprovements``) accepts every proposal that passes
    the acceptance criterion, matching GEPA's original behavior.

    Contract: ``select`` must return proposals FROM the given list (the same
    objects, not copies) — the engine ignores foreign objects, deduplicates
    identical candidates, and reports everything unselected as rejected. The
    acceptance criterion passed in is memoized per batch: consulting it any
    number of times costs exactly one underlying judgement per proposal.
    """

    def select(
        self,
        proposals: list[CandidateProposal],
        state: GEPAState,
        acceptance_criterion: AcceptanceCriterion,
    ) -> list[CandidateProposal]: ...


class AllImprovements(SelectionStrategy):
    """Accept all proposals that pass the acceptance criterion."""

    def select(
        self,
        proposals: list[CandidateProposal],
        state: GEPAState,
        acceptance_criterion: AcceptanceCriterion,
    ) -> list[CandidateProposal]:
        return [p for p in proposals if acceptance_criterion.should_accept(p, state)]


class BestImprovement(SelectionStrategy):
    """Accept only the single best-improving proposal."""

    def select(
        self,
        proposals: list[CandidateProposal],
        state: GEPAState,
        acceptance_criterion: AcceptanceCriterion,
    ) -> list[CandidateProposal]:
        best: CandidateProposal | None = None
        best_imp = float("-inf")
        for p in proposals:
            if not acceptance_criterion.should_accept(p, state):
                continue
            imp = sum(p.subsample_scores_after or []) - sum(p.subsample_scores_before or [])
            if imp > best_imp:
                best, best_imp = p, imp
        return [best] if best else []


class TopKImprovements(SelectionStrategy):
    """Accept top-K proposals by improvement margin."""

    def __init__(self, k: int):
        self.k = k

    def select(
        self,
        proposals: list[CandidateProposal],
        state: GEPAState,
        acceptance_criterion: AcceptanceCriterion,
    ) -> list[CandidateProposal]:
        passing = [
            (sum(p.subsample_scores_after or []) - sum(p.subsample_scores_before or []), p)
            for p in proposals
            if acceptance_criterion.should_accept(p, state)
        ]
        passing.sort(key=lambda x: x[0], reverse=True)
        return [p for _, p in passing[: self.k]]


class GreedyCoverage(SelectionStrategy):
    """Spend up to k validation slots on complementary per-example gains.

    Start with the largest net improvement. For each subsequent pick, maximize
    the increase in the sum of the best positive gains per training ID.
    Break ties by net improvement, then input order.
    """

    def __init__(self, k: int):
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        self.k = k

    def select(
        self,
        proposals: list[CandidateProposal],
        state: GEPAState,
        acceptance_criterion: AcceptanceCriterion,
    ) -> list[CandidateProposal]:
        remaining = []
        for proposal in proposals:
            if not acceptance_criterion.should_accept(proposal, state):
                continue
            ids = proposal.subsample_indices
            before = proposal.subsample_scores_before
            after = proposal.subsample_scores_after
            if ids is None or before is None or after is None:
                raise ValueError("GreedyCoverage requires subsample IDs and paired scores")
            gains: dict[Hashable, float] = {}
            for example_id, old, new in zip(ids, before, after, strict=True):
                gain = new - old
                if not isfinite(gain):
                    raise ValueError("GreedyCoverage requires finite improvements")
                # The epoch sampler can pad a minibatch with repeated IDs.
                gains[example_id] = max(gains.get(example_id, gain), gain)
            remaining.append((proposal, gains, sum(gains.values())))

        selected = []
        covered: dict[Hashable, float] = {}
        while remaining and len(selected) < self.k:
            best_key = (0.0, 0.0)
            best = None
            for proposal, gains, net in remaining:
                # Keep a strong standalone candidate even when a specialist
                # fixes more examples but regresses on many others.
                marginal = net
                if selected:
                    marginal = sum(max(0.0, gain - covered.get(i, 0.0)) for i, gain in gains.items())
                if marginal > 0 and (marginal, net) > best_key:
                    best_key = (marginal, net)
                    best = proposal, gains
            if best is None:
                break
            winner, gains = best
            selected.append(winner)
            for i, gain in gains.items():
                covered[i] = max(covered.get(i, 0.0), gain)
            # The engine only validates distinct candidate texts.
            remaining = [item for item in remaining if item[0].candidate != winner.candidate]
        return selected
