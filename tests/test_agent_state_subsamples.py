import json
from pathlib import Path

import pytest

import gepa
from gepa.core.adapter import EvaluationBatch
from gepa.core.state import GEPAState
from gepa.strategies.proposal_sampling import SameParentSampling
from gepa.strategies.proposal_selection import TopKImprovements


class VocabularyAdapter:
    """Optimize vocabulary coverage on the repository's recorded prompts."""

    def evaluate(self, batch, candidate, capture_traces=False):
        vocab = set(candidate["vocabulary"].split())
        counts = [len(vocab.intersection(words)) for words in batch]
        return EvaluationBatch(outputs=counts, scores=counts, trajectories=batch if capture_traces else None)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return {"vocabulary": [{"words": words} for words in eval_batch.trajectories]}

    def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
        return {"vocabulary": " ".join(reflective_dataset["vocabulary"][0]["words"])}


@pytest.mark.parametrize(("k", "skip_first"), [(1, False), (2, False), (1, True)])
def test_agent_state_exports_selected_minibatches(tmp_path, k, skip_first):
    prompts = Path(__file__).parent / "test_pareto_frontier_types"
    trainset = [
        sorted(set(path.read_text(encoding="utf-8").split()))
        for path in (prompts / "optimized_prompt_hybrid.txt", prompts / "optimized_prompt_objective.txt")
    ]
    # With seed 0 the smaller vocabulary is sampled first. TopK ranks the other
    # proposal first, even if both are kept. A perfect first task is skipped.
    trainset.sort(key=len)
    result = gepa.optimize(
        seed_candidate={"vocabulary": " ".join(trainset[0]) if skip_first else ""},
        trainset=trainset,
        adapter=VocabularyAdapter(),
        reflection_minibatch_size=1,
        sampling_strategy=SameParentSampling(2),
        selection_strategy=TopKImprovements(k),
        perfect_score=len(trainset[0]),
        stop_callbacks=lambda state: state.i >= 0,
        run_dir=str(tmp_path),
        write_agent_state=True,
        seed=0,
    )
    assert result.num_candidates == k + 1
    state = GEPAState.load(str(tmp_path))
    for idx in range(1, result.num_candidates):
        source = trainset.index(result.candidates[idx]["vocabulary"].split())
        iteration = tmp_path / "iterations" / state.iteration_id_for_candidate_idx(idx)
        component = iteration / "components" / "vocabulary.txt"
        assert component.read_text(encoding="utf-8") == result.candidates[idx]["vocabulary"]
        meta = json.loads((iteration / "meta.json").read_text(encoding="utf-8"))
        assert meta["subsample_ids"] == [source]
        assert meta["subsample_scores_before"] == [result.val_subscores[0][source]]
        assert meta["subsample_scores_after"] == [result.val_subscores[idx][source]]
