# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

import pytest

from gepa.lm import LMOutput
from gepa.strategies.instruction_proposal import (
    InstructionProposalError,
    InstructionProposalSignature,
    parse_proposal,
)


class TestInstructionProposalSignature:
    """Test InstructionProposalSignature functions."""

    def test_render_preserves_literal_placeholders_in_values(self):
        instruction = r"Keep <side_info> and \1 verbatim."
        feedback = "Explain <curr_param>."

        prompt = InstructionProposalSignature.prompt_renderer(
            {
                "current_instruction_doc": instruction,
                "dataset_with_feedback": [{"Feedback": feedback}],
                "prompt_template": "<curr_param> | <side_info> | <curr_param>",
            }
        )

        assert prompt == f"{instruction} | # Example 1\n## Feedback\n{feedback}\n\n | {instruction}"

    @pytest.mark.parametrize(
        "lm_output,expected_instruction",
        [
            # Test with language specifier
            (
                """Here's the improved instruction:
```markdown
This is the actual instruction content.
It should not include the word 'markdown'.
```
""",
                "This is the actual instruction content.\nIt should not include the word 'markdown'.",
            ),
            # Test without language specifier (original behavior)
            (
                """Here's the instruction:
```
This is the instruction without language specifier.
```
Done.""",
                "This is the instruction without language specifier.",
            ),
            # Language specifier followed by CRLF or trailing whitespace
            ("```markdown\r\nThis is the instruction.\r\n```", "This is the instruction."),
            ("```markdown \nThis is the instruction.\n```", "This is the instruction."),
            ("```text\t\r\nThis is the instruction.\r\n```", "This is the instruction."),
            ("```\r\nThis is the instruction.\r\n```", "This is the instruction."),
            # A longer fence wraps content that itself contains ```
            ("````markdown\nUse ``` for code.\n````", "Use ``` for code."),
            # Fence attributes belong to the info string
            ('```markdown title="x"\nThis is the instruction.\n```', "This is the instruction."),
            ("```python {.numberLines}\nx = 1\n```", "x = 1"),
            # Text on the fence line that isn't a tag or attributes is kept
            ("```Respond x=1\nThen stop.\n```", "Respond x=1\nThen stop."),
            ("```You are a helpful assistant.\nBe concise.\n```", "You are a helpful assistant.\nBe concise."),
            # An output that is one ~~~ block; an embedded ~~~ example is not a wrapper
            ("~~~markdown\r\nThis is the instruction.\r\n~~~", "This is the instruction."),
            ("~~~markdown\nStart.\n```python\npass\n```\nEnd.\n~~~", "Start.\n```python\npass\n```\nEnd."),
            ("~~~\r\nRun this.\r\n```\r\nls\r\n```\r\n~~~~", "Run this.\r\n```\r\nls\r\n```"),
            # Separate or mismatched tilde fences must not hide a backtick proposal.
            ("~~~\nfirst\n~~~\n```\nproposal\n```\n~~~\nlast\n~~~", "proposal"),
            ("~~~~\n```\nproposal\n```\n~~~", "proposal"),
            ("Do X.\n~~~\ncode\n~~~\nThen Y.", "Do X.\n~~~\ncode\n~~~\nThen Y."),
            (
                """```markdown
Don't get confused by these backticks: ```
```""",
                "Don't get confused by these backticks: ```",
            ),
            # Test stripping the output string
            (
                """```

Here are the instructions.

```""",
                "Here are the instructions.",
            ),
            # Test multiple sets of backticks (should take the "outermost" block)
            (
                """Begin text
```plaintext
Begin instructions

```
Internal block 1
```

```python
Internal block 2
```

End instructions
```
End text
""",
                "Begin instructions\n\n```\nInternal block 1\n```\n\n```python\nInternal block 2\n```\n\nEnd instructions",
            ),
            ("```text\nHere are the instructions.", "Here are the instructions."),
            ("Here are the instructions.\n```", "Here are the instructions."),
            (
                "Here are some backticks:\n```\nI hope you didn't get confused.",
                "Here are some backticks:\n```\nI hope you didn't get confused.",
            ),
            ("  Here are the unfenced instructions.  ", "Here are the unfenced instructions."),
        ],
    )
    def test_extract_code_blocks(self, lm_output, expected_instruction):
        """Test extraction of instructions from various code block formats."""
        result = InstructionProposalSignature.output_extractor(lm_output)
        assert result["new_instruction"] == expected_instruction

    @pytest.mark.parametrize(
        "lm_output,expected_instruction",
        [
            ("Preamble\n```\nNew instruction\n```\nDone.", "New instruction"),
            ("<think>Reasoning</think>\n```markdown\nNew instruction\n```", "New instruction"),
            ("```\nUse this nested block:\n```python\npass\n```\n```", "Use this nested block:\n```python\npass\n```"),
            ("Do not emit <think> tags in your output.", "Do not emit <think> tags in your output."),
            (LMOutput("```\nComplete proposal\n```\ntrailing", finish_reason="length"), "Complete proposal"),
        ],
    )
    def test_extractor_accepts_complete_proposals_with_surrounding_text(self, lm_output, expected_instruction):
        result = InstructionProposalSignature.output_extractor(lm_output)
        assert result["new_instruction"] == expected_instruction

    @pytest.mark.parametrize(
        "lm_output",
        [
            "<think>The generation stopped mid-reasoning",
            "<think>first</think>\n<think>The second thought was cut off",
            LMOutput("The provider stripped reasoning tags", finish_reason="length"),
            LMOutput("```text\nThe instruction was cut off", finish_reason="max_tokens"),
        ],
    )
    def test_parser_returns_a_typed_miss_for_incomplete_proposals(self, lm_output):
        result = parse_proposal(InstructionProposalSignature, lm_output)

        assert result.text is None
        assert result.error is not None

    @pytest.mark.parametrize(
        "lm_output",
        [
            LMOutput("  Unfenced proposal  ", finish_reason="stop"),
            LMOutput("```\nFenced proposal\n```", finish_reason="stop"),
            LMOutput("~~~\nTilde proposal\n~~~", finish_reason="stop"),
            LMOutput("```\nUnclosed proposal", finish_reason="stop"),
        ],
    )
    def test_parsed_text_is_a_plain_str(self, lm_output):
        """Candidates hold ``str``, not ``LMOutput``, whatever form the reflection takes."""
        result = parse_proposal(InstructionProposalSignature, lm_output)

        assert type(result.text) is str

    @pytest.mark.parametrize("lm_output", ["", "   ", "```\n```", "```markdown\r\n```", "~~~text\n~~~"])
    def test_empty_proposals_are_a_typed_miss(self, lm_output):
        """An empty reflection must not become the next candidate's text."""
        result = parse_proposal(InstructionProposalSignature, lm_output)

        assert result.text is None
        assert result.error == "reflection output is empty"

    @pytest.mark.parametrize(
        "reasoning",
        [
            "<think>\nThe current prompt is ```Answer.``` Draft:\n```\nAnswer with units.\n```\nLooks good.\n</think>\n\n",
            "\n<think>Try ```a draft```</think>\n<think>Or ```another```</think>\n",
            "<think></think>\n",
        ],
    )
    @pytest.mark.parametrize(
        "answer",
        ["```\nAlways include units.\n```", "~~~\nAlways include units.\n~~~", "Always include units."],
    )
    def test_reasoning_before_the_answer_is_not_part_of_the_proposal(self, reasoning, answer):
        """Fences inside an inline reasoning block must not be read as the start of the instruction."""
        result = parse_proposal(InstructionProposalSignature, reasoning + answer)

        assert result.text == "Always include units."

    def test_reasoning_tags_inside_the_proposal_are_kept(self):
        instruction = "Write your reasoning in <think>...</think> first.\nThen answer."
        result = parse_proposal(InstructionProposalSignature, f"<think>Keep the tags.</think>\n```\n{instruction}\n```")

        assert result.text == instruction

    @pytest.mark.parametrize(
        "lm_output,error",
        [
            (
                LMOutput("<think>Draft: ```a```</think>\n```\nThe instruction was cut", finish_reason="length"),
                "incomplete",
            ),
            ("<think>Draft: ```a```</think>\n", "empty"),
        ],
    )
    def test_fences_in_reasoning_do_not_hide_a_missing_proposal(self, lm_output, error):
        result = parse_proposal(InstructionProposalSignature, lm_output)

        assert result.text is None
        assert result.error is not None and error in result.error

    def test_legacy_extractor_raises_only_at_its_hard_fail_boundary(self):
        with pytest.raises(InstructionProposalError, match="incomplete"):
            InstructionProposalSignature.output_extractor("<think>unfinished")

    def test_reasoning_envelopes_are_extensible_without_changing_the_adapter(self):
        class ReasoningSignature(InstructionProposalSignature):
            reasoning_tags = ("think", "reasoning")

        rejected = parse_proposal(ReasoningSignature, "<reasoning>unfinished")
        assert rejected.text is None
        assert rejected.error is not None and "unterminated reasoning" in rejected.error

        assert InstructionProposalSignature.output_extractor("<reasoning>valid unfenced instruction") == {
            "new_instruction": "<reasoning>valid unfenced instruction"
        }


def test_unfenced_lm_output_is_saved_as_plain_str(tmp_path):
    """An unfenced ``LMOutput`` reflection must not be pickled into the candidate or ``gepa_state.bin``."""
    import gepa
    from gepa.core.adapter import EvaluationBatch

    class Adapter:
        propose_new_texts = None

        def evaluate(self, batch, candidate, capture_traces=False):
            scores = [1.0 if "improved" in candidate["p"] else 0.2 for _ in batch]
            trajectories = [{}] * len(batch) if capture_traces else None
            return EvaluationBatch(outputs=[None] * len(batch), scores=scores, trajectories=trajectories)

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            return {c: [{"Feedback": "f"}] for c in components_to_update}

    result = gepa.optimize(
        seed_candidate={"p": "seed"},
        trainset=[1, 2],
        valset=[1, 2],
        adapter=Adapter(),
        reflection_lm=lambda prompt: LMOutput("improved", finish_reason="stop"),
        max_metric_calls=8,
        run_dir=str(tmp_path),
    )

    assert [c["p"] for c in result.candidates] == ["seed", "improved"]
    assert all(type(c["p"]) is str for c in result.candidates)
    assert b"LMOutput" not in (tmp_path / "gepa_state.bin").read_bytes()
