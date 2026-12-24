import math

import pytest

from tabgym.post_training.rewards import answer_reward, extract_final_answer, format_reward


def test_final_answer_grammar_accepts_standard_and_conversational_outputs():
    assert extract_final_answer("Reasoning\nAnswer: B") == "B"
    assert extract_final_answer([{"role": "assistant", "content": "Answer: 2.5"}]) == "2.5"
    assert extract_final_answer(" B\n") == "B"
    # A CoT completion as the reasoning SFT target freezes it: leading space,
    # free-text rationale, then the one terminal answer line.
    assert extract_final_answer(" Age 55 matches the yes rows.\nAnswer: B") == "B"
    assert extract_final_answer("Reasoning\nB") is None
    assert extract_final_answer("Answer: A\nAnswer: B") is None


def test_mixed_task_answer_reward():
    rewards = answer_reward(
        [" B", "A", "12", "bad"],
        gold_answer=["B", "B", "10", "10"],
        task_type=["classification", "classification", "regression", "regression"],
        regression_scale=[None, None, 2.0, 2.0],
    )
    assert rewards[0] == 1.0
    assert rewards[1] == 0.0
    assert rewards[2] == pytest.approx(math.exp(-1))
    assert rewards[3] == 0.0


def test_format_reward_is_task_aware():
    rewards = format_reward(
        ["B", "nope", "1.2", "nan"],
        task_type=["classification", "regression", "regression", "regression"],
    )
    assert rewards == [1.0, 0.0, 1.0, 0.0]


def test_reward_rejects_misaligned_metadata():
    with pytest.raises(ValueError, match="equal lengths"):
        answer_reward(["Answer: A"], ["A"], ["classification"], [])
