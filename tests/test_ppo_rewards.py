from types import SimpleNamespace

import pytest
import torch

from verl import DataProto
from verl.trainer.main_ppo import RewardManager


@pytest.fixture
def rollout():
    tokens = {
        1: "<|im_start|>user\nExample: <answer> demo </answer>\n<|im_end|>",
        2: "<search> capital of France </search>",
        3: "<information> The capital is Paris. </information>",
        4: "<answer> Paris </answer>",
        5: "<answer> Rome </answer>",
    }
    tokenizer = SimpleNamespace(decode=lambda ids: "".join(tokens[int(token)] for token in ids))
    data = DataProto.from_dict(
        tensors={
            "prompts": torch.tensor([[0, 1], [0, 1]]),
            "responses": torch.tensor([[2, 3, 4, 0], [2, 3, 5, 0]]),
            "attention_mask": torch.tensor([[0, 1, 1, 1, 1, 0]] * 2),
            "info_mask": torch.tensor([[0, 1, 1, 0, 1, 0]] * 2),
            "turn_mask": torch.tensor([[0, 1, 1, 0]] * 2),
        },
        non_tensors={
            "data_source": ["nq", "nq"],
            "reward_model": [{"ground_truth": {"target": ["Paris"]}}] * 2,
        },
    )
    return tokenizer, data


@pytest.mark.parametrize(("renorm", "wrong_answer_process_reward"), [(False, 0.5), (True, -0.5)])
def test_training_scores_process_and_outcome(rollout, monkeypatch, renorm, wrong_answer_process_reward):
    from verl.utils.reward_score import process_reward

    tokenizer, data = rollout
    scored_turns = []

    async def score_turns(turns):
        scored_turns.extend(turns)
        return [{"score": 1, "max_score": 2}] * len(turns)

    monkeypatch.setattr(process_reward, "compute_process_reward_in_batch", score_turns)
    config = SimpleNamespace(renorm=renorm, renorm_beta=1.0)
    manager = RewardManager(tokenizer, num_examine=0, process_reward_enable=True, process_reward_config=config)

    torch.testing.assert_close(
        manager(data),
        torch.tensor([[0.0, 0.5, 1.0, 0.0], [0.0, wrong_answer_process_reward, 0.0, 0.0]]),
    )
    assert [(turn["index"], turn["turn_pos"]) for turn in scored_turns] == [(0, 1), (1, 1)]
    assert data.process_reward_metrics["process_reward_valid_count"] == 2


def test_outcome_only_scores_decoded_response_without_turn_mask(rollout):
    tokenizer, data = rollout
    del data.batch["turn_mask"]
    manager = RewardManager(tokenizer, num_examine=0)

    torch.testing.assert_close(
        manager(data),
        torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]),
    )
