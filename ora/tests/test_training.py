"""CPU checks for the Ora post-training objectives and input contract."""

import json
from types import SimpleNamespace

import pytest
import torch

from ora.training.data import Encoder, append_tokens, read_rows
from ora.training.objectives import PolicyWindow, advantages, default_reward, grpo_loss, log_probs

pytestmark = pytest.mark.cpu


def test_prompt_mask_and_shift():
    prompt = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.ones(1, 3),
        "mm_token_type_ids": torch.tensor([[0, 1, 0]]),
    }
    completion = torch.tensor([[2, 0]])
    batch = append_tokens(prompt, completion)
    assert batch["mm_token_type_ids"].tolist() == [[0, 1, 0, 0, 0]]
    assert batch["attention_mask"].sum() == 5
    logits = torch.randn(1, 5, 4, requires_grad=True)

    def forward(logits_to_keep, **kwargs):
        assert kwargs["input_ids"].tolist() == [[1, 2, 3, 2, 0]]
        return SimpleNamespace(logits=logits[:, -logits_to_keep:])

    result = log_probs(forward, prompt, completion)
    expected = logits.log_softmax(-1)[0, [2, 3], [2, 0]]
    torch.testing.assert_close(result[0], expected)
    result.sum().backward()
    assert not logits.grad[:, [0, 1, 4]].any()


def test_group_rewards_and_gradient():
    rewards = torch.tensor([1.0, 0.0])
    adv = advantages(rewards)
    assert adv[0] > 0 and adv[1] < 0
    assert not advantages(torch.ones(3)).any()
    with pytest.raises(ValueError):
        advantages(torch.tensor([float("nan"), 0.0]))
    logits = torch.zeros(1, 2, 4, requires_grad=True)

    def forward(**kwargs):
        return SimpleNamespace(logits=logits * 1.0)

    window = PolicyWindow(SimpleNamespace(offset=1, size=2), True)
    loss = grpo_loss(forward, None, {"input_ids": torch.tensor([[0]])}, torch.tensor([[2]]), window, adv[0], 0)
    loss.backward()
    assert logits.grad[0, 0, 2] < 0 and logits.grad[0, 0, 1] > 0
    assert not logits.grad[0, 0, [0, 3]].any()
    assert default_reward({"actions": [1, 2]}, [1, 3]) == 0.5


def test_data_validation(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"prompt": "move", "actions": [2], "answer": "yes"}))
    with pytest.raises(ValueError, match="either"):
        read_rows(path)
    path.write_text(json.dumps({"prompt": "move", "actions": [2]}))
    assert read_rows(path)[0]["actions"] == [2]


def test_ora_action_encoding(tmp_path):
    class Tokenizer:
        eos_token_id = 1

        def get_vocab(self):
            return {"a": 0, "end": 1, "<|action_0|>": 2, "<|action_1|>": 3}

        def __len__(self):
            return 4

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["is_action_generation"]
            return "prompt"

    class Processor:
        tokenizer = Tokenizer()

        def __call__(self, **kwargs):
            return torch.tensor([0])

    (tmp_path / "config.json").write_text(json.dumps({"ora_action_config": {"path": "side.json"}}))
    (tmp_path / "side.json").write_text(
        json.dumps(
            {
                "token_layout": {"action_token_count": 2, "action_token_offset": 2},
                "action_tokenizer": {"expected_n_tokens": 2},
            }
        )
    )
    encoder = Encoder(Processor(), tmp_path, tmp_path)
    _, labels = encoder.encode({"prompt": "move", "actions": [1, 0]}, "cpu")
    assert labels.tolist() == [[3, 2, 1]]
    with pytest.raises(ValueError, match="local action"):
        encoder.encode({"prompt": "move", "actions": [1, 2]}, "cpu")
