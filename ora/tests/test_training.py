"""CPU checks for the Ora post-training objectives and input contract."""

import json
from types import SimpleNamespace

import pytest
import torch

from ora.training.data import Encoder, SupervisedCollator, read_rows
from ora.training.model import lora_config

pytest.importorskip("trl")
from ora.training.__main__ import parse_args
from ora.training.objectives import PolicyWindow, default_reward, reward_adapter

pytestmark = pytest.mark.cpu


def test_prompt_mask_and_shift():
    prompt = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.ones(1, 3),
        "mm_token_type_ids": torch.tensor([[0, 1, 0]]),
    }
    completion = torch.tensor([[2, 0]])
    encoder = SimpleNamespace(encode=lambda row, device: (prompt, completion))
    batch = SupervisedCollator(encoder, 5)([{}])
    assert batch["mm_token_type_ids"].tolist() == [[0, 1, 0, 0, 0]]
    assert batch["attention_mask"].sum() == 5
    assert batch["labels"].tolist() == [[-100, -100, -100, 2, 0]]
    with pytest.raises(ValueError, match="max-length"):
        SupervisedCollator(encoder, 4)([{}])


def test_action_window_and_reward():
    encoder = SimpleNamespace(offset=1, size=2, validate_actions=lambda ids: None)
    window = PolicyWindow(encoder, True)
    scores = window(None, None, torch.zeros(1, 4))
    assert scores.softmax(-1).tolist() == [[0.0, 0.5, 0.5, 0.0]]
    rows = [{"actions": [1, 0]}]
    assert reward_adapter(encoder, rows, default_reward)([[2, 2]], [0]) == [0.5]
    with pytest.raises(ValueError, match="Non-finite"):
        reward_adapter(encoder, rows, lambda row, pred: float("nan"))([[1, 2]], [0])


def test_lora_overrides(tmp_path):
    path = tmp_path / "lora.json"
    path.write_text(json.dumps({"r": 32, "lora_alpha": 64, "lora_dropout": 0.05, "use_rslora": True}))
    opts = ["--model", "m", "--data", "d", "--output", "o", "--lora-config", str(path)]
    config = lora_config(
        parse_args(["lora", *opts, "--rank", "8", "--target-modules", "q_proj,v_proj", "--no-use-rslora"])
    )
    assert config.r == 8 and config.lora_alpha == 64 and config.lora_dropout == 0.05
    assert config.target_modules == {"q_proj", "v_proj"} and not config.use_rslora
    with pytest.raises(ValueError, match="GRPO"):
        lora_config(parse_args(["grpo", *opts]))
    assert lora_config(parse_args(["grpo", *opts, "--lora-dropout", "0"])).use_rslora


@pytest.mark.parametrize(
    "flag,value", [("--lora-r", "0"), ("--lora-alpha", "0"), ("--lora-dropout", "1"), ("--target-modules", "q_proj,")]
)
def test_invalid_lora_options(flag, value):
    with pytest.raises(ValueError):
        lora_config(parse_args(["lora", "--model", "m", "--data", "d", "--output", "o", flag, value]))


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
