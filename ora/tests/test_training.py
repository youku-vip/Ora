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


@pytest.mark.parametrize("mode", ["sft", "grpo"])
@pytest.mark.parametrize("lora", [True, False])
def test_a100_presets(mode, lora, monkeypatch):
    from pathlib import Path

    from ora.training.__main__ import training_options

    folder = Path(__file__).resolve().parents[2] / "configs/training"
    name = f"{mode}_{'lora' if lora else 'full'}_a100_80g.json"
    args = parse_args(["--config", str(folder / name)])
    assert args.mode == mode and args.use_lora == lora
    assert args.lora_config == folder / "lora.json"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for cards in [2, 4, 8]:
        options = training_options(args, cards)
        assert options["bf16"]
        assert options["gradient_accumulation_steps"] == args.accum
        assert options["per_device_train_batch_size"] == args.batch_size
        if lora:
            assert "fsdp" not in options and options["gradient_checkpointing"]
            assert lora_config(args).r == 16
        else:
            assert options["fsdp"] and options["fsdp_config"]["version"] == 2
            assert options["fsdp_config"]["cpu_offload"] == (cards == 2)
            assert options["fsdp_config"]["activation_checkpointing"]
    switch = "--no-lora" if lora else "--use-lora"
    override = parse_args([mode, "--config", str(folder / name), switch, "--lr", "0.00003", "--accum", "3"])
    assert override.use_lora != lora and override.lr == 3e-5 and override.accum == 3
    assert training_options(override, 4).get("fsdp", False) == lora


@pytest.mark.parametrize(
    "config",
    [{"accmu": 2}, {"batch_size": 0}, {"use_lora": "false"}, {"lr": -1}, {"group_size": 4}, {"warmup_ratio": 1.0}],
)
def test_reject_invalid_training_config(config, tmp_path):
    path = tmp_path / "train.json"
    path.write_text(json.dumps(dict(mode="sft", model="base", output="out", data="data.jsonl", **config)))
    with pytest.raises(SystemExit):
        parse_args(["--config", str(path)])


def test_legacy_modes():
    opts = ["--model", "m", "--data", "d", "--output", "o"]
    assert not parse_args(["sft", *opts]).use_lora
    assert parse_args(["lora", *opts]).use_lora
    assert parse_args(["grpo", *opts]).use_lora
    assert not parse_args(["grpo", *opts, "--no-use-lora"]).use_lora


def test_supervised_batch_preserves_patch_order():
    def encode(row, device):
        i = row["length"]
        prompt = {
            "input_ids": torch.ones(1, i, dtype=torch.long),
            "attention_mask": torch.ones(1, i),
            "mm_token_type_ids": torch.ones(1, i),
            "pixel_values": torch.full((i, 4), i),
            "image_grid_thw": torch.tensor([[1, 1, i]]),
        }
        return prompt, torch.tensor([[8, 9]])

    encoder = SimpleNamespace(encode=encode, tokenizer=SimpleNamespace(pad_token_id=7))
    batch = SupervisedCollator(encoder, 5)([{"length": 1}, {"length": 3}])
    assert batch["input_ids"].tolist() == [[1, 8, 9, 7, 7], [1, 1, 1, 8, 9]]
    assert batch["labels"].tolist() == [[-100, 8, 9, -100, -100], [-100, -100, -100, 8, 9]]
    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 0, 0]
    assert batch["mm_token_type_ids"][0].tolist() == [1, 0, 0, 0, 0]
    assert batch["pixel_values"][:, 0].tolist() == [1, 3, 3, 3]
    assert batch["image_grid_thw"].tolist() == [[1, 1, 1], [1, 1, 3]]
