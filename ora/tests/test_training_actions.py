"""CPU tests for FSQ input selection, normalization, and backbone freezing."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ora.training import actions
from ora.training.data import read_rows

pytest.importorskip("trl")
from ora.training.__main__ import parse_args, restrict_to_backbone

pytestmark = pytest.mark.cpu
EXAMPLES = Path(__file__).resolve().parents[2] / "examples/training"


def test_raw_and_code_equivalence(tmp_path, monkeypatch):
    raw = EXAMPLES / "episodes_raw.jsonl"
    data = json.loads(raw.read_text())
    step = data["steps"][0]
    raw_values = np.array(step.pop("raw_actions"), dtype=np.float32)
    codes = [3, 2121, 3243, 2784, 3711]
    step["actions"] = codes
    path = EXAMPLES / "episodes_codes.jsonl"
    assert json.loads(path.read_text()) == data
    # No model files exist here. Code-only jobs never load the codec.
    expected = read_rows(path, tmp_path, "codes")
    assert read_rows(path) == expected
    stats = dict(q01=[-2.0] * 20, q99=[2.0] * 20, offset=[0.0] * 20, gripper_mask=[0] * 9 + [1] + [0] * 9 + [1])
    calls = []

    class Codec:
        def encode_batch(self, values):
            calls.append(len(values))
            assert values.dtype == np.float32
            # Motion channels scale by two, grippers preserve absolute values.
            np.testing.assert_allclose(values[0, :, :9], raw_values[:, :9] / 2)
            np.testing.assert_allclose(values[0, :, 19], raw_values[:, 19])
            return [codes for _ in values]

    monkeypatch.setattr(actions, "load_action_codec", lambda root: (Codec(), "quantile_regularize", stats))
    assert read_rows(raw, tmp_path, "raw") == expected
    path = tmp_path / "mixed.jsonl"
    path.write_text(raw.read_text() * 129 + json.dumps(data))
    assert read_rows(path, tmp_path) == expected * 130
    assert calls == [1, 128, 1]


def test_action_input_selection(tmp_path):
    with pytest.raises(ValueError, match="expected raw_actions"):
        read_rows(EXAMPLES / "episodes.jsonl", tmp_path, "raw")
    with pytest.raises(ValueError, match="codes mode"):
        read_rows(EXAMPLES / "episodes_raw.jsonl", tmp_path, "codes")
    with pytest.raises(ValueError, match="model directory"):
        read_rows(EXAMPLES / "episodes_raw.jsonl")
    path = tmp_path / "both.jsonl"
    path.write_text(json.dumps({"prompt": "move", "actions": [1] * 5, "raw_actions": [[0] * 20] * 5}))
    with pytest.raises(ValueError, match="conflicts"):
        read_rows(path)


@pytest.mark.parametrize(
    "values",
    [
        [[0] * 20] * 4,
        [[0] * 19] * 5,
        [[0] * 19 + [1.1]] * 5,
        [[0] * 9 + [-0.1] + [0] * 10] * 5,
        [[float("nan")] * 20] * 5,
        [[True] + [0] * 19] * 5,
        [[0] * 20, [1]],
    ],
)
def test_invalid_raw_actions(values, tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps({"task": "lift", "steps": [{"observation": "ready", "raw_actions": values}]}))
    with pytest.raises(ValueError, match="Line 1, step 1"):
        read_rows(path, tmp_path)


@pytest.mark.parametrize("mode", ["sft", "grpo"])
def test_action_flags(mode, tmp_path):
    cfg = tmp_path / "train.json"
    cfg.write_text(
        json.dumps(dict(mode=mode, data="data", model="model", output="out", action_input="raw", backbone_only=True))
    )
    args = parse_args(["--config", str(cfg)])
    assert args.action_input == "raw" and args.backbone_only
    args = parse_args(["--config", str(cfg), "--action-input", "codes", "--no-backbone-only"])
    assert args.action_input == "codes" and not args.backbone_only


def test_backbone_only_preserves_existing_freezes():
    policy = torch.nn.Module()
    policy.model = torch.nn.Module()
    policy.model.visual = torch.nn.Linear(2, 2)
    policy.lm_head = torch.nn.Linear(2, 2)
    backbone = policy.model.language_model = torch.nn.Module()
    backbone.embed_tokens = torch.nn.Embedding(4, 2)
    backbone.layers = torch.nn.Linear(2, 2)
    backbone.layers.requires_grad_(False)
    backbone.layers.lora_A = torch.nn.Linear(2, 1, bias=False)
    restrict_to_backbone(policy)
    assert [name for name, p in policy.named_parameters() if p.requires_grad] == [
        "model.language_model.layers.lora_A.weight"
    ]
    with pytest.raises(ValueError, match="No trainable"):
        restrict_to_backbone(policy.requires_grad_(False))
