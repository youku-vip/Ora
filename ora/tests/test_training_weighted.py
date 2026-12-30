"""CPU regression checks for decomposed Ora rewards."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ora.training.config import TrainingConfig, parse_args

pytest.importorskip("trl")
from ora.training import weighted

pytestmark = pytest.mark.cpu


def config(**kwargs):
    return TrainingConfig(mode="grpo", model=Path("model"), output=Path("out"), **kwargs)


def pose():
    return np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], (5, 2))


def test_physical_geometry():
    cfg = config()
    goal = pose()
    actual = goal.copy().reshape(5, 2, 10)
    actual[..., 0] = cfg.position_scale_m
    actual[..., 3:9] = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0]
    actual[..., 9] = cfg.gripper_scale
    result = weighted.physical_scores(actual, goal, cfg)
    assert result == pytest.approx(
        dict(
            position=np.exp(-1), rotation=np.exp(-np.pi / 2 / cfg.rotation_scale_rad), gripper=np.exp(-1), smoothness=1
        )
    )
    actual[2, :, 0] += 0.01
    assert weighted.physical_scores(actual, goal, cfg)["smoothness"] < 1
    actual[..., 3:9] = 0
    assert weighted.physical_scores(actual, goal, cfg)["rotation"] == 0


def test_weighted_fsq_reward_and_metrics(monkeypatch):
    calls = []

    def decode(codes):
        calls.append(codes)
        chunk = pose()
        chunk[:, [0, 10]] = codes[0] * 0.025
        return chunk

    def load(root):
        return SimpleNamespace(decode=decode), "zscore", dict(mean=[0] * 20, std=[2] * 20)

    monkeypatch.setattr(weighted, "load_action_codec", load)
    reward = weighted.WeightedReward(
        config(
            position_reward_weight=1,
            rotation_reward_weight=0,
            gripper_reward_weight=0,
            smoothness_reward_weight=0,
            action_token_reward_weight=1,
        )
    )
    step = {"actions": [0] * 5}
    row = {"steps": [step]}
    assert reward(row, step) == pytest.approx(1)
    assert reward(row, {"actions": [1, 0, 0, 0, 0]}) == pytest.approx((0.8 + np.exp(-1)) / 2)
    assert reward(row, {"done": True}) == 0
    assert len(calls) == 2
    result = reward.metrics.flush(SimpleNamespace(device="cpu", reduce=lambda x, reduction: x))
    assert result["action_chunk_accuracy"] == pytest.approx(1 / 3)
    assert result["action_token_accuracy"] == pytest.approx(9 / 15)
    assert result["position_reward"] == pytest.approx((1 + np.exp(-1)) / 3)
    assert "answer_reward" not in result


def test_token_only_and_text_reward():
    reward = weighted.WeightedReward(
        config(**{k + "_reward_weight": 0 for k in weighted.PHYSICAL}, reasoning_reward_weight=3)
    )
    assert reward({"actions": [1] * 5}, [0, 1, 1, 1, 1]) == 0.8
    assert reward.codec is None
    row = {"steps": [{"reasoning": "X", "answer": "yes"}]}
    assert reward(row, {"answer": "yes"}) == 0
    assert reward(row, {"reasoning": "x", "answer": "no"}) == 0.75
    assert reward({"steps": [{"done": True}]}, {"done": True}) == 1


@pytest.mark.parametrize("stage", ["sft", "grpo"])
def test_presets_and_overrides(stage):
    for kind in ("full", "lora"):
        path = Path(__file__).resolve().parents[2] / "configs/training" / f"{stage}_{kind}_a100_80g.json"
        option = "--position-scale-m" if stage == "grpo" else "--action-loss-weight"
        args = parse_args(["--config", str(path), option, "0.123"])
        assert getattr(args, option[2:].replace("-", "_")) == 0.123
        with pytest.raises(SystemExit):
            parse_args(["--config", str(path), option, "-1"])


def test_unequal_rank_counts():
    import torch

    # This rank has no done labels. The other has a different number of action tokens.
    metrics = weighted.Metrics(["action_loss", "done_accuracy"])
    metrics.add("action_loss", 2, 2)
    other = torch.tensor([[12, 3], [1, 1]])
    accelerator = SimpleNamespace(device="cpu", num_processes=2, reduce=lambda x, reduction: x + other)
    assert metrics.flush(accelerator) == {"action_loss": 2.8, "done_accuracy": 1.0}
    accelerator.reduce = lambda x, reduction: x + 2.0
    trainer = SimpleNamespace(accelerator=accelerator, weights=torch.tensor([0.0, 1.0, 1.0, 3.0, 2.0]))
    batches = [{"loss_groups": torch.tensor([[0, 3, 0]])}]
    assert weighted.OraSFTTrainer._get_num_items_in_batch(trainer, batches, "cpu").item() == 2.5
