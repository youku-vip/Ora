"""CPU checks for global planning, normalization and rank-local token accounting."""

from math import gcd
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ora.training.batching import BatchStats, Size, balance, planned_steps
from ora.training.config import TrainingConfig, parse_args

pytest.importorskip("trl")
from ora.training.weighted import effective_weights

pytestmark = pytest.mark.cpu


def cfg(mode="sft", **kwargs):
    return TrainingConfig(
        mode=mode,
        model=Path("model"),
        output=Path("out"),
        batching_strategy="length_bucket",
        length_bucket_boundaries=(32, 64, 128, 256),
        **kwargs,
    )


@pytest.mark.parametrize("world", [1, 2, 4, 8])
def test_sft_global_budget(world):
    sizes = [Size(t, 2, 12) for t in ([15, 20, 100, 233, 50, 60, 30] * 11)]
    options = cfg(
        dynamic_batch_size=True,
        max_batch_size=6,
        max_tokens_per_gpu=256,
        max_images_per_gpu=8,
        max_visual_tokens_per_gpu=48,
    )
    steps = planned_steps(sizes, options, world, 1)
    assert steps == planned_steps(sizes, options, world, 1)
    assert steps != planned_steps(sizes, options, world, 2)
    seen = set()
    for step in steps:
        assert len(step) == world
        for batch in step:
            assert 0 < len(batch) <= 4
            assert max(sizes[i].tokens for i in batch) * len(batch) <= 256
            seen.update(batch)
    assert seen == set(range(len(sizes)))
    with pytest.raises(ValueError, match="budget"):
        planned_steps([Size(257)], options, world, 0)


def test_bucket_and_balancing():
    sizes = [Size(x) for x in [10, 200] * 8]
    steps = planned_steps(sizes, cfg(dynamic_batch_size=True, max_batch_size=4), 2, 0)
    assert all(len({sizes[i].tokens for batch in step for i in batch}) == 1 for step in steps)
    sizes = [Size(x) for x in (100, 80, 70, 50)]
    ranks = balance(range(4), sizes, 2)
    assert [sum(sizes[i].tokens for i in group) for group in ranks] == [150, 150]


@pytest.mark.parametrize("world,batch,group", [(1, 1, 4), (2, 1, 4), (3, 2, 4), (4, 2, 4), (8, 1, 4), (2, 8, 4)])
def test_grpo_global_groups(world, batch, group):
    options = cfg("grpo", batch_size=batch, group_size=group, num_iterations=2)
    steps = planned_steps([Size(i * 10 + 1) for i in range(17)], options, world, 3)
    repeats = group // gcd(world * batch, group)
    seen = set()
    for start in range(0, len(steps), repeats * 2):
        step = steps[start]
        assert steps[start : start + repeats * 2] == [step] * (repeats * 2)
        assert len(step) == world and all(len(b) == batch * repeats for b in step)
        merged = [i for b in step for i in b]
        for j in range(0, len(merged), group):
            assert merged[j : j + group] == [merged[j]] * group
        seen.update(merged)
    assert seen == set(range(17))


def test_loss_normalizations():
    groups = torch.tensor([[0, 1, 1, 2, 0, 3, 3, 0], [0, 4, 0, 0, 0, 0, 0, 0], [0] * 8])
    weights = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
    tokens = effective_weights(groups, weights, "weighted_tokens")
    torch.testing.assert_close(tokens, weights[groups])
    episodes = effective_weights(groups, weights, "per_episode")
    torch.testing.assert_close(episodes.sum(1), torch.tensor([1.0, 1.0, 0.0]))
    turns = effective_weights(groups, weights, "per_turn")
    torch.testing.assert_close(turns[0], torch.tensor([0, 1 / 3, 1 / 3, 2 / 3, 0, 1.5, 1.5, 0]))
    assert turns[1].sum() == 4
    assert torch.isfinite(effective_weights(groups, weights * 0, "per_episode")).all()


def test_monitor():
    encoder = SimpleNamespace(tokenizer=SimpleNamespace(convert_tokens_to_ids=lambda _: 7))
    stats = BatchStats(cfg(), encoder)
    acc = SimpleNamespace(device=torch.device("cpu"), gather=lambda x: x, pad_across_processes=lambda x, **kw: x)
    stats.record(
        dict(
            input_ids=torch.tensor([[1, 7, 2], [1, 2, 0]]),
            attention_mask=torch.tensor([[1, 1, 1], [1, 1, 0]]),
            labels=torch.tensor([[-100, -100, 2], [-100, 2, -100]]),
        )
    )
    log = stats.flush(acc)
    assert log["padding_tokens"] == 1 and log["token_utilization"] == pytest.approx(5 / 6)
    assert log["visual_tokens"] == 1 and log["supervised_tokens"] == 2
    assert stats.flush(acc) == {}
    stats.record(
        dict(
            prompt_ids=torch.ones((2, 3)),
            prompt_mask=torch.tensor([[0, 1, 1], [1, 1, 1]]),
            completion_mask=torch.tensor([[1, 0], [1, 1]]),
        )
    )
    assert stats.flush(acc)["padding_ratio"] == pytest.approx(0.2)


def test_config():
    base = ["--model", "m", "--output", "o", "--data", "d"]
    args = parse_args(
        [
            "sft",
            *base,
            "--loss-normalization",
            "per_turn",
            "--dynamic-batch-size",
            "--max-tokens-per-gpu",
            "4096",
            "--length-bucket-boundaries",
            "64",
            "256",
            "--no-log-gpu-memory",
        ]
    )
    assert args.loss_normalization == "per_turn" and args.max_tokens_per_gpu == 4096
    assert args.length_bucket_boundaries == (64, 256) and not args.log_gpu_memory
    with pytest.raises(SystemExit):
        parse_args(["grpo", *base, "--dynamic-batch-size"])
    with pytest.raises(SystemExit):
        parse_args(["sft", *base, "--length-bucket-boundaries", "128", "64"])


def test_sp_planning():
    options = cfg(sequence_parallel_size=4, dynamic_batch_size=True, max_tokens_per_gpu=64)
    sizes = [Size(255), Size(256)]
    assert len(planned_steps(sizes, options, 1, 0)) == 2
    with pytest.raises(ValueError, match="budget"):
        planned_steps([Size(257)], options, 1, 0)
    options = cfg("grpo", sequence_parallel_size=4, group_size=4)
    steps = planned_steps(sizes, options, 2, 0)
    assert len(steps) == 4
    for step in steps:
        assert sorted(step) == [[0] * 4, [1] * 4]
    for mode in ["sft", "grpo"]:
        for kind in ["lora", "full"]:
            path = f"configs/training/{mode}_{kind}_a100_80g_sp4.json"
            parsed = parse_args(["--config", path])
            assert parsed.sequence_parallel_size == 4 and parsed.max_length == 32768


@pytest.mark.parametrize("world", [1, 2, 4, 8])
def test_multisource_dynamic(world):
    from ora.training.config import LeRobotSource

    opts = cfg(dynamic_batch_size=True, max_tokens_per_gpu=128, max_batch_size=4)
    opts.data = tuple(LeRobotSource(root=Path(str(i))) for i in range(3))
    sources = [0] * 13 + [1] * 4 + [2]
    sizes = [Size(n) for n in [16, 32, 95] * 6]
    steps = planned_steps(sizes, opts, world, 2, sources)
    assert steps == planned_steps(sizes, opts, world, 2, sources)
    seen = set()
    counts = [0] * 3
    for step in steps:
        local = [0] * 3
        for batch in step:
            assert len(batch) * max(sizes[i].tokens for i in batch) <= 128
            for i in batch:
                seen.add(i)
                local[sources[i]] += 1
                counts[sources[i]] += 1
        assert max(local) - min(local) <= 1
        assert max(counts) - min(counts) <= 1
    assert seen == set(range(len(sizes)))


@pytest.mark.parametrize("sp,world", [(1, 8), (4, 2), (4, 1)])
def test_multisource_grpo(sp, world):
    from ora.training.config import LeRobotSource

    opts = cfg("grpo", sequence_parallel_size=sp, group_size=4)
    opts.data = tuple(LeRobotSource(root=Path(str(i))) for i in range(2))
    sources = [0] * 7 + [1] * 2
    steps = planned_steps([Size(80)] * 9, opts, world, 0, sources)
    draws = []
    for step in steps[:: 4 if sp > 1 else 1]:
        ids = [i for batch in step for i in batch]
        for j in range(0, len(ids), 4):
            assert ids[j : j + 4] == [ids[j]] * 4
            draws.append(sources[ids[j]])
    assert len(draws) == 14
    assert all(set(draws[i : i + 2]) == {0, 1} for i in range(0, len(draws), 2))


def test_multisource_ratio():
    from ora.training.config import LeRobotSource

    opts = cfg(batch_size=3)
    opts.data = (LeRobotSource(root=Path("a"), weight=2), LeRobotSource(root=Path("b")))
    sources = [0] * 8 + [1] * 2
    steps = planned_steps([Size(80)] * 10, opts, 1, 0, sources)
    assert len(steps) == 4
    for step in steps:
        assert sorted(sources[i] for i in step[0]) == [0, 0, 1]
