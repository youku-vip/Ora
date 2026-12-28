"""Run with torchrun --standalone --nproc-per-node=gpu -m ora.training ..."""

import argparse
import importlib
import os
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DistributedSampler
from transformers import AutoProcessor

from .data import Encoder, read_rows
from .model import build, save
from .objectives import advantages, default_reward, grpo_loss, log_probs, rollout


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["sft", "lora", "grpo", "merge"])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu-offload", action="store_true")
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--beta", type=float, default=0.04)
    p.add_argument("--reward", help="Python module:function for GRPO")
    a = p.parse_args()
    if (a.mode == "merge") != bool(a.adapter) or (a.mode != "merge" and not a.data):
        p.error("merge requires --adapter, training requires --data and a standalone --model")
    if a.lr is None:
        a.lr = {"sft": 1e-5, "lora": 1e-4, "grpo": 5e-6, "merge": 1}[a.mode]
    if (
        min(a.rank, a.accum, a.epochs, a.max_length, a.save_every, a.max_new_tokens, a.lr) <= 0
        or (a.max_steps is not None and a.max_steps < 1)
        or a.group_size < 2
        or a.beta < 0
    ):
        p.error("Expected positive settings, group size >= 2 and beta >= 0")
    return a


def train(a, device, rank, world):
    torch.manual_seed(a.seed)
    if a.output.exists() and any(a.output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {a.output}")
    if a.mode == "merge":
        a.mode = "sft"
        _, policy = build(a, torch.device("cpu"), 1)
        save(policy, a, a.output, 0, 1)
        return
    rows = read_rows(a.data)
    if a.mode == "sft" and world > 1 and len({bool(row.get("images")) for row in rows}) > 1:
        raise ValueError("For FSDP use an all-image or all-text dataset per run")
    encoder = Encoder(AutoProcessor.from_pretrained(a.model), a.model, a.data.parent)
    reward = default_reward
    if a.reward:
        module, name = a.reward.split(":")
        reward = getattr(importlib.import_module(module), name)
    model, policy = build(a, device, world)
    torch.manual_seed(a.seed + rank)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=a.lr, foreach=False)
    sampler = DistributedSampler(rows, num_replicas=world, rank=rank, seed=a.seed)
    step = 0
    for epoch in range(a.epochs):
        sampler.set_epoch(epoch)
        indices = list(sampler)
        for start in range(0, len(indices), a.accum):
            chunk = indices[start : start + a.accum]
            stats = torch.zeros(3, device=device)
            optimizer.zero_grad(set_to_none=True)
            for index in chunk:
                row = rows[index]
                prompt, target = encoder.encode(row, device)
                budget = a.max_new_tokens if a.mode == "grpo" and row.get("actions") is None else target.size(1)
                if prompt["input_ids"].size(1) + budget > a.max_length:
                    raise ValueError(f"Example {index} exceeds --max-length including completion")
                if a.mode == "grpo":
                    samples, rewards, window = rollout(policy, encoder, prompt, row, a, reward)
                    adv = advantages(rewards)
                    stats[1] += rewards.mean() / len(chunk)
                    stats[2] += rewards.std(unbiased=False) / len(chunk)
                else:
                    samples = [target]
                for j, completion in enumerate(samples):
                    sync = index == chunk[-1] and j == len(samples) - 1
                    context = model.no_sync() if world > 1 and a.mode != "sft" and not sync else nullcontext()
                    with context:
                        if a.mode == "grpo":
                            loss = grpo_loss(model, policy, prompt, completion, window, adv[j], a.beta)
                        else:
                            loss = -log_probs(model, prompt, completion).mean()
                        loss = loss / (len(chunk) * len(samples))
                        stats[0] += loss.detach()
                        loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if world > 1:
                dist.all_reduce(stats)
                stats /= world
            if rank == 0:
                print(
                    f"step={step} loss={stats[0]:.6g} grad_norm={float(norm):.5g} "
                    f"reward={stats[1]:.5g} reward_std={stats[2]:.5g}",
                    flush=True,
                )
            last = step == a.max_steps or (epoch == a.epochs - 1 and start + a.accum >= len(indices))
            if last or step % a.save_every == 0:
                save(policy, a, a.output / ("final" if last else f"step-{step}"), rank, world)
                if world > 1:
                    dist.barrier()
            if last:
                return


def main():
    args = parse_args()
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cpu")
    if torch.cuda.is_available() and args.mode != "merge":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    if world > 1:
        if args.mode == "merge":
            raise ValueError("Merge in a single process")
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        train(args, device, int(os.environ.get("RANK", 0)), world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
