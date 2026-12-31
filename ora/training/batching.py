"""Epoch-specific multimodal length planning for torchrun workers."""

from bisect import bisect_left
from collections import defaultdict
from math import ceil, gcd
from random import Random
from time import monotonic
from typing import NamedTuple

import torch
from torch.utils.data import DataLoader

from .episodes import DIRECT_PREFIX, episode_batch


class Size(NamedTuple):
    tokens: int
    images: int = 0
    visual: int = 0


def measure(row, encoder, grpo, limit):
    """Encode once per episode. All GRPO prefixes share the SFT sequence."""
    if "steps" not in row:
        batch, completion = encoder.encode(row, "cpu")
        ids = batch["input_ids"][0]
        return [
            Size(len(ids) + (0 if grpo else completion.numel()), len(row.get("images", [])), visual_count(ids, encoder))
        ]
    batch = episode_batch(row, encoder, 2**63 - 1 if grpo else limit)
    ids = batch["input_ids"][0]
    if not grpo:
        return [Size(len(ids), sum(len(s["images"]) for s in row["steps"]), visual_count(ids, encoder))]
    tok = encoder.tokenizer
    start = tok.convert_tokens_to_ids("<|im_start|>")
    headers = (ids == start).nonzero().flatten().tolist()[1::2]
    header = len(tok.encode("<|im_start|>assistant\n", add_special_tokens=False))
    direct = len(tok.encode(DIRECT_PREFIX, add_special_tokens=False))
    result = []
    images = 0
    visual = (ids == tok.convert_tokens_to_ids("<|image_pad|>")).cumsum(0)
    for left, step in zip(headers, row["steps"], strict=True):
        images += len(step["images"])
        n = left + header + (0 if step["enable_thinking"] else direct)
        result.append(Size(n, images, int(visual[n - 1])))
    return result


def visual_count(ids, encoder):
    return int((ids == encoder.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum())


def sizes_for(rows, encoder, cfg, accelerator, targets=None):
    """Assign the CPU prepass round-robin and share only lengths, never image tensors."""
    grpo = cfg.mode == "grpo"
    lengths = {}
    error = None
    for i in range(accelerator.process_index, len(rows), accelerator.num_processes):
        try:
            lengths[i] = measure(rows[i], encoder, grpo, cfg.max_length)
        except Exception as exc:
            # Let all ranks leave the length collective before reporting a bad row.
            error = f"Cannot measure row {i}: {exc}"
            break
    if accelerator.num_processes > 1:
        parts = [None] * accelerator.num_processes
        torch.distributed.all_gather_object(parts, (error, lengths))
        error = next((message for message, _ in parts if message), None)
        lengths = {i: v for _, part in parts for i, v in part.items()}
    if error:
        raise ValueError(error)
    sizes = [lengths[i][j] for i, j in targets] if targets is not None else [lengths[i][0] for i in range(len(rows))]
    if grpo:
        reserve = encoder.slots if rows[0].get("actions") is not None else cfg.max_new_tokens
        if any(s.tokens + reserve > cfg.max_length for s in sizes):
            raise ValueError("GRPO prompt plus completion exceeds --max-length")
    if not grpo and any(s.tokens > cfg.max_length for s in sizes):
        raise ValueError("SFT sample exceeds max_length")
    return sizes


def interleave(order, sources, weights, multiple, rng):
    """Smooth weighted round robin. Never restart quotas at a batch boundary."""
    pools = [[] for _ in weights]
    for i in order:
        pools[sources[i]].append(i)
    if any(not pool for pool in pools):
        raise ValueError("Every LeRobot source must have supervised examples")
    priority = list(range(len(pools)))
    if len(set(weights)) == 1:
        rng.shuffle(priority)
    total = sum(weights)
    # Keep epoch sizes stable even when the largest source is drawn first.
    minimum = max((len(pool) * total + w - 1) // w for pool, w in zip(pools, weights, strict=True))
    credits = [0] * len(pools)
    used = [0] * len(pools)
    remaining = len(order)
    mixed = []
    while remaining or len(mixed) < minimum or len(mixed) % multiple:
        for i, w in enumerate(weights):
            credits[i] += w
        src = max(priority, key=credits.__getitem__)
        credits[src] -= total
        pool = pools[src]
        if used[src] < len(pool):
            remaining -= 1
        mixed.append(pool[used[src] % len(pool)])
        used[src] += 1
    return mixed


def planned_steps(sizes, cfg, world, epoch, sources=None):
    """Return steps in global rank order. No worker independently filters samples."""
    rng = Random(f"{cfg.seed}:batches:{epoch}")
    buckets = defaultdict(list)
    for i, s in enumerate(sizes):
        key = bisect_left(cfg.length_bucket_boundaries, s.tokens) if cfg.batching_strategy == "length_bucket" else 0
        buckets[key].append(i)
    order = []
    boundaries = set()
    keys = sorted(buckets)
    if sources is not None and cfg.shuffle_buckets:
        rng.shuffle(keys)
    for key in keys:
        bucket = buckets[key]
        if cfg.shuffle_within_bucket:
            rng.shuffle(bucket)
        order.extend(bucket)
        boundaries.add(len(order))
    if sources is not None:
        # Shuffle bucket order before mixing so small steps still rotate sources.
        # A complete generation group counts as one draw, as does an SP replica set.
        width = world
        if cfg.mode == "grpo":
            if cfg.sequence_parallel_size == 1:
                width = world * cfg.batch_size // gcd(world * cfg.batch_size, cfg.group_size)
        elif not cfg.dynamic_batch_size:
            width *= cfg.batch_size
        order = interleave(order, sources, [src.weight for src in cfg.data], width, rng)
        boundaries.clear()
    steps = []
    if cfg.mode == "grpo":
        repeat = cfg.group_size // gcd(world * cfg.batch_size, cfg.group_size)
        if cfg.sequence_parallel_size > 1:
            repeat = cfg.group_size
        local = cfg.batch_size * repeat
        width = world * local // cfg.group_size
        if len(order) < width:
            raise ValueError("Need one complete global generation batch")
        # Complete the final generation from adjacent, similar-length prompts.
        if missing := (-len(order)) % width:
            order.extend(order[-width : -width + missing])
        for start in range(0, len(order), width):
            prompts = order[start : start + width]
            if cfg.distributed_length_balancing:
                prompts = [
                    i for rank in balance(prompts, sizes, world if local % cfg.group_size == 0 else 1) for i in rank
                ]
            candidates = [i for i in prompts for _ in range(cfg.group_size)]
            steps.append([candidates[j : j + local] for j in range(0, len(candidates), local)])
    else:
        repeat = 1
        dynamic = cfg.dynamic_batch_size
        cap = cfg.max_batch_size if dynamic else cfg.batch_size
        if cfg.sequence_parallel_size > 1:
            cap = 1
        start = 0
        while start < len(order):
            end = start
            largest = Size(0)
            while end < len(order) and end - start < world * cap:
                # Finish a dynamic block at a bucket boundary when every
                # worker has data. Merge undersized tails with the next bucket.
                if dynamic and end in boundaries and end - start >= world and len(order) - end >= world:
                    break
                s = sizes[order[end]]
                new = Size(*map(max, zip(largest, s, strict=True)))
                count = (end - start) // world + 1
                if dynamic and (
                    ceil(new.tokens / cfg.sequence_parallel_size) * count > cfg.max_tokens_per_gpu
                    or (cfg.max_images_per_gpu and new.images * count > cfg.max_images_per_gpu)
                    or (cfg.max_visual_tokens_per_gpu and new.visual * count > cfg.max_visual_tokens_per_gpu)
                ):
                    if end == start or (sources is not None and end - start < world):
                        raise ValueError(f"Sample {order[end]} {s} exceeds a per-GPU budget")
                    break
                largest = new
                end += 1
            if sources is not None and dynamic:
                # Consume whole rank rounds. A partial tail repeated per rank
                # would overweight its last source and undo the quota schedule.
                end -= (end - start) % world
            # When possible leave a full global step instead of repeating tail rows.
            if dynamic and 0 < len(order) - end < world and len(order) - start >= 2 * world:
                end = len(order) - world
            block = order[start:end]
            # Keep all ranks active on the last step, including tiny demo datasets.
            if len(block) < world:
                block = (block * ceil(world / len(block)))[:world]
            if cfg.distributed_length_balancing:
                local_batches = balance(block, sizes, world)
            else:
                local_batches = [block[r::world] for r in range(world)]
            steps.append(local_batches)
            start = end
    if cfg.shuffle_buckets and sources is None:
        rng.shuffle(steps)
    return [step for step in steps for _ in range(repeat * cfg.num_iterations if cfg.mode == "grpo" else 1)]


def balance(indices, sizes, world):
    """Greedily assign the longest remaining sequence to the lightest non-full rank."""
    groups = [[] for _ in range(world)]
    loads = [0] * world
    cap = ceil(len(indices) / world)
    for i in sorted(indices, key=lambda x: sizes[x].tokens, reverse=True):
        r = min((r for r in range(world) if len(groups[r]) < cap), key=lambda r: loads[r])
        groups[r].append(i)
        loads[r] += sizes[i].tokens
    return groups


class RankBatches:
    """Local batches are already sharded; Trainer transfers tensors in _prepare_inputs."""

    def __init__(self, trainer):
        self.trainer = trainer
        self.cfg = trainer.ora_config
        self.plans = {}
        self.static_sizes = None
        self.sources = None
        self.epoch = 0
        self.dataset = trainer.train_dataset

    def plan(self, epoch, rows=None):
        if epoch not in self.plans:
            tr = self.trainer
            acc = tr.accelerator
            grpo = self.cfg.mode == "grpo"
            if self.static_sizes is None:
                dataset = self.dataset
                encoder = dataset.encoder if grpo else tr.data_collator.encoder
                if rows is None:
                    rows = dataset.rows if grpo else dataset
                targets = dataset.targets if grpo and dataset.episodes else None
                if isinstance(self.cfg.data, tuple):
                    indices = (i for i, _ in targets) if targets is not None else range(len(rows))
                    self.sources = [rows[i]["dataset_index"] for i in indices]
                sizes = sizes_for(rows, encoder, self.cfg, acc, targets)
                if tr.epoch_rows is None:
                    self.static_sizes = sizes
            else:
                sizes = self.static_sizes
            sp = self.cfg.sequence_parallel_size
            steps = planned_steps(sizes, self.cfg, acc.num_processes // sp, epoch, self.sources)
            self.plans[epoch] = [step[acc.process_index // sp] for step in steps]
        return self.plans[epoch]

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.plans.pop(epoch - 1, None)

    def __len__(self):
        return len(self.plan(self.epoch))

    def __iter__(self):
        return iter(self.plan(self.epoch))


class PlannedLoader(DataLoader):
    def set_epoch(self, epoch):
        self.batch_sampler.set_epoch(epoch)


class PlannedTraining:
    ora_config = None
    epoch_rows = None

    def get_train_dataloader(self):
        cfg = self.ora_config
        if cfg is None or (
            not isinstance(cfg.data, tuple)
            and cfg.batching_strategy == "standard"
            and not cfg.dynamic_batch_size
            and cfg.sequence_parallel_size == 1
        ):
            return super().get_train_dataloader()
        return PlannedLoader(
            self.train_dataset,
            batch_sampler=RankBatches(self),
            collate_fn=self.data_collator,
            pin_memory=self.accelerator.device.type == "cuda",
        )

    def set_initial_training_values(self, args, dataloader):
        values = list(super().set_initial_training_values(args, dataloader))
        if isinstance(dataloader, PlannedLoader) and self.ora_config.dynamic_batch_size:
            if args.max_steps > 0:
                # An epoch contains at least one update. Trainer stops at max_steps.
                values[0] = args.max_steps
            else:
                # Transformers fixes scheduler length before training. Measure each
                # offset now, keeping only integer index plans for future epochs.
                updates = 0
                for epoch in range(values[0]):
                    rows = self.epoch_rows(epoch) if epoch and self.epoch_rows else None
                    n = len(dataloader.batch_sampler.plan(epoch, rows))
                    del rows
                    fraction = min(1.0, args.num_train_epochs - epoch)
                    updates += ceil(fraction * ceil(n / self.ora_config.accum))
                values[-1] = updates
        return tuple(values)

    def _run_epoch(self, **kwargs):
        loader = kwargs["train_dataloader"]
        if isinstance(loader, PlannedLoader):
            loader.set_epoch(kwargs["epoch"])
            kwargs["steps_in_epoch"] = len(loader)
            kwargs["num_update_steps_per_epoch"] = ceil(len(loader) / self.ora_config.accum)
        return super()._run_epoch(**kwargs)


class BatchStats:
    """Interval statistics over actual loss batches, including GRPO completion padding."""

    def __init__(self, cfg, encoder):
        self.cfg = cfg
        self.pad = encoder.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.reset()

    def reset(self):
        self.start = monotonic()
        self.lengths = []
        self.totals = []

    def record(self, inputs):
        if not self.cfg.log_batch_metrics:
            return
        if "prompt_mask" in inputs:
            ids = inputs["prompt_ids"]
            mask = inputs["prompt_mask"]
            target = inputs["completion_mask"]
            lengths = mask.sum(1) + target.sum(1)
            width = mask.numel() + target.numel()
        else:
            ids = inputs["input_ids"]
            mask = inputs["attention_mask"]
            target = inputs["labels"] != -100
            lengths = mask.sum(1)
            width = mask.numel()
        self.lengths.append(lengths.detach())
        images = len(inputs.get("image_grid_thw", []))
        self.totals.append(
            torch.stack(
                [
                    lengths.sum(),
                    lengths.new_tensor(width),
                    target.sum(),
                    (ids == self.pad).sum(),
                    lengths.new_tensor(images),
                ]
            )
        )

    def flush(self, acc):
        result = {}
        if self.totals:
            lengths = torch.cat(self.lengths)
            lengths = acc.gather(acc.pad_across_processes(lengths, dim=0, pad_index=0))
            lengths = lengths[lengths > 0].float()
            totals = acc.gather(torch.stack(self.totals).unsqueeze(0)).float()
            sp = self.cfg.sequence_parallel_size
            valid, total, supervised, visual, images = (totals.sum((0, 1)) / sp).tolist()
            result["sequence_parallel_size"] = sp
            loads = totals[:, :, 0]
            result.update(
                sequence_length_min=lengths.min().item(),
                sequence_length_max=lengths.max().item(),
                sequence_length_mean=lengths.mean().item(),
                sequence_length_p95=torch.quantile(lengths, 0.95).item(),
                batch_size_per_gpu=len(lengths) / loads.numel(),
                total_tokens=total,
                valid_tokens=valid,
                supervised_tokens=supervised,
                padding_tokens=total - valid,
                padding_ratio=1 - valid / total,
                token_utilization=valid / total,
                image_count=images,
                visual_tokens=visual,
                rank_token_imbalance=(loads.max(0).values / loads.mean(0) - 1).mean().item(),
                tokens_per_second=valid / max(monotonic() - self.start, 1e-9),
            )
        if self.cfg.log_gpu_memory and acc.device.type == "cuda":
            memory = torch.tensor(
                [[torch.cuda.memory_allocated(), torch.cuda.memory_reserved(), torch.cuda.max_memory_allocated()]],
                device=acc.device,
            )
            for name, v in zip(
                ("allocated", "reserved", "peak"), acc.gather(memory).max(0).values.tolist(), strict=True
            ):
                result[f"gpu_memory_{name}_gb"] = v / 2**30
        self.reset()
        return result
