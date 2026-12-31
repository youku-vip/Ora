"""Ora token-weighted supervision and offline physical action rewards."""

from difflib import SequenceMatcher
from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F
from trl import SFTTrainer

from ora.models.base_adapter import FMVLAAdapter
from ora.utils.math_utils import rot6d_to_rotmat

from .actions import load_action_codec
from .batching import PlannedTraining

GROUPS = ("reasoning", "answer", "action", "done")
PHYSICAL = ("position", "rotation", "gripper", "smoothness")
ACCURACIES = (
    "route_accuracy",
    "action_chunk_accuracy",
    "action_token_accuracy",
    "done_accuracy",
    "reasoning_accuracy",
    "answer_accuracy",
)


class Metrics:
    """Reduce sums and counts separately so ranks without a given target add no bias."""

    def __init__(self, names):
        self.names = tuple(names)
        self.values = {}

    def add(self, key, total, count=1):
        a, b = self.values.get(key, (0, 0))
        self.values[key] = (a + total, b + count)

    def flush(self, accelerator):
        data = torch.stack(
            [
                torch.as_tensor(x, device=accelerator.device, dtype=torch.float64)
                for name in self.names
                for x in self.values.get(name, (0, 0))
            ]
        ).view(-1, 2)
        reduced = accelerator.reduce(data, reduction="sum").tolist()
        self.values.clear()
        return {key: total / count for key, (total, count) in zip(self.names, reduced, strict=True) if count}


def effective_weights(groups, weights, mode):
    """Token coefficients and denominator for one microbatch, before global reduction."""
    w = weights[groups]
    if mode == "per_episode":
        mass = w.sum(1, keepdim=True)
        w = w / torch.where(mass > 0, mass, torch.ones_like(mass))
    elif mode == "per_turn":
        # Every assistant span is separated by masked user/header tokens.
        valid = groups.ne(0)
        first = valid & ~F.pad(valid[:, :-1], (1, 0))
        turn = first.flatten().long().cumsum(0)
        counts = w.new_zeros(turn.numel() + 1)
        counts.scatter_add_(0, turn, (w > 0).flatten().to(w.dtype))
        w = w / counts[turn].view_as(w).clamp_min(1)
    return w


class MetricLogging(PlannedTraining):
    batch_stats = None
    ora_metrics = None

    def log(self, logs, start_time=None):
        if self.batch_stats is not None:
            logs = {**logs, **self.batch_stats.flush(self.accelerator)}
        if self.ora_metrics is not None:
            logs = {**logs, **self.ora_metrics.flush(self.accelerator)}
        super().log(logs, start_time)


class OraSFTTrainer(MetricLogging, SFTTrainer):
    def __init__(self, *args, ora_config, **kwargs):
        super().__init__(*args, **kwargs)
        self.normalization = ora_config.loss_normalization
        self.model_accepts_loss_kwargs = True  # normalize once over the full accumulation window
        self.weights = torch.tensor(
            [0.0] + [getattr(ora_config, k + "_loss_weight") for k in GROUPS], device=self.accelerator.device
        )
        self.ora_metrics = Metrics([k + "_loss" for k in GROUPS] + list(ACCURACIES))

    def _get_num_items_in_batch(self, batch_samples, device):
        # DDP/FSDP average gradients, hence use the mean weight sum across ranks.
        total = sum(
            effective_weights(
                b["loss_groups"][:, 1:].to(device), self.weights, getattr(self, "normalization", "weighted_tokens")
            ).sum()
            for b in batch_samples
        )
        return self.accelerator.reduce(total, reduction="sum") / self.accelerator.num_processes

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if getattr(self, "batch_stats", None) is not None:
            self.batch_stats.record(inputs)
        inputs = dict(inputs)
        inputs.pop("_prediction_loss_only", None)
        groups = inputs.pop("loss_groups")[:, 1:]
        labels = inputs.pop("labels")[:, 1:]
        valid = groups.ne(0)
        # Qwen supports projecting just the causal predecessors of supervised tokens.
        positions = valid.any(dim=0).nonzero().flatten()
        outputs = model(**inputs, logits_to_keep=positions, use_cache=False)
        logits = outputs.logits[valid[:, positions]]
        targets = labels[valid]
        kinds = groups[valid]
        ce = F.cross_entropy(logits.float(), targets, reduction="none")
        weights = effective_weights(groups, self.weights, getattr(self, "normalization", "weighted_tokens"))[valid]
        denom = weights.sum() if num_items_in_batch is None else torch.as_tensor(num_items_in_batch, device=ce.device)
        loss = (ce * weights).sum() / torch.where(denom > 0, denom, torch.ones_like(denom))
        with torch.no_grad():
            predicted = logits.argmax(-1)
            hits = predicted.eq(targets)
            for index, key in enumerate(GROUPS, 1):
                mask = kinds.eq(index)
                count = mask.sum()
                self.ora_metrics.add(key + "_loss", (ce * mask).sum(), count)
                name = "action_token" if key == "action" else key
                self.ora_metrics.add(name + "_accuracy", (hits & mask).sum(), count)
            enc = self.data_collator.encoder
            if enc.slots:
                chunks = hits[kinds == 3].view(-1, enc.slots).all(-1)
                self.ora_metrics.add("action_chunk_accuracy", chunks.sum(), chunks.numel())
            first = (valid & ~F.pad(valid[:, :-1], (1, 0)))[valid]
            # Direct answers already have the route prefilled.
            route = first & ((kinds >= 3) | targets.eq(enc.tokenizer.convert_tokens_to_ids("<think>")))
            correct = torch.where(kinds == 3, (predicted >= enc.offset) & (predicted < enc.offset + enc.size), hits)
            self.ora_metrics.add("route_accuracy", (route & correct).sum(), route.sum())
        return (loss, outputs) if return_outputs else loss


def physical_scores(prediction, target, cfg):
    """Both arrays are denormalized, observation-relative 5x20 EEF chunks."""
    p, t = (np.asarray(x, dtype=np.float64).reshape(5, 2, 10) for x in (prediction, target))
    xyz = p[..., :3] - t[..., :3]
    with np.errstate(invalid="ignore", divide="ignore"):
        rp, rt = (rot6d_to_rotmat(x[..., 3:9]) for x in (p, t))
        cosine = ((rp * rt).sum(axis=(-2, -1)) - 1) / 2
        angles = np.arccos(np.clip(cosine, -1.0, 1.0))
    errors = {
        "position": np.linalg.norm(xyz, axis=-1).mean() / cfg.position_scale_m,
        "rotation": angles.mean() / cfg.rotation_scale_rad,
        "gripper": np.abs(p[..., 9] - t[..., 9]).mean() / cfg.gripper_scale,
        "smoothness": np.linalg.norm(np.diff(xyz, n=2, axis=0), axis=-1).mean() / cfg.smoothness_scale_m,
    }
    return {k: float(np.exp(-v)) if np.isfinite(v) else 0.0 for k, v in errors.items()}


class WeightedReward:
    """One scalar per TRL completion. Only compare fields of the expected decision."""

    def __init__(self, config):
        self.cfg = config
        self.codec = None
        self.weights = {
            k: getattr(config, k + "_reward_weight")
            for k in ("route", "action_token", "reasoning", "answer", "done", *PHYSICAL)
        }
        self.physical = any(self.weights[k] for k in PHYSICAL)
        self.metrics = Metrics([k + "_reward" for k in self.weights] + ["combined_reward", *ACCURACIES])
        self.decode = lru_cache(maxsize=1024)(self._decode)

    def _decode(self, codes):
        if self.codec is None:
            self.codec = load_action_codec(self.cfg.model)
        codec, norm, stats = self.codec
        return FMVLAAdapter._denormalize(codec.decode(list(codes)), norm, stats)

    def __call__(self, row, prediction):
        step = row["steps"][-1] if "steps" in row else row
        if isinstance(prediction, list):
            prediction = {"actions": prediction}
        elif isinstance(prediction, str):
            prediction = {"answer": prediction}
        fields = {k for k in ("reasoning", "answer", "actions", "done") if step.get(k)}
        match = bool(fields) and fields == set(prediction)
        scores = {"route": float(match)}
        self.metrics.add("route_accuracy", float(match))
        if "actions" in fields:
            target = step["actions"]
            codes = prediction.get("actions", [])
            correct = sum(a == b for a, b in zip(codes, target)) if match else 0
            scores["action_token"] = correct / len(target)
            self.metrics.add("action_token_accuracy", correct, len(target))
            self.metrics.add("action_chunk_accuracy", float(match and codes == target))
            if self.physical:
                scores.update(
                    physical_scores(self.decode(tuple(codes)), self.decode(tuple(target)), self.cfg)
                    if match
                    else dict.fromkeys(PHYSICAL, 0.0)
                )
        elif "done" in fields:
            scores["done"] = float(match and prediction["done"])
            self.metrics.add("done_accuracy", scores["done"])
        else:
            for k in sorted(fields):
                ref = step[k].strip().casefold()
                pred = prediction.get(k, "").strip().casefold()
                scores[k] = SequenceMatcher(None, ref, pred).ratio() if match else 0.0
                self.metrics.add(k + "_accuracy", float(match and ref == pred))
        for k, v in scores.items():
            self.metrics.add(k + "_reward", v)
        total = sum(self.weights[k] for k in scores)
        value = sum(self.weights[k] * v for k, v in scores.items()) / total if total else 0.0
        self.metrics.add("combined_reward", value)
        return value
