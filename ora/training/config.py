"""Shared JSON and CLI settings for Ora's TRL trainers."""

import argparse
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveFloat, PositiveInt, ValidationError

TurnSource = Literal["autonomous", "user_chat", "user_instruction", "task_prompt"]


def infer_source(instruction: str) -> TurnSource:
    if not isinstance(instruction, str):
        raise ValueError("instruction must be a string")
    return "user_chat" if instruction.strip() else "autonomous"


class ReplaySettings(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    replay_policy: Literal["auto", "always", "never"] = "auto"
    replay_autonomous_text: bool = True
    replay_user_reply: bool = False

    def should_replay(self, source: TurnSource) -> bool:
        if self.replay_policy != "auto":
            return self.replay_policy == "always"
        return self.replay_autonomous_text if source in ("autonomous", "task_prompt") else self.replay_user_reply


class LeRobotSource(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    root: Path
    weight: PositiveInt = 1
    trajectory_root: Path | None = None
    camera_keys: tuple[str, str, str] | None = None
    stride: PositiveInt | None = None
    action_format: Literal["auto", "absolute-eef", "raw", "codes", "sidecar"] | None = None


class TrainingConfig(ReplaySettings):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)

    mode: Literal["sft", "grpo", "lora", "merge"]
    model: Path
    output: Path
    data: Path | tuple[LeRobotSource, ...] | None = None
    adapter: Path | None = None
    trajectory_root: Path | None = None
    lerobot_camera_keys: tuple[str, str, str] | None = None
    lerobot_action_format: Literal["auto", "absolute-eef", "raw", "codes", "sidecar"] = "auto"
    lerobot_stride: PositiveInt | None = None
    lerobot_sampling_strategy: Literal["fixed", "random", "cycle"] = "cycle"
    lerobot_sampling_seed: int = 42
    action_input: Literal["auto", "raw", "codes"] = "auto"
    backbone_only: bool = False
    use_lora: bool | None = None
    lora_config: Path | None = None
    rank: int | None = None
    lora_alpha: int | None = None
    lora_dropout: float | None = None
    lora_bias: Literal["none", "all", "lora_only"] | None = None
    target_modules: str | None = None
    use_rslora: bool | None = None
    use_dora: bool | None = None

    lr: PositiveFloat | None = None
    epochs: PositiveFloat = 1
    batch_size: PositiveInt = 1
    accum: PositiveInt = 4
    max_length: PositiveInt = 2048
    sequence_parallel_size: PositiveInt = 1
    batching_strategy: Literal["standard", "length_bucket"] = "standard"
    length_bucket_boundaries: tuple[PositiveInt, ...] = (2048, 4096, 8192, 16384, 32768, 65536)
    shuffle_buckets: bool = True
    shuffle_within_bucket: bool = True
    distributed_length_balancing: bool = True
    dynamic_batch_size: bool = False
    max_tokens_per_gpu: PositiveInt = 16384
    max_batch_size: PositiveInt = 8
    max_images_per_gpu: PositiveInt | None = None
    max_visual_tokens_per_gpu: PositiveInt | None = None
    log_batch_metrics: bool = True
    log_gpu_memory: bool = True
    image_max_pixels: int | None = Field(default=None, ge=65536)
    max_steps: PositiveInt | None = None
    lr_scheduler_type: Literal["constant", "constant_with_warmup", "linear", "cosine"] = "constant"
    warmup_ratio: float = Field(default=0, ge=0, lt=1)
    max_grad_norm: PositiveFloat = 1.0
    weight_decay: NonNegativeFloat = 0.0
    save_every: PositiveInt = 100
    save_total_limit: PositiveInt | None = None
    logging_steps: PositiveInt = 1
    seed: int = 42
    cpu_offload: bool | None = None
    bf16: bool = True
    gradient_checkpointing: bool = True

    loss_type: Literal["weighted_ce"] = "weighted_ce"
    loss_normalization: Literal["weighted_tokens", "per_episode", "per_turn"] = "weighted_tokens"
    reasoning_loss_weight: NonNegativeFloat = 1.0
    answer_loss_weight: NonNegativeFloat = 1.0
    action_loss_weight: NonNegativeFloat = 3.0
    done_loss_weight: NonNegativeFloat = 2.0
    reasoning_reward_weight: NonNegativeFloat = 1.0
    answer_reward_weight: NonNegativeFloat = 1.0
    done_reward_weight: NonNegativeFloat = 1.0
    route_reward_weight: NonNegativeFloat = 0.0
    action_token_reward_weight: NonNegativeFloat = 0.25
    position_reward_weight: NonNegativeFloat = 0.3
    rotation_reward_weight: NonNegativeFloat = 0.2
    gripper_reward_weight: NonNegativeFloat = 0.15
    smoothness_reward_weight: NonNegativeFloat = 0.1
    position_scale_m: PositiveFloat = 0.05
    rotation_scale_rad: PositiveFloat = 0.3
    gripper_scale: PositiveFloat = 0.2
    smoothness_scale_m: PositiveFloat = 0.02

    group_size: int = Field(default=4, ge=2)
    max_new_tokens: PositiveInt = 64
    beta: NonNegativeFloat = 0.04
    temperature: PositiveFloat = 1.0
    epsilon: PositiveFloat = 0.2
    num_iterations: PositiveInt = 1
    reward: str | None = None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("mode", nargs="?", default=None, choices=["sft", "grpo", "lora", "merge"])
    parser.add_argument("--config", type=Path, help="Training JSON. Explicit CLI flags take precedence.")
    for name in ("model", "output", "data", "adapter", "lr-scheduler-type"):
        parser.add_argument(f"--{name}")
    for name in (
        "batch-size",
        "accum",
        "max-length",
        "image-max-pixels",
        "max-steps",
        "save-every",
        "save-total-limit",
        "logging-steps",
        "seed",
    ):
        parser.add_argument(f"--{name}", type=int)
    for name in ("lr", "epochs", "warmup-ratio", "max-grad-norm", "weight-decay"):
        parser.add_argument(f"--{name}", type=float)
    parser.add_argument("--sequence-parallel-size", type=int)
    parser.add_argument("--batching-strategy", choices=["standard", "length_bucket"])
    parser.add_argument("--length-bucket-boundaries", type=int, nargs="+")
    parser.add_argument("--loss-normalization", choices=["weighted_tokens", "per_episode", "per_turn"])
    for key in ("max-tokens-per-gpu", "max-batch-size", "max-images-per-gpu", "max-visual-tokens-per-gpu"):
        parser.add_argument("--" + key, type=int)
    for key in (
        "dynamic-batch-size",
        "distributed-length-balancing",
        "shuffle-buckets",
        "shuffle-within-bucket",
        "log-batch-metrics",
        "log-gpu-memory",
    ):
        parser.add_argument("--" + key, action=argparse.BooleanOptionalAction)
    parser.add_argument("--trajectory-root")
    parser.add_argument("--lerobot-camera-keys", nargs=3)
    parser.add_argument("--lerobot-action-format", choices=["auto", "absolute-eef", "raw", "codes", "sidecar"])
    parser.add_argument("--lerobot-stride", type=int)
    parser.add_argument("--lerobot-sampling-strategy", choices=["fixed", "random", "cycle"])
    parser.add_argument("--lerobot-sampling-seed", type=int)
    parser.add_argument("--replay-policy", choices=["auto", "always", "never"])
    parser.add_argument("--replay-autonomous-text", action=argparse.BooleanOptionalAction)
    parser.add_argument("--replay-user-reply", action=argparse.BooleanOptionalAction)
    parser.add_argument("--action-input", choices=["auto", "raw", "codes"])
    for name in ("backbone-only", "cpu-offload", "bf16", "gradient-checkpointing", "use-lora"):
        parser.add_argument(f"--{name}", action=argparse.BooleanOptionalAction)
    parser.add_argument("--no-lora", action="store_false", dest="use_lora")
    peft = parser.add_argument_group("PEFT")
    peft.add_argument("--lora-config")
    peft.add_argument("--rank", "--lora-r", type=int)
    peft.add_argument("--lora-alpha", type=int)
    peft.add_argument("--lora-dropout", type=float)
    peft.add_argument("--lora-bias", choices=["none", "all", "lora_only"])
    peft.add_argument("--target-modules", help="Comma-separated module names")
    peft.add_argument("--use-rslora", action=argparse.BooleanOptionalAction)
    peft.add_argument("--use-dora", action=argparse.BooleanOptionalAction)
    grpo = parser.add_argument_group("GRPO")
    for name in ("group-size", "max-new-tokens", "num-iterations"):
        grpo.add_argument(f"--{name}", type=int)
    for name in ("beta", "temperature", "epsilon"):
        grpo.add_argument(f"--{name}", type=float)
    for field in TrainingConfig.model_fields:
        if field.endswith("_loss_weight"):
            parser.add_argument("--" + field.replace("_", "-"), type=float)
        elif field.endswith("_reward_weight") or "_scale" in field:
            grpo.add_argument("--" + field.replace("_", "-"), type=float)
    grpo.add_argument("--reward", help="Python module:function for GRPO")

    overrides = vars(parser.parse_args(argv))
    path = overrides.pop("config", None)
    mode = overrides.pop("mode")
    values = {}
    if path:
        try:
            values = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            parser.error(f"{path}: {exc}")
        if not isinstance(values, dict):
            parser.error("Expected a JSON object for --config")
        if isinstance(values.get("lora_config"), str):
            values["lora_config"] = str((path.parent / values["lora_config"]).resolve())
    if mode:
        if values.get("mode", mode) != mode:
            parser.error("Mode does not match --config")
        values["mode"] = mode
    values.update(overrides)
    if isinstance(values.get("data"), list):
        values["data"] = [{"root": x} if isinstance(x, str) else x for x in values["data"]]
    try:
        args = TrainingConfig.model_validate_json(json.dumps(values))
    except ValidationError as exc:
        parser.error(str(exc))
    if (
        not args.length_bucket_boundaries
        or tuple(sorted(set(args.length_bucket_boundaries))) != args.length_bucket_boundaries
    ):
        parser.error("length_bucket_boundaries must be strictly increasing")
    if args.mode == "grpo" and args.dynamic_batch_size:
        parser.error("GRPO requires fixed generation groups. Use length_bucket without dynamic_batch_size")
    if args.mode == "grpo" and any(
        k.endswith("_loss_weight") or k in {"loss_type", "loss_normalization"} for k in values
    ):
        parser.error("Weighted CE options require SFT or LoRA mode")
    if args.mode in {"sft", "lora"} and not any(
        (args.reasoning_loss_weight, args.answer_loss_weight, args.action_loss_weight, args.done_loss_weight)
    ):
        parser.error("At least one SFT loss weight must be positive")
    if (
        args.mode == "grpo"
        and not args.reward
        and not any(getattr(args, k) for k in TrainingConfig.model_fields if k.endswith("_reward_weight"))
    ):
        parser.error("At least one GRPO reward weight must be positive")
    if isinstance(args.data, tuple):
        if not args.data or len({src.root.resolve() for src in args.data}) != len(args.data):
            parser.error("Provide a nonempty list of distinct LeRobot roots")
        if args.trajectory_root is not None:
            parser.error("Set trajectory_root on each LeRobot source instead of globally")
    if args.mode == "merge":
        if not args.adapter or args.data or args.use_lora:
            parser.error("merge requires --adapter, --model and --output only")
    elif args.adapter or not args.data:
        parser.error("Training requires --data and a standalone --model")
    if args.mode != "grpo" and any(action.dest in values for action in grpo._group_actions):
        parser.error("GRPO options require grpo mode")
    if args.use_lora is None:
        args.use_lora = args.mode in {"lora", "grpo"}
    if args.mode == "lora" and not args.use_lora:
        parser.error("Use sft for full supervised training")
    if not args.use_lora and any(action.dest in overrides for action in peft._group_actions):
        parser.error("PEFT flags require --use-lora")
    if args.lr is None:
        if args.mode == "grpo":
            args.lr = 5e-6 if args.use_lora else 1e-6
        else:
            args.lr = 1e-4 if args.use_lora else 1e-5
    return args
