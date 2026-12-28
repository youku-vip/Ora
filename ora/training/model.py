"""Load the Ora policy and configure PEFT for TRL."""

import json
import shutil

import torch
from transformers import Qwen3_5ForConditionalGeneration

from ora.inference.checkpoint import policy_precision

DEFAULT_TARGETS = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|"
    r"linear_attn\.(in_proj_qkv|out_proj)|mlp\.(gate|up|down)_proj)"
)


def lora_config(args):
    from peft import LoraConfig

    settings = json.loads(args.lora_config.read_text()) if args.lora_config else {}
    if not isinstance(settings, dict):
        raise ValueError("LoRA configuration must be a JSON object")
    allowed = {
        "r",
        "lora_alpha",
        "lora_dropout",
        "bias",
        "use_rslora",
        "use_dora",
        "target_modules",
        "modules_to_save",
        "exclude_modules",
        "rank_pattern",
        "alpha_pattern",
    }
    if unknown := settings.keys() - allowed:
        raise ValueError(f"Unknown LoRA options: {sorted(unknown)}")
    for key, value in (
        ("r", args.rank),
        ("lora_alpha", args.lora_alpha),
        ("lora_dropout", args.lora_dropout),
        ("bias", args.lora_bias),
        ("use_rslora", args.use_rslora),
        ("use_dora", args.use_dora),
    ):
        if value is not None:
            settings[key] = value
    if args.target_modules is not None:
        settings["target_modules"] = [name.strip() for name in args.target_modules.split(",")]
    rank = settings.setdefault("r", 16)
    if type(rank) is not int or rank < 1:
        raise ValueError("LoRA r must be a positive integer")
    alpha = settings.setdefault("lora_alpha", 2 * rank)
    dropout = settings.setdefault("lora_dropout", 0.0)
    if type(alpha) is not int or alpha < 1 or not 0 <= dropout < 1:
        raise ValueError("Expected positive integer lora_alpha and 0 <= lora_dropout < 1")
    targets = settings.setdefault("target_modules", DEFAULT_TARGETS)
    if not targets or not isinstance(targets, (list, str)) or (isinstance(targets, list) and not all(targets)):
        raise ValueError("Expected target_modules as a nonempty list or regex")
    if args.mode == "grpo" and (settings.get("bias", "none") != "none" or dropout):
        raise ValueError("GRPO requires bias=none for a frozen reference and lora_dropout=0 for on-policy sampling")
    return LoraConfig(**settings)


def load_policy(path, dtype):
    if policy_precision(path) not in (None, "bf16"):
        raise ValueError("Use the unquantized Ora-BF16 policy")
    policy, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, dtype=dtype, attn_implementation="sdpa", output_loading_info=True
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"Incomplete policy checkpoint: {info}")
    return policy


def export_policy(policy, source_dir, path, state):
    for name, tensor in state.items():
        # Ora keeps the recurrent decay and norm parameters in FP32.
        recurrent = name.endswith(("linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.norm.weight"))
        if tensor.is_floating_point() and not recurrent:
            tensor = tensor.bfloat16()
        state[name] = tensor.cpu()
    policy.save_pretrained(path, state_dict=state, max_shard_size="32GB")
    for source in source_dir.iterdir():
        if (
            source.is_file()
            and source.suffix in {".json", ".jinja", ".pt", ".txt"}
            and not source.name.endswith(".index.json")
        ):
            shutil.copyfile(source, path / source.name)


def merge(args):
    from peft import PeftModel

    policy = load_policy(args.model, torch.float32)
    policy = PeftModel.from_pretrained(policy, args.adapter).merge_and_unload()
    export_policy(policy, args.model, args.output, policy.state_dict())
