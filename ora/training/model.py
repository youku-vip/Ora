"""Train the HF policy directly and preserve Ora's serving artifacts on export."""

import shutil

import torch
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
from torch.nn.parallel import DistributedDataParallel
from transformers import Qwen3_5ForConditionalGeneration

from ora.inference.checkpoint import policy_precision


def build(args, device, world):
    if policy_precision(args.model) not in (None, "bf16"):
        raise ValueError("Use the unquantized Ora-BF16 policy")
    full = args.mode == "sft"
    distributed = world > 1
    dtype = torch.float32 if full or device.type == "cpu" else torch.bfloat16
    policy, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=dtype, attn_implementation="sdpa", output_loading_info=True
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"Incomplete policy checkpoint: {info}")
    if args.adapter or not full:
        from peft import LoraConfig, PeftModel, get_peft_model

        if args.adapter:
            policy = PeftModel.from_pretrained(policy, args.adapter).merge_and_unload()
        if not full:
            policy = get_peft_model(
                policy,
                LoraConfig(
                    r=args.rank,
                    lora_alpha=2 * args.rank,
                    lora_dropout=0.0,
                    bias="none",
                    target_modules=(
                        r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|"
                        r"linear_attn\.(in_proj_qkv|out_proj)|mlp\.(gate|up|down)_proj)"
                    ),
                ),
            )
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy.train()
    if full and distributed:
        options = dict(mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32))
        if args.cpu_offload:
            options["offload_policy"] = CPUOffloadPolicy()
        for layer in policy.model.language_model.layers:
            fully_shard(layer, **options)
        fully_shard(policy, **options)
        return policy, policy
    policy.to(device)
    wrapper = DistributedDataParallel(policy, broadcast_buffers=False) if distributed else policy
    return wrapper, policy


def save(policy, args, path, rank, world):
    if args.mode == "sft":
        if world > 1:
            state = get_model_state_dict(policy, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        else:
            state = policy.state_dict()
        if rank == 0:
            for name, tensor in state.items():
                # Ora keeps the recurrent decay and norm parameters in FP32.
                recurrent = name.endswith(("linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.norm.weight"))
                if tensor.is_floating_point() and not recurrent:
                    tensor = tensor.bfloat16()
                state[name] = tensor.cpu()
            policy.save_pretrained(path, state_dict=state, max_shard_size="32GB")
            for source in args.model.iterdir():
                if (
                    source.is_file()
                    and source.suffix in {".json", ".jinja", ".pt", ".txt"}
                    and not source.name.endswith(".index.json")
                ):
                    shutil.copyfile(source, path / source.name)
    elif rank == 0:
        policy.save_pretrained(path, save_embedding_layers=False)
