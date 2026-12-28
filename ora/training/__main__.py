"""Run with torchrun --standalone --nproc-per-node=gpu -m ora.training ..."""

import argparse
import importlib
import os
from math import gcd
from pathlib import Path

import torch
from transformers import AutoProcessor, set_seed
from trl import GRPOConfig, SFTConfig, SFTTrainer

from .data import TEMPLATE, Encoder, Prompts, SupervisedCollator, read_rows
from .model import export_policy, load_policy, lora_config, merge
from .objectives import OraGRPOTrainer, PolicyWindow, default_reward, reward_adapter


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["sft", "lora", "grpo", "merge"])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--data", type=Path)
    group = p.add_argument_group("PEFT")
    group.add_argument("--lora-config", type=Path)
    group.add_argument("--rank", "--lora-r", type=int)
    group.add_argument("--lora-alpha", type=int)
    group.add_argument("--lora-dropout", type=float)
    group.add_argument("--lora-bias", choices=["none", "all", "lora_only"])
    group.add_argument("--target-modules", help="Comma-separated module names")
    group.add_argument("--use-rslora", action=argparse.BooleanOptionalAction)
    group.add_argument("--use-dora", action=argparse.BooleanOptionalAction)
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
    a = p.parse_args(argv)
    if (a.mode == "merge") != bool(a.adapter) or (a.mode != "merge" and not a.data):
        p.error("merge requires --adapter, training requires --data and a standalone --model")
    if a.mode in {"sft", "merge"} and any(getattr(a, action.dest) is not None for action in group._group_actions):
        p.error("Use lora or grpo mode for LoRA options")
    if a.lr is None:
        a.lr = {"sft": 1e-5, "lora": 1e-4, "grpo": 5e-6, "merge": 1}[a.mode]
    if (
        min(a.accum, a.epochs, a.max_length, a.save_every, a.max_new_tokens, a.lr) <= 0
        or (a.max_steps is not None and a.max_steps < 1)
        or a.group_size < 2
        or a.beta < 0
    ):
        p.error("Expected positive settings, group size >= 2 and beta >= 0")
    return a


def make_trainer(a, world):
    full = a.mode == "sft"
    distributed = full and world > 1
    rows = read_rows(a.data)
    if distributed and len({bool(row.get("images")) for row in rows}) > 1:
        raise ValueError("For FSDP use an all-image or all-text dataset per run")
    processor = AutoProcessor.from_pretrained(a.model)
    processor.chat_template = TEMPLATE
    processor.tokenizer.chat_template = TEMPLATE
    encoder = Encoder(processor, a.model, a.data.parent)
    peft = None if full else lora_config(a)
    common = dict(
        output_dir=str(a.output),
        learning_rate=a.lr,
        per_device_train_batch_size=1,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps or -1,
        gradient_accumulation_steps=a.accum,
        bf16=torch.cuda.is_available(),
        gradient_checkpointing=not distributed,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        logging_steps=1,
        save_steps=a.save_every,
        save_only_model=True,
        remove_unused_columns=False,
        seed=a.seed,
        lr_scheduler_type="constant",
        ddp_find_unused_parameters=True,
        optim="adamw_torch",
    )
    if distributed:
        common.update(
            fsdp=True,
            fsdp_config=dict(
                version=2,
                transformer_layer_cls_to_wrap=["Qwen3_5DecoderLayer"],
                cpu_offload=a.cpu_offload,
                activation_checkpointing=True,
                state_dict_type="FULL_STATE_DICT",
            ),
        )
    if a.mode == "grpo":
        dataset = Prompts(rows, encoder)
        processor.tokenizer.padding_side = "left"
        reward = default_reward
        if a.reward:
            module, name = a.reward.split(":")
            reward = getattr(importlib.import_module(module), name)
        # Smallest number of local samples making a complete global group.
        steps = a.group_size // gcd(a.group_size, world)
        if len(rows) < world * steps // a.group_size:
            raise ValueError("Provide at least one global generation batch of distinct prompts")
        config = GRPOConfig(
            **common,
            num_generations=a.group_size,
            steps_per_generation=steps,
            max_completion_length=encoder.slots if dataset.action else a.max_new_tokens,
            chat_template_kwargs=dict(enable_thinking=False, is_action_generation=dataset.action),
            beta=a.beta,
            loss_type="grpo",
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            mask_truncated_completions=False,
        )
    else:
        config = SFTConfig(**common, max_length=None, dataset_kwargs={"skip_prepare_dataset": True})
    dtype = torch.float32 if full or not torch.cuda.is_available() else torch.bfloat16
    model = load_policy(a.model, dtype)
    kwargs = dict(model=model, args=config, processing_class=processor, peft_config=peft)
    if a.mode == "grpo":
        trainer = OraGRPOTrainer(**kwargs, train_dataset=dataset, reward_funcs=reward_adapter(encoder, rows, reward))
        trainer.ora_max_length = a.max_length
        trainer.model.get_output_embeddings().register_forward_hook(PolicyWindow(encoder, dataset.action))
        return trainer
    return SFTTrainer(**kwargs, train_dataset=rows, data_collator=SupervisedCollator(encoder, a.max_length))


def main():
    args = parse_args()
    world = int(os.environ.get("WORLD_SIZE", 1))
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {args.output}")
    if args.mode == "merge":
        if world > 1:
            raise ValueError("Merge in a single process")
        merge(args)
        return
    set_seed(args.seed)
    trainer = make_trainer(args, world)
    trainer.train()
    path = args.output / "final"
    if args.mode == "sft":
        state = trainer.accelerator.get_state_dict(trainer.model_wrapped)
        if trainer.is_world_process_zero():
            export_policy(trainer.accelerator.unwrap_model(trainer.model_wrapped), args.model, path, state)
    else:
        trainer.save_model(str(path))
    trainer.accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
