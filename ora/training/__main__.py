"""Run with torchrun --standalone --nproc-per-node=gpu -m ora.training ..."""

import importlib
import os
from math import gcd
from random import Random

import torch
from transformers import AutoProcessor, TrainerCallback, set_seed
from trl import GRPOConfig, SFTConfig

from .batching import BatchStats
from .config import TrainingConfig, parse_args
from .data import TEMPLATE, Encoder, Prompts, SupervisedCollator, read_rows
from .model import export_policy, load_policy, lora_config, merge
from .objectives import EpisodeWindow, OraGRPOTrainer, PolicyWindow, reward_adapter
from .weighted import OraSFTTrainer, WeightedReward


def training_options(a: TrainingConfig, world: int):
    full = not a.use_lora
    distributed = full and world > 1
    offload = (distributed and world < 4) if a.cpu_offload is None else a.cpu_offload
    if offload and not distributed:
        raise ValueError("CPU offload requires multi-GPU full training")
    common = dict(
        output_dir=str(a.output),
        learning_rate=a.lr,
        per_device_train_batch_size=a.batch_size,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps or -1,
        gradient_accumulation_steps=a.accum,
        bf16=a.bf16 and torch.cuda.is_available(),
        gradient_checkpointing=a.gradient_checkpointing and not distributed,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        logging_steps=a.logging_steps,
        save_steps=a.save_every,
        save_total_limit=a.save_total_limit,
        save_only_model=True,
        remove_unused_columns=False,
        seed=a.seed,
        lr_scheduler_type=a.lr_scheduler_type,
        warmup_steps=a.warmup_ratio,
        weight_decay=a.weight_decay,
        max_grad_norm=a.max_grad_norm,
        ddp_find_unused_parameters=True,
        optim="adamw_torch",
    )
    if distributed:
        common.update(
            fsdp=True,
            fsdp_config=dict(
                version=2,
                transformer_layer_cls_to_wrap=["Qwen3_5DecoderLayer"],
                cpu_offload=offload,
                activation_checkpointing=a.gradient_checkpointing,
                state_dict_type="FULL_STATE_DICT",
            ),
        )
    return common


def vision_usage(rows, mode):
    """FSDP ranks must use the same branches for each training example."""
    for row in rows:
        has_image = False
        for step in row.get("steps", [row]):
            has_image |= bool(step.get("images"))
            if mode == "grpo" and step.get("loss", True):
                yield has_image
        if mode == "sft":
            yield has_image


def restrict_to_backbone(model):
    """Retain only trainable language backbone parameters, including any PEFT adapters."""
    for name, param in model.named_parameters():
        if ".language_model." not in name or ".embed_tokens." in name:
            param.requires_grad_(False)
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("No trainable backbone parameters. Check LoRA target modules.")


def make_trainer(a: TrainingConfig, world: int):
    if world % a.sequence_parallel_size:
        raise ValueError("sequence_parallel_size must divide WORLD_SIZE")
    if a.sequence_parallel_size > 1 and a.batch_size != 1:
        raise ValueError("Sequence parallelism requires batch_size=1")
    trainer = _build_trainer(a, world)
    if a.sequence_parallel_size > 1:
        from .sequence import setup

        setup(trainer, a.sequence_parallel_size)
    trainer.ora_config = a
    encoder = trainer.train_dataset.encoder if a.mode == "grpo" else trainer.data_collator.encoder
    trainer.batch_stats = BatchStats(a, encoder)
    if (isinstance(a.data, tuple) or (a.data / "meta/info.json").is_file()) and a.lerobot_sampling_strategy != "fixed":
        trainer.epoch_rows = lambda epoch: _training_rows(a, epoch, [])
    if a.backbone_only:
        restrict_to_backbone(trainer.model)
    return trainer


def _training_rows(a, epoch, padding):
    if isinstance(a.data, tuple):
        rows = []
        for index, src in enumerate(a.data):
            if not (src.root / "meta/info.json").is_file():
                raise ValueError(f"Expected a native LeRobot dataset at {src.root}")
            local = a.model_copy(
                update=dict(
                    data=src.root,
                    trajectory_root=src.trajectory_root,
                    lerobot_camera_keys=src.camera_keys or a.lerobot_camera_keys,
                    lerobot_stride=src.stride or a.lerobot_stride,
                    lerobot_action_format=src.action_format or a.lerobot_action_format,
                )
            )
            extra = []
            subset = _training_rows(local, epoch, extra)
            padding.append(sum(extra))
            for row in subset:
                row.update(dataset_index=index, _media_root=str(src.root.resolve()))
            rows.extend(subset)
        return rows
    return read_rows(
        a.data,
        a.model,
        a.action_input,
        trajectory_root=a.trajectory_root,
        action_format=a.lerobot_action_format,
        stride=a.lerobot_stride,
        sampling_strategy=a.lerobot_sampling_strategy,
        sampling_seed=a.lerobot_sampling_seed,
        epoch=epoch,
        prompt_padding=padding if a.mode == "grpo" else None,
        replay_policy=a.replay_policy,
        replay_autonomous_text=a.replay_autonomous_text,
        replay_user_reply=a.replay_user_reply,
        camera_keys=a.lerobot_camera_keys,
    )


def _pad_sources(dataset, padding, cfg, epoch):
    if not isinstance(cfg.data, tuple):
        return _pad_prompts(dataset, sum(padding), cfg.lerobot_sampling_seed, epoch)
    pools = [[] for _ in cfg.data]
    for target in dataset.targets:
        pools[dataset.rows[target[0]]["dataset_index"]].append(target)
    for i, (pool, count) in enumerate(zip(pools, padding, strict=True)):
        if not pool:
            raise ValueError(f"No GRPO decisions in {cfg.data[i].root}")
        _pad_prompts(dataset, count, cfg.lerobot_sampling_seed + i, epoch, pool)


def _pad_prompts(dataset, count, seed, epoch, pool=None):
    if count:
        original = dataset.targets.copy() if pool is None else pool
        rng = Random(f"{seed}:{epoch}:padding")
        while count:
            extra = rng.sample(original, min(count, len(original)))
            dataset.targets.extend(extra)
            count -= len(extra)


class SamplingEpoch(TrainerCallback):
    """Refresh the dataset in place before the Trainer constructs its epoch iterator."""

    def __init__(self, config, dataset):
        self.config = config
        self.dataset = dataset
        self.epoch = 0

    def on_epoch_begin(self, args, state, control, **kwargs):
        epoch = int(state.epoch or 0)
        if epoch == self.epoch:
            return
        padding = []
        rows = _training_rows(self.config, epoch, padding)
        if self.config.mode == "grpo":
            updated = Prompts(rows, self.dataset.encoder)
            _pad_sources(updated, padding, self.config, epoch)
            if len(updated) != len(self.dataset):
                raise ValueError("GRPO prompt count changed across epochs")
            self.dataset.rows, self.dataset.targets = updated.rows, updated.targets
        else:
            self.dataset[:] = rows
        self.epoch = epoch


def _build_trainer(a: TrainingConfig, world: int):
    common = training_options(a, world)
    full = not a.use_lora
    padding = []
    rows = _training_rows(a, 0, padding)
    if common.get("fsdp") and len(set(vision_usage(rows, a.mode))) > 1:
        raise ValueError("For FSDP use an all-image or all-text dataset per run")
    processor = AutoProcessor.from_pretrained(a.model)
    if a.image_max_pixels is not None:
        processor.image_processor.size.longest_edge = a.image_max_pixels
    processor.chat_template = TEMPLATE
    processor.tokenizer.chat_template = TEMPLATE
    root = a.data[0].root if isinstance(a.data, tuple) else a.data
    encoder = Encoder(processor, a.model, root if root.is_dir() else root.parent)
    peft = None if full else lora_config(a)
    if a.mode == "grpo":
        dataset = Prompts(rows, encoder)
        if dataset.episodes and a.max_new_tokens < encoder.slots + 1:
            raise ValueError("Allow enough tokens for an action block and its delimiter")
        processor.tokenizer.padding_side = "left"
        reward = WeightedReward(a)
        if a.reward:
            module, name = a.reward.split(":")
            reward = getattr(importlib.import_module(module), name)
        # Smallest number of local samples making a complete global group.
        global_batch = a.batch_size * world
        steps = a.group_size // gcd(a.group_size, global_batch)
        if a.sequence_parallel_size > 1:
            global_batch = world // a.sequence_parallel_size
            steps = a.group_size
        if len(dataset) < global_batch * steps // a.group_size:
            raise ValueError("Provide at least one global generation batch of distinct prompts")
        _pad_sources(dataset, padding, a, 0)
        config = GRPOConfig(
            **common,
            num_generations=a.group_size,
            steps_per_generation=steps,
            max_completion_length=encoder.slots if dataset.action else a.max_new_tokens,
            chat_template_kwargs=dict(
                enable_thinking=dataset.episodes, is_action_generation=dataset.action or dataset.episodes
            ),
            beta=a.beta,
            loss_type="grpo",
            temperature=a.temperature,
            epsilon=a.epsilon,
            num_iterations=a.num_iterations,
            model_init_kwargs=(
                dict(device_map=None, dtype="bfloat16" if common["bf16"] else "float32", attn_implementation="sdpa")
                if full and a.beta
                else None
            ),
            top_k=0,
            top_p=1.0,
            mask_truncated_completions=False,
        )
    else:
        config = SFTConfig(**common, max_length=None, dataset_kwargs={"skip_prepare_dataset": True})
    dtype = torch.float32 if full or not common["bf16"] else torch.bfloat16
    model = load_policy(a.model, dtype)
    kwargs = dict(model=model, args=config, processing_class=processor, peft_config=peft)
    if (isinstance(a.data, tuple) or (a.data / "meta/info.json").is_file()) and a.lerobot_sampling_strategy != "fixed":
        kwargs["callbacks"] = [SamplingEpoch(a, dataset if a.mode == "grpo" else rows)]
    if a.mode == "grpo":
        trainer = OraGRPOTrainer(**kwargs, train_dataset=dataset, reward_funcs=reward_adapter(encoder, dataset, reward))
        if isinstance(reward, WeightedReward):
            trainer.ora_metrics = reward.metrics
        trainer.ora_max_length = a.max_length
        if dataset.episodes:
            trainer.episode_window = EpisodeWindow(encoder)
            model.register_forward_hook(trainer.episode_window, with_kwargs=True)
            if trainer.ref_model is not None:
                trainer.ref_model.register_forward_hook(trainer.episode_window, with_kwargs=True)
            return trainer
        window = PolicyWindow(encoder, dataset.action)
        trainer.model.get_output_embeddings().register_forward_hook(window)
        if trainer.ref_model is not None:
            trainer.ref_model.get_output_embeddings().register_forward_hook(window)
        return trainer
    return OraSFTTrainer(
        **kwargs, train_dataset=rows, data_collator=SupervisedCollator(encoder, a.max_length), ora_config=a
    )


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
    if trainer.is_world_process_zero():
        args.cpu_offload = bool(trainer.is_fsdp_enabled and trainer.args.fsdp_config["cpu_offload"])
        args.bf16 = trainer.args.bf16
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "training_config.json").write_text(args.model_dump_json(indent=2, exclude_unset=True) + "\n")
        print(
            f"mode={args.mode} use_lora={args.use_lora} workers={world} bf16={trainer.args.bf16} "
            f"action_input={args.action_input} backbone_only={args.backbone_only} "
            f"fsdp={trainer.is_fsdp_enabled} cpu_offload={args.cpu_offload}",
            flush=True,
        )
    trainer.train()
    path = args.output / "final"
    if not args.use_lora:
        state = trainer.accelerator.get_state_dict(trainer.model_wrapped)
        if trainer.is_world_process_zero():
            export_policy(trainer.accelerator.unwrap_model(trainer.model_wrapped), args.model, path, state)
    else:
        trainer.save_model(str(path))
    trainer.accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
