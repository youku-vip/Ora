# Ora: Real-Time, Long-Context Robot Intelligence

[![Play with Ora on Hugging Face](docs/media/play-with-ora.svg)](https://huggingface.co/spaces/Amazon-FAR/Ora)

[Project website](https://ora-omni.github.io) · [Checkpoints](https://huggingface.co/collections/Amazon-FAR/ora-6b20afcb4bc1fc17457e350c) · **Technical Report: coming soon**

Ora is a 9B-parameter Realtime Omni Action Model (ROMA) that interleaves grounded visual-textual reasoning and robot actions in a single long-context token stream. Built directly on a vision-language model, Ora preserves frontier-style contextual reasoning while absorbing real-world dexterity from large-scale robot action data and on-policy RL. Using a 1M-token context window—up to 5 to 10 minutes of continuous interaction—Ora decides on its own when to think and when to act, and can execute 30 Hz bimanual control within a 167 ms step budget while hiding nearly all reasoning latency behind execution.

![Two robot arms face three numbered wooden cubes on a table outside the university library.](docs/media/figure-1-top-left-three-cubes.jpg)

[Train Ora with SFT and GRPO](#training) · [中文训练指南](docs/training.md)

## Checkpoints

The policy produces the actions sent to the robot. For speculative decoding, a DFlash2 drafter proposes blocks of tokens that the policy verifies.

| Checkpoint | Available formats |
| --- | --- |
| Ora policy | [NVFP4](https://huggingface.co/Amazon-FAR/Ora-NVFP4) · [FP8](https://huggingface.co/Amazon-FAR/Ora-FP8) · [BF16](https://huggingface.co/Amazon-FAR/Ora-BF16) |
| DFlash2 drafter | [NVFP4](https://huggingface.co/Amazon-FAR/Ora-DFlash2-NVFP4) · [FP8](https://huggingface.co/Amazon-FAR/Ora-DFlash2-FP8) · [BF16](https://huggingface.co/Amazon-FAR/Ora-DFlash2-BF16) |

NVFP4 checkpoints pack the MLP weights into four bits and store selected other projections in FP8. FP8 checkpoints store selected projections with one scale per output row. BF16 checkpoints contain the reference weights before quantization.

The policy repos include the camera processor and the tokenizers for language and robot actions. Each model card describes how that checkpoint was generated. All six checkpoints are licensed under Apache 2.0.

## Usage

### Download checkpoints

From the root of the Ora checkout, download the FP8 policy at the revision pinned by this release.

```bash
scripts/playground_setup.sh --models-only --precision fp8 --skip-drafter
```

The installer puts the policy in `.cache/models/policy-fp8`. For speculative decoding, omit `--skip-drafter` to also download the matching drafter to `.cache/models/dflash2-fp8`. The installer also accepts `--precision bf16` and `--precision mixed` (NVFP4).

Pass `--precision fp8` to `scripts/playground.sh` to use the downloaded FP8 checkpoints. Add `--drafter none` to run with the policy alone.

### Inference backends

We support two inference backends, **SGLang** and **TensorRT-LLM (TRT)**. We use SGLang for throughput when several stations share a GPU, and TRT for low latency when a robot is waiting for its next action. Select the backend in `scripts/playground.sh` with `--engine sglang` or `--engine trt`.

A third engine, [FlashRT](serving/flashrt/README.md), serves the policy as a native program on RTX 5090 and RTX PRO 6000 Blackwell, H100 / H200, A100 / A800 and Jetson AGX Thor: `scripts/playground.sh --engine flashrt`, or a standalone server (`serving/flashrt/run.sh`).

### Run LMMS evaluations

To see how Ora answers an image question, try one example from ERQA. This command runs Ora on one GPU and scores its answer.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/eval/run_ora_lmms_eval.sh --setup --backend sglang --precision fp8 --tasks erqa --limit 1
```

You’ll find the score in `result.json` in the directory the launcher prints. To run all nine image benchmarks or compare Ora with MolmoAct2, follow the [LMMS evaluation guide](docs/workflows/evaluations.md#lmms-image-benchmarks).

### Run headless evaluations

You can test Ora in simulation from the terminal. Start with one trial where the robot puts plastic bottles in a bin, then run all 29 ABC tasks across 20 seeds each. The runner writes the trial outcomes and summarizes successes and errors in `report.json`. [Run a headless ABC evaluation](docs/workflows/evaluations.md#headless-abc-simulation)

### Use the simulation playground

You can also drive the simulated robot from your browser. On a Linux GPU host, this command installs the simulator, its assets and the model on first use, then starts one model server, one simulated YAM station and the web UI.

```bash
scripts/playground.sh --setup --gpus 0 --stations 1
```

The UI listens on `127.0.0.1:8770` only. Forward it from your computer with `ssh -N -L 18770:127.0.0.1:8770 <your-node>` and open http://127.0.0.1:18770. Open the Scene panel to choose a task and a variation, keep the task's instruction or type your own, and press play. You'll see Ora's reasoning in the chat while the arms move in the 3D view and the three camera feeds. Stop everything with `scripts/playground.sh --stop`.

The [playground quickstart](docs/playground-quickstart.md) lists hardware requirements and walks through cloning Ora, starting a station and using the UI. For several GPUs, multiple stations or public hosting, follow the [simulation playground guide](docs/launch-sim-playground.md).

### Use the real-robot playground

The same UI runs a real bimanual YAM station. On the GPU host, start the model with the real cameras' shapes.

```bash
scripts/playground.sh --setup --preset real --gpus 0 --stations 0 --no-prewarm
```

On the YAM box, the computer wired to the arms and cameras, run setup once. Leave the model tunnel open in this terminal.

```bash
scripts/playground_setup.sh --real
ssh -N -L 18371:127.0.0.1:18371 <gpu-node>
```

In a second terminal on the YAM box, start the station and UI from the Ora checkout.

```bash
scripts/playground.sh --preset real --station-adapter yam_real --model ws://127.0.0.1:18371
```

Setup asks which CAN adapter drives each arm and which RealSense camera is the top, left-wrist and right-wrist view. Before you press play, check the three camera feeds and the measured joints in the 3D view, and press Home so the arms start from the pose the model was trained from. Hold the arms and keep the grippers clear whenever you start or stop the station, because the arms can move.

The [real-robot playground guide](docs/launch-real-playground.md) walks through the setup, the checks before a rollout, and how to stop safely.

## Training

Use **SFT** to learn from complete demonstrations, then **GRPO** to compare alternative decisions at recorded steps. GRPO can also start directly from the original BF16 policy. The walkthrough below runs both stages with LoRA on one multi-GPU host. See the [中文训练指南](docs/training.md) for memory settings and more examples.

| TRL trainer | Full training with FSDP2 | LoRA with DDP |
| --- | --- | --- |
| SFTTrainer | [SFT full](configs/training/sft_full_a100_80g.json) | [SFT LoRA](configs/training/sft_lora_a100_80g.json) |
| GRPOTrainer | [GRPO full](configs/training/grpo_full_a100_80g.json) | [GRPO LoRA](configs/training/grpo_lora_a100_80g.json) |

### 1. Prepare the environment and base policy

Run from the repository root on Linux with Python 3.12, `uv` and CUDA. Use the **Ora-BF16 policy** for training. The quantized inference checkpoints and DFlash2 drafters are unsupported. Keep the processor, tokenizer, action codec and normalization files together.

```bash
uv sync --locked
source .venv/bin/activate
uv pip install -r configs/training/requirements.txt
export MODEL="$PWD/.cache/models/policy-bf16"
hf download Amazon-FAR/Ora-BF16 --local-dir "$MODEL"
python -c 'import torch; print("Visible GPUs:", torch.cuda.device_count())'
```

The launcher uses all visible GPUs by default. Set `CUDA_VISIBLE_DEVICES=0,1,2,3` to use the first four. The presets target 80 GB A100s with BF16 and gradient checkpointing. For full training, start with 4–8 GPUs. On 2–3 GPUs, automatic CPU offload increases host memory use. Budget roughly 36 GB of host RAM per process just to load the full FP32 policy, plus room for export and offload.

#### Distributed batches on A100 80 GB

All four standard [training presets](configs/training) enable `batching_strategy: "length_bucket"` and `distributed_length_balancing`. Multi-GPU LoRA uses DDP and full training uses FSDP2. To use two four-GPU hosts, run this on both with the same data, shared output directory and reachable address of node 0. Set `NODE_RANK=1` on the second host.

```bash
NNODES=2 NODE_RANK=0 MASTER_ADDR=10.0.0.10 MASTER_PORT=29500 NPROC_PER_NODE=4 \
  bash scripts/train_ora.sh --config configs/training/sft_lora_a100_80g.json
```

| Preset | Per-GPU microbatch | Sequence limit |
| --- | --- | --- |
| SFT full | Up to 4 episodes and 8,192 padded tokens | 8,192 |
| SFT LoRA | Up to 8 episodes and 16,384 padded tokens | 8,192 |
| GRPO full / LoRA | 1 candidate per training microstep, 4 per global group | 8,192 including generation budget |

These are starting budgets. With the default `sequence_parallel_size=1`, a sequence must fit on one rank. Oversized samples raise an error. To tune the presets, start with a short run and inspect the logs.

- The processor measures tokens including images and replay. Workers share lengths and build the same plan for each sampling epoch. `length_bucket_boundaries` sets increasing upper bounds. `shuffle_within_bucket` permutes samples and `shuffle_buckets` shuffles planned steps. Small tails can cross bucket boundaries. If there are too few samples to keep all ranks active, SFT repeats tail samples.
- SFT uses `dynamic_batch_size`, `max_tokens_per_gpu` and `max_batch_size`. Optional `max_images_per_gpu` and `max_visual_tokens_per_gpu` cap vision cost. Planning conservatively multiplies each maximum by the largest rank batch size. Epoch-based dynamic training measures future offsets up front for the LR schedule. A positive `max_steps` allows lazy planning. Use `dynamic_batch_size: false` for fixed `batch_size` and also set `batching_strategy: "standard"` to restore the framework sampler.
- GRPO keeps candidates for a prompt contiguous in global rank order. Groups may span GPUs. The last generation batch repeats whole prompt groups if needed. Dynamic SFT budgets do not apply.
- Every `logging_steps`, `log_batch_metrics` reports sequence lengths, tokens, images, throughput, `padding_ratio`, `token_utilization` (valid / padded capacity) and `rank_token_imbalance` (mean of per-step maximum / mean valid tokens across ranks minus one). `log_gpu_memory` reports the largest allocated, reserved and peak allocated GPU memory across ranks in GiB. See the [Chinese tuning guide](docs/training.md).

#### Sequence parallelism for long trajectories

For a trajectory that exceeds one GPU's decoder activation budget, use a sequence-parallel (SP) preset. The following are **starting configurations**, pending A100 memory and NCCL validation.

| Four GPUs per sequence | Full fine-tuning | LoRA |
| --- | --- | --- |
| SFT | [FSDP2](configs/training/sft_full_a100_80g_sp4.json) | [DDP](configs/training/sft_lora_a100_80g_sp4.json) |
| GRPO | [FSDP2](configs/training/grpo_full_a100_80g_sp4.json) | [DDP](configs/training/grpo_lora_a100_80g_sp4.json) |

```bash
NPROC_PER_NODE=4 bash scripts/train_ora.sh --config configs/training/sft_lora_a100_80g_sp4.json --max-steps 2
NPROC_PER_NODE=4 bash scripts/train_ora.sh --config configs/training/grpo_lora_a100_80g_sp4.json --max-steps 2
```

- Set `sequence_parallel_size` in JSON or pass `--sequence-parallel-size`. It must divide world size, query heads and linear key heads. On eight GPUs, SP4 runs two independent sequences at once. Choose contiguous GPUs connected by fast links.
- Use `batch_size=1`. SP processes one sequence per group per forward. SFT checks the per-GPU token budget against the rounded-up shard length. `max_length` still limits the whole sequence (32,768 in SP4). Image limits apply before splitting. Ora's frame offsets and action horizon are unchanged.
- The Qwen3.5 decoder shards positions and hidden states, exchanges sequence blocks for heads via all-to-all, then restores local blocks. Full attention, causal convolution and DeltaNet recurrence retain the entire history. Vision encoding, input embeddings, final gathered states and selected logits still cost memory on each GPU.
- GRPO assigns one complete prompt group to each SP group. A group generates candidates serially with synchronized sampling, recomputing the prefix without KV caching. This trades speed for reduced decoder memory. Policy and reference scoring use the same sharding. Peers share the candidate order. Ora token counts remove SP duplicates, while TRL's own counters can include replicas.

### 2. Prepare SFT and GRPO data

Both stages accept a JSONL file, a dataset directory or a single episode directory in `data` / `--data`.

#### Native LeRobot v3.0 with per-episode annotations

Point `--data` at the directory containing `meta/info.json`. SFT and GRPO read local Parquet shards, shared MP4 streams or embedded camera images directly. The training requirements include PyArrow and PyAV. No JPEG export, `frames.jsonl` or separate LeRobot installation is needed.

The [runnable synthetic dataset](examples/training/lerobot_v3) contains two episodes in shared files. Each episode adds one Ora annotation file, `episode_{episode_index:06d}/trajectory.jsonl`. To keep the dataset read-only, set `--trajectory-root /path/to/labels` and put the same episode folders there. Use increasing **episode-local** `frame_index` values. The task comes from `meta/tasks.parquet`.

Keep all actions in the LeRobot `action` column. Omit both `raw_actions` and `actions` from the annotations. With `--action-input raw`, the loader builds the unnormalized chunks in memory and encodes them with the checkpoint's frozen FSQ codec.

##### Balanced batches from multiple LeRobot v3 roots

Use the [SFT](configs/training/sft_lora_a100_80g_multi.json) or [GRPO](configs/training/grpo_lora_a100_80g_multi.json) example to train on both bundled datasets. From the repository root, replace `model` with your checkpoint path. In any preset, replace the single `data` path with an array. Equal weights are the default. For example, `"data": ["/data/cups", "/data/blocks"]` mixes the two roots equally.

```json
{
  "data": [
    {"root": "/data/cups", "weight": 2, "stride": 5},
    {"root": "/data/blocks", "weight": 1, "trajectory_root": "/labels/blocks"}
  ]
}
```

Each root owns its episode IDs, media and labels. Override `camera_keys`, `action_format`, `stride` and `trajectory_root` per source as needed. Use distinct roots and positive integer sampling weights. Passing `--data` replaces the array with a single path.

Balance applies to the **global SFT microbatch** (episodes) or **GRPO generation batch** (prompts before candidate expansion). SP peers count once. With equal weights, source counts in each batch differ by at most one. Uneven slots rotate across batches. Weighted round robin carries quotas across steps. Smaller sources repeat until every source is covered and the final rank round is full. A highly imbalanced mix can substantially increase epoch length. The planner uses length buckets within sources and prioritizes source balance when lengths differ. This controls sampling frequency, not loss weights or token counts.

##### Native control frequency

SFT, GRPO and the optional exporter use the positive recording rate in `meta/info.json`. For `absolute-eef`, each row must correspond to one control tick. At every rate, observation `t` predicts the five original actions at `t+5` through `t+9`, without interpolation or resampling. At 10 Hz, frame 40 predicts frames 45–49 (0.5–0.9 s ahead). At 30 Hz the same offsets span 0.167–0.300 s. Keep video timestamps and action rows synchronized. Do not relabel a 30 Hz recording as 10 Hz.

`lerobot_stride` selects observation frames only. Replay keeps the same anchor. No frequency token is added, so match the deployment control rate to the demonstrations and validate action accuracy when changing rates. This training option does not change the inference scheduler.

##### Temporal sampling across epochs

Merge these fields into an SFT or GRPO preset for native LeRobot input. The four A100 presets default to `cycle` and one epoch. Set `epochs` to at least the stride for a full cycle and ensure `max_steps` does not cut it short.

```json
{
  "lerobot_stride": 5,
  "lerobot_sampling_strategy": "cycle",
  "lerobot_sampling_seed": 42,
  "epochs": 5
}
```

| Strategy | Regular observation frames in each episode |
| --- | --- |
| `fixed` | Always 0, 5, 10, … for stride 5. Use for exact annotation timing. |
| `random` | Draw an offset in [0, stride) per episode and epoch. Repeats are possible. |
| `cycle` (default) | Visit each offset once per stride-length cycle. Start at 0 in the first epoch, then shuffle the remaining offsets. Shuffle each subsequent cycle independently. |

Override JSON with `--lerobot-sampling-strategy random --lerobot-sampling-seed 7`. Offsets change at epoch boundaries, independent of rank and minibatch order. Stride 1, sidecar-only data and non-native inputs retain their timing.

For `cycle` and `random`, each semantic event moves from frame `t` to `t+d` with the episode offset `d`. This includes standalone narration, reasoning, user questions and replies, and `done`. Each event appears once, even off the regular grid. The instruction, reasoning, answer, source, replay and loss settings travel together. A replay reuses the shifted images and state, with targets at `t+d+5` through `t+d+9`. Shifting a user question does not automatically request a replay.

For the cup example at stride 5 and offset 1, narration moves from 90 to 91 (action targets 96–100). The question and answer move from 180 to 181 without a replay. Completion at 300 would land outside the recording, so it uses the last in-bounds grid frame, 296. **Check that completion is already visible there.** For exact completion timing use `fixed`, or record at least `stride-1` extra frames of the finished state after the annotated completion.

Adjacent events can move together. An event stays at its original frame if the shift would change tasks, break event order, go out of bounds (except the terminal fallback), or leave an action without a complete window. Explicit action blocks stay anchored. Completion never moves onto or before a preceding annotation. No decisions follow the aligned completion.

Each epoch reloads the selected native rows. Allow context headroom for changes in turn count. TRL caches the GRPO sampler length, so shorter passes repeat seeded prompt indices to match the sum of per-episode maximum counts. This does not duplicate turns inside the history. No future action is padded or interpolated.

##### Automatic replay for SFT and GRPO

The [red cup example](examples/training/lerobot_v3_cup) includes 301 synthetic frames at 30 Hz, three MP4 streams, metadata, states and actions. Its complete [trajectory.jsonl](examples/training/lerobot_v3_cup/episode_000000/trajectory.jsonl) is below. The task in Parquet is “将桌面右侧的红色杯子放入收纳盒。”

```jsonl
{"frame_index":0,"reasoning":"<think>目标是桌面右侧的红色杯子。</think>","answer":"我会使用右手抓取杯子。"}
{"frame_index":90,"answer":"我会闭合右侧夹爪。"}
{"frame_index":120,"reasoning":"<think>杯子已经稳定夹持。</think>","answer":"我会慢慢提起杯子。"}
{"frame_index":180,"instruction":"你现在在做什么？","answer":"我正在搬运杯子。"}
{"frame_index":240,"answer":"我会将杯子放入收纳盒。"}
{"frame_index":300,"done":true}
```

| Frames | Inferred source | Default supervision |
| --- | --- | --- |
| 0, 120 | `autonomous` | Reasoning and answer in one text turn, then an action on the same images and state |
| 90, 240 | `autonomous` | Empty think block and narration, then a separate action on the same capture |
| 180 | `user_chat` | Answer the new question once, resume at the next sampled observation |
| 300 | No text decision | Task completion only |

Merge these fields into any of the four A100 training presets. With this stride the example produces 15 decisions, including five ordinary actions at frames 30, 60, 150, 210 and 270. This sparse setting is for checking the example. The default stride for absolute targets is 5.

```json
{
  "data": "examples/training/lerobot_v3_cup",
  "lerobot_stride": 30,
  "action_input": "raw",
  "image_max_pixels": 65536,
  "max_length": 6144,
  "replay_policy": "auto",
  "replay_autonomous_text": true,
  "replay_user_reply": false
}
```

For native text annotations, a nonblank `instruction` implies `user_chat`. Otherwise the source is `autonomous`. The initial task does not count. A change from the native task table without an explicit instruction becomes `task_prompt`. These are labeling defaults. Prefer recorded replay information when available.

- In `auto`, `autonomous` and `task_prompt` use `replay_autonomous_text`. Both `user_chat` and `user_instruction` use `replay_user_reply`. An explicit `source` replaces the inference and stays out of the prompt.
- `always` and `never` override both switches for eligible text. CLI flags such as `--replay-policy never`, `--no-replay-autonomous-text` and `--replay-user-reply` override JSON.
- A per-frame boolean `replay_action` wins over policy. Direct replies (`enable_thinking: false`) and `text_only: true` cannot request replay. Ordinary actions and completion are unaffected. No action is fabricated in `sidecar` mode.

Alternative annotations for three frames, showing source and replay overrides

```jsonl
{"frame_index":90,"instruction":"现在闭爪。","source":"task_prompt","answer":"开始闭爪。"}
{"frame_index":120,"answer":"请确认抓取位置。","replay_action":false}
{"frame_index":180,"instruction":"请继续。","answer":"继续搬运。","replay_action":true}
```

**Migration** — Previously, an unprompted `answer` suppressed automatic action sampling. For a final confirmation or a pause, set `replay_action: false` if no action follows on that capture. A requested replay needs a complete action window or an explicit action block. A conflicting text-only setting and explicit action raise an error.

##### Shared-file gripper examples

Complete [episode 0 annotations](examples/training/lerobot_v3/episode_000000/trajectory.jsonl) for “Close the right gripper and confirm.”

```jsonl
{"frame_index":0,"reasoning":"<think>Only the right gripper should close.</think>","answer":"I will close the right gripper."}
{"frame_index":10,"reasoning":"<think>The right gripper is closed.</think>","answer":"The right gripper is closed.","replay_action":false}
{"frame_index":15,"done":true}
```

Frame 0 gives **two assistant turns**. The policy reasons and announces the next move in a single text turn. The missing `instruction` selects autonomous replay. The simulator replays the same three images and state without repeating the instruction. A new assistant turn emits five action tokens derived from frames 5–9. Frame 5 uses targets from frames 10–14 without a text turn. Frame 10 explicitly suppresses replay for the requested confirmation and frame 15 ends the task.

Complete [episode 1 annotations](examples/training/lerobot_v3/episode_000001/trajectory.jsonl) for “Close the left gripper and confirm.” At frame 5 an empty think block precedes public narration and a replay. At frame 10 the operator explicitly disables thinking for a separate question.

```jsonl
{"frame_index":0,"reasoning":"<think>Only the left gripper should close.</think>"}
{"frame_index":5,"answer":"I will keep closing the left gripper."}
{"frame_index":10,"instruction":"Is the left gripper closed?","enable_thinking":false,"answer":"The left gripper is closed."}
{"frame_index":15,"done":true}
```

#### When to annotate reasoning and replies

The [Ora Space](https://huggingface.co/spaces/Amazon-FAR/Ora) demonstrates interaction. The [first-token router](ora/inference/trtllm/turn_protocol.py), [streaming backend](ora/inference/streaming/trt_backend.py) and [lockstep replay](docs/playground.md#headless-abc-and-reasoning-suites) define the protocol used here. The following labeling recommendations describe this trainer. The model chooses the route in autonomous mode. No gripper threshold or timer forces a text turn.

| What the operator or robot observes | Annotation | Training target |
| --- | --- | --- |
| Routine reach, transport or steady grip | No row needed at a sampled frame | Five action codes |
| Planning, a changed goal, contact, a missed grasp or recovery that changes the next move | `reasoning` | Text ends, same observation is replayed, separate action turn |
| Only a judgment was recorded, with no immediate action | `reasoning`, `text_only: true` | Text ends without sampling a native action |
| Autonomous narration of a grasp, handover, placement or recovery followed by action on the same capture | `answer`, optional `reasoning` | Text with public narration, then a new action turn on the same capture |
| User question, clarification request or requested confirmation | `instruction` and `answer`, optional `reasoning` | One text turn with an audible reply |
| Reply without a recorded rationale | `answer` | Empty think block then reply. Set `enable_thinking: false` only for an explicit direct chat request to prefill that block. |
| Verified terminal state | `done: true` alone | Task-done token |

In a [recorded lockstep run](docs/training.md#官方仿真实测) of the yogurt pick-and-place task, all six autonomous text turns contained public text after `</think>`. Three had empty reasoning. All six were followed by an action on the same capture. A manual question was followed by an answer and a fresh capture. These counts describe one run. Verify `capture_seq`, `frame_ref` and `replay` before choosing the label.

Use the frame on which evidence was available. A close command alone cannot establish a successful grasp. Keep a later action on its own frame if it depends on a new observation. The two synthetic episodes produce five and six training turns respectively.

For both commands below, use `--data examples/training/lerobot_v3 --lerobot-action-format absolute-eef --lerobot-stride 5 --action-input raw --image-max-pixels 65536 --max-length 2048` in place of the data and image flags. This mode requires 20D bimanual end-effector states and absolute action targets. It builds actions from frames `t+5` through `t+9` relative to the measured pose at `t`. Annotations between stride positions are always included. See the [native training guide](docs/training.md#lerobot-v30) for camera mapping, pre-chunked actions, code-only labels, and sampling limits.

#### Three-camera episode directories

See the [runnable sample](examples/training/dataset/episode_000001). Each `episode_000001/` contains three camera folders and two JSONL files. The loader joins by local `frame_index`, never by line number.

| Entry | Contents |
| --- | --- |
| `head/`, `left_wrist/`, `right_wrist/` | Synchronized JPEGs such as `000000.jpg` in each folder. The loader uses Ora's base, left wrist and right wrist camera names in this order. |
| [frames.jsonl](examples/training/dataset/episode_000001/frames.jsonl) | Observations with increasing `frame_index`, optional `episode_index`, timestamp in seconds, `observation` text and either raw 20D `observation.state` or `state_bins`. |
| [trajectory.jsonl](examples/training/dataset/episode_000001/trajectory.jsonl) | One row per selected decision. Give `task` on the first row, then use `instruction` for changes. Include `frame_index` and the corresponding targets described below. |

The sample reuses the same photo in all views to test loading. To run it, replace `--data examples/training/episodes.jsonl` with `--data examples/training/dataset` in both commands below. Retain `--image-max-pixels 65536`. Each observation, including a replay, contributes three images to the history.

If you need individually editable JPEGs, the [optional exporter](ora/training/export_lerobot.py) creates this layout from a local v3.0 dataset.

#### Single-file episodes

Use **one task per JSONL line**. Its ordered `steps` form a single conversation, following [Ora's interaction model](https://ora-omni.github.io/). This JSONL schema is local to the trainer. Each new observation extends the previous context. At the bare assistant header the policy chooses its first token, which starts reasoning, an action block or task completion.

A compact example uses text observations to illustrate a mid-task instruction change. [episodes.jsonl](examples/training/episodes.jsonl) includes camera and state inputs for an interruption, a recovery and a grasp retry. These synthetic traces reuse [one photo](docs/media/ora-bowl-demo.jpg) with invented states and codes. Use them only to check the pipeline.

```jsonl
{"episode_id":"switch","task":"Point to the blue bowl.","steps":[{"observation":"Blue on right, yellow on left.","reasoning":"The requested bowl is on the right.","actions":[10,33,712,98,178]},{"observation":"Gripper centered.","actions":[55,21,95,1102,301]},{"observation":"Gripper moving right.","instruction":"Switch to yellow.","reasoning":"The new target is on the left.","answer":"Switching to yellow."},{"observation":"Gripper above the table.","actions":[314,912,270,11,4]},{"observation":"Gripper points at yellow.","done":true}]}
```

| Field | How to record it |
| --- | --- |
| `task`, `episode_id` | Required initial instruction, inserted once. The identifier is optional. |
| `steps[].images` | Map camera names to paths relative to the JSONL file, in deployment order, e.g. `{"top":"top/001.jpg","wrist":"wrist/001.jpg"}`. |
| `state_bins` | 20 integers in 0–255, after applying the checkpoint's state normalization and binning. |
| `observation`, `instruction` | Current observation text and newly received user input. Supply at least one of images, state, observation or instruction per step. |
| `reasoning` | A short judgment, plain or wrapped in `<think>…</think>`. A standalone reasoning turn may end without a reply. |
| `answer` | Public text after `</think>`, including unprompted narration. Native LeRobot input uses the replay policy above. |
| `replay_action` | Set to `true` with `answer` or `reasoning` when the next action reuses the capture. Native mode samples the action from Parquet. Single-file data requires a matching action block. Incompatible with `text_only` and `enable_thinking: false`. |
| `raw_actions` | Five rows of 20 physical values each. Supply unnormalized, observation-relative end-effector actions. The loader normalizes and encodes them with the frozen Ora FSQ codec. |
| `actions` | Five precomputed local codes in 0–4095 for the same codec. Omit vocabulary offsets and delimiters. |
| `done` | Set to `true` only on the final step of a completed task. |
| `loss` | Optional, defaults to `true`. Set to `false` to keep a decision in history without training on it. |

A source step containing both reasoning and an action expands into two turns, each with its own assistant header. Only a natural-language reply can follow `</think>` within a text turn. A standalone reasoning step in single-file data stays text-only. In native LeRobot input, use `text_only: true` to suppress the automatic action. Replayed turns inherit `loss` and `frame_index`.

In `synthetic-gripper-close`, source steps 3 and 6 assess different grasp outcomes. The next action turns retry and lift respectively. Routine closed-gripper steps need no reasoning.

- **SFT** processes the whole episode as one causal sequence. It supervises each enabled decision once, including its first token. It masks observations, instructions, formatting headers and fixed action/completion delimiters.
- **GRPO** samples candidates for each enabled step from the recorded history and current observation. Neither the current target nor future frames enter the prompt. This is offline training at individual decisions. It does not roll out the policy in a simulator.
- Split train and validation data by episode. `max_length` covers all image tokens and history plus the SFT targets or GRPO generation budget. Oversized inputs raise an error. Adjust `image_max_pixels` and the context limit to fit available memory. The walkthrough caps each image at 65,536 pixels. For FSDP, keep vision use consistent across SFT sequences or GRPO prefixes.
- The legacy single-turn files [sft.jsonl](examples/training/sft.jsonl), [grpo.jsonl](examples/training/grpo.jsonl) and [actions_synthetic.jsonl](examples/training/actions_synthetic.jsonl) still work separately. Do not mix them with episodes. Only legacy GRPO requires separate text and action runs.

#### Raw actions and backbone-only training

Both SFT and GRPO accept [raw actions](examples/training/episodes_raw.jsonl) or [the equivalent codes](examples/training/episodes_codes.jsonl). Set `action_input` to `raw` or `codes` to require that representation. The default `auto` accepts either representation per step. Never supply both on the same step.

For Ora-BF16, each row follows the [policy contract](docs/workflows/trt-inference.md#policy-contract). At observation time `t`, use rows `t+5` through `t+9` relative to the measured pose at `t`. Each arm contributes XYZ displacement, a 6D relative rotation and absolute gripper closure in [0, 1], left arm first. Raw joint logs require conversion to this layout. Loading raw actions runs the CPU codec once per chunk per process. The training target remains discrete. Code-only data skips encoding. The default physical GRPO reward still loads the decoder when scoring actions.

Set `backbone_only: true` to update only the language decoder blocks and final norm, freezing the vision tower, input embeddings and output head. With LoRA this restricts updates to trainable PEFT parameters in that backbone. The four presets default to `false` to preserve their original scope. The FSQ codec stays frozen in all modes.

```bash
# SFT with physical action chunks, no offline quantization step
bash scripts/train_ora.sh --config configs/training/sft_lora_a100_80g.json \
    --model "$MODEL" --data examples/training/episodes_raw.jsonl --action-input raw \
    --output outputs/raw-check --max-steps 2

# GRPO with precomputed codes, updating only backbone weights
bash scripts/train_ora.sh --config configs/training/grpo_full_a100_80g.json \
    --model "$MODEL" --data examples/training/episodes_codes.jsonl --action-input codes \
    --backbone-only --output outputs/codes-check --max-steps 2
```

These two checks use the same synthetic gripper task. They exercise the data paths independently. Follow the next sections for a sequential SFT and GRPO run.

#### Weighted SFT and metrics

Both A100 SFT presets use these settings. CLI flags such as `--action-loss-weight 2` override JSON. All four weights are finite and nonnegative. Use `weighted_tokens` and set all weights to 1 for equal token weighting.

```json
{
  "loss_type": "weighted_ce",
  "loss_normalization": "per_episode",
  "reasoning_loss_weight": 1.0,
  "answer_loss_weight": 1.0,
  "action_loss_weight": 3.0,
  "done_loss_weight": 2.0
}
```

Choose `loss_normalization` before training.

- `weighted_tokens` uses the category weights directly (default when omitted).
- `per_episode` scales each supervised row to total weight 1, giving short and long episodes equal weight.
- `per_turn` divides each token weight by the number of positive-weight targets in its assistant turn. Category weights still distinguish actions from replies.

The trainer divides the sum of weighted next-token cross-entropies by the sum of supervised token weights across ranks and accumulation microbatches. A zero weight removes that group's gradient. In a combined text turn, reasoning includes the closing think tag, and the answer gets the rest, including text EOS. A single-field turn belongs entirely to its field (including an empty think block for answer-only narration). Prefilled direct-reply prefixes, observations, action/done delimiters, padding and `loss:false` stay masked.

Every `logging_steps`, check `reasoning_loss`, `answer_loss`, `action_loss`, `done_loss` (unweighted token means), their token accuracies (`reasoning_accuracy`, `answer_accuracy`, `action_token_accuracy`, `done_accuracy`), `action_chunk_accuracy` (all five correct) and `route_accuracy` (first-token type for routed turns). SFT uses teacher forcing. A missing metric means no corresponding target was observed in that interval. As in [OraSim's training loop](https://github.com/yunbeiz/OraSim/blob/b4f33fd6469b48c169cf68adaebe3562e6080e86/ora_ft/train.py), action loss and accuracy are logged separately. Here the full episode remains causal.

### 3. Run SFT and merge its adapter

This two-step check uses a fresh output directory. The presets use a warmup, so the first step can have a zero learning rate. For a training run, point `--data` at your dataset, remove `--max-steps 2` and set `--epochs` or your own step limit.

```bash
bash scripts/train_ora.sh --config configs/training/sft_lora_a100_80g.json \
    --model "$MODEL" --data examples/training/episodes.jsonl --image-max-pixels 65536 \
    --output outputs/sft-demo --max-steps 2

python -m ora.training merge --model "$MODEL" \
    --adapter outputs/sft-demo/final --output outputs/sft-merged
export POLICY="$PWD/outputs/sft-merged"
```

Merge runs in a single CPU process. Always merge an adapter into the exact base used for that stage. For **full SFT**, substitute the full preset, skip the merge and set `POLICY` to the run's `final` directory. To skip SFT entirely, use `export POLICY="$MODEL"`.

## Reinforcement learning

### 4. Run GRPO and choose a reward

```bash
bash scripts/train_ora.sh --config configs/training/grpo_lora_a100_80g.json \
    --model "$POLICY" --data examples/training/episodes.jsonl --image-max-pixels 65536 \
    --output outputs/grpo-demo --group-size 4 --max-steps 2

python -m ora.training merge --model "$POLICY" \
    --adapter outputs/grpo-demo/final --output outputs/grpo-merged
```

#### GRPO physical rewards

Both GRPO presets use the following defaults. Override any option with its hyphenated CLI flag, for example `--position-scale-m 0.03`. These are starting values for experimentation.

```json
{
  "reasoning_reward_weight": 1.0,
  "answer_reward_weight": 1.0,
  "done_reward_weight": 1.0,
  "route_reward_weight": 0.0,
  "action_token_reward_weight": 0.25,
  "position_reward_weight": 0.3,
  "rotation_reward_weight": 0.2,
  "gripper_reward_weight": 0.15,
  "smoothness_reward_weight": 0.1,
  "position_scale_m": 0.05,
  "rotation_scale_rad": 0.3,
  "gripper_scale": 0.2,
  "smoothness_scale_m": 0.02
}
```

The built-in scorer checks the predicted field set, including the presence of reasoning. A malformed turn or wrong fields score zero. Eligible scores form a weighted mean over the current turn only, including optional route credit. A zero denominator gives zero. With only one active term, its positive weight cancels. Text uses case-insensitive string similarity. Completion uses exact match. Replayed actions are scored separately.

For actions, the frozen checkpoint FSQ decoder and inverse normalization convert **both** candidate and reference codes into observation-relative 5×20 physical targets. Each physical score is `exp(-mean_error / scale)` with positive scales. Errors average across arms and time. Position uses Euclidean distance in meters, rotation uses the SO(3) angle in radians, gripper uses absolute closure error, and smoothness compares second differences of XYZ in meters per sampled step squared. Smoothness measures agreement with the reference trajectory. No simulator success is inferred. To use only code accuracy for actions, set the four physical weights and route weight to zero and keep a positive token weight.

Logs include `combined_reward`, `route_reward`, `reasoning_reward`, `answer_reward`, `done_reward`, `action_token_reward`, `position_reward`, `rotation_reward`, `gripper_reward` and `smoothness_reward` for observed categories. Accuracy names match SFT, but GRPO checks generated samples, exact stripped case-insensitive text and matching decision fields. All component statistics aggregate sums and counts across ranks. TRL also logs its policy loss, reward spread, clipping and KL when enabled. The custom reward hook replaces the built-in scorer and its component logs.

Use `--reward my_rewards:score` for a custom finite score. For episodes, `score(row, prediction)` receives history through the labeled current step (`row["steps"][-1]`), a zero-based expanded turn index `row["step_index"]` and a predicted decision dictionary. See the [reward example](docs/training.md#grpo). The [alias-aware reward](examples/training/rewards.py) is for legacy text rows only.

- `group_size` sets candidates per decision. With eight GPUs, `batch_size=1` and `group_size=4`, each generation batch needs at least two decision points. Allow at least six tokens in `max_new_tokens` for five codes and a delimiter, and enough space for the longest text turn.
- The full GRPO preset sets `beta=0` to save memory. A positive value enables the KL penalty and loads a separate frozen reference for full training. LoRA uses the base policy with adapters disabled.
- Check `reward`, `reward_std`, `grad_norm` and `kl` when enabled. If every candidate in a group gets the same score, that group supplies no preference signal. Check the reward function and sampled answers before scaling up.

### 5. Check outputs and start a larger run

Each run writes `training_config.json` and a `final/` directory. Full training exports a standalone policy with `model.safetensors` and Ora's auxiliary files. LoRA exports `adapter_model.safetensors` and `adapter_config.json`. After the walkthrough, the standalone policy is in `outputs/grpo-merged`. Evaluate it on held-out episodes or in simulation before considering hardware deployment.

Use a new output directory for each run. Intermediate checkpoints omit optimizer and RNG state. To continue from trained weights, pass the full or merged policy directory as `--model` for a new run.

Command-line flags override the training JSON. Both stages support `use_lora` (`--use-lora` or `--no-lora`) and [PEFT settings](configs/training/lora.json). Switching the flag leaves learning rate, accumulation and KL settings unchanged, so choose the matching preset first. See the [training guide](docs/training.md) for the complete configuration workflow.
