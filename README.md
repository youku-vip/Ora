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

Use **SFT** to teach Ora from labeled responses, then **GRPO** to score multiple responses to each prompt. GRPO can also start directly from the original BF16 policy. The walkthrough below runs both stages with LoRA on one multi-GPU host. See the [中文训练指南](docs/training.md) for memory settings and more examples.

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

### 2. Prepare SFT and GRPO data

Both trainers read UTF-8 JSONL, one object per line. Each row needs a prompt and **exactly one** target. Image paths are resolved relative to the JSONL file. The examples below assume the file lives in [examples/training](examples/training).

| Field | Format | Meaning |
| --- | --- | --- |
| `prompt` | Nonempty string | Single user instruction or question. The trainer applies Ora's chat template. |
| `images` | Optional list of paths | Camera images in prompt order. Omit for text-only rows. |
| `answer` | Nonempty string | Text target for SFT or reference answer for GRPO. |
| `actions` | List of integers | Local action codes for one action block. The current policy expects five codes in 0–4095. |

**SFT example** from [sft.jsonl](examples/training/sft.jsonl). Only the response and end token contribute to the supervised loss. The prompt and image tokens are masked.

```jsonl
{"prompt":"How many bowls are on the table? Give just the number.","images":["../../docs/media/ora-bowl-demo.jpg"],"answer":"4"}
```

**GRPO example** from [grpo.jsonl](examples/training/grpo.jsonl). The trainer samples candidates from the prompt and scores them against the reference. Extra fields such as `aliases` are available to custom rewards. The built-in reward only uses the target.

```jsonl
{"prompt":"What color is the front right bowl? Give one color.","images":["../../docs/media/ora-bowl-demo.jpg"],"answer":"blue","aliases":["light blue"]}
```

**Action example** for either trainer from [actions_synthetic.jsonl](examples/training/actions_synthetic.jsonl). The numbers below are synthetic and only demonstrate the format. For training, normalize recorded trajectories with the matching policy statistics and encode them with its action tokenizer. Supply local codes without a vocabulary offset or end token. The loader does not encode raw joint arrays or video.

```jsonl
{"prompt":"Reach for the blue bowl.","images":["../../docs/media/ora-bowl-demo.jpg"],"actions":[21,301,17,4080,993]}
```

Keep text and action targets in separate GRPO runs. For distributed full training, either include images in every row or omit them throughout. The [bundled photo](docs/media/ora-bowl-demo.jpg) and small example files are for checking the pipeline. Use separate training and held-out data to measure quality.

### 3. Run SFT and merge its adapter

This two-step check uses a fresh output directory. The presets use a warmup, so the first step can have a zero learning rate. For a training run, point `--data` at your dataset, remove `--max-steps 2` and set `--epochs` or your own step limit.

```bash
bash scripts/train_ora.sh --config configs/training/sft_lora_a100_80g.json \
    --model "$MODEL" --data examples/training/sft.jsonl \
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
    --model "$POLICY" --data examples/training/grpo.jsonl \
    --output outputs/grpo-demo --group-size 4 --max-steps 2

python -m ora.training merge --model "$POLICY" \
    --adapter outputs/grpo-demo/final --output outputs/grpo-merged
```

The default text reward measures case-insensitive string similarity. The action reward is the fraction of matching code positions. This can be sparse and does not measure task success. For an alias-aware text reward, add `--reward examples.training.rewards:exact_answer` to the GRPO command. The [example function](examples/training/rewards.py) receives the original row and a prediction. Custom rewards must return a finite number, with higher values indicating better outcomes. A reference target is still required.

- `group_size` sets candidates per prompt. With eight GPUs, `batch_size=1` and `group_size=4`, each generation batch needs at least two prompts. Text generation uses `max_new_tokens`. Actions always use the codec's fixed block length.
- The full GRPO preset sets `beta=0` to save memory. A positive value enables the KL penalty and loads a separate frozen reference for full training. LoRA uses the base policy with adapters disabled.
- Check `reward`, `reward_std`, `grad_norm` and `kl` when enabled. If every candidate in a group gets the same score, that group supplies no preference signal. Check the reward function and sampled answers before scaling up.

### 5. Check outputs and start a larger run

Each run writes `training_config.json` and a `final/` directory. Full training exports a standalone policy with `model.safetensors` and Ora's auxiliary files. LoRA exports `adapter_model.safetensors` and `adapter_config.json`. After the walkthrough, the standalone policy is in `outputs/grpo-merged`. Evaluate it on held-out prompts or in simulation before considering hardware deployment.

Use a new output directory for each run. Intermediate checkpoints omit optimizer and RNG state. To continue from trained weights, pass the full or merged policy directory as `--model` for a new run.

Command-line flags override the training JSON. Both stages support `use_lora` (`--use-lora` or `--no-lora`) and [PEFT settings](configs/training/lora.json). Switching the flag leaves learning rate, accumulation and KL settings unchanged, so choose the matching preset first. See the [training guide](docs/training.md) for the complete configuration workflow.
