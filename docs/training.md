# Ora 多卡训练

训练入口使用 Hugging Face 格式的 Ora-BF16 策略。支持单轮文本、单图或多图输入，目标为文本或一组已编码的机器人动作。暂不处理视频、原始关节轨迹和在线仿真环境。请勿传入 FP8、NVFP4 或 DFlash2 权重。

## 准备环境

在仓库根目录执行。沿用项目锁定的 PyTorch、torchvision 和 Transformers，训练依赖单独安装。后续命令在激活的环境中运行。重新执行 uv sync 后需再次安装训练依赖。

```bash
uv sync --locked
source .venv/bin/activate
uv pip install -r configs/training/requirements.txt
hf download Amazon-FAR/Ora-BF16 --local-dir /data/Ora-BF16
export MODEL=/data/Ora-BF16
export DATA=/data/train.jsonl
```

保留下载目录中的处理器、分词器、动作配置、归一化统计和动作编解码器。每行 JSON 是一个样本。图片路径相对 JSONL 文件解析，按列表顺序放在指令之前。以下编码仅演示格式，实际训练请换成对应观测的标签。

```jsonl
{"prompt":"方块是什么颜色？","images":["cam/001.jpg"],"answer":"红色"}
{"prompt":"拿起红色方块","images":["cam/002.jpg","wrist/002.jpg"],"actions":[21,301,17,4080,993]}
```

每行必须包含非空 prompt 和 answer、actions 两者之一。省略 images 可训练纯文本。使用与该策略配套的动作分词器和归一化统计预先得到局部码，当前 Ora 为 5 个 0 到 4095 的整数。程序核对 action_config.json 和词表并添加偏移。动作提示跳过思考块。监督损失只覆盖目标及结束符。分布式全量训练要求同一次运行中所有样本都带图，或者全部不带图，以保持视觉分支的参与情况一致。

## 用仓库示例跑通两个阶段

[SFT 样本](../examples/training/sft.jsonl)和 [GRPO 样本](../examples/training/grpo.jsonl)都引用仓库已有的[机械臂与碗的照片](media/ora-bowl-demo.jpg)。前者用答案计算监督损失，后者用答案给模型生成的候选打分。[模拟动作样本](../examples/training/actions_synthetic.jsonl)只用于核对数据格式，不能当作真实机器人示范。

完成上面的环境准备后，在仓库根目录执行以下命令。两阶段各训练两步。每次合并适配器都使用该阶段实际加载的基座。

```bash
bash scripts/train_ora.sh --config configs/training/sft_lora_a100_80g.json \
    --model "$MODEL" --data examples/training/sft.jsonl --output outputs/sft-demo --max-steps 2
python -m ora.training merge --model "$MODEL" --adapter outputs/sft-demo/final --output outputs/sft-merged

bash scripts/train_ora.sh --config configs/training/grpo_lora_a100_80g.json \
    --model outputs/sft-merged --data examples/training/grpo.jsonl --output outputs/grpo-demo --max-steps 2
python -m ora.training merge --model outputs/sft-merged --adapter outputs/grpo-demo/final --output outputs/grpo-merged
```

检查 `outputs/grpo-merged` 中的模型、分词器和动作配置。切换到真实数据时，请更换输出目录，移除两步限制，并留出独立验证集。要接受多个正确答案，可在 GRPO 命令中添加 `--reward examples.training.rewards:exact_answer`，使用[示例奖励函数](../examples/training/rewards.py)读取 `aliases`。

## 多张 A100 80GB

从以下四套配置选一套。它们面向单机多卡的 Ora 9B BF16，均开启梯度检查点，每卡每个微步处理 1 条样本或候选。参数是起点，尚未在 A100 上实测显存和吞吐。

| 训练配置 | 多卡策略 | 学习率 | 梯度累积 | 长度上限 | KL 系数 |
| --- | --- | --- | --- | --- | --- |
| [SFT 全量](../configs/training/sft_full_a100_80g.json) | FSDP2 | 1e-5 | 8 | 2048 | — |
| [SFT LoRA](../configs/training/sft_lora_a100_80g.json) | DDP | 1e-4 | 4 | 2048 | — |
| [GRPO 全量](../configs/training/grpo_full_a100_80g.json) | FSDP2 | 1e-6 | 8 | 1536 | 0 |
| [GRPO LoRA](../configs/training/grpo_lora_a100_80g.json) | DDP | 5e-6 | 4 | 2048 | 0.04 |

配置默认从 `/data/Ora-BF16` 加载权重。SFT 读取 `/data/train.jsonl`，GRPO 读取 `/data/grpo.jsonl`。请按需修改 `model`、`data`、`output`，也可以用命令行覆盖。脚本自动使用本机可见 GPU。可用 `CUDA_VISIBLE_DEVICES` 选择卡，或设置 `NPROC_PER_NODE` 指定进程数。

```bash
# 先检查两次更新，单独指定输出目录。3% 的预热会让首步学习率为 0。
bash scripts/train_ora.sh --config configs/training/sft_lora_a100_80g.json \
    --model "$MODEL" --data "$DATA" --output outputs/check --max-steps 2

# 正式训练，按需选择一条命令
bash scripts/train_ora.sh --config configs/training/sft_full_a100_80g.json
bash scripts/train_ora.sh --config configs/training/sft_lora_a100_80g.json
bash scripts/train_ora.sh --config configs/training/grpo_full_a100_80g.json
bash scripts/train_ora.sh --config configs/training/grpo_lora_a100_80g.json
```

### 配置覆盖与显存

- `mode` 选 `sft` 或 `grpo`。两者都能用 `"use_lora": true` 开启 LoRA，设为 `false` 训练全部参数。命令行对应 `--use-lora` 和 `--no-lora`。开关只切换训练方式，文件中已有的学习率、累积步数和 KL 系数保持原值。建议直接选用匹配的配置。
- 优先级为命令行、训练 JSON、内置默认值。JSON 的 `lora_config` 相对该文件所在目录解析，关闭 LoRA 时不加载。其余相对路径以启动目录为准。原来的位置参数命令仍可用。没有设置开关时，`sft` 默认全量，`grpo` 默认 LoRA，旧的 `lora` 等同于 `sft --use-lora`。
- SFT 每次更新的样本数通常为卡数 × `batch_size` × `accum`。长度上限 `max_length` 包括图片占位符及目标。超长样本会报错。显存紧张时先减少每卡批量、图片分辨率或实际序列长度。
- LoRA 每卡保留一份基座。全量训练建议 4 至 8 卡。全量配置的 `cpu_offload` 为 `null` 时，2 至 3 卡自动卸载到主机，4 卡及以上默认关闭。可用 `--cpu-offload` 手动开启。全量加载阶段每个进程会先在主机上构造约 36 GB 的 FP32 参数，导出、参考模型和卸载还需额外空间。
- 可调整 `epochs`、`lr`、`lr_scheduler_type`、`warmup_ratio`、`weight_decay`、`max_grad_norm`、`seed` 等参数。正数 `max_steps` 优先于轮数。运行 `python -m ora.training --help` 查看命令行选项。
- 使用新输出目录。主进程在 `training_config.json` 记录传入的设置及实际开关。预设每 100 步保存一次，最多保留 2 个中间检查点，分别由 `save_every` 和 `save_total_limit` 控制。检查点不含优化器和随机状态。

### 导出与合并

两种任务都在输出目录下的 `final` 导出权重。全量训练会保留 Ora 动作配置和编解码器，可直接用于下一阶段。LoRA 训练输出 PEFT 适配器，需要独立基座时，用单进程在 CPU 上合并到训练时使用的模型。

```bash
python -m ora.training merge --model "$MODEL" --adapter outputs/sft_lora/final --output outputs/merged
```

## LoRA 配置

SFT 和 GRPO 开启 LoRA 后都支持 [PEFT 配置文件](../configs/training/lora.json)。优先级从高到低为命令行、JSON、内置默认值。只改 rank 时，JSON 中显式指定的 alpha 保持原值。

```bash
bash scripts/train_ora.sh sft "$MODEL" "$DATA" outputs/lora-custom --use-lora \
    --lora-config configs/training/lora.json \
    --rank 32 --lora-alpha 64 --lora-dropout 0.05 \
    --target-modules q_proj,v_proj,in_proj_qkv,out_proj --use-rslora
```

| JSON 字段 | 命令行 | 作用 |
| --- | --- | --- |
| r | --rank 或 --lora-r | 低秩矩阵的秩，默认 16 |
| lora_alpha | --lora-alpha | 缩放参数，未指定时取 2 倍秩 |
| lora_dropout | --lora-dropout | 取值范围 [0, 1)，默认 0 |
| target_modules | --target-modules | 命令行用逗号分隔模块后缀，JSON 可用列表或正则字符串 |
| bias | --lora-bias | none、all、lora_only |
| use_rslora | --use-rslora 或 --no-use-rslora | 按秩的平方根缩放 |
| use_dora | --use-dora 或 --no-use-dora | 启用或关闭 DoRA |

JSON 还可设置 rank_pattern、alpha_pattern、exclude_modules 和 modules_to_save。后者会额外训练并保存完整模块，请留意显存。训练后在 final/adapter_config.json 核对 PEFT 实际参数。GRPO 使用 LoRA 时要求 bias 为 none 且 lora_dropout 为 0，以便禁用适配器时保留冻结的参考策略，并使采样与评分一致。

## GRPO

请把文本和动作样本拆成两个 JSONL 文件，分别训练。每次运行使用一种输出词表。下面以动作任务为例，也可将基座换成原始 BF16 策略或合并后的目录。

```bash
bash scripts/train_ora.sh grpo outputs/sft_full/final /data/actions.jsonl outputs/grpo \
    --lora-config configs/training/lora.json \
    --group-size 4 --max-new-tokens 64 --beta 0.04 --lr 5e-6 --accum 2
```

TRL 负责组内采样、跨卡汇总奖励、优势标准化、裁剪和 KL 正则化。全量 GRPO 预设用 `beta=0` 节省参考模型显存。设为正值时 TRL 将额外加载冻结参考模型。LoRA 模式通过禁用适配器计算参考概率。可配置 `temperature`、裁剪参数 `epsilon` 和每批候选的复用次数 `num_iterations`。全局生成批量取（卡数 × `batch_size`）与 `group_size` 的最小公倍数，数据量至少覆盖一个生成批次。例如 8 卡、组大小 4 时，每批需要至少 2 条提示。--accum 控制梯度累积的微步数。

策略和冻结参考模型使用相同的输出词表限制。文本生成受 --max-new-tokens 限制，动作生成固定为动作块长度。动作没有额外的 EOS，TRL 可能将其统计为达到长度上限，因此动作训练保留这些样本的损失。

默认文本奖励采用忽略大小写的字符串相似度，动作奖励用逐位置命中比例。这两种奖励适合检查流程。动作编码命中可能很稀疏，不能衡量机器人执行成功率。若 reward_std 持续为零，组内没有相对偏好信号。初始 loss 接近零也可能有非零梯度，结合 grad_norm 判断。

通过 --reward my_rewards:score 加载可导入的 Python 函数，每个进程独立调用。输入为原始行字典和预测文本或局部动作码列表，返回有限数值，越大越好。例如在根目录 my_rewards.py 中为纯文本短答案编写评分函数。

```python
def score(row, prediction):
    accepted = [row["answer"], *row.get("aliases", [])]
    return float(prediction.strip().casefold() in {s.strip().casefold() for s in accepted})
```

使用自定义奖励时仍按上述数据格式提供目标。机器人任务建议用离线解码后的轨迹误差或仿真结果评分。训练和评估均不会自动控制实机。
