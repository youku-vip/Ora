# Ora 多卡训练

使用 Hugging Face 格式的 Ora-BF16 策略。SFT 和 GRPO 共用一份按时间排列的任务轨迹。一个任务只写一行，任务开始时给出目标，后续逐步追加相机帧、机器人状态、新指令和模型决策。请勿传入 FP8、NVFP4 或 DFlash2 权重。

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

保留下载目录中的处理器、分词器、动作配置、归一化统计和动作编解码器。

## 按任务准备训练数据

以下 JSONL 是本仓库的训练接口，按 [Ora 官网](https://ora-omni.github.io/)展示的交互方式和[仓库推理协议](../ora/inference/trtllm/turn_protocol.py)组织。每行包含初始指令 `task` 和非空的 `steps` 数组，可用 `episode_id` 追踪样本。训练集和验证集按任务划分，避免同一条轨迹的不同前缀落入两个集合。

下面省略图像和状态，展示用户临时更换目标时的标注。

```jsonl
{"episode_id":"switch","task":"指向蓝碗。","steps":[{"observation":"蓝碗在右，黄碗在左。","reasoning":"目标蓝碗在右侧。"},{"observation":"夹爪居中。","actions":[55,21,95,1102,301]},{"observation":"夹爪正在向右移动。","instruction":"换成黄碗。","reasoning":"新目标在左侧，需要改变方向。","answer":"好的，改指黄碗。"},{"observation":"夹爪还在桌面上方。","actions":[314,912,270,11,4]},{"observation":"夹爪已经指向黄碗。","done":true}]}
```

| 步骤 | 本步新增的输入 | 本步训练目标 |
| --- | --- | --- |
| 1 | 首帧观测和初始指令 | 用 `reasoning` 标出目标方位 |
| 2 | 夹爪居中 | 根据第一步的判断输出动作块 |
| 3 | 夹爪右移和用户的新指令 | 结合已执行动作重新判断方向，可附一句回复 |
| 4 | 最新夹爪位置 | 结合前面三步的观测、推理、动作和改令输出新动作块 |
| 5 | 夹爪已指向黄碗 | 输出任务结束标记 |

### 观测与决策字段

每步至少提供一种输入。真实机器人数据应将同一时刻的多路图像、状态和新指令对齐，动作标签对应这次观测之后要执行的动作。

- `images` 按部署时的相机顺序写成对象，如 `{"top":"top/001.jpg","wrist":"wrist/001.jpg"}`。路径相对 JSONL 所在目录解析。
- `state_bins` 包含 20 个 0 到 255 的整数。先用匹配的统计量归一化，再用策略配套的状态分词器离散化。加载器将每个值补齐到三位。
- `observation` 只描述当前可见的信息。`task` 在首步插入一次，中途新增的指令写在当步的 `instruction`。不要提前写入后续指令或结果。

每步只选一种决策。模型从助手消息头后的第一个 token 开始决定本步类型。

- 在任务开始、夹爪闭合、子任务切换、用户干预或异常恢复等关键节点，用 `reasoning` 写简短判断。需要向用户回复时加 `answer`。模板自动添加 `<think>` 和 `</think>`。下一次观测到达后再标注下一步动作。
- 普通执行步骤直接用 `actions`。用匹配的统计量和动作编解码器预处理动作块，当前模型要求 5 个 0 到 4095 的局部码。无需手动添加词表偏移和结束符。加载器不处理原始关节数组或视频。
- 确认任务完成时在最后一步写 `"done": true`，对应 `<|robot_task_done|>`。未完成的轨迹可以不标结束。
- 某步只作为历史时，保留其决策并加 `"loss": false`。它仍会影响后续决策。每条轨迹至少有一个参与训练的决策。

**SFT** 将整条轨迹编码为一个因果序列。每个启用的助手决策只监督一次，包括决定类型的首 token、推理及回复和文本结束符，或动作码、任务结束标记。观测、用户指令、消息头、动作和任务结束后的固定分隔符不计算损失。

**GRPO** 对每个启用的决策点分别构造前缀。以上例第 3 步为例，模型能看到前两步的完整历史和“换成黄碗”，看不到第 3 步的标注或之后的帧。第 4 步沿用示范中的第 3 步判断。候选动作不会改变下一帧，训练不会连接仿真器或控制实机。

旧版单轮 [SFT](../examples/training/sft.jsonl)、[GRPO](../examples/training/grpo.jsonl) 和[动作](../examples/training/actions_synthetic.jsonl)文件仍可单独使用。不要与任务轨迹混在同一文件里。只有单轮 GRPO 需要分开训练文本与动作。

### 夹爪闭合时如何标注 reasoning

即使没有新指令，夹爪闭合也可能触发抓取判断。按实测日志把 `reasoning` 对齐到模型作出判断时可见的观测，保留此前的动作和状态变化。闭合命令和实际闭合可能相隔多帧。中间有其他决策时也按原顺序保留。

[示例轨迹](../examples/training/episodes.jsonl)中的 `synthetic-gripper-close` 演示了同一任务里的两次闭合。

| 步骤 | 右夹爪及目标的观测 | 训练目标 |
| --- | --- | --- |
| 1 | 蓝碗在右侧 | `reasoning` 确定抓取位置 |
| 2 | 夹爪张开，位于碗沿旁 | `actions` 尝试闭合 |
| 3 | 第一次闭合，碗沿在两指外 | `reasoning` 判断空抓，准备重新对齐 |
| 4 | 夹爪仍然闭合 | `actions` 重新张开并调整位置 |
| 5 | 碗沿位于张开的两指之间 | `actions` 再次尝试闭合 |
| 6 | 第二次闭合，手指接触碗沿 | `reasoning` 准备提起，尚未确认碗已离开桌面 |
| 7 | 碗沿仍在两指之间 | `actions` 维持夹持并提起 |
| 8 | 碗已离开桌面 | `done` 标记任务完成 |

示例沿用[双臂 20 维状态布局](../ora/data/robots.py)，左右夹爪的下标分别为 9、19，从 0 开始。示例里的分箱值仅用于展示变化。标注时结合实际夹爪反馈和当前图像区分空抓、接触与持续夹持。不要用动作码或固定分箱阈值推断抓取成功，也无需在持续闭合的每一帧重复标注推理。

## 用仓库示例跑通两个阶段

[三条示例轨迹](../examples/training/episodes.jsonl)分别展示用户改令、动作未到位后的恢复和夹爪闭合后的抓取判断。为方便检查流程，三条轨迹复用了[同一张照片](media/ora-bowl-demo.jpg)，状态和动作均为模拟值，不能作为真实机器人示范。以下命令将每张图像限制为 65,536 像素，两阶段各执行两次更新。每次合并适配器都使用该阶段实际加载的基座。

```bash
bash scripts/train_ora.sh --config configs/training/sft_lora_a100_80g.json \
    --model "$MODEL" --data examples/training/episodes.jsonl --image-max-pixels 65536 \
    --output outputs/sft-demo --max-steps 2
python -m ora.training merge --model "$MODEL" --adapter outputs/sft-demo/final --output outputs/sft-merged

bash scripts/train_ora.sh --config configs/training/grpo_lora_a100_80g.json \
    --model outputs/sft-merged --data examples/training/episodes.jsonl --image-max-pixels 65536 \
    --output outputs/grpo-demo --max-steps 2
python -m ora.training merge --model outputs/sft-merged --adapter outputs/grpo-demo/final --output outputs/grpo-merged
```

检查 `outputs/grpo-merged` 中的模型、分词器和动作配置。切换到真实数据时，请更换输出目录，移除两步限制，并留出独立验证集。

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
- SFT 每次更新的样本数通常为卡数 × `batch_size` × `accum`。SFT 的 `max_length` 覆盖整条轨迹，GRPO 计算历史、当前观测及 `max_new_tokens` 预算，两者都包含展开后的图像 token。超长会报错，程序不会静默丢弃早期历史。
- 长轨迹需按实测显存配置 `max_length`。可用 `image_max_pixels` 或 `--image-max-pixels` 调整单帧像素上限，最小为 65536，默认沿用处理器配置。短示例的上下文上限不适合直接套用到长任务。FSDP 要求所有 SFT 轨迹或所有 GRPO 训练前缀都含图，或者全部不含图。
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

同一条轨迹可以交替出现推理和动作。以下命令从全量 SFT 导出目录开始训练，也可换成原始 BF16 策略或合并后的目录。

```bash
bash scripts/train_ora.sh grpo outputs/sft_full/final /data/grpo.jsonl outputs/grpo \
    --lora-config configs/training/lora.json \
    --group-size 4 --max-new-tokens 64 --beta 0.04 --lr 5e-6 --accum 2
```

TRL 负责组内采样、跨卡汇总奖励、优势标准化、裁剪和 KL 正则化。全量 GRPO 预设用 `beta=0` 节省参考模型显存。设为正值时 TRL 将额外加载冻结参考模型。LoRA 模式通过禁用适配器计算参考概率。可配置 `temperature`、裁剪参数 `epsilon` 和每批候选的复用次数 `num_iterations`。全局生成批量取（卡数 × `batch_size`）与 `group_size` 的最小公倍数，数据量至少覆盖一个生成批次。例如 8 卡、组大小 4 时，每批需要至少 2 条提示。--accum 控制梯度累积的微步数。

策略和参考模型在同一个前缀下使用相同的生成约束。首个 token 可选推理、动作或结束。采样到动作码后补齐动作块，采样到推理标记后生成文本。轨迹模式下 `max_new_tokens` 至少为 6，包含 5 个动作码和固定分隔符。为推理和回复留出足够长度。

默认奖励先检查类型，选错类型得零分。推理使用忽略大小写的字符串相似度，有参考回复时取两者均值。动作按相同位置的码命中率打分。结束决策按是否正确结束打分。动作码奖励通常很稀疏，不能代表真实成功率。若 `reward_std` 持续为零，组内没有相对偏好信号。初始 `loss` 接近零时可结合 `grad_norm` 判断是否有梯度。

通过 `--reward my_rewards:score` 加载可导入的函数，返回有限数值，越大越好。轨迹模式下 `row["step_index"]` 从 0 开始，`row["steps"]` 只包含截至当前步骤的记录，最后一项含当前参考决策。预测为含 `reasoning` 和 `answer`、含 `actions` 或含 `done` 的字典，未闭合的推理返回空字典。以下示例在默认奖励上增加少量类型判断分，便于检查模型是否能选择合适的决策类型。

```python
from ora.training.objectives import default_reward


def score(row, prediction):
    target = row["steps"][-1]
    kind = "done" if target.get("done") else "actions" if "actions" in target else "reasoning"
    return 0.1 * float(kind in prediction) + 0.9 * default_reward(row, prediction)
```

正式训练可改用解码后的动作误差或独立评估器。旧版单轮文本任务可用 [exact_answer](../examples/training/rewards.py) 读取 `aliases`，该函数不适用于轨迹数据。
