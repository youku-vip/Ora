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

SFT 和 GRPO 都能直接把配置项 `data` 或命令行参数 `--data` 指向整个数据集目录、单个任务目录或已有的 JSONL 文件。训练集与验证集按任务拆分，避免相同任务的不同前缀分别进入训练集和验证集。

### 三路相机目录

[可直接加载的样例](../examples/training/dataset/episode_000001)采用每条任务轨迹一个目录的方式。样例重复使用一张照片，仅用于验证数据管线。

```text
dataset/
├── episode_000001/
│   ├── head/           # 000000.jpg、000001.jpg、000002.jpg
│   ├── left_wrist/     # 文件名与 head 对齐
│   ├── right_wrist/
│   ├── frames.jsonl
│   └── trajectory.jsonl
└── episode_000002/
    └── ...
```

[frames.jsonl](../examples/training/dataset/episode_000001/frames.jsonl) 每行是一帧观测。必填的 `frame_index` 为任务内非负整数，可跳号。相机文件名为该编号补齐六位后加 `.jpg`。三个目录按顺序映射为 `base_0_rgb`、`left_wrist_0_rgb`、`right_wrist_0_rgb`。

```jsonl
{"episode_index":1,"frame_index":0,"timestamp":0.0,"state_bins":[120,125,132,127,115,121,133,129,128,0,120,121,134,127,117,129,138,122,121,0]}
{"episode_index":1,"frame_index":1,"timestamp":0.333333,"state_bins":[120,125,132,127,115,121,133,129,128,0,120,121,134,127,117,129,138,122,121,255]}
{"episode_index":1,"frame_index":2,"timestamp":0.5,"state_bins":[120,125,132,127,115,121,133,129,128,0,120,121,134,127,117,129,138,122,121,255]}
```

- `episode_index` 可省略，填写时必须与目录编号一致。`timestamp` 以秒为单位，同一任务内严格递增。可选的 `observation` 只描述当前观测。
- 有原始状态时可将 `state_bins` 换为 `"observation.state": [...]`。这是一个带点的键，值是实测双臂绝对末端位姿，每臂依次为 XYZ、Rot6D 和夹爪闭合量，先左后右，共 20 维。加载器根据检查点统计量归一化并分箱。两个状态字段不能同时出现。

[trajectory.jsonl](../examples/training/dataset/episode_000001/trajectory.jsonl) 每行是一个决策。首行提供任务目标，后续新指令写入对应步骤的 `instruction`。以下示例在第一步推理后直接发出动作，第二步观察到夹爪闭合后推理并回复。

```jsonl
{"frame_index":0,"task":"Close the right gripper and tell me when it is closed.","reasoning":"Only the right gripper should close.","actions":[3,2121,3243,2784,3711]}
{"frame_index":1,"reasoning":"The right gripper has closed and the left is still open.","answer":"The right gripper is closed."}
{"frame_index":2,"done":true}
```

两个文件各自按 `frame_index` 严格递增，通过帧号匹配。可以保留高频观测，只在有决策的帧写入轨迹。未被引用的观测不会加入模型上下文。需要保留某步的观测和决策但不训练它时，写入该决策并加 `"loss": false`。重复帧号、缺失观测或引用帧缺少任一相机图片都会报错。每个任务独立累积上下文。

```bash
bash scripts/train_ora.sh --config configs/training/sft_lora_a100_80g.json \
    --model "$MODEL" --data examples/training/dataset --image-max-pixels 65536 \
    --output outputs/sft-directory --max-steps 2

bash scripts/train_ora.sh --config configs/training/grpo_lora_a100_80g.json \
    --model "$MODEL" --data examples/training/dataset/episode_000001 --image-max-pixels 65536 \
    --output outputs/grpo-directory --max-steps 2
```

这两条命令独立检查两种训练入口。连续训练时，请按下文流程把 GRPO 的 `--model` 指向 SFT 合并后的模型。每个决策都会增加三张图片，长任务请根据实际长度调整 `max_length`，超过上限会报错。

### LeRobot v3.0

[原生 LeRobot v3.0](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) 通过元数据管理共享 Parquet 和视频文件中的任务边界。已有上面的目录可直接训练。原生数据集先用 [export_lerobot](../ora/training/export_lerobot.py) 导出到新目录。导出工具调用官方 `LeRobotDataset`，读取本地数据集。LeRobot 和训练环境的 PyTorch 版本要求不同，请使用独立环境。以下命令在仓库根目录执行。

```bash
uv venv .venv-export --python 3.12
uv pip install --python .venv-export/bin/python --torch-backend cpu \
    lerobot==0.4.4 torch==2.8.0 torchvision==0.23.0 torchcodec==0.7.0 scipy
HF_HUB_OFFLINE=1 .venv-export/bin/python -m ora.training.export_lerobot \
    --root /data/lerobot-v3 --output /data/ora-episodes --action-format absolute-eef \
    --camera-keys observation.images.head observation.images.left_wrist observation.images.right_wrist
```

`--root` 应包含 `meta/info.json`，`--output` 必须是尚不存在的目录。根据源数据实际列名设置三路相机键，顺序为头部、左腕、右腕。状态列必须是上述 20 维 `observation.state`，动作列为 `action`。选择与录制语义一致的 `--action-format`。

| 模式 | 源数据的动作含义 | 采样方式 |
| --- | --- | --- |
| `absolute-eef` | 30 Hz，每帧 20 维双臂绝对末端目标 | 默认每 5 帧采一次。从当前任务取 `t+5` 到 `t+9` 的目标，统一转换到相对于 `t` 实测位姿的动作块。尾部不足 5 个完整未来目标的帧不作为决策起点，不跨任务补齐。 |
| `raw` | 每帧已经有按 Ora 约定计算的 5×20 相对动作块 | 默认逐帧写入 `raw_actions` |
| `codes` | 每帧已经有 5 个本地整数动作码 | 默认逐帧写入 `actions` |

可用 `--stride` 设置决策采样间隔。导出仅保留选中的帧和原始帧号，首条任务文本写入 `task`，采样时检测到任务文本变化则写入 `instruction`。源数据中选中帧的非空字符串列 `reasoning` 和 `answer` 会随帧保留。只有推理时同轮接动作，存在回复时同轮接回复并省略动作。若关键标注不在默认采样点上，可设 `--stride 1` 密集导出后再筛选。导出不会把关节角转换成末端位姿，也不会自动推断推理、回复或任务成功。请根据日志补标 `trajectory.jsonl`。回复步骤用 `reasoning` 和 `answer` 替换动作，确认完成的最后一步用 `done` 替换动作。训练时把 `data` 改成 `/data/ora-episodes`。

### 单文件轨迹

以下 JSONL 是本仓库的训练接口，按 [Ora 官网](https://ora-omni.github.io/)展示的交互方式组织。每行包含初始指令 `task` 和非空的 `steps` 数组，可用 `episode_id` 追踪样本。

下面省略图像和状态，展示用户临时更换目标时的标注。

```jsonl
{"episode_id":"switch","task":"指向蓝碗。","steps":[{"observation":"蓝碗在右，黄碗在左。","reasoning":"目标蓝碗在右侧。","actions":[10,33,712,98,178]},{"observation":"夹爪居中。","actions":[55,21,95,1102,301]},{"observation":"夹爪正在向右移动。","instruction":"换成黄碗。","reasoning":"新目标在左侧，需要改变方向。","answer":"好的，改指黄碗。"},{"observation":"夹爪还在桌面上方。","actions":[314,912,270,11,4]},{"observation":"夹爪已经指向黄碗。","done":true}]}
```

| 步骤 | 本步新增的输入 | 本步训练目标 |
| --- | --- | --- |
| 1 | 首帧观测和初始指令 | `reasoning` 判断方位，同轮用 `actions` 开始移动 |
| 2 | 夹爪居中 | 根据第一步的判断输出动作块 |
| 3 | 夹爪右移和用户的新指令 | 结合已执行动作重新判断方向，可附一句回复 |
| 4 | 最新夹爪位置 | 结合前面三步的观测、推理、动作和改令输出新动作块 |
| 5 | 夹爪已指向黄碗 | 输出任务结束标记 |

### 观测与决策字段

每步至少提供一种输入。真实机器人数据应将同一时刻的多路图像、状态和新指令对齐，动作标签对应这次观测之后要执行的动作。

- `images` 按部署时的相机顺序写成对象，如 `{"top":"top/001.jpg","wrist":"wrist/001.jpg"}`。路径相对 JSONL 所在目录解析。
- `state_bins` 包含 20 个 0 到 255 的整数。先用匹配的统计量归一化，再用策略配套的状态分词器离散化。加载器将每个值补齐到三位。
- `observation` 只描述当前可见的信息。`task` 在首步插入一次，中途新增的指令写在当步的 `instruction`。不要提前写入后续指令或结果。

每次观测对应一条助手消息。允许四种组合，分别是推理后回复、推理后执行动作、直接执行动作和 `done: true`。动作可以用 `raw_actions` 或 `actions` 表示。推理结束后，模型在同一轮选择回复或动作。除模板换行外，中间没有结束符、新观测或新的助手消息头。

旧版只有 `reasoning` 的步骤会报错。请根据日志补齐同一轮的回复或动作。如果下一步动作依赖新观测，不能直接将它移到前一步。当前[TRT 推理路由](../ora/inference/trtllm/turn_protocol.py)按首个 token 分流，尚不支持执行推理后同轮生成的动作。

- 在任务开始、夹爪闭合、子任务切换、用户干预或异常恢复等关键节点，用 `reasoning` 写简短判断。在同一步骤里写入回复 `answer` 或动作块（`raw_actions` 或 `actions`）。模板自动添加 `<think>` 和 `</think>`。
- 普通执行步骤直接写动作块，省略 `reasoning`。加载器不处理视频。
- 确认任务完成时在最后一步写 `"done": true`，对应 `<|robot_task_done|>`。未完成的轨迹可以不标结束。
- 某步只作为历史时，保留其决策并加 `"loss": false`。它仍会影响后续决策。每条轨迹至少有一个参与训练的决策。

**SFT** 将整条轨迹编码为一个因果序列。每个启用的助手决策只监督一次，包括决定类型的首 token、推理及其后的回复或动作码，以及文本结束符或任务结束标记。观测、用户指令、消息头、动作和任务结束后的固定分隔符不计算损失。

**GRPO** 对每个启用的决策点分别构造前缀。以上例第 3 步为例，模型能看到前两步的完整历史和“换成黄碗”，看不到第 3 步的标注或之后的帧。第 4 步沿用示范中的第 3 步判断。候选动作不会改变下一帧，训练不会连接仿真器或控制实机。

旧版单轮 [SFT](../examples/training/sft.jsonl)、[GRPO](../examples/training/grpo.jsonl) 和[动作](../examples/training/actions_synthetic.jsonl)文件仍可单独使用。不要与任务轨迹混在同一文件里。只有单轮 GRPO 需要分开训练文本与动作。

### 原始动作与量化动作

SFT 和 GRPO 共用动作加载器。四套 A100 配置都支持 `action_input` 和 `backbone_only`，两项可独立选择。

| `action_input` | 动作字段 | 加载行为 |
| --- | --- | --- |
| `raw` | `raw_actions` | 直接读取未归一化的 5×20 动作块，加载时完成归一化和 FSQ 编码 |
| `codes` | `actions` | 读取 5 个 0 到 4095 的局部动作码，跳过编解码器加载和编码 |
| `auto`（默认） | 两者任选其一 | 按步骤识别，允许不同步骤使用不同格式，同一步不能同时提供两个字段 |

**原始动作的坐标约定**沿用 [Ora-BF16 的动作定义](workflows/trt-inference.md#policy-contract)。以观测时刻 `t` 的实测位姿为锚点，取 `t+5` 到 `t+9` 共五行。每行 20 个数，先左臂再右臂，每臂依次包含位置增量 XYZ、六维旋转增量和夹爪绝对闭合量。旋转满足 `R_goal = delta_R @ R_anchor`。夹爪下标为 9 和 19，0 表示张开，1 表示闭合。原始关节角日志需要先转换到这个末端坐标格式。不要提前归一化，也不要把当前帧之后的动作写进观测。

[原始样例](../examples/training/episodes_raw.jsonl)中，右夹爪闭合量依次为 0.1、0.3、0.5、0.8、1.0。用配套 Ora-BF16 编码器得到[等价动作码样例](../examples/training/episodes_codes.jsonl)中的 `[3, 2121, 3243, 2784, 3711]`。两份样例里，推理和动作都在第一条助手消息中。请勿手动添加词表偏移或结束符。

原始模式会校验检查点的 `norm_stats.json`、`action_tokenizer.pt` 和 `action_tokenizer_stats.json`，各进程加载数据时在 CPU 上分批编码，每个动作块只编码一次，后续各轮训练复用动作码。无需另存量化文件。训练目标仍为离散 token，FSQ 编解码器始终冻结。GRPO 自定义奖励收到的参考动作与预测动作均为局部码。

**仅训练主干**时，设置 `"backbone_only": true` 或添加 `--backbone-only`。此处主干指语言解码器层及其最终归一化层。视觉网络、输入嵌入和输出头全部冻结。启用 LoRA 后只更新主干内允许训练的 PEFT 参数。默认值为 `false`，可用 `--no-backbone-only` 恢复原配置的更新范围。

以下命令分别检查两条输入路径。两种任务都可以互换动作输入格式或切换 LoRA。

```bash
bash scripts/train_ora.sh --config configs/training/sft_lora_a100_80g.json \
    --model "$MODEL" --data examples/training/episodes_raw.jsonl --action-input raw \
    --output outputs/raw-check --max-steps 2

bash scripts/train_ora.sh --config configs/training/grpo_full_a100_80g.json \
    --model "$MODEL" --data examples/training/episodes_codes.jsonl --action-input codes \
    --backbone-only --output outputs/codes-check --max-steps 2
```

### 夹爪闭合时如何标注 reasoning

即使没有新指令，夹爪闭合也可能触发抓取判断。按实测日志把 `reasoning` 对齐到模型作出判断时可见的观测，保留此前的动作和状态变化。闭合命令和实际闭合可能相隔多帧。中间有其他决策时也按原顺序保留。

[示例轨迹](../examples/training/episodes.jsonl)中的 `synthetic-gripper-close` 演示了同一任务里的两次闭合。

| 步骤 | 右夹爪及目标的观测 | 训练目标 |
| --- | --- | --- |
| 1 | 蓝碗在右侧 | `reasoning` 确定位置，紧接 `actions` 靠近 |
| 2 | 夹爪张开，位于碗沿旁 | `actions` 尝试闭合 |
| 3 | 第一次闭合，碗沿在两指外 | `reasoning` 判断空抓，紧接 `actions` 开始重试 |
| 4 | 夹爪仍然闭合 | `actions` 继续张开并调整位置 |
| 5 | 碗沿位于张开的两指之间 | `actions` 再次尝试闭合 |
| 6 | 第二次闭合，手指接触碗沿 | `reasoning` 判断接触，紧接 `actions` 开始提起 |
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

策略和参考模型在同一个前缀下使用相同的生成约束。首个 token 可选推理、动作或结束。采样到动作码后补齐动作块，采样到推理标记后先生成推理，再根据自身输出选择回复或动作。轨迹模式下 `max_new_tokens` 至少为 6，包含 5 个动作码和固定分隔符。组合步骤还需为推理、模板换行和后续回复或完整动作块留足长度。

默认奖励先检查是否需要推理和最终输出类型，选错或生成不完整得零分。推理和回复使用忽略大小写的字符串相似度，动作按相同位置的码命中率打分。组合步骤取推理与后续输出两项分数的均值。结束决策按是否正确结束打分。动作码奖励通常很稀疏，不能代表真实成功率。若 `reward_std` 持续为零，组内没有相对偏好信号。初始 `loss` 接近零时可结合 `grad_norm` 判断是否有梯度。

通过 `--reward my_rewards:score` 加载可导入的函数，返回有限数值，越大越好。轨迹模式下 `row["step_index"]` 从 0 开始，`row["steps"]` 只包含截至当前步骤的记录，最后一项含当前参考决策。预测字典与上述四种组合一致，生成不完整则返回空字典。以下示例在默认奖励上增加少量类型判断分，便于检查模型是否能选择合适的决策类型。

```python
from ora.training.objectives import default_reward


def score(row, prediction):
    target = row["steps"][-1]
    kind = "done" if target.get("done") else "actions" if "actions" in target else "answer"
    matched = kind in prediction and bool(target.get("reasoning")) == bool(prediction.get("reasoning"))
    return 0.1 * float(matched) + 0.9 * default_reward(row, prediction)
```

正式训练可改用解码后的动作误差或独立评估器。旧版单轮文本任务可用 [exact_answer](../examples/training/rewards.py) 读取 `aliases`，该函数不适用于轨迹数据。
