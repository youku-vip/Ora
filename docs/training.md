# Ora 多卡训练

使用 Hugging Face 格式的 Ora-BF16 策略。SFT 和 GRPO 共用一份按时间排列的任务轨迹。每条任务独立累积上下文，任务开始时给出目标，后续逐步追加相机帧、机器人状态、新指令和模型决策。请勿传入 FP8、NVFP4 或 DFlash2 权重。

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

### 多个 LeRobot v3 数据集均衡训练

在任意 SFT 或 GRPO 训练配置中将 `data` 换成路径数组即可等权混合，如 `"data": ["/data/cups", "/data/blocks"]`。如需指定各来源的比例与采样方式，可使用如下配置片段。

```json
{
  "data": [
    {"root": "/data/cups", "weight": 2, "stride": 5},
    {"root": "/data/blocks", "weight": 1, "trajectory_root": "/labels/blocks"}
  ]
}
```

每个 `root` 指向独立的 LeRobot v3 原生目录，允许不同数据集使用相同的 episode 编号。每个来源单独读取视频、Parquet、任务表和标注。未指定 `trajectory_root` 时从该数据集根目录下的 episode 文件夹读取标注。多数据集模式请将外置标注目录写在对应来源内。每个来源还可设置 `stride`、`camera_keys`、`action_format` 覆盖全局设置。命令行 `--data` 会将数组整体替换为单一路径。

- 默认 `weight=1`。等权时，每个全局批次各来源的条数最多相差 1。两个来源、8 个位置时各取 4 条，3 个位置时交替分配 2+1 和 1+2。只有一个位置时只能逐批轮换。
- 权重为正整数。上例按 2 比 1 轮询，批次有 6 个位置时取 4+2。无法整分时，剩余配额带到后续批次。权重控制样本频次，不保证各来源 token 数或损失贡献相同。
- SFT 按全局微批中的轨迹计数。GRPO 按一次生成的独立提示位置计数，先混合再生成完整候选组。序列并行副本只计一次。8 卡 SP4 每组每次前向处理一条序列，等权双来源时两个组各处理一个来源。GRPO 训练时可能重复使用同一批候选。
- 先按来源和长度组织样本，再按比例混合。不同来源长度差异很大时优先保证比例。动态 Token 预算仍生效。较小来源会循环采样，直到各来源至少遍历一次并补齐尾批。数据量或权重悬殊时，一个 epoch 可能很长，可用 `max_steps` 控制更新次数。
- 各数据集按各自原始帧率读取，保持 t+5 到 t+9 动作窗口。建议先检查各数据集的相机顺序、机器人状态、动作单位和坐标系是否一致。

仓库提供[双来源 SFT](../configs/training/sft_lora_a100_80g_multi.json) 和[双来源 GRPO](../configs/training/grpo_lora_a100_80g_multi.json) 配置，混合夹爪与红杯示例。以下命令从仓库根目录运行，按需替换模型路径。

```bash
NPROC_PER_NODE=8 bash scripts/train_ora.sh --config configs/training/sft_lora_a100_80g_multi.json --model /data/Ora-BF16 --max-steps 2
NPROC_PER_NODE=8 bash scripts/train_ora.sh --config configs/training/grpo_lora_a100_80g_multi.json --model /data/Ora-BF16 --max-steps 2
```

### LeRobot v3.0

将 `data` 指向含 `meta/info.json` 的[原生数据集根目录](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3)。SFT 和 GRPO 都直接读 Parquet 和共享 MP4，也支持 Parquet 内嵌图像。训练依赖已包含 PyArrow 和 PyAV，无需安装 LeRobot 或生成 JPG、`frames.jsonl`、量化文件。另加的 `trajectory.jsonl` 是 Ora 标注文件。

[完整可运行样例](../examples/training/lerobot_v3)由 LeRobot 0.4.4 生成，包含两条 30 Hz 合成轨迹，每条 16 帧，图像为测试色块。两条轨迹共享一个数据分片和三路视频。请仅用于检查训练流程。

| 样例中的路径 | 含义 |
| --- | --- |
| `meta/info.json`、`meta/stats.json` | LeRobot 的特征、帧率、文件路径格式及统计。训练归一化使用 Ora 检查点的统计。 |
| `meta/tasks.parquet`、`meta/episodes/chunk-000/file-000.parquet` | 任务文本、各 episode 的索引范围、分片编号和视频起止时间 |
| `data/chunk-000/file-000.parquet` | `index`、`episode_index`、`frame_index`、`timestamp`、`task_index`、`observation.state` 和 `action` |
| `videos/observation.images.head/chunk-000/file-000.mp4` | 头部相机。左右腕对应 `observation.images.left_wrist` 和 `observation.images.right_wrist`。 |
| [episode_000000/trajectory.jsonl](../examples/training/lerobot_v3/episode_000000/trajectory.jsonl) | 关闭右夹爪并确认，第 5 帧无需标注 |
| [episode_000001/trajectory.jsonl](../examples/training/lerobot_v3/episode_000001/trajectory.jsonl) | 关闭左夹爪并确认，第 5 帧主动说明动作，重放后从 Parquet 取动作 |

每个 episode 提供一个标注文件。原始数据只读时，可设 `--trajectory-root /data/labels`，文件放在 `/data/labels/episode_000000/trajectory.jsonl` 等位置。任务文本按 `task_index` 查表，选中帧的任务发生变化时追加指令。临时改令可在该帧写 `instruction`。每行按任务内从 0 开始的 `frame_index` 严格递增，可跳号。可选的 `episode_index` 必须与目录一致。共享 MP4 按该 episode 在视频中的起始时间加本帧 `timestamp` 定位，图像在构造训练样本时解码。

**所有动作均从 LeRobot 的 `action` 列采样。** 两个标注文件都省略 `raw_actions` 和 `actions`。`action_input: "raw"` 表示加载器在内存中构造未归一化的动作块，再用检查点的 FSQ 编码，无需把动作写入 JSONL。

例如，下表为第一个任务第 5 帧的 Parquet 数据，浮点数已四舍五入。第二个任务的 `frame_index` 重新从 0 开始，使用独立的历史上下文。

| 列 | 示例值 |
| --- | --- |
| `index`、`episode_index`、`frame_index` | `5`、`0`、`5` |
| `timestamp`、`task_index` | `0.166667` 秒、`0` |
| `observation.state` | `[0,0,0,1,0,0,0,1,0,0,0,0,0,1,0,0,0,1,0,0.1]` |
| `action` | `[0,0,0,1,0,0,0,1,0,0,0,0,0,1,0,0,0,1,0,0.1]` |

合成样例里两列的数值恰好相同。真实数据应分别记录实测状态和控制目标。

### 不同控制频率下的动作窗口

SFT、GRPO 和可选导出器从 `meta/info.json` 读取正数 `fps`。每行对应一个控制周期，图像、状态与动作须同步。使用 `absolute-eef` 或让 `auto` 识别 20 维动作，无需额外频率参数。固定取原始帧 `t+5` 至 `t+9`，不插值、不重采样。以第 40 帧为例，预测目标始终为第 45、46、47、48、49 帧，位姿均相对第 40 帧实测状态计算。

| 数据频率 | 预测时间范围 | 默认每 5 帧采样一次观测的间隔 |
| --- | --- | --- |
| 10 Hz | 500–900 ms | 500 ms |
| 20 Hz | 250–450 ms | 250 ms |
| 30 Hz | 166.7–300 ms | 166.7 ms |
| 60 Hz | 83.3–150 ms | 83.3 ms |

`lerobot_stride` 只决定常规观测间隔。标注仍使用原始帧号，重放时动作窗口不前移。已分块的 `raw` 和 `codes` 不会再次偏移。请勿只修改元数据来模拟另一种频率。若相机与控制频率不同，需先保证每行与控制周期对齐。训练不会向提示词加入频率，也不会修改部署控制器。建议按部署频率选择示范，单独验证不同频率下的动作量化误差与执行效果。

### 按 epoch 改变采样偏移

将以下字段合入 SFT 或 GRPO 配置。四份 A100 配置默认使用 `cycle`，默认只训练一轮。要走完步长为 5 的完整周期，需训练 5 个 epoch，且不要让 `max_steps` 提前终止训练。

```json
{
  "lerobot_stride": 5,
  "lerobot_sampling_strategy": "cycle",
  "lerobot_sampling_seed": 42,
  "epochs": 5
}
```

| 策略 | 偏移 d |
| --- | --- |
| `fixed` | 始终为 0，复现原始标注时刻 |
| `random` | 每个 episode 在每个 epoch 独立抽取 0 到 stride−1，允许重复 |
| `cycle` | 每个周期遍历所有偏移一次。首轮为 0，随后打乱剩余偏移，之后各周期重新打乱 |

可用 `--lerobot-sampling-strategy random --lerobot-sampling-seed 7` 覆盖 JSON。偏移由种子、episode 编号和 epoch 决定，与进程编号和 batch 顺序无关。每个 epoch 开始时重新选帧并编码动作，单次优化更新不改变偏移。`stride=1`、纯 `sidecar`、单文件及可编辑图片目录不改变采样位置。

**标注不会因偏移被过滤。** 常规观测为 d、d+stride、d+2×stride 等。自主推理、单独的主动回复、用户问答和 done 均按原帧号加 d 移动。每条记录的 instruction、reasoning、answer、source、重放设置和 loss 标记一起移动，不在原帧重复标注。新帧的三路图像和状态用于文本回合及其重放动作，初始任务在第一条选中观测输入一次。原始 JSONL 不变。

| 第 130 帧有自主 reasoning | 附近常规观测 | 推理及重放帧 | 动作目标 |
| --- | --- | --- | --- |
| d=0 | 125、130、135 | 130 | 135～139 |
| d=1 | 126、131、136 | 131 | 136～140 |
| d=4 | 129、134、139 | 134 | 139～143 |

以红杯示例为例，步长为 5，偏移为 1 时，各事件按下表对齐。

| 事件 | 原始帧 | 本轮帧 | 默认训练目标 |
| --- | --- | --- | --- |
| 自主说明闭爪 | 90 | 91 | 回复后重放第 91 帧，预测 96～100 帧动作 |
| 用户询问进度 | 180 | 181 | 问题和回复一起移动，不重放 |
| 自主说明放置 | 240 | 241 | 回复后重放第 241 帧，预测 246～250 帧动作 |
| 完成 | 300 | 296 | 第 301 帧越界，使用本轮最后一个有效采样点，仅训练完成标记 |

**末帧完成标注可能提前。** 当 `done` 的目标帧越界时，取当前采样网格内最后一帧。若候选帧不存在、跨任务、与前一条标注重合或早于该标注，则保留原帧。请确认候选帧已能观察到任务完成。推荐在标注完成后继续录制至少 `stride-1` 帧真实完成状态，或使用 `fixed` 保持精确时刻。对齐后的 done 只出现一次，后续帧不再作为决策起点。

相邻标注可一起移动。若移动会改变事件顺序、跨任务、使普通标注越界或让需要动作的回合缺少完整窗口，该标注保留原帧。纯文本问答无需未来动作窗口。显式给出 `actions` 或 `raw_actions` 的记录固定在原帧。原始数据文件保持不变。

偏移可能改变有效回合数，需给 `max_length` 留余量。TRL 的 GRPO 采样器在初始化时固定长度，因此按每个 episode 可用回合数的最大值求和，较短的轮次按种子重复抽取已有提示词索引补齐。历史内不会插入重复回合，也不会填充动作。SFT 仍按整条 episode 训练。

### 红杯抓放与自动重放

[完整的红杯数据集](../examples/training/lerobot_v3_cup)按 LeRobot v3.0 存储，含 301 帧合成数据、三路示意视频、任务表、状态和动作。它用于检查数据流程，不能用来评估抓取能力。初始任务“将桌面右侧的红色杯子放入收纳盒。”只在任务表中写一次。[全部标注](../examples/training/lerobot_v3_cup/episode_000000/trajectory.jsonl)如下。

```jsonl
{"frame_index":0,"reasoning":"<think>目标是桌面右侧的红色杯子。</think>","answer":"我会使用右手抓取杯子。"}
{"frame_index":90,"answer":"我会闭合右侧夹爪。"}
{"frame_index":120,"reasoning":"<think>杯子已经稳定夹持。</think>","answer":"我会慢慢提起杯子。"}
{"frame_index":180,"instruction":"你现在在做什么？","answer":"我正在搬运杯子。"}
{"frame_index":240,"answer":"我会将杯子放入收纳盒。"}
{"frame_index":300,"done":true}
```

| 帧号 | 默认来源 | 训练回合 |
| --- | --- | --- |
| 0、120 | `autonomous` | 同一回合输出推理和公开说明，随后重放三路图像和状态，新回合预测动作 |
| 90、240 | `autonomous` | 空思考块后输出说明，重放后预测动作 |
| 180 | `user_chat` | 回复用户一次，不采样该帧的动作。下个采样点继续使用新观测 |
| 300 | 结束 | 只预测完成标记 |

把以下字段合入任意一份 SFT 或 GRPO 的 A100 配置。也可以在下文两阶段命令里把数据路径换成 `examples/training/lerobot_v3_cup`，将步长改为 30、上下文长度改为 6144。此处用稀疏采样检查流程，另有 30、60、150、210、270 五个常规动作，共 5 个文本、9 个动作、1 个结束回合。正式训练按实际采样密度调整上下文预算，绝对动作默认步长为 5。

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

**判定顺序**

1. 只有包含 `reasoning` 或 `answer` 的标注参与重放。普通动作、只有新指令的动作帧和 `done` 不受策略影响。`text_only: true` 或 `enable_thinking: false` 只训练文本，强制重放会报错。
2. 逐帧 `replay_action: true/false` 优先级最高。没写时，`replay_policy` 的 `always` 或 `never` 统一开启或关闭可重放文本的动作采样。
3. 默认 `auto` 优先使用手填的 `source`。省略时，去掉首尾空白后有 `instruction` 视作 `user_chat`，否则视作 `autonomous`。初始任务不算临时指令。任务表变更而标注未写指令时，加载器自动追加新任务并标为 `task_prompt`。
4. `autonomous` 和 `task_prompt` 使用 `replay_autonomous_text`，默认开启。`user_chat` 和 `user_instruction` 使用 `replay_user_reply`，默认关闭。`source` 只作元数据，不会写入提示词。命令行可用 `--replay-policy never`、`--no-replay-autonomous-text` 或 `--replay-user-reply` 覆盖配置文件。

以下是替换原标注的三个例子，分别演示立即执行新任务、主动询问后等待、用户回复后继续使用同一观测。不要在同一帧追加第二行。

```jsonl
{"frame_index":90,"instruction":"现在闭爪。","source":"task_prompt","answer":"开始闭爪。"}
{"frame_index":120,"answer":"请确认抓取位置。","replay_action":false}
{"frame_index":180,"instruction":"请继续。","answer":"继续搬运。","replay_action":true}
```

**迁移旧数据**时请复核没有 `instruction` 的 `answer`。以前默认只训练回复，现在默认还训练同帧动作。若日志显示下一动作依赖新观测，或本帧只有结束确认，请设 `replay_action: false`。若要求重放但缺少完整动作窗口，需要提供真实动作块。显式动作与禁用重放冲突时会报错。`sidecar` 不会自动从 Parquet 补动作。自动判断是标注约定，有实测重放信息时优先按记录覆盖。

### 共享分片的夹爪示例

第一条任务为 `Close the right gripper and confirm.`，以下是 `episode_000000/trajectory.jsonl` 的全部内容。

```jsonl
{"frame_index":0,"reasoning":"<think>Only the right gripper should close.</think>","answer":"I will close the right gripper."}
{"frame_index":10,"reasoning":"<think>The right gripper is closed.</think>","answer":"The right gripper is closed.","replay_action":false}
{"frame_index":15,"done":true}
```

| 帧 | 训练目标 |
| --- | --- |
| 0 | 先推理并说明下一步，结束文本回合后重放第 0 帧的图像和状态，在新回合预测动作。动作来自第 5 至 9 帧的 `action`，右夹爪闭合量依次为 0.1、0.3、0.5、0.8、1。 |
| 5 | 没有标注行，使用原生 `action` 第 10 至 14 帧构造动作块。 |
| 10 | 观察到夹爪闭合，推理后直接回复 `answer`，该轮不再附加动作。 |
| 15 | 单独输出任务完成标记。不能在此之后继续标注。 |

第二条任务为 `Close the left gripper and confirm.`，以下是 `episode_000001/trajectory.jsonl` 的全部内容。第 5 帧用空思考块加动作说明，随后重放这一帧，单独预测第 10 至 14 帧的动作。第 10 帧模拟用户关闭思考后提问。

```jsonl
{"frame_index":0,"reasoning":"<think>Only the left gripper should close.</think>"}
{"frame_index":5,"answer":"I will keep closing the left gripper."}
{"frame_index":10,"instruction":"Is the left gripper closed?","enable_thinking":false,"answer":"The left gripper is closed."}
{"frame_index":15,"done":true}
```

#### 什么时候标 reasoning 和 answer

[官方仿真入口](https://huggingface.co/spaces/Amazon-FAR/Ora)可用于观察交互。回合边界依据[首 token 路由](../ora/inference/trtllm/turn_protocol.py)、[流式推理后端](../ora/inference/streaming/trt_backend.py)和[同步仿真重放](playground.md#headless-abc-and-reasoning-suites)。下表是本仓库的标注建议。官方没有在这些接口中规定每次闭爪或每隔几帧必须推理，采样间隔也不会触发思考。

| 当帧可见的事件 | 标注字段 | 训练时如何处理 |
| --- | --- | --- |
| 常规移动、持续夹持、沿已确定的轨迹搬运 | 普通采样点可不写 | 仅动作 |
| 需要选目标、决定抓取点、应对改令或切换子任务 | `reasoning` | 文本回合结束后重放同帧，另起动作回合 |
| 闭爪后需要判断接触、空抓或滑落，随后重试或提起 | `reasoning` | 只用当帧已有证据。闭爪指令本身不能证明抓取成功 |
| 只有判断，后续动作依赖新观测或该帧没有动作 | `reasoning` 和 `text_only: true` | 单独结束文本回合，跳过该帧动作采样 |
| 自主说明接下来如何抓、交接或放置，紧接着在同一采集帧上执行 | `answer`，有推理时加 `reasoning` | 文本回合先结束。重放图像和状态，另起动作回合 |
| 用户询问进度、需要澄清目标、请求协助或要求完成后告知 | `instruction` 和 `answer`，按需加 `reasoning` | 同一文本回合先判断再回复，不生成动作 |
| 有回复但没有推理内容 | `answer` | 默认生成空思考块后回复。只有操作员明确关闭思考时才加 `enable_thinking: false`，此时由输入预填空块，仅监督回复与结束符 |
| 任务已确认完成 | 仅 `done: true` | 单独的任务完成标记。需要通知用户时先在较早的帧回复 |

推荐写 `<think>判断</think>`。纯文本和旧版重复起始标签也会规范为一对标签。`answer` 保存 `</think>` 之后的公开文本，包括主动叙述动作计划。没有用户提问也可能有 `answer`。空思考块可省略 `reasoning` 或填 `"<think></think>"`。不要据此关闭思考开关。

上述采样策略用于原生 LeRobot 数据。单文件或可编辑目录没有原生动作列，重放需提供实际动作块，有 `answer` 时同时设置 `replay_action: true`。普通纯动作任务可以保留空标注文件。每个采样间隔外的标注帧也会保留。`loss: false` 使该条记录展开的所有回合仅作为历史。

第一条轨迹实际有 5 个助手回合，第二条有 6 个。第一个样例的回合顺序如下，省略具体视觉和动作 token，换行由模板生成。

| 回合 | 用户侧输入 | 助手侧输出 |
| --- | --- | --- |
| 1 | 第 0 帧观测和初始任务 | `<think>Only the right gripper should close.</think>I will close the right gripper.<\|im_end\|>` |
| 2 | 重放第 0 帧观测，不重复任务或新指令 | 5 个动作码 |
| 3 | 第 5 帧观测 | 5 个动作码 |
| 4 | 第 10 帧观测 | `<think>The right gripper is closed.</think>The right gripper is closed.<\|im_end\|>` |
| 5 | 第 15 帧观测 | `<\|robot_task_done\|>` |

每个回合都有独立的助手消息头。动作回合不能以 `<think>` 开始。实际控制时若下一次观测已经变化，请在原帧标 `text_only: true`，将动作保留在真正的决策帧。

在四套 A100 配置中均可添加或修改以下字段。默认按头部、左腕、右腕顺序读取三路图像。若数据集的列名不同，按此顺序修改 `lerobot_camera_keys`。路径相对于启动目录。

```json
{
  "data": "examples/training/lerobot_v3",
  "lerobot_camera_keys": ["observation.images.head", "observation.images.left_wrist", "observation.images.right_wrist"],
  "lerobot_action_format": "absolute-eef",
  "lerobot_stride": 5,
  "action_input": "raw",
  "image_max_pixels": 65536,
  "max_length": 2048
}
```

所有模式都需要符合 Ora 约定的 20 维双臂绝对末端实测状态 `observation.state`。每臂依次为 XYZ、Rot6D、夹爪绝对闭合量，先左后右。请核对物理含义，加载器无法根据维度区分末端位姿和关节角。

| `lerobot_action_format` | 原生 `action` | 默认采样 |
| --- | --- | --- |
| `absolute-eef` | 原始控制频率的 20 维绝对末端目标，以观测 `t` 为锚点取同一任务内 `t+5` 至 `t+9`，转换为 5×20 的相对 `raw_actions` | 每 5 帧 |
| `raw` | 已按上述约定计算的 5×20 未归一化相对动作块 | 每帧 |
| `codes` | 5 个本地动作码，可配合 `action_input: "codes"` 和 `backbone_only: true` | 每帧 |
| `sidecar` | 忽略原生动作列，每个标注帧显式提供 `raw_actions`、`actions`、推理加回复或 `done` | 仅标注帧 |
| `auto`（默认） | 按上述三种形状匹配，其他形状或没有动作列时采用 `sidecar` | 随所选模式 |

显式标注优先于原生动作列。每步只能选择一种输出。改变 `lerobot_stride` 只改变采样间隔，动作预测窗口固定。未标注的尾帧如果缺少完整动作窗口会跳过，已标注的尾帧必须补齐输出。不会跨任务取动作或复制末帧填充。长任务需根据实际上下文长度调整采样间隔、图像像素和 `max_length`，超长会报错。原始动作在加载时用冻结的 FSQ 编码，详见[动作坐标与归一化](#原始动作与量化动作)。

以下命令用同一份原生数据做两步 SFT，合并适配器后做两步离线 GRPO。全量训练可选用对应的 `*_full_a100_80g.json`，直接把 SFT 的 `final` 作为 GRPO 基座，跳过适配器合并。

```bash
DATA=examples/training/lerobot_v3
args=(--data "$DATA" --lerobot-action-format absolute-eef --lerobot-stride 5 --action-input raw --image-max-pixels 65536 --max-length 2048)
bash scripts/train_ora.sh --config configs/training/sft_lora_a100_80g.json \
    --model "$MODEL" "${args[@]}" --output outputs/v3-sft --max-steps 2
python -m ora.training merge --model "$MODEL" --adapter outputs/v3-sft/final --output outputs/v3-merged
bash scripts/train_ora.sh --config configs/training/grpo_lora_a100_80g.json \
    --model outputs/v3-merged "${args[@]}" --output outputs/v3-grpo --max-steps 2
python -m ora.training merge --model outputs/v3-merged --adapter outputs/v3-grpo/final --output outputs/v3-policy
```

#### 官方仿真实测

在 [Amazon-FAR/Ora](https://huggingface.co/spaces/Amazon-FAR/Ora) 的 `grab_specific_object_from_clutter` 场景中使用种子 0、`abc-sim`、`lockstep`，初始指令为 `grab the yogurt and place it in the box`。下表来自一次完整 MCAP 录制，编号从 0 开始。合成训练样例仅演示格式，与此录制分开。

| 文本回合 turn_id | 当轮内容摘要 | 思考块 | 当轮 → 下一动作的 capture_seq | replay |
| --- | --- | --- | --- | --- |
| 0 | 计划用右手抓取 | 有内容 | 1 → 1 | 是 |
| 7 | 下移、闭合并提起 | 空 | 7 → 7 | 是 |
| 32 | 将酸奶移向左手 | 有内容 | 31 → 31 | 是 |
| 36 | 左手抓稳再松开右手 | 有内容 | 34 → 34 | 是 |
| 56 | 移至盒内并释放 | 空 | 53 → 53 | 是 |
| 94 | 确认已在盒内，准备收臂 | 空 | 90 → 90 | 是 |
| 277 | 回答用户询问酸奶的位置 | 有内容 | 273 → 274 | 否 |

共 343 个路由回合，336 个动作回合和 7 个文本回合。7 次都有公开文本。前 6 次没有用户追问，下一次观测的 `capture_seq`、`frame_ref`、20 维状态均保持不变，且 `replay=true`。人工提问后的下一帧为新采集。本次观察不能推导所有任务或实时模式的固定触发条件。物体已经放进红盒，随后手动暂停，未观察到任务结束标记。

复核时按 `/episode` 中的 `route.turn_id` 连接 `/policy/reasoning` 和 `action_chunk`。文本增量中起始路由标记已被消费，按 `</think>` 分出公开文本。检查 `/policy/observation` 的 `manual`、`observation_seq` 和时间顺序。本次普通观测 277 被拒绝，手动问答和较早动作都使用过观测号 275。仅凭相邻观测号不能判断重放，也不能把它直接当成 LeRobot 帧号。有关帧引用见[录制实现](../ora/playground/mcap_log.py)。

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

[trajectory.jsonl](../examples/training/dataset/episode_000001/trajectory.jsonl) 每行是一个决策。首行提供任务目标，后续新指令写入对应步骤的 `instruction`。以下示例在第一步先推理，再重放同一观测执行动作，第二步观察到夹爪闭合后推理并回复。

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

### 可选导出为可编辑目录

如需逐帧编辑 JPEG，可用 [export_lerobot](../ora/training/export_lerobot.py) 导出到新目录。仅此工具使用官方 `LeRobotDataset`。LeRobot 和训练环境的 PyTorch 版本要求不同，导出时请使用独立环境。以下命令在仓库根目录执行。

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
| `absolute-eef` | 原始控制频率，每帧 20 维双臂绝对末端目标 | 默认每 5 帧采一次。从当前任务取 `t+5` 到 `t+9` 的目标，统一转换到相对于 `t` 实测位姿的动作块。尾部不足 5 个完整未来目标的帧不作为决策起点，不跨任务补齐。 |
| `raw` | 每帧已经有按 Ora 约定计算的 5×20 相对动作块 | 默认逐帧写入 `raw_actions` |
| `codes` | 每帧已经有 5 个本地整数动作码 | 默认逐帧写入 `actions` |

可用 `--stride` 设置决策采样间隔。导出仅保留选中的帧和原始帧号，首条任务文本写入 `task`，采样时检测到任务文本变化则写入 `instruction`。源数据中选中帧的非空字符串列 `reasoning` 和 `answer` 会随帧保留。只有推理时在重放观测后另起动作回合，存在回复时同轮接回复并省略动作。若关键标注不在默认采样点上，可设 `--stride 1` 密集导出后再筛选。导出不会把关节角转换成末端位姿，也不会自动推断推理、回复或任务成功。请根据日志补标 `trajectory.jsonl`。回复步骤用 `reasoning` 和 `answer` 替换动作，确认完成的最后一步用 `done` 替换动作。训练时把 `data` 改成 `/data/ora-episodes`。

### 单文件轨迹

以下 JSONL 是本仓库的训练接口，按 [Ora 官网](https://ora-omni.github.io/)展示的交互方式组织。每行包含初始指令 `task` 和非空的 `steps` 数组，可用 `episode_id` 追踪样本。

下面省略图像和状态，展示用户临时更换目标时的标注。

```jsonl
{"episode_id":"switch","task":"指向蓝碗。","steps":[{"observation":"蓝碗在右，黄碗在左。","reasoning":"目标蓝碗在右侧。","actions":[10,33,712,98,178]},{"observation":"夹爪居中。","actions":[55,21,95,1102,301]},{"observation":"夹爪正在向右移动。","instruction":"换成黄碗。","reasoning":"新目标在左侧，需要改变方向。","answer":"好的，改指黄碗。"},{"observation":"夹爪还在桌面上方。","actions":[314,912,270,11,4]},{"observation":"夹爪已经指向黄碗。","done":true}]}
```

| 步骤 | 本步新增的输入 | 本步训练目标 |
| --- | --- | --- |
| 1 | 首帧观测和初始指令 | `reasoning` 判断方位，重放观测后用 `actions` 开始移动 |
| 2 | 夹爪居中 | 根据第一步的判断输出动作块 |
| 3 | 夹爪右移和用户的新指令 | 结合已执行动作重新判断方向，可附一句回复 |
| 4 | 最新夹爪位置 | 结合前面三步的观测、推理、动作和改令输出新动作块 |
| 5 | 夹爪已指向黄碗 | 输出任务结束标记 |

### 观测与决策字段

每步至少提供一种输入。真实机器人数据应将同一时刻的多路图像、状态和新指令对齐，动作标签对应这次观测之后要执行的动作。

- `images` 按部署时的相机顺序写成对象，如 `{"top":"top/001.jpg","wrist":"wrist/001.jpg"}`。路径相对 JSONL 所在目录解析。
- `state_bins` 包含 20 个 0 到 255 的整数。先用匹配的统计量归一化，再用策略配套的状态分词器离散化。加载器将每个值补齐到三位。
- `observation` 只描述当前可见的信息。`task` 在首步插入一次，中途新增的指令写在当步的 `instruction`。不要提前写入后续指令或结果。

单文件和可编辑目录允许只标推理。源记录中同时出现 `reasoning` 和 `raw_actions` 或 `actions` 时，加载器拆成两个独立回合。重放时保留相机、实测状态和观测描述，沿用相同帧号。初始任务及新增指令只发送一次。若回复与动作对应不同观测，按各自的真实帧号标注。

- 普通执行步骤直接写动作块，省略 `reasoning`。
- 确认任务完成时在最后一步写 `"done": true`，对应 `<|robot_task_done|>`。未完成的轨迹可以不标结束。
- 某步只作为历史时，保留其决策并加 `"loss": false`。它仍会影响后续决策。每条轨迹至少有一个参与训练的决策。

**SFT** 将整条轨迹编码为一个因果序列。每个启用的助手决策只监督一次，包括决定类型的首 token、推理、可选回复或独立的动作码，以及文本结束符或任务结束标记。观测、用户指令、消息头、动作和任务结束后的固定分隔符不计算损失。

**GRPO** 对每个启用的决策点分别构造前缀。以上例第 3 步为例，模型能看到前两步的完整历史和“换成黄碗”，看不到第 3 步的标注或之后的帧。第 4 步沿用示范中的第 3 步判断。候选动作不会改变下一帧，训练不会连接仿真器或控制实机。

旧版单轮 [SFT](../examples/training/sft.jsonl)、[GRPO](../examples/training/grpo.jsonl) 和[动作](../examples/training/actions_synthetic.jsonl)文件仍可单独使用。不要与任务轨迹混在同一文件里。只有单轮 GRPO 需要分开训练文本与动作。

### 原始动作与量化动作

SFT 和 GRPO 共用动作加载器。四套 A100 配置都支持 `action_input` 和 `backbone_only`，两项可独立选择。

| `action_input` | 动作字段 | 加载行为 |
| --- | --- | --- |
| `raw` | `raw_actions` | 直接读取未归一化的 5×20 动作块，加载时完成归一化和 FSQ 编码 |
| `codes` | `actions` | 读取 5 个 0 到 4095 的局部动作码，跳过编码。GRPO 开启物理奖励时仍需解码器 |
| `auto`（默认） | 两者任选其一 | 按步骤识别，允许不同步骤使用不同格式，同一步不能同时提供两个字段 |

**原始动作的坐标约定**沿用 [Ora-BF16 的动作定义](workflows/trt-inference.md#policy-contract)。以观测时刻 `t` 的实测位姿为锚点，取 `t+5` 到 `t+9` 共五行。每行 20 个数，先左臂再右臂，每臂依次包含位置增量 XYZ、六维旋转增量和夹爪绝对闭合量。旋转满足 `R_goal = delta_R @ R_anchor`。夹爪下标为 9 和 19，0 表示张开，1 表示闭合。原始关节角日志需要先转换到这个末端坐标格式。不要提前归一化，也不要把当前帧之后的动作写进观测。

[原始样例](../examples/training/episodes_raw.jsonl)中，右夹爪闭合量依次为 0.1、0.3、0.5、0.8、1.0。用配套 Ora-BF16 编码器得到[等价动作码样例](../examples/training/episodes_codes.jsonl)中的 `[3, 2121, 3243, 2784, 3711]`。两份样例里，第一条助手消息只含推理，第二条只含动作。请勿手动添加词表偏移或结束符。

原始模式会校验检查点的 `norm_stats.json`、`action_tokenizer.pt` 和 `action_tokenizer_stats.json`，各进程加载数据时在 CPU 上分批编码，每次重新采样时编码本轮选中的动作块。无需另存量化文件。训练目标仍为离散 token，FSQ 编解码器始终冻结。GRPO 自定义奖励收到的参考动作与预测动作均为局部码。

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
| 1 | 蓝碗在右侧 | `reasoning` 确定位置，重放后用 `actions` 靠近 |
| 2 | 夹爪张开，位于碗沿旁 | `actions` 尝试闭合 |
| 3 | 第一次闭合，碗沿在两指外 | `reasoning` 判断空抓，重放后用 `actions` 开始重试 |
| 4 | 夹爪仍然闭合 | `actions` 继续张开并调整位置 |
| 5 | 碗沿位于张开的两指之间 | `actions` 再次尝试闭合 |
| 6 | 第二次闭合，手指接触碗沿 | `reasoning` 判断接触，重放后用 `actions` 开始提起 |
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

从以下四套配置选一套。它们面向单机和多机多卡的 Ora 9B BF16，均开启梯度检查点和长度分桶。参数是起点，尚未在 A100 上实测显存和吞吐。

| 训练配置 | 多卡策略 | 学习率 | 梯度累积 | 长度上限 | KL 系数 |
| --- | --- | --- | --- | --- | --- |
| [SFT 全量](../configs/training/sft_full_a100_80g.json) | FSDP2 | 1e-5 | 8 | 8192 | — |
| [SFT LoRA](../configs/training/sft_lora_a100_80g.json) | DDP | 1e-4 | 4 | 8192 | — |
| [GRPO 全量](../configs/training/grpo_full_a100_80g.json) | FSDP2 | 1e-6 | 8 | 8192 | 0 |
| [GRPO LoRA](../configs/training/grpo_lora_a100_80g.json) | DDP | 5e-6 | 4 | 8192 | 0.04 |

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

### 跨卡训练与长度分桶

单机直接运行上面的命令。双机各 4 卡时，在两台机器上执行下面的命令，将地址换成主节点可达的内网地址，第二台设置 `NODE_RANK=1`。各节点使用相同代码、数据、配置和共享输出目录。LoRA 用 DDP 同步梯度，全量用 FSDP2 分片模型状态。普通配置默认 `sequence_parallel_size=1`。单条轨迹超过一张卡的解码器显存预算时，可改用下方 SP4 配置。

```bash
NNODES=2 NODE_RANK=0 MASTER_ADDR=10.0.0.10 MASTER_PORT=29500 NPROC_PER_NODE=4 \
  bash scripts/train_ora.sh --config configs/training/sft_lora_a100_80g.json
```

四套配置均使用 `batching_strategy="length_bucket"`。各卡分摊预处理，按处理器展开后的 token 数分桶，包括历史、多路图像和重放。各进程共享长度，按相同的 seed 和 epoch 生成全局批次计划，保证微步数一致。原有 `fixed`、`cycle`、`random` 帧采样及 t+5 到 t+9 的目标保持不变。动态 SFT 按轮训练时会提前测量各轮长度，确定学习率调度总步数。启动较慢时可设置正数 `max_steps` 按轮按需规划。

| JSON 字段 | 设置与作用 |
| --- | --- |
| `length_bucket_boundaries` | 递增的 token 上界，超过最后一档另分一桶，仍受 `max_length` 限制。 |
| `shuffle_within_bucket`、`shuffle_buckets` | 分别控制桶内洗牌和生成批次后的全局步序洗牌。小桶尾部可能与相邻桶合并。 |
| `distributed_length_balancing` | 按长度从大到小分给当前负载较低且未满的卡。GRPO 优先保持候选组完整。 |
| `dynamic_batch_size` | SFT 预设开启。设为 false 使用固定 `batch_size`，再设 `batching_strategy="standard"` 可恢复框架采样器。 |
| `max_tokens_per_gpu`、`max_batch_size` | SFT 全量为 8192、4，LoRA 为 16384、8。以全局微步最长序列乘每卡最大条数保守估算含 Padding 的开销。 |
| `max_images_per_gpu`、`max_visual_tokens_per_gpu` | 可选的 SFT 每卡图像数、视觉 token 数上限，采用相同保守估算。null 表示不额外限制。 |

SFT 尾批不足卡数时会重复部分尾部样本。单条超过预算会报错。GRPO 固定每卡每微步 1 条候选，按全局顺序每 4 条为一组，可跨卡汇总奖励。末批不足时按完整组补齐。8 卡时每次生成至少需要两个不同的决策点。

`log_batch_metrics` 按 `logging_steps` 汇总实际训练张量。关注 `sequence_length_min/max/mean/p95`、`batch_size_per_gpu`、`valid_tokens`、`supervised_tokens`、`padding_tokens`、`image_count`、`visual_tokens` 和 `tokens_per_second`。`token_utilization` 是有效 token 占总容量的比例，`padding_ratio` 是其补数。`rank_token_imbalance` 先按微步计算各卡最大有效 token 数除以平均数再减 1，随后取区间均值，越接近 0 越均衡。

`log_gpu_memory` 在 CUDA 上报告各卡最大值，单位 GiB。`gpu_memory_allocated_gb` 为当前分配，`gpu_memory_reserved_gb` 为当前保留，`gpu_memory_peak_gb` 为累计分配峰值。先用少量步数试跑，利用率偏低时细化长度桶，显存紧张时先降低每卡预算或图像像素上限。

### 单条长轨迹跨卡训练

下面的预设每 4 卡共同计算一条序列，整条序列上限为 32768 token。该上限是试跑起点，尚未在 A100 上验证峰值显存。

| 训练 | 全量 FSDP2 | LoRA DDP |
| --- | --- | --- |
| SFT | [全量 SP4](../configs/training/sft_full_a100_80g_sp4.json) | [LoRA SP4](../configs/training/sft_lora_a100_80g_sp4.json) |
| GRPO | [全量 SP4](../configs/training/grpo_full_a100_80g_sp4.json) | [LoRA SP4](../configs/training/grpo_lora_a100_80g_sp4.json) |

```bash
NPROC_PER_NODE=4 bash scripts/train_ora.sh --config configs/training/sft_lora_a100_80g_sp4.json --max-steps 2
NPROC_PER_NODE=4 bash scripts/train_ora.sh --config configs/training/grpo_lora_a100_80g_sp4.json --max-steps 2
```

- JSON 的 `sequence_parallel_size` 或命令行 `--sequence-parallel-size` 控制每组卡数，必须整除总进程数、全注意力查询头数和线性注意力键头数。连续编号的卡组成一组，优先选 NVLink 互联的卡。8 卡设为 4 时有两个数据并行组，各处理一条不同的轨迹。
- 设置 `batch_size=1`。开启 SP 后每组每次前向只处理一条序列。动态 SFT 的 `max_tokens_per_gpu` 限制分片长度，例如 30001 个 token 分给四卡时每卡 7501 个位置。末尾补齐位置不参与损失。图像数、视觉 token 限制及 `max_length` 仍按整条计算。
- 模型先计算全局多模态位置，再切分解码器输入。每层通过 All-to-All 将序列分片换成注意力头分片，完整执行因果注意力或卷积与 DeltaNet 递推，再换回本卡的序列分片。历史、重放、帧偏移和动作目标均保留。
- GRPO 每组处理一个提示，依次采样 `group_size` 个候选，组内广播采样结果、同步候选顺序。生成关闭 KV 缓存并逐 token 重算前缀，长回复会明显变慢。策略与参考模型评分也切分序列。Ora 的 token 统计已去除同组副本，TRL 内置计数可能包含副本。
- 视觉编码、初始嵌入、最后汇总的隐藏状态和选定位置的词表输出仍占用每张卡显存。显存不会严格按卡数等比例下降。先用最长样本试跑并查看 `gpu_memory_peak_gb`。视觉侧显存不足时可降低 `image_max_pixels`。

### 配置覆盖与显存

- `mode` 选 `sft` 或 `grpo`。两者都能用 `"use_lora": true` 开启 LoRA，设为 `false` 训练全部参数。命令行对应 `--use-lora` 和 `--no-lora`。开关只切换训练方式，文件中已有的学习率、累积步数和 KL 系数保持原值。建议直接选用匹配的配置。
- 优先级为命令行、训练 JSON、内置默认值。JSON 的 `lora_config` 相对该文件所在目录解析，关闭 LoRA 时不加载。其余相对路径以启动目录为准。原来的位置参数命令仍可用。没有设置开关时，`sft` 默认全量，`grpo` 默认 LoRA，旧的 `lora` 等同于 `sft --use-lora`。
- 固定批量 SFT 每次更新的样本数通常为卡数 × `batch_size` × `accum`。SFT 的 `max_length` 覆盖整条轨迹，GRPO 计算历史、当前观测及 `max_new_tokens` 预算，两者都包含展开后的图像 token。超长会报错，程序不会静默丢弃早期历史。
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

## SFT 分项损失

全量与 LoRA 使用同一套按 token 加权的交叉熵。以下为两套 A100 SFT 预设值，命令行如 `--action-loss-weight 2` 优先于文件。以下数值是实验起点，四项权重全部设为 1 并选择 weighted_tokens 可恢复 token 等权。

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

`loss_normalization` 决定如何调整每个 token 的类别权重。

- `weighted_tokens` 直接使用类别权重，旧配置省略字段时沿用此方式。
- `per_episode` 将每条有正权重目标的样本权重和归一到 1，长短轨迹等权。
- `per_turn` 将每个 token 的权重除以所在助手回合的正权重 token 数。连续的推理和回复属于同一回合，动作等类别仍保留相对权重。

每个梯度累积窗口将有效 token 的交叉熵乘以调整后的权重，求和后除以所有进程的有效权重总和。零权重只关闭该类目标的梯度，分项统计仍保留。混合文本从开头到 `</think>` 归为推理，之后的分隔符、回复和文本结束标记归为回复。仅推理或仅回复时整段归属相应类别，只有回复时包含模型生成的空思考块。预填的空思考块、图像、状态、用户输入、动作与完成回合的结束符、填充及 `loss:false` 均不计入损失。

按 `logging_steps` 输出总 `loss` 和未加权的 `reasoning_loss`、`answer_loss`、`action_loss`、`done_loss`。对应准确率为 `reasoning_accuracy`、`answer_accuracy`、`action_token_accuracy`、`done_accuracy`。SFT 按真实历史预测下一 token，`action_chunk_accuracy` 要求五个码全部正确，`route_accuracy` 检查自主回合首 token 类型。分项按各卡有效计数汇总，当前窗口没有样本的类别不显示。

## GRPO

同一条轨迹可以交替出现推理和动作。以下命令从全量 SFT 导出目录开始训练，也可换成原始 BF16 策略或合并后的目录。

```bash
bash scripts/train_ora.sh grpo outputs/sft_full/final /data/grpo.jsonl outputs/grpo \
    --lora-config configs/training/lora.json \
    --group-size 4 --max-new-tokens 64 --beta 0.04 --lr 5e-6 --accum 2
```

TRL 负责组内采样、跨卡汇总奖励、优势标准化、裁剪和 KL 正则化。全量 GRPO 预设用 `beta=0` 节省参考模型显存。设为正值时 TRL 将额外加载冻结参考模型。LoRA 模式通过禁用适配器计算参考概率。可配置 `temperature`、裁剪参数 `epsilon` 和每批候选的复用次数 `num_iterations`。全局生成批量取（卡数 × `batch_size`）与 `group_size` 的最小公倍数，数据量至少覆盖一个生成批次。例如 8 卡、组大小 4 时，每批需要至少 2 条提示。--accum 控制梯度累积的微步数。

策略和参考模型在同一个前缀下使用相同的生成约束。首个 token 可选推理、动作或结束。采样到动作码后补齐动作块，采样到推理标记后只能继续文本，关闭思考块后可回复或结束。直接回复模式使用预填的空思考块。轨迹模式下 `max_new_tokens` 至少为 6，包含 5 个动作码和固定分隔符。文本回合需为推理、模板换行及可选回复留足长度。

默认奖励配置如下。权重为有限非负数，误差尺度必须为正，支持命令行覆盖，例如 `--rotation-scale-rad 0.2`。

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

预测字段集合必须匹配当前参考回合，包含是否有推理。缺少字段、回合不完整或类型错误时计零分。匹配时，对当前适用项和可选路由奖励取加权平均。分母为零时得零分。单项正权重在归一化中抵消，因此仅增大 done 权重不会提高结束回合在采样中的占比。文本使用忽略大小写的字符串相似度。结束标志精确匹配，重放动作独立评分。

动作码按位置计算命中率。预测码和参考码都用检查点的冻结 FSQ 解码器解码并反归一化，得到相对观测帧的 5×20 动作。物理分项得分为 `exp(-平均误差 / 尺度)`，对双臂及各时间步取平均。四个物理权重都为零时跳过解码。若要恢复原动作码评分，同时保持路由权重为零、动作码权重为正。

| 日志 | 计算方式 |
| --- | --- |
| `position_reward` | XYZ 欧氏距离，单位米 |
| `rotation_reward` | Rot6D 转旋转矩阵后的 SO(3) 测地角，单位弧度 |
| `gripper_reward` | 夹爪闭合量绝对误差 |
| `smoothness_reward` | 两条 XYZ 轨迹二阶差分之间的欧氏距离，按采样步计算 |
| `action_token_reward` | 同位置动作码命中率 |
| `reasoning_reward`、`answer_reward` | 文本相似度 |
| `route_reward`、`done_reward` | 输出字段匹配和结束决策命中 |
| `combined_reward` | 当前窗口逐候选加权得分的均值 |

GRPO 与 SFT 共用准确率名称，GRPO 按实际生成结果统计，文本要求去除首尾空白并忽略大小写后完全匹配，路由要求字段集合匹配。TRL 另行记录策略损失、奖励离散度、裁剪及启用时的 KL。物理奖励衡量与解码示范的接近程度，无法判断实际抓取是否成功。若组内奖励完全一致，模型没有相对偏好信号。

通过 `--reward my_rewards:score` 加载可导入的函数，返回有限数值，越大越好。轨迹模式下 `row["step_index"]` 是展开后从 0 开始的回合索引，原始帧号为 `row["steps"][-1]["frame_index"]`。`row["steps"]` 只包含截至当前步骤的记录，最后一项含当前参考决策。预测字典只包含当前回合的输出字段，生成不完整则返回空字典。自定义函数会替换内置加权奖励及其分项日志。以下示例复用原始动作码和文本评分函数，加入类型判断分。

```python
from ora.training.objectives import default_reward


def score(row, prediction):
    target = row["steps"][-1]
    expected = {k for k in ("reasoning", "answer", "actions", "done") if target.get(k)}
    matched = set(prediction) == expected
    return 0.1 * float(matched) + 0.9 * default_reward(row, prediction)
```

旧版单轮文本任务可用 [exact_answer](../examples/training/rewards.py) 读取 `aliases`，该函数不适用于轨迹数据。
