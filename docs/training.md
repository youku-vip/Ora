# Ora 多卡训练

训练入口使用 Hugging Face 格式的 Ora-BF16 策略。支持单轮文本、单图或多图输入，目标为文本或一组已编码的机器人动作。暂不处理视频、原始关节轨迹和在线仿真环境。请勿传入 FP8、NVFP4 或 DFlash2 权重。

| 运行模式 | 训练框架 | 多卡策略 |
| --- | --- | --- |
| lora | TRL SFTTrainer + PEFT LoraConfig | Accelerate DDP |
| sft | TRL SFTTrainer 全量微调 | Accelerate FSDP2 |
| grpo | TRL GRPOTrainer + PEFT LoraConfig | Accelerate DDP |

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

每行必须包含非空 prompt 和 answer、actions 两者之一。省略 images 可训练纯文本。使用与该策略配套的动作分词器和归一化统计预先得到局部码，当前 Ora 为 5 个 0 到 4095 的整数。程序核对 action_config.json 和词表并添加偏移。动作提示跳过思考块。监督损失只覆盖目标及结束符。分布式全量 SFT 要求同一次运行中所有样本都带图，或者全部不带图，以保持视觉分支的参与情况一致。

## 多张 A100 80GB

脚本默认使用本机全部可见 GPU。可用 CUDA_VISIBLE_DEVICES 选择卡，或设置 NPROC_PER_NODE。监督训练时每卡每次处理一个样本，默认累积 4 次，有效提示数为卡数乘以 4，最后一批可能更小。每轮随机打乱，分布式采样器会补齐尾部。先以独立输出目录试跑，观察峰值显存、主机内存及梯度范数。

```bash
bash scripts/train_ora.sh lora "$MODEL" "$DATA" outputs/check --max-steps 1 --accum 1
bash scripts/train_ora.sh lora "$MODEL" "$DATA" outputs/lora --rank 16 --lr 1e-4 --epochs 2
bash scripts/train_ora.sh sft "$MODEL" "$DATA" outputs/sft --lr 1e-5 --epochs 1
```

- LoRA 用 DDP，每卡一份 BF16 基座，训练语言模型的注意力、线性注意力和 MLP 投影。默认 rank 16，alpha 为 rank 的两倍。
- 全量 SFT 使用 FSDP2 分片、BF16 计算和 FP32 主参数。含图时视觉塔也参与训练。建议从 4 至 8 卡开始。2 至 3 卡时脚本自动加 --cpu-offload，更多卡也可手动开启。加载时每个进程先在主机上构造约 36 GB 的 FP32 权重，另需预留导出及卸载空间。卸载会增加主机内存和传输开销。
- 默认启用梯度检查点，长度上限 2048 包括视觉标记和目标。超长会报错。显存不足时先减小输入分辨率与序列长度。这里只给出起始配置，实际容量和速度需在目标机器验证。
- 每 100 次更新保存一次，可用 --save-every 修改。最后保存到输出目录下的 final。请使用新的输出目录。Trainer 的 checkpoint 只保存模型和相关元数据，不含优化器和随机状态。全量训练的 final 会另外保留 Ora 动作配置及编解码器文件，请用 final 目录衔接下一阶段。

全量 SFT 的 final 可直接作为下一阶段的模型目录。LoRA 和 GRPO 输出 PEFT 适配器，可先用单进程在 CPU 上合并到对应基座。

```bash
python -m ora.training merge --model "$MODEL" --adapter outputs/lora/final --output outputs/merged
```

## LoRA 配置

lora 和 grpo 都支持 [PEFT 配置文件](../configs/training/lora.json)。优先级从高到低为命令行、JSON、内置默认值。只改 rank 时，JSON 中显式指定的 alpha 保持原值。全量 sft 不加载适配器，需要参数高效监督微调时用 lora 模式。

```bash
bash scripts/train_ora.sh lora "$MODEL" "$DATA" outputs/lora-custom \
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

JSON 还可设置 rank_pattern、alpha_pattern、exclude_modules 和 modules_to_save。后者会额外训练并保存完整模块，请留意显存。训练后在 final/adapter_config.json 核对 PEFT 实际参数。GRPO 要求 bias 为 none 且 lora_dropout 为 0，以便禁用适配器时保留冻结的参考策略，并使采样与评分一致。

## GRPO

请把文本和动作样本拆成两个 JSONL 文件，分别训练。每次运行使用一种输出词表。下面以动作任务为例，也可将基座换成原始 BF16 策略或合并后的目录。

```bash
bash scripts/train_ora.sh grpo outputs/sft/final /data/actions.jsonl outputs/grpo \
    --lora-config configs/training/lora.json \
    --group-size 4 --max-new-tokens 64 --beta 0.04 --lr 5e-6 --accum 2
```

TRL 负责组内采样、跨卡汇总奖励、优势标准化、裁剪和 KL 正则化。设置 --beta 0 可关闭 KL 项。每卡每个微步处理一条候选。全局生成批量取卡数与组大小的最小公倍数，数据量至少覆盖一个生成批次。例如 8 卡、组大小 4 时，每批需要至少 2 条提示。--accum 控制梯度累积的微步数。

策略和冻结参考模型使用相同的输出词表限制。文本生成受 --max-new-tokens 限制，动作生成固定为动作块长度。动作没有额外的 EOS，TRL 可能将其统计为达到长度上限，因此动作训练保留这些样本的损失。

默认文本奖励采用忽略大小写的字符串相似度，动作奖励用逐位置命中比例。这两种奖励适合检查流程。动作编码命中可能很稀疏，不能衡量机器人执行成功率。若 reward_std 持续为零，组内没有相对偏好信号。初始 loss 接近零也可能有非零梯度，结合 grad_norm 判断。

通过 --reward my_rewards:score 加载可导入的 Python 函数，每个进程独立调用。输入为原始行字典和预测文本或局部动作码列表，返回有限数值，越大越好。例如在根目录 my_rewards.py 中为纯文本短答案编写评分函数。

```python
def score(row, prediction):
    accepted = [row["answer"], *row.get("aliases", [])]
    return float(prediction.strip().casefold() in {s.strip().casefold() for s in accepted})
```

使用自定义奖励时仍按上述数据格式提供目标。机器人任务建议用离线解码后的轨迹误差或仿真结果评分。训练和评估均不会自动控制实机。
