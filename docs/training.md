# Ora 多卡训练

训练入口使用 Hugging Face 格式的 Ora-BF16 策略。支持单轮文本、单图或多图输入，目标为文本或一组已编码的机器人动作。暂不处理视频、原始关节轨迹和在线仿真环境。请勿传入 FP8、NVFP4 或 DFlash2 权重。

## 准备环境

在仓库根目录执行。沿用项目锁定的 PyTorch、torchvision 和 Transformers，按需安装 PEFT。后续命令在激活的环境中运行，重新执行 uv sync 后需重新安装 PEFT。

```bash
uv sync --locked
source .venv/bin/activate
uv pip install peft==0.19.1
hf download Amazon-FAR/Ora-BF16 --local-dir /data/Ora-BF16
export MODEL=/data/Ora-BF16
export DATA=/data/train.jsonl
```

保留下载目录中的处理器、分词器、动作配置、归一化统计和动作编解码器。每行 JSON 是一个样本。图片路径相对 JSONL 文件解析，按列表顺序放在指令之前。以下编码仅演示格式，实际训练请换成对应观测的标签。

```jsonl
{"prompt":"方块是什么颜色？","images":["cam/001.jpg"],"answer":"红色"}
{"prompt":"拿起红色方块","images":["cam/002.jpg","wrist/002.jpg"],"actions":[21,301,17,4080,993]}
```

每行必须包含非空 prompt 和 answer、actions 两者之一。省略 images 可训练纯文本。使用与该策略配套的动作分词器和归一化统计预先得到局部码，当前 Ora 为 5 个 0 到 4095 的整数。程序核对 action_config.json 和词表并添加偏移。动作提示跳过思考块。监督损失只覆盖目标及结束符，每条样本等权。分布式全量 SFT 要求同一次运行中所有样本都带图，或者全部不带图，以保持视觉分支的参与情况一致。

## 多张 A100 80GB

脚本默认使用本机全部可见 GPU。可用 CUDA_VISIBLE_DEVICES 选择卡，或设置 NPROC_PER_NODE。每卡每次处理一个样本，默认累积 4 次，有效提示数为卡数乘以 4，最后一批可能更小。每轮随机打乱，分布式采样器会补齐尾部。先以独立输出目录试跑，观察峰值显存、主机内存及梯度范数。

```bash
bash scripts/train_ora.sh lora "$MODEL" "$DATA" outputs/check --max-steps 1 --accum 1
bash scripts/train_ora.sh lora "$MODEL" "$DATA" outputs/lora --rank 16 --lr 1e-4 --epochs 2
bash scripts/train_ora.sh sft "$MODEL" "$DATA" outputs/sft --lr 1e-5 --epochs 1
```

- LoRA 用 DDP，每卡一份 BF16 基座，训练语言模型的注意力、线性注意力和 MLP 投影。默认 rank 16，alpha 为 rank 的两倍。
- 全量 SFT 使用 FSDP2 分片、BF16 计算和 FP32 参数及梯度归约。含图时视觉塔也参与训练。建议从 4 至 8 卡开始。2 至 3 卡时脚本自动加 --cpu-offload，更多卡也可手动开启。加载时每个进程先在主机上构造约 36 GB 的 FP32 权重，另需预留导出及卸载空间。卸载会增加主机内存和传输开销。
- 默认启用梯度检查点，长度上限 2048 包括视觉标记和目标。超长会报错。显存不足时先减小输入分辨率与序列长度。这里只给出起始配置，实际容量和速度需在目标机器验证。
- 每 100 次更新保存一次，可用 --save-every 修改。最后保存到输出目录下的 final。请使用新的输出目录。保存的是模型或适配器，不含优化器、随机状态和采样进度。

全量 SFT 的 final 可直接作为下一阶段的模型目录。LoRA 和 GRPO 输出 PEFT 适配器，可先用单进程在 CPU 上合并到对应基座。

```bash
python -m ora.training merge --model "$MODEL" --adapter outputs/lora/final --output outputs/merged
```

## GRPO

可将下面的基座换成原始 BF16 策略或合并后的目录。

```bash
bash scripts/train_ora.sh grpo outputs/sft/final "$DATA" outputs/grpo \
    --group-size 4 --max-new-tokens 64 --beta 0.04 --lr 5e-6 --accum 2
```

每个进程为每条提示顺序采样一组候选，组内标准化奖励。每组只用于一次策略更新，更新前采样策略与当前策略相同，概率比在该点为 1，裁剪不生效。通过禁用 LoRA 获取冻结参考策略的对数概率。设 --beta 0 可关闭 KL 项。文本生成限于语言词表，动作生成限于动作词表并按固定长度采样。

默认文本奖励采用忽略大小写的字符串相似度，动作奖励用逐位置命中比例。这两种奖励适合检查流程。动作编码命中可能很稀疏，不能衡量机器人执行成功率。若 reward_std 持续为零，组内没有相对偏好信号。初始 loss 接近零也可能有非零梯度，结合 grad_norm 判断。

通过 --reward my_rewards:score 加载可导入的 Python 函数，每个进程独立调用。输入为原始行字典和预测文本或局部动作码列表，返回有限数值，越大越好。例如在根目录 my_rewards.py 中为纯文本短答案编写评分函数。

```python
def score(row, prediction):
    accepted = [row["answer"], *row.get("aliases", [])]
    return float(prediction.strip().casefold() in {s.strip().casefold() for s in accepted})
```

使用自定义奖励时仍按上述数据格式提供目标。机器人任务建议用离线解码后的轨迹误差或仿真结果评分。训练和评估均不会自动控制实机。
