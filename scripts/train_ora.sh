#!/usr/bin/env bash
# Single-node launcher for the Ora BF16 policy. Run from the repository root.
set -euo pipefail
if (( $# < 4 )); then
    echo "Usage: bash scripts/train_ora.sh {lora|sft|grpo} MODEL_DIR DATA.jsonl OUTPUT_DIR [options]" >&2
    exit 2
fi
mode=$1
model=$2
data=$3
output=$4
shift 4
workers=${NPROC_PER_NODE:-$(python -c 'import torch; print(torch.cuda.device_count())')}
if (( workers < 1 )); then
    echo "No CUDA devices visible" >&2
    exit 1
fi
options=()
case "$mode" in
    sft)
        if (( workers < 2 )); then
            echo "Use at least two GPUs for 9B full SFT" >&2
            exit 1
        elif (( workers < 4 )); then
            options+=(--cpu-offload)
        fi ;;
    lora|grpo) ;;
    *) echo "Expected lora, sft or grpo" >&2; exit 2 ;;
esac
export TOKENIZERS_PARALLELISM=false
exec torchrun --standalone --nproc-per-node="$workers" -m ora.training "$mode" \
    --model "$model" --data "$data" --output "$output" "${options[@]}" "$@"
