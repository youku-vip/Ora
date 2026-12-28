#!/usr/bin/env bash
# Single-node launcher for the Ora BF16 policy. Run from the repository root.
set -euo pipefail
case "${1:-}" in
    --config|--config=*) ;;
    sft|lora|grpo)
        if (( $# >= 4 )) && [[ "$2" != --* ]]; then
            mode=$1 model=$2 data=$3 output=$4
            shift 4
            set -- "$mode" --model "$model" --data "$data" --output "$output" "$@"
        fi ;;
    *)
        echo "Usage: bash scripts/train_ora.sh --config FILE [options]" >&2
        echo "       bash scripts/train_ora.sh {lora|sft|grpo} MODEL_DIR DATA.jsonl OUTPUT_DIR [options]" >&2
        exit 2 ;;
esac
workers=${NPROC_PER_NODE:-$(python -c 'import torch; print(torch.cuda.device_count())')}
if (( workers < 1 )); then
    echo "No CUDA devices visible" >&2
    exit 1
fi
export TOKENIZERS_PARALLELISM=false
exec torchrun --standalone --nproc-per-node="$workers" -m ora.training "$@"
