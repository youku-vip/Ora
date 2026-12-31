#!/usr/bin/env bash
# Single-node or multi-node launcher for the Ora BF16 policy. Run from the repository root.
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
nodes=${NNODES:-1}
if (( nodes == 1 )); then
    launch=(--standalone)
else
    : "${NODE_RANK:?Set the zero-based NODE_RANK on each host}"
    : "${MASTER_ADDR:?Set the address of node zero}"
    if (( nodes < 1 || NODE_RANK < 0 || NODE_RANK >= nodes )); then
        echo "Expected NNODES > 0 and 0 <= NODE_RANK < NNODES" >&2
        exit 2
    fi
    launch=(--nnodes="$nodes" --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="${MASTER_PORT:-29500}")
fi
exec torchrun "${launch[@]}" --nproc-per-node="$workers" -m ora.training "$@"
