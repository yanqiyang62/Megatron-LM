#!/bin/bash
# GPT-3-style dense 340B pretraining baseline for 64 x 8-GPU H100 nodes.
#
# The matching logical/physical placement is documented in
# examples/gpt3/340b_datacenter_topology.json. Submit from a shared filesystem:
#
#   mkdir -p "$OUTPUT_PATH"
#   sbatch -A <account> -p <partition> \
#     --export=ALL,DATA_PATH=/shared/data/my_text_document,VOCAB_FILE=/shared/tokenizer/gpt2-vocab.json,MERGE_FILE=/shared/tokenizer/gpt2-merges.txt,OUTPUT_PATH=/shared/runs/gpt-340b \
#     examples/gpt3/train_gpt_340b_slurm.sh
#
# DATA_PATH is a Megatron indexed-dataset prefix (without .bin/.idx).

#SBATCH --job-name=gpt-340b
#SBATCH --nodes=64
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail

: "${SLURM_JOB_NODELIST:?Submit this script with sbatch}"
: "${OUTPUT_PATH:?Set OUTPUT_PATH to a shared output directory}"

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MEGATRON_PATH=${MEGATRON_PATH:-$(cd -- "${SCRIPT_DIR}/../.." && pwd)}
TOPOLOGY_FILE=${TOPOLOGY_FILE:-${SCRIPT_DIR}/340b_datacenter_topology.json}
TOPOLOGY_SIMULATOR=${TOPOLOGY_SIMULATOR:-${SCRIPT_DIR}/simulate_340b_topology.py}
DATA_RECIPE_SIMULATOR=${DATA_RECIPE_SIMULATOR:-${SCRIPT_DIR}/simulate_340b_data_recipe.py}
export MEGATRON_PATH

DATA_PATH=${DATA_PATH:-}
DATA_RECIPE_FILE=${DATA_RECIPE_FILE:-}
DATA_PROFILE=${DATA_PROFILE:-legacy_300b}
DATA_ROOT=${DATA_ROOT:-}
TOKENIZER_TYPE=${TOKENIZER_TYPE:-GPT2BPETokenizer}
if [[ -z "${DATA_PATH}" && -z "${DATA_RECIPE_FILE}" ]]; then
    echo "Set DATA_PATH for one indexed dataset, or DATA_RECIPE_FILE plus DATA_ROOT for a blend." >&2
    exit 2
fi

GPUS_PER_NODE=${GPUS_PER_NODE:-8}
TP_SIZE=${TP_SIZE:-8}
PP_SIZE=${PP_SIZE:-8}
CP_SIZE=${CP_SIZE:-1}
EXPECTED_DP_SIZE=${EXPECTED_DP_SIZE:-8}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-1024}
SEQ_LENGTH=${SEQ_LENGTH:-4096}

export MASTER_ADDR
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=${MASTER_PORT:-29500}
export NNODES=${SLURM_NNODES}
export GPUS_PER_NODE
export WORLD_SIZE=$((NNODES * GPUS_PER_NODE))

MODEL_PARALLEL_SIZE=$((TP_SIZE * PP_SIZE * CP_SIZE))
if (( WORLD_SIZE % MODEL_PARALLEL_SIZE != 0 )); then
    echo "WORLD_SIZE=${WORLD_SIZE} must be divisible by TP*PP*CP=${MODEL_PARALLEL_SIZE}" >&2
    exit 2
fi
DP_SIZE=$((WORLD_SIZE / MODEL_PARALLEL_SIZE))
if (( DP_SIZE != EXPECTED_DP_SIZE )); then
    echo "This topology expects DP=${EXPECTED_DP_SIZE}, got DP=${DP_SIZE}." >&2
    echo "Use 64 nodes x 8 GPUs or regenerate the topology and retune the batch size." >&2
    exit 2
fi
if (( GLOBAL_BATCH_SIZE % (MICRO_BATCH_SIZE * DP_SIZE) != 0 )); then
    echo "GLOBAL_BATCH_SIZE must be divisible by MICRO_BATCH_SIZE*DP_SIZE." >&2
    exit 2
fi

# Hopper/Ampere + TP>1 + non-FSDP requires this setting. Leave it unset on
# Blackwell; this recipe intentionally uses Megatron's distributed optimizer,
# not Torch-FSDP2 or Megatron-FSDP.
GPU_ARCH=${GPU_ARCH:-hopper}
case "${GPU_ARCH}" in
    hopper|Hopper|HOPPER|ampere|Ampere|AMPERE) export CUDA_DEVICE_MAX_CONNECTIONS=1 ;;
    blackwell|Blackwell|BLACKWELL) unset CUDA_DEVICE_MAX_CONNECTIONS || true ;;
    *) echo "GPU_ARCH must be hopper, ampere, or blackwell" >&2; exit 2 ;;
esac

export PYTHONPATH="${MEGATRON_PATH}:${PYTHONPATH:-}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}

CHECKPOINT_PATH=${CHECKPOINT_PATH:-${OUTPUT_PATH}/checkpoints}
TENSORBOARD_PATH=${TENSORBOARD_PATH:-${OUTPUT_PATH}/tensorboard}
DATA_CACHE_PATH=${DATA_CACHE_PATH:-${OUTPUT_PATH}/data-cache}
mkdir -p "${CHECKPOINT_PATH}" "${TENSORBOARD_PATH}" "${DATA_CACHE_PATH}"

cd "${MEGATRON_PATH}"
echo "Megatron commit: $(git rev-parse HEAD)"
echo "Master: ${MASTER_ADDR}:${MASTER_PORT}; nodes=${NNODES}; GPUs=${WORLD_SIZE}; TP=${TP_SIZE}; PP=${PP_SIZE}; DP=${DP_SIZE}; CP=${CP_SIZE}"
python3 "${TOPOLOGY_SIMULATOR}" --topology "${TOPOLOGY_FILE}" validate \
    --world-size "${WORLD_SIZE}" \
    --nodes "${NNODES}" \
    --gpus-per-node "${GPUS_PER_NODE}"

DATA_PATH_ARGS=()
DEFAULT_TRAIN_SAMPLES=73242188
DEFAULT_LR_WARMUP_SAMPLES=732422
if [[ -n "${DATA_RECIPE_FILE}" ]]; then
    : "${DATA_ROOT:?Set DATA_ROOT when using DATA_RECIPE_FILE}"
    while IFS= read -r data_path_token; do
        DATA_PATH_ARGS+=("${data_path_token}")
    done < <(
        python3 "${DATA_RECIPE_SIMULATOR}" \
            --recipe "${DATA_RECIPE_FILE}" \
            megatron-blend \
            --profile "${DATA_PROFILE}" \
            --data-root "${DATA_ROOT}" \
            --check-files
    )
    if (( ${#DATA_PATH_ARGS[@]} == 0 )); then
        echo "The selected data recipe produced an empty blend." >&2
        exit 2
    fi
    DEFAULT_TRAIN_SAMPLES=$(
        python3 "${DATA_RECIPE_SIMULATOR}" \
            --recipe "${DATA_RECIPE_FILE}" \
            value --profile "${DATA_PROFILE}" --field train_samples
    )
    DEFAULT_LR_WARMUP_SAMPLES=$(
        python3 "${DATA_RECIPE_SIMULATOR}" \
            --recipe "${DATA_RECIPE_FILE}" \
            value --profile "${DATA_PROFILE}" --field warmup_samples
    )
    if [[ "${TOKENIZER_TYPE}" == "GPT2BPETokenizer" ]]; then
        echo "Warning: GPT-2 BPE is inefficient for the Chinese/multilingual recipe; use a reviewed multilingual tokenizer for production." >&2
    fi
else
    DATA_PATH_ARGS=("${DATA_PATH}")
fi

TRAIN_SAMPLES=${TRAIN_SAMPLES:-${DEFAULT_TRAIN_SAMPLES}}
LR_DECAY_SAMPLES=${LR_DECAY_SAMPLES:-${TRAIN_SAMPLES}}
LR_WARMUP_SAMPLES=${LR_WARMUP_SAMPLES:-${DEFAULT_LR_WARMUP_SAMPLES}}

TOKENIZER_ARGS=(--tokenizer-type "${TOKENIZER_TYPE}")
case "${TOKENIZER_TYPE}" in
    GPT2BPETokenizer)
        : "${VOCAB_FILE:?Set VOCAB_FILE for GPT2BPETokenizer}"
        : "${MERGE_FILE:?Set MERGE_FILE for GPT2BPETokenizer}"
        TOKENIZER_ARGS+=(
            --vocab-file "${VOCAB_FILE}"
            --merge-file "${MERGE_FILE}"
            --make-vocab-size-divisible-by 128
        )
        ;;
    HuggingFaceTokenizer)
        : "${TOKENIZER_MODEL:?Set TOKENIZER_MODEL for HuggingFaceTokenizer}"
        TOKENIZER_ARGS+=(
            --tokenizer-model "${TOKENIZER_MODEL}"
            --make-vocab-size-divisible-by 128
        )
        ;;
    *)
        echo "TOKENIZER_TYPE must be GPT2BPETokenizer or HuggingFaceTokenizer in this recipe." >&2
        exit 2
        ;;
esac

MODEL_ARGS=(
    --use-mcore-models
    --transformer-impl transformer_engine
    --num-layers 120
    --hidden-size 15360
    --ffn-hidden-size 61440
    --num-attention-heads 120
    --kv-channels 128
    --seq-length "${SEQ_LENGTH}"
    --max-position-embeddings "${SEQ_LENGTH}"
    --position-embedding-type rope
    --rotary-base 10000
    --attention-backend flash
    --normalization LayerNorm
    --norm-epsilon 1e-5
    --init-method-std 0.006
    --attention-dropout 0.0
    --hidden-dropout 0.0
)

PARALLEL_ARGS=(
    --tensor-model-parallel-size "${TP_SIZE}"
    --pipeline-model-parallel-size "${PP_SIZE}"
    --context-parallel-size "${CP_SIZE}"
    --num-layers-per-virtual-pipeline-stage 5
    --sequence-parallel
    --use-distributed-optimizer
    --overlap-grad-reduce
    --overlap-param-gather
    --distributed-timeout-minutes 60
)

TRAINING_ARGS=(
    --micro-batch-size "${MICRO_BATCH_SIZE}"
    --global-batch-size "${GLOBAL_BATCH_SIZE}"
    --train-samples "${TRAIN_SAMPLES}"
    --lr "${LR:-4.0e-5}"
    --min-lr "${MIN_LR:-4.0e-6}"
    --lr-decay-style cosine
    --lr-decay-samples "${LR_DECAY_SAMPLES}"
    --lr-warmup-samples "${LR_WARMUP_SAMPLES}"
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.95
    --clip-grad 1.0
    --bf16
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
)

DATA_ARGS=(
    "${TOKENIZER_ARGS[@]}"
    --data-path
    "${DATA_PATH_ARGS[@]}"
    --split "${DATA_SPLIT:-9998,1,1}"
    --data-cache-path "${DATA_CACHE_PATH}"
    --num-workers "${NUM_WORKERS:-8}"
    --no-create-attention-mask-in-dataloader
)

LOGGING_ARGS=(
    --log-interval "${LOG_INTERVAL:-10}"
    --eval-interval "${EVAL_INTERVAL:-500}"
    --eval-iters "${EVAL_ITERS:-10}"
    --save-interval "${SAVE_INTERVAL:-500}"
    --save "${CHECKPOINT_PATH}"
    --load "${CHECKPOINT_PATH}"
    --ckpt-format torch_dist
    --auto-detect-ckpt-format
    --tensorboard-dir "${TENSORBOARD_PATH}"
    --log-timers-to-tensorboard
    --log-memory-to-tensorboard
    --log-throughput
)

if [[ -n "${WANDB_API_KEY:-}" ]]; then
    LOGGING_ARGS+=(
        --wandb-project "${WANDB_PROJECT:-gpt-340b}"
        --wandb-exp-name "${WANDB_NAME:-gpt-340b-${SLURM_JOB_ID}}"
    )
fi

MEGATRON_ARGS=(
    "${MODEL_ARGS[@]}"
    "${PARALLEL_ARGS[@]}"
    "${TRAINING_ARGS[@]}"
    "${DATA_ARGS[@]}"
    "${LOGGING_ARGS[@]}"
)

SRUN_ARGS=(
    --nodes="${NNODES}"
    --ntasks="${NNODES}"
    --ntasks-per-node=1
    --kill-on-bad-exit=1
    --label
)
if [[ -n "${CONTAINER_IMAGE:-}" ]]; then
    SRUN_ARGS+=(--container-image="${CONTAINER_IMAGE}" --container-workdir="${MEGATRON_PATH}")
    if [[ -n "${CONTAINER_MOUNTS:-}" ]]; then
        SRUN_ARGS+=(--container-mounts="${CONTAINER_MOUNTS}")
    fi
fi

srun "${SRUN_ARGS[@]}" bash -c '
    set -euo pipefail
    cd "$MEGATRON_PATH"
    NODE_RANK=${SLURM_NODEID}
    exec uv run python -m torch.distributed.run \
        --nnodes="$NNODES" \
        --nproc-per-node="$GPUS_PER_NODE" \
        --node-rank="$NODE_RANK" \
        --master-addr="$MASTER_ADDR" \
        --master-port="$MASTER_PORT" \
        pretrain_gpt.py "$@"
' bash "${MEGATRON_ARGS[@]}"
