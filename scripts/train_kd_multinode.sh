#!/usr/bin/env bash
set -euo pipefail

STUDENT_MODEL="${1:?Usage: train_kd_multinode.sh <student_model> <cache_dir> <output_dir>}"
CACHE_DIR="${2:?Usage: train_kd_multinode.sh <student_model> <cache_dir> <output_dir>}"
OUTPUT_DIR="${3:?Usage: train_kd_multinode.sh <student_model> <cache_dir> <output_dir>}"

: "${NNODES:?Set NNODES to the total number of machines, e.g. 2}"
: "${NODE_RANK:?Set NODE_RANK on each machine, starting from 0}"
: "${MASTER_ADDR:?Set MASTER_ADDR to node 0 IP or hostname}"

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-7200}"
export TOKENIZERS_PARALLELISM=false

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_PORT="${MASTER_PORT:-29501}"
RDZV_ID="${RDZV_ID:-qwen_kd_$(basename "${OUTPUT_DIR}")}"

EXTRA_ARGS=()
if [[ "${CPU_OFFLOAD:-0}" == "1" || "${CPU_OFFLOAD:-false}" == "true" ]]; then
  EXTRA_ARGS+=(--cpu-offload)
fi
if [[ "${SAVE_HF_MODEL:-0}" == "1" || "${SAVE_HF_MODEL:-false}" == "true" ]]; then
  EXTRA_ARGS+=(--save-hf-model)
fi
if [[ "${SAVE_EACH_EPOCH:-1}" == "0" || "${SAVE_EACH_EPOCH:-true}" == "false" ]]; then
  EXTRA_ARGS+=(--no-save-each-epoch)
fi

torchrun \
  --nnodes="${NNODES}" \
  --node_rank="${NODE_RANK}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --rdzv_id="${RDZV_ID}" \
  --rdzv_backend=c10d \
  --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
  -m qwen_pruner.distill.train_topk_distill \
  --student-model "${STUDENT_MODEL}" \
  --cache-dir "${CACHE_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --train-mode full \
  --per-device-batch-size "${PER_DEVICE_BATCH_SIZE:-1}" \
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-16}" \
  --num-epochs "${NUM_EPOCHS:-2}" \
  --learning-rate "${LEARNING_RATE:-1e-5}" \
  --temperature "${TEMPERATURE:-2.0}" \
  --ce-weight "${CE_WEIGHT:-0.2}" \
  --kd-weight "${KD_WEIGHT:-0.8}" \
  --loss-chunk-size "${LOSS_CHUNK_SIZE:-128}" \
  --save-steps "${SAVE_STEPS:-500}" \
  --device npu \
  --dtype bf16 \
  --trust-remote-code \
  "${EXTRA_ARGS[@]}"
