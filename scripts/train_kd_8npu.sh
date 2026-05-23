#!/usr/bin/env bash
set -euo pipefail

STUDENT_MODEL="${1:?Usage: train_kd_8npu.sh <student_model> <cache_dir> <output_dir>}"
CACHE_DIR="${2:?Usage: train_kd_8npu.sh <student_model> <cache_dir> <output_dir>}"
OUTPUT_DIR="${3:?Usage: train_kd_8npu.sh <student_model> <cache_dir> <output_dir>}"

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-7200}"
export TOKENIZERS_PARALLELISM=false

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
  --nproc_per_node=8 \
  --master_port "${MASTER_PORT:-29501}" \
  -m qwen_pruner.distill.train_topk_distill \
  --student-model "${STUDENT_MODEL}" \
  --cache-dir "${CACHE_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --train-mode full \
  --per-device-batch-size "${PER_DEVICE_BATCH_SIZE:-1}" \
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-32}" \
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
