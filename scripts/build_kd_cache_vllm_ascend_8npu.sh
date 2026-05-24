#!/usr/bin/env bash
set -euo pipefail

TEACHER_MODEL="${1:?Usage: build_kd_cache_vllm_ascend_8npu.sh <teacher_model> <data_file> <cache_dir>}"
DATA_FILE="${2:?Usage: build_kd_cache_vllm_ascend_8npu.sh <teacher_model> <data_file> <cache_dir>}"
CACHE_DIR="${3:?Usage: build_kd_cache_vllm_ascend_8npu.sh <teacher_model> <data_file> <cache_dir>}"

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

if compgen -G "${CACHE_DIR}/samples/*.pt" >/dev/null && [[ "${RESUME_CACHE:-0}" != "1" ]]; then
  echo "${CACHE_DIR}/samples already contains .pt files. Remove it first or set RESUME_CACHE=1." >&2
  exit 1
fi

python -m qwen_pruner.distill.build_topk_cache_vllm \
  --teacher-model "${TEACHER_MODEL}" \
  --data-file "${DATA_FILE}" \
  --output "${CACHE_DIR}" \
  --seq-len "${SEQ_LEN:-2048}" \
  --top-k "${TOP_K:-64}" \
  --temperature "${TEMPERATURE:-2.0}" \
  --max-samples "${MAX_SAMPLES:-10000}" \
  --batch-size "${VLLM_BATCH_SIZE:-8}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE:-8}" \
  --dtype "${VLLM_DTYPE:-bfloat16}" \
  --trust-remote-code
