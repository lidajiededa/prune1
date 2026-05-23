#!/usr/bin/env bash
set -euo pipefail

TEACHER_MODEL="${1:?Usage: build_kd_cache_parallel_8npu.sh <teacher_model> <data_file> <cache_dir>}"
DATA_FILE="${2:?Usage: build_kd_cache_parallel_8npu.sh <teacher_model> <data_file> <cache_dir>}"
CACHE_DIR="${3:?Usage: build_kd_cache_parallel_8npu.sh <teacher_model> <data_file> <cache_dir>}"

# Default: 2 parallel teacher instances, each using 4 NPUs.
# Override example:
#   CACHE_SHARDS=4 CARD_GROUPS='0,1;2,3;4,5;6,7' bash scripts/build_kd_cache_parallel_8npu.sh ...
CACHE_SHARDS="${CACHE_SHARDS:-2}"
CARD_GROUPS="${CARD_GROUPS:-0,1,2,3;4,5,6,7}"
SEQ_LEN="${SEQ_LEN:-2048}"
TOP_K="${TOP_K:-64}"
TEMPERATURE="${TEMPERATURE:-2.0}"
MAX_SAMPLES="${MAX_SAMPLES:-10000}"

IFS=';' read -r -a CARD_GROUP_ARRAY <<< "${CARD_GROUPS}"
if [[ "${#CARD_GROUP_ARRAY[@]}" -ne "${CACHE_SHARDS}" ]]; then
  echo "CARD_GROUPS count (${#CARD_GROUP_ARRAY[@]}) must match CACHE_SHARDS (${CACHE_SHARDS})." >&2
  exit 1
fi

if compgen -G "${CACHE_DIR}/samples/*.pt" >/dev/null && [[ "${RESUME_CACHE:-0}" != "1" ]]; then
  echo "${CACHE_DIR}/samples already contains .pt files. Remove it first or set RESUME_CACHE=1." >&2
  exit 1
fi

mkdir -p "${CACHE_DIR}/logs" "${CACHE_DIR}/samples"

pids=()
for shard in $(seq 0 $((CACHE_SHARDS - 1))); do
  cards="${CARD_GROUP_ARRAY[$shard]}"
  log_file="${CACHE_DIR}/logs/shard_${shard}.log"
  echo "Starting cache shard ${shard}/${CACHE_SHARDS} on NPUs ${cards}; log=${log_file}"
  (
    export ASCEND_RT_VISIBLE_DEVICES="${cards}"
    python -m qwen_pruner.distill.build_topk_cache \
      --teacher-model "${TEACHER_MODEL}" \
      --data-file "${DATA_FILE}" \
      --output "${CACHE_DIR}" \
      --seq-len "${SEQ_LEN}" \
      --top-k "${TOP_K}" \
      --temperature "${TEMPERATURE}" \
      --max-samples "${MAX_SAMPLES}" \
      --rank-index "${shard}" \
      --rank-count "${CACHE_SHARDS}" \
      --device npu \
      --device-map auto \
      --dtype bf16 \
      --trust-remote-code \
      --skip-metadata
  ) >"${log_file}" 2>&1 &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    failed=1
  fi
done

if [[ "${failed}" -ne 0 ]]; then
  echo "At least one cache shard failed. Check ${CACHE_DIR}/logs/shard_*.log." >&2
  exit 1
fi

python -m qwen_pruner.distill.finalize_topk_cache \
  --cache-dir "${CACHE_DIR}" \
  --teacher-model "${TEACHER_MODEL}" \
  --seq-len "${SEQ_LEN}" \
  --top-k "${TOP_K}" \
  --temperature "${TEMPERATURE}" \
  --trust-remote-code
