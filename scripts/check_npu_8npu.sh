#!/usr/bin/env bash
set -euo pipefail

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-7200}"

EXTRA_ARGS=()
if [[ "${CHECK_VLLM:-0}" == "1" || "${CHECK_VLLM:-false}" == "true" ]]; then
  EXTRA_ARGS+=(--check-vllm)
fi

torchrun \
  --nproc_per_node="${NPROC_PER_NODE:-8}" \
  --master_port "${MASTER_PORT:-29601}" \
  -m qwen_pruner.check_npu_env \
  --check-distributed \
  "${EXTRA_ARGS[@]}"
