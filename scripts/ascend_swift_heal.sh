#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${1:?Usage: ascend_swift_heal.sh <pruned_model_dir> <dataset_path_or_id> [output_dir]}"
DATASET="${2:?Usage: ascend_swift_heal.sh <pruned_model_dir> <dataset_path_or_id> [output_dir]}"
OUTPUT_DIR="${3:-output/qwen-pruned-heal}"

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"

swift sft \
  --model "${MODEL_DIR}" \
  --dataset "${DATASET}" \
  --train_type lora \
  --target_modules all-linear \
  --torch_dtype bfloat16 \
  --num_train_epochs "${NUM_TRAIN_EPOCHS:-2}" \
  --learning_rate "${LEARNING_RATE:-1e-4}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-16}" \
  --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE:-1}" \
  --max_length "${MAX_LENGTH:-2048}" \
  --save_steps "${SAVE_STEPS:-200}" \
  --eval_steps "${EVAL_STEPS:-200}" \
  --output_dir "${OUTPUT_DIR}"
