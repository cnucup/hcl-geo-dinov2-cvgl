#!/usr/bin/env bash
set -e
export PYTHONUNBUFFERED=1

MODEL_NAME="${MODEL_NAME:-vit_base_patch14_dinov2.lvd142m}"
IMG_SIZE="${IMG_SIZE:-378}"
DATA_FOLDER="${DATA_FOLDER:-/content/dataset/cvusa}"
STAGE1_BASE_PATH="${STAGE1_BASE_PATH:-/content/drive/MyDrive/cmp784_project/HCL_Geo_runs/cvusa_dinov2_stage1}"
MODEL_PATH="${MODEL_PATH:-${STAGE1_BASE_PATH}}"
SAVE_SUBDIR="${SAVE_SUBDIR:-70_tuned_lr3e5}"
GPS_DICT_PATH="${GPS_DICT_PATH:-}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
EPOCHS="${EPOCHS:-40}"

# Tuned hyperparameters for Step 4 (70 FoV) to prevent ViT drift & memorization
LR="${LR:-0.00003}"
LR_END="${LR_END:-0.000001}"
DISTILL_WEIGHT="${DISTILL_WEIGHT:-0.25}"
NOISE_WEIGHT="${NOISE_WEIGHT:-0.10}"
NO_REPEAT_FOV="${NO_REPEAT_FOV:-0}"

EXTRA_FLAGS=""
if [ "${NO_REPEAT_FOV}" = "1" ]; then
  EXTRA_FLAGS="--no_repeat_fov"
  if [ "${SAVE_SUBDIR}" = "70_tuned_lr3e5" ]; then
    SAVE_SUBDIR="70_tuned_lr3e5_norepeat"
  fi
fi

echo "============================================================"
echo "HCL-Geo Stage I — Step 4 ONLY (70 FoV Tuned Fix)"
echo "Backbone         : ${MODEL_NAME} (Sat: ${IMG_SIZE}x${IMG_SIZE}, Grd: 140x756)"
echo "Start From (180) : ${STAGE1_BASE_PATH}/180/best_model.pth (READ-ONLY)"
echo "Teacher (360)    : ${STAGE1_BASE_PATH}/teacher/best_model.pth (READ-ONLY)"
echo "New Save Folder  : ${MODEL_PATH}/${SAVE_SUBDIR} (existing /70 is UNTOUCHED)"
echo "Hyperparameters  : lr=${LR}, distill_weight=${DISTILL_WEIGHT}, noise_weight=${NOISE_WEIGHT}, no_repeat_fov=${NO_REPEAT_FOV}"
echo "============================================================"

# Task 4 (Tuned): Continual Learning - 70 FoV starting from existing 180/best_model.pth
python ./train_cvusa_contin.py --mixed_precision --verbose --custom_sampling --gps_sample --sim_sample --normalize_features --cudnn_benchmark \
  --model "${MODEL_NAME}" --img_size "${IMG_SIZE}" \
  --limit_Fov 70 --save_subdir "${SAVE_SUBDIR}" \
  --lr "${LR}" --lr_end "${LR_END}" \
  --distill_weight "${DISTILL_WEIGHT}" --noise_weight "${NOISE_WEIGHT}" ${EXTRA_FLAGS} \
  --prob_rotate 0 --prob_flip 0 --epochs "${EPOCHS}" --noise 360 \
  --batch_size "${BATCH_SIZE}" --num_workers "${NUM_WORKERS}" \
  --data_folder "${DATA_FOLDER}" --gps_dict_path "${GPS_DICT_PATH}" --model_path "${MODEL_PATH}" \
  --continue_learn "${STAGE1_BASE_PATH}/180/best_model.pth" \
  --teacher_path "${STAGE1_BASE_PATH}/teacher/best_model.pth"

# Evaluate the new Tuned 70 FoV Model across 360, 180, 90, 70 FoV
python ./evaluate_stage1_dinov2.py \
  --model "${MODEL_NAME}" --img_size "${IMG_SIZE}" ${EXTRA_FLAGS} \
  --data_folder "${DATA_FOLDER}" \
  --checkpoint "${MODEL_PATH}/${SAVE_SUBDIR}/best_model.pth" \
  --batch_size "${BATCH_SIZE}" --num_workers "${NUM_WORKERS}"
