#!/usr/bin/env bash
set -e
export PYTHONUNBUFFERED=1

MODEL_NAME="${MODEL_NAME:-vit_base_patch14_dinov2.lvd142m}"
IMG_SIZE="${IMG_SIZE:-378}"
DATA_FOLDER="${DATA_FOLDER:-/content/dataset/cvusa}"
STAGE1_CHECKPOINT="${STAGE1_CHECKPOINT:-/content/drive/MyDrive/HCL_Geo_runs/cvusa_dinov2_lora_stage1/70/best_model.pth}"
MODEL_PATH="${MODEL_PATH:-/content/drive/MyDrive/HCL_Geo_runs/cvusa_dinov2_lora_stage2_review}"
GPS_DICT_PATH="${GPS_DICT_PATH:-}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
EPOCHS="${EPOCHS:-40}"
NUM_EXPERT_BLOCKS="${NUM_EXPERT_BLOCKS:-1}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"

echo "============================================================"
echo "HCL-Geo Stage II (Review - 4 FoV Experts) with DINOv2 + LoRA"
echo "Backbone         : ${MODEL_NAME} (Sat: ${IMG_SIZE}x${IMG_SIZE}, Grd: 140x756)"
echo "Expert Blocks (k): ${NUM_EXPERT_BLOCKS} | LoRA: r=${LORA_R}, alpha=${LORA_ALPHA}"
echo "Stage I Weights  : ${STAGE1_CHECKPOINT}"
echo "Save Directory   : ${MODEL_PATH}"
echo "============================================================"

python ./train_cvusa_review.py --mixed_precision --verbose --custom_sampling --gps_sample --sim_sample --normalize_features --cudnn_benchmark \
  --model "${MODEL_NAME}" --img_size "${IMG_SIZE}" \
  --num_expert_blocks "${NUM_EXPERT_BLOCKS}" \
  --use_lora --lora_r "${LORA_R}" --lora_alpha "${LORA_ALPHA}" \
  --prob_rotate 0 --prob_flip 0 --epochs "${EPOCHS}" \
  --batch_size "${BATCH_SIZE}" --num_workers "${NUM_WORKERS}" \
  --data_folder "${DATA_FOLDER}" --gps_dict_path "${GPS_DICT_PATH}" --model_path "${MODEL_PATH}" \
  --continue_learn "${STAGE1_CHECKPOINT}"
