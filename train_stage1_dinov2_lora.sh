#!/usr/bin/env bash
set -e
export PYTHONUNBUFFERED=1

MODEL_NAME="${MODEL_NAME:-vit_base_patch14_dinov2.lvd142m}"
IMG_SIZE="${IMG_SIZE:-378}"
DATA_FOLDER="${DATA_FOLDER:-/content/dataset/cvusa}"
MODEL_PATH="${MODEL_PATH:-/content/drive/MyDrive/HCL_Geo_runs/cvusa_dinov2_lora_stage1}"
GPS_DICT_PATH="${GPS_DICT_PATH:-}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
EPOCHS="${EPOCHS:-40}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"

echo "============================================================"
echo "HCL-Geo Stage I (Learn) with DINOv2 ViT-B/14 + LoRA (Q2)"
echo "Backbone       : ${MODEL_NAME} (Sat: ${IMG_SIZE}x${IMG_SIZE}, Grd: 140x756)"
echo "LoRA Config    : r=${LORA_R}, alpha=${LORA_ALPHA}"
echo "Dataset Folder : ${DATA_FOLDER}"
echo "Save Directory : ${MODEL_PATH}"
echo "============================================================"

# Task 1: Teacher (360 FoV, North-aligned, noise=0) with LoRA
python ./train_cvusa_teacher.py --mixed_precision --verbose --custom_sampling --gps_sample --sim_sample --normalize_features --cudnn_benchmark \
  --model "${MODEL_NAME}" --img_size "${IMG_SIZE}" \
  --use_lora --lora_r "${LORA_R}" --lora_alpha "${LORA_ALPHA}" \
  --limit_Fov 360 --prob_rotate 0.75 --prob_flip 0.5 --epochs "${EPOCHS}" --noise 0 \
  --batch_size "${BATCH_SIZE}" --num_workers "${NUM_WORKERS}" \
  --data_folder "${DATA_FOLDER}" --gps_dict_path "${GPS_DICT_PATH}" --model_path "${MODEL_PATH}"

# Task 2: Continual Learning - 360 FoV with Unknown Orientation (noise=360) with LoRA
python ./train_cvusa_contin.py --mixed_precision --verbose --custom_sampling --gps_sample --sim_sample --normalize_features --cudnn_benchmark \
  --model "${MODEL_NAME}" --img_size "${IMG_SIZE}" \
  --use_lora --lora_r "${LORA_R}" --lora_alpha "${LORA_ALPHA}" \
  --limit_Fov 360 --prob_rotate 0 --prob_flip 0 --epochs "${EPOCHS}" --noise 360 \
  --batch_size "${BATCH_SIZE}" --num_workers "${NUM_WORKERS}" \
  --data_folder "${DATA_FOLDER}" --gps_dict_path "${GPS_DICT_PATH}" --model_path "${MODEL_PATH}" \
  --continue_learn "${MODEL_PATH}/teacher/best_model.pth" --teacher_path "${MODEL_PATH}/teacher/best_model.pth"

# Task 3: Continual Learning - 180 FoV with Unknown Orientation (noise=360) with LoRA
python ./train_cvusa_contin.py --mixed_precision --verbose --custom_sampling --gps_sample --sim_sample --normalize_features --cudnn_benchmark \
  --model "${MODEL_NAME}" --img_size "${IMG_SIZE}" \
  --use_lora --lora_r "${LORA_R}" --lora_alpha "${LORA_ALPHA}" \
  --limit_Fov 180 --prob_rotate 0 --prob_flip 0 --epochs "${EPOCHS}" --noise 360 \
  --batch_size "${BATCH_SIZE}" --num_workers "${NUM_WORKERS}" \
  --data_folder "${DATA_FOLDER}" --gps_dict_path "${GPS_DICT_PATH}" --model_path "${MODEL_PATH}" \
  --continue_learn "${MODEL_PATH}/360/best_model.pth" --teacher_path "${MODEL_PATH}/teacher/best_model.pth"

# Task 4: Continual Learning - 70 FoV with Unknown Orientation (noise=360) with LoRA
python ./train_cvusa_contin.py --mixed_precision --verbose --custom_sampling --gps_sample --sim_sample --normalize_features --cudnn_benchmark \
  --model "${MODEL_NAME}" --img_size "${IMG_SIZE}" \
  --use_lora --lora_r "${LORA_R}" --lora_alpha "${LORA_ALPHA}" \
  --limit_Fov 70 --prob_rotate 0 --prob_flip 0 --epochs "${EPOCHS}" --noise 360 \
  --batch_size "${BATCH_SIZE}" --num_workers "${NUM_WORKERS}" \
  --data_folder "${DATA_FOLDER}" --gps_dict_path "${GPS_DICT_PATH}" --model_path "${MODEL_PATH}" \
  --continue_learn "${MODEL_PATH}/180/best_model.pth" --teacher_path "${MODEL_PATH}/teacher/best_model.pth"

# Evaluate Stage I LoRA Final Model across 360, 180, 90, 70 FoV (Unknown Orientation)
python ./evaluate_stage1_dinov2.py \
  --model "${MODEL_NAME}" --img_size "${IMG_SIZE}" \
  --use_lora --lora_r "${LORA_R}" --lora_alpha "${LORA_ALPHA}" \
  --data_folder "${DATA_FOLDER}" \
  --checkpoint "${MODEL_PATH}/70/best_model.pth" \
  --batch_size "${BATCH_SIZE}" --num_workers "${NUM_WORKERS}"
