#!/usr/bin/env bash
set -e

DATA_FOLDER="${DATA_FOLDER:-/content/dataset/cvusa}"
MODEL_PATH="${MODEL_PATH:-/content/drive/MyDrive/HCL_Geo_runs/cvusa}"
GPS_DICT_PATH="${GPS_DICT_PATH:-}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-2}"

echo "============================================================"
echo "Starting / Resuming HCL-Geo Training Pipeline"
echo "Dataset Folder : ${DATA_FOLDER}"
echo "Save Directory : ${MODEL_PATH}"
echo "============================================================"

# Stage 1: Teacher (360 FoV, North-aligned)
python ./train_cvusa_teacher.py --mixed_precision --verbose --custom_sampling --gps_sample --sim_sample --normalize_features --cudnn_benchmark \
  --limit_Fov 360 --prob_rotate 0.75 --prob_flip 0.5 --epochs 40 --noise 0 \
  --batch_size "${BATCH_SIZE}" --num_workers "${NUM_WORKERS}" \
  --data_folder "${DATA_FOLDER}" --gps_dict_path "${GPS_DICT_PATH}" --model_path "${MODEL_PATH}"

# Stage 2: Continual Learning - 360 FoV (Unaligned / Noise=360)
python ./train_cvusa_contin.py --mixed_precision --verbose --custom_sampling --gps_sample --sim_sample --normalize_features --cudnn_benchmark \
  --limit_Fov 360 --prob_rotate 0 --prob_flip 0 --epochs 40 --noise 360 \
  --batch_size "${BATCH_SIZE}" --num_workers "${NUM_WORKERS}" \
  --data_folder "${DATA_FOLDER}" --gps_dict_path "${GPS_DICT_PATH}" --model_path "${MODEL_PATH}" \
  --continue_learn "${MODEL_PATH}/teacher/best_model.pth" --teacher_path "${MODEL_PATH}/teacher/best_model.pth"

# Stage 3: Continual Learning - 180 FoV
python ./train_cvusa_contin.py --mixed_precision --verbose --custom_sampling --gps_sample --sim_sample --normalize_features --cudnn_benchmark \
  --limit_Fov 180 --prob_rotate 0 --prob_flip 0 --epochs 40 --noise 360 \
  --batch_size "${BATCH_SIZE}" --num_workers "${NUM_WORKERS}" \
  --data_folder "${DATA_FOLDER}" --gps_dict_path "${GPS_DICT_PATH}" --model_path "${MODEL_PATH}" \
  --continue_learn "${MODEL_PATH}/360/best_model.pth" --teacher_path "${MODEL_PATH}/teacher/best_model.pth"

# Stage 4: Continual Learning - 70 FoV
python ./train_cvusa_contin.py --mixed_precision --verbose --custom_sampling --gps_sample --sim_sample --normalize_features --cudnn_benchmark \
  --limit_Fov 70 --prob_rotate 0 --prob_flip 0 --epochs 40 --noise 360 \
  --batch_size "${BATCH_SIZE}" --num_workers "${NUM_WORKERS}" \
  --data_folder "${DATA_FOLDER}" --gps_dict_path "${GPS_DICT_PATH}" --model_path "${MODEL_PATH}" \
  --continue_learn "${MODEL_PATH}/180/best_model.pth" --teacher_path "${MODEL_PATH}/teacher/best_model.pth"

# Stage 5: Review (Multi-Expert Fusion across FoVs)
python ./train_cvusa_review.py --mixed_precision --verbose --custom_sampling --gps_sample --sim_sample --normalize_features --cudnn_benchmark \
  --prob_rotate 0 --prob_flip 0 --epochs 80 \
  --batch_size "${BATCH_SIZE}" --num_workers "${NUM_WORKERS}" \
  --data_folder "${DATA_FOLDER}" --gps_dict_path "${GPS_DICT_PATH}" --model_path "${MODEL_PATH}" \
  --continue_learn "${MODEL_PATH}/70/best_model.pth"
