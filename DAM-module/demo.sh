#!/bin/bash

# Thư mục chứa code của bạn (nếu cần chuyển thư mục trước khi chạy)
# cd /path/to/your/project/folder

# 1. Định nghĩa các tham số cấu hình
MODEL_NAME="sfnet" #datanas09/kiennh/nerf-gan/datasets/6/images_2
NUM_CLASSES=6
DATA_FOLDER="../datasets/blur/images"  # Thay bằng đường dẫn tới thư mục ảnh của bạn
CKPT_PATH="./save/Linear/Linear_path_sfnet_lr_0.1/last.pth"       # Thay bằng đường dẫn tới file .pth

# 2. Tên file python xử lý inference (Giả sử bạn đặt tên file là inference.py)
PYTHON_SCRIPT="demo_class.py"

# --- BẮT ĐẦU CHẠY ---
echo "=========================================================="
echo " Starting Inference Pipeline..."
echo " Model: $MODEL_NAME"
echo " Data folder: $DATA_FOLDER"
echo " Checkpoint: $CKPT_PATH"
echo "=========================================================="

# Chạy lệnh python với các tham số đã khai báo
python $PYTHON_SCRIPT \
    --model $MODEL_NAME \
    --n_cls $NUM_CLASSES \
    --data_folder "$DATA_FOLDER" \
    --ckpt "$CKPT_PATH" \
    --batch_size  8

echo "=========================================================="
echo " Inference Completed!"
echo "=========================================================="