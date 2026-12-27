
CKPT_PATH="/datanas09/kiennh/nerf-gan/DR-learning/sfnet_new.pth"

# "/datanas09/kiennh/nerf-gan/DR-learning/save/SupCon/path_models/SupCon_path_resnet34_lr_0.001_decay_0.0001_bsz_64_temp_0.1_trial_0_cosine/ckpt_epoch_20.pth"

DATA_DIR="../datasets/"

CUDA_VISIBLE_DEVICES=0 python main_classifier.py \
    --model sfnet \
    --dataset path \
    --data_folder "$DATA_DIR" \
    --ckpt "$CKPT_PATH" \
    --n_cls 6 \
    --batch_size 64 \
    --learning_rate 0.1 \
    --weight_decay 1e-4 \
    --epochs 2 \
    --print_freq 5

DATA_DIR="../datasets/Output_Dataset"

# 2. Đường dẫn tới file weights (.pth) CỦA BƯỚC LINEAR PROBING (Downstream)
# LƯU Ý: Tuyệt đối KHÔNG dùng file last.pth của bước train SupCon gốc nhé.
CKPT_PATH="./save/Linear/Linear_path_sfnet_lr_0.1/last.pth"

# 3. Thư mục lưu biểu đồ Confusion Matrix
SAVE_DIR="./eval_results"

echo "=================================================="
echo "==> Bắt đầu chạy Inference & Evaluation..."
echo "=================================================="

CUDA_VISIBLE_DEVICES=0 python infer_classifier.py \
    --model sfnet \
    --data_folder "$DATA_DIR" \
    --n_cls 6 \
    --ckpt "$CKPT_PATH" \
    --batch_size 64 \
    # --epochs
    --save_dir "$SAVE_DIR"

echo "=================================================="
echo "==> Đã hoàn thành! Hãy kiểm tra biểu đồ tại thư mục: $SAVE_DIR"
echo "=================================================="