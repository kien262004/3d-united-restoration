# DAM-module — Degradation-Aware Module

Module huấn luyện trước khối trích xuất đặc trưng suy giảm ảnh (**Degradation-Aware Module — DAM**) bằng **Supervised Contrastive Learning (SupCon)** và đánh giá downstream bằng **Linear Classifier** trong hệ thống **3D United Restoration**.

Checkpoint sinh ra từ module này (ví dụ: `sfnet_new_linear.pth`) được nạp trực tiếp vào `degrad_net` của [`main_pipeline`](../main_pipeline/README.md) để điều kiện hóa quá trình phục hồi và render 3D.

## Cấu trúc thư mục

```text
DAM-module/
├── main_supcon_new.py      # Huấn luyện SupCon encoder + tự động vẽ t-SNE theo epoch
├── main_classifier.py      # Huấn luyện linear classifier (linear probing) từ checkpoint SupCon
├── infer.py                # Trích xuất đặc trưng encoder và xuất biểu đồ t-SNE
├── infer_classifier.py     # Đánh giá classifier (classification report & confusion matrix)
├── demo_class.py           # Demo suy luận phân loại suy giảm trên thư mục ảnh thô
├── losses.py               # Cài đặt SupConLoss / SimCLR loss
├── util.py                 # AverageMeter, TwoCropTransform, scheduler, optimizer, save_model
├── networks/
│   ├── dwt_no_merge_new.py # Backbone chính: sfnet (DWT Spatial-Frequency), resnet18/34/50/101
│   ├── dwt.py              # Khối biến đổi Wavelet (DWT)
│   └── ...
├── dataset/                # Dataset helpers
├── train.sh                # Script mẫu huấn luyện SupCon
├── run_classify.sh         # Script mẫu train + eval linear classifier
├── infer.sh                # Script mẫu trích xuất đặc trưng & vẽ t-SNE
└── demo.sh                 # Script mẫu chạy demo trên ảnh thô
```

## Các backbone hỗ trợ

Định nghĩa trong `networks/dwt_no_merge_new.py` (`model_dict`):

| Tên `--model` | Feature Dim | Ghi chú |
| :--- | :---: | :--- |
| `sfnet` | `512` | Mặc định cho pipeline 3D United Restoration (kết hợp nhánh không gian & tần số DWT) |
| `resnet18` | `512` | Backbone ResNet nhẹ |
| `resnet34` | `512` | Backbone ResNet trung bình |
| `resnet50` | `2048` | Backbone ResNet sâu |
| `resnet101` | `2048` | Backbone ResNet sâu |

## Chuẩn bị dữ liệu

Dữ liệu ảnh suy giảm được tổ chức theo chuẩn `torchvision.datasets.ImageFolder`:

```text
datasets/
├── train/
│   ├── dark/
│   ├── haze/
│   ├── rain/
│   ├── motion/
│   ├── burstnoise/
│   └── clean/
└── small_val/
    ├── dark/
    ├── haze/
    ├── rain/
    ├── motion/
    ├── burstnoise/
    └── clean/
```

## Hướng dẫn sử dụng

### 1. Huấn luyện SupCon Encoder (Pretraining)

Chạy nhanh qua `train.sh` (hỗ trợ ghi đè biến môi trường và truyền thêm tham số CLI):

```bash
cd DAM-module
GPU_ID=0 MODEL_NAME=sfnet DATA_FOLDER=../datasets/train VAL_FOLDER=../datasets/small_val bash train.sh
```

Hoặc chạy trực tiếp bằng Python:

```bash
CUDA_VISIBLE_DEVICES=0 python3 main_supcon_new.py \
  --batch_size 64 \
  --learning_rate 0.001 \
  --temp 0.1 \
  --cosine \
  --num_workers 4 \
  --epochs 100 \
  --lr_decay_epochs "50,80,90,95" \
  --dataset path \
  --data_folder ../datasets/train \
  --val_folder ../datasets/small_val \
  --mean "(0.4914, 0.4822, 0.4465)" \
  --std "(0.2675, 0.2565, 0.2761)" \
  --method SupCon \
  --save_freq 5 \
  --model sfnet \
  --size 112
```

- Checkpoint được lưu tại: `save/SupCon/path_models/<model_name>/ckpt_epoch_*.pth` và `last.pth`.
- Biểu đồ t-SNE validation được lưu tại: `save/SupCon/path_models/<model_name>_tsne/`.
- Hỗ trợ resume bằng cờ `--pretrain /path/to/ckpt.pth`.

### 2. Linear Probing & Đánh giá Classifier

Chạy trọn gói train linear head + đánh giá confusion matrix qua `run_classify.sh`:

```bash
GPU_ID=0 \
MODEL_NAME=sfnet \
NUM_CLASSES=6 \
SUPCON_CKPT=./save/SupCon/path_models/<experiment>/ckpt_epoch_20.pth \
DATA_DIR=../datasets \
EVAL_DATA_DIR=../datasets/Output_Dataset \
SAVE_DIR=./eval_results \
bash run_classify.sh
```

Hoặc chạy từng bước:

```bash
# Train linear classifier
python3 main_classifier.py \
  --model sfnet --dataset path --data_folder ../datasets \
  --ckpt /path/to/supcon_ckpt.pth --n_cls 6 --batch_size 64 --learning_rate 0.1 --epochs 2

# Đánh giá và xuất confusion matrix
python3 infer_classifier.py \
  --model sfnet --data_folder ../datasets/Output_Dataset \
  --ckpt ./save/Linear/Linear_path_sfnet_lr_0.1/last.pth --n_cls 6 --save_dir ./eval_results
```

### 3. Trích xuất đặc trưng & Vẽ t-SNE

```bash
GPU_ID=0 \
MODEL_NAME=sfnet \
CKPT_PATH=./save/SupCon/path_models/<experiment>/ckpt_epoch_20.pth \
DATA_FOLDER=../datasets/Output_Dataset \
OUTPUT_DIR=./visualize \
bash infer.sh
```

Kết quả được lưu tại `<OUTPUT_DIR>/tsne_full.png` và `<OUTPUT_DIR>/per_label/class_*.png`.

### 4. Demo phân loại trên thư mục ảnh

```bash
GPU_ID=0 \
MODEL_NAME=sfnet \
NUM_CLASSES=6 \
DATA_FOLDER=../datasets/blur/images \
CKPT_PATH=./save/Linear/Linear_path_sfnet_lr_0.1/last.pth \
bash demo.sh
```

## Tích hợp checkpoint vào `main_pipeline`

Sau khi có checkpoint DAM (từ bước SupCon hoặc Linear Probing), sao chép vào thư mục `main_pipeline/` hoặc truyền đường dẫn trực tiếp qua `--degrad_ckpt`:

```bash
cp ./save/Linear/Linear_path_sfnet_lr_0.1/last.pth ../main_pipeline/sfnet_new_linear.pth
```

Lưu ý: tham số `--degrad_model` bên `main_pipeline` (mặc định `sfnet`) phải khớp với `--model` đã dùng khi huấn luyện DAM.

## Tham khảo

Module này được phát triển dựa trên mã nguồn [SupContrast](https://github.com/HobbitLong/SupContrast):

```bibtex
@article{khosla2020supervised,
  title={Supervised Contrastive Learning},
  author={Khosla, Prannay and Teterwak, Piotr and Wang, Chen and Sarna, Aaron and Tian, Yonglong and Isola, Phillip and Maschinot, Aaron and Liu, Ce and Krishnan, Dilip},
  journal={NeurIPS},
  year={2020}
}
```
