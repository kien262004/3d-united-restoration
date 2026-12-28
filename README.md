# 3D United Restoration

Pipeline phục hồi ảnh đa góc nhìn 3D (3D Degradation Restoration & Novel View Synthesis) gồm 2 module chính:

- `DAM-module`: huấn luyện trước khối nhận diện/biểu diễn suy giảm ảnh (Degradation-Aware Module). Checkpoint sinh ra từ module này được dùng làm trọng số khởi tạo cho `degrad_net`.
- `main_pipeline`: pipeline phục hồi và render novel view. Pipeline dùng `degrad_net` để trích xuất đặc trưng suy giảm từ các source views, sau đó điều kiện hóa `feature_net` và mạng render transformer để sinh ảnh kết quả.

Luồng tổng quát:

```text
Ảnh suy giảm -> DAM-module pretrain -> checkpoint DAM (ví dụ: sfnet_new_linear.pth)
checkpoint DAM -> degrad_net trong main_pipeline
main_pipeline + dữ liệu posed multi-view -> ảnh phục hồi / novel view
```

## Kết quả trực quan (Base vs Best)

Một số kết quả mẫu trên các tác vụ phục hồi 3D có độ cải thiện rõ rệt giữa mô hình `base` và mô hình `best`:

| Task | Base | Best (Ours) |
| :--- | :---: | :---: |
| **Low-Light (`dark`)** | ![dark base](assets/samples/dark/base.png) | ![dark best](assets/samples/dark/best.png) |
| **Dehazing (`haze`)** | ![haze base](assets/samples/haze/base.png) | ![haze best](assets/samples/haze/best.png) |
| **Motion Deblur (`motion`)** | ![motion base](assets/samples/motion/base.png) | ![motion best](assets/samples/motion/best.png) |
| **Real Defocus (`defocus_real`)** | ![defocus_real base](assets/samples/defocus_real/base.png) | ![defocus_real best](assets/samples/defocus_real/best.png) |
| **Real Motion (`motion_real`)** | ![motion_real base](assets/samples/motion_real/base.png) | ![motion_real best](assets/samples/motion_real/best.png) |

## Cấu trúc thư mục

```text
.
+-- DAM-module/
|   +-- main_supcon_new.py       # train DAM bằng supervised contrastive learning
|   +-- main_classifier.py       # linear probing/classifier cho DAM
|   +-- infer.py                 # trích xuất đặc trưng & vẽ t-SNE cho DAM
|   +-- infer_classifier.py      # đánh giá classifier (confusion matrix, report)
|   +-- demo_class.py            # demo phân loại suy giảm trên thư mục ảnh
|   +-- train.sh / infer.sh / run_classify.sh / demo.sh
|   +-- networks/                # các backbone DAM (sfnet, resnet18/34/50/101)
+-- main_pipeline/
    +-- config.py                # định nghĩa toàn bộ CLI arguments
    +-- train.py                 # train pipeline chính
    +-- finetune.py              # finetune (tái sử dụng vòng lặp train với --finetune)
    +-- eval_transibr.py         # evaluation (PSNR / SSIM / LPIPS) & xuất ảnh
    +-- render_gsn.py            # render chuỗi góc nhìn mới
    +-- ibrnet/
    |   +-- model.py             # khởi tạo degrad_net, feature_net, net_coarse/net_fine
    |   +-- degrad_network.py    # kiến trúc degrad_net tương ứng DAM
    |   +-- criterion.py         # MSE + VGG perceptual loss
    |   +-- runtime_utils.py     # các hàm dùng chung cho train/eval/render
    |   +-- data_loaders/        # dataset loaders (resolve theo --data_root hoặc <rootdir>/data)
    +-- configs/                 # config train/finetune mẫu
    +-- run.sh / eval.sh / finetune.sh / render.sh
```

## 1. Huấn luyện DAM-module

`DAM-module` được train trước trên dataset ảnh suy giảm theo cấu trúc `ImageFolder`:

```text
datasets/
+-- train/
|   +-- dark/
|   +-- haze/
|   +-- rain/
|   +-- motion/
|   +-- burstnoise/
|   +-- clean/
+-- small_val/
    +-- dark/
    +-- haze/
    +-- rain/
    +-- motion/
    +-- burstnoise/
    +-- clean/
```

Chạy train DAM (có thể ghi đè qua biến môi trường hoặc tham số CLI):

```bash
cd DAM-module
GPU_ID=0 MODEL_NAME=sfnet DATA_FOLDER=../datasets/train VAL_FOLDER=../datasets/small_val bash train.sh
```

Checkpoint được lưu tại:

```text
DAM-module/save/SupCon/path_models/<experiment_name>/ckpt_epoch_*.pth
```

## 2. Đưa DAM checkpoint vào `main_pipeline`

`main_pipeline` hỗ trợ chọn backbone và đường dẫn checkpoint DAM trực tiếp qua tham số CLI:

- `--degrad_model`: mặc định `sfnet` (hỗ trợ `sfnet`, `resnet18`, `resnet34`, `resnet50`, `resnet101`).
- `--degrad_ckpt`: mặc định `sfnet_new_linear.pth` (tự động tìm trong thư mục hiện tại hoặc `main_pipeline/`).
- `--freeze_degrad`: đóng băng `degrad_net` trong lúc train (tùy chọn).

Đặt checkpoint DAM phù hợp vào `main_pipeline/` (hoặc truyền đường dẫn trực tiếp qua `--degrad_ckpt`):

```bash
cp DAM-module/save/SupCon/path_models/<experiment_name>/ckpt_epoch_XX.pth main_pipeline/sfnet_new_linear.pth
```

## 3. Train & Finetune `main_pipeline`

Chuẩn bị dataset theo hướng dẫn trong `main_pipeline/README.md`. Tất cả data loader mặc định đọc dữ liệu từ `--data_root` (nếu không truyền sẽ dùng `<rootdir>/data`).

Chạy train mẫu:

```bash
cd main_pipeline
GPU_ID=0 ROOTDIR=. EXPNAME=bench_01 bash run.sh --data_root /path/to/data
```

Chạy finetune mẫu:

```bash
cd main_pipeline
GPU_ID=0 ROOTDIR=. EXPNAME=finetune_defocus FT_CORRUP=defocus bash finetune.sh --data_root /path/to/data
```

Checkpoint của pipeline được lưu tại:

```text
<rootdir>/out/<expname>/model_*.pth
```

## 4. Evaluation và Render kết quả

Chạy evaluation (tính PSNR, SSIM, LPIPS và xuất ảnh):

```bash
cd main_pipeline
GPU_ID=0 EXPNAME=bench_01 EVAL_DATASET=scene_test FOLDER_NAME=output_scene bash eval.sh --data_root /path/to/data
```

Render novel view:

```bash
cd main_pipeline
GPU_ID=0 EXPNAME=bench_01 EVAL_SCENE=still CKPT_PATH=out/bench_01/model_870000.pth bash render.sh --data_root /path/to/data
```

## Ghi chú quan trọng

- Kiến trúc `--degrad_model` phải khớp với checkpoint DAM (`--degrad_ckpt`, mặc định `sfnet` + `sfnet_new_linear.pth`).
- Nếu tắt VGG perceptual loss (ví dụ khi `N_rand` không phải số chính phương), truyền `--vgg_loss_weight 0`.
- Không commit file trọng số `.pth`/`.pt`/`.ckpt` hoặc dữ liệu lớn lên Git (đã được cấu hình trong `.gitignore`).

## Tài liệu chi tiết theo module

- DAM-module: xem thêm `DAM-module/README.md`.
- Main pipeline: xem thêm `main_pipeline/README.md`.
