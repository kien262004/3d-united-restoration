# Main Pipeline — 3D United Restoration

Pipeline huấn luyện, finetune, đánh giá và render novel view cho bài toán phục hồi cảnh 3D đa suy giảm (**3D United Restoration**).

Pipeline kết hợp 3 thành phần chính:
1. **`degrad_net`** (`ibrnet/degrad_network.py`): nạp trọng số từ [`DAM-module`](../DAM-module/README.md) để trích xuất đặc trưng suy giảm (`degrad_feat`, `regressed`) từ các source views.
2. **`feature_net`** (`ibrnet/feature_network.py`): mạng ResUNet trích xuất bản đồ đặc trưng 2D được điều kiện hóa theo đặc trưng suy giảm.
3. **`net_coarse` / `net_fine`** (`ibrnet/transformer_network.py`, `ibrnet/mlp_network.py`): tổng hợp thông tin đa góc nhìn (view + ray transformer) để tái tạo ảnh sạch và bản đồ độ sâu ở góc nhìn mới.

## Cấu trúc thư mục

```text
main_pipeline/
├── config.py               # Định nghĩa toàn bộ CLI arguments (hỗ trợ configargparse)
├── train.py                # Vòng lặp huấn luyện chính (hỗ trợ DDP, TensorBoard, logging)
├── finetune.py             # Entrypoint finetune (tái sử dụng train.py với --finetune)
├── eval_transibr.py        # Đánh giá PSNR / SSIM / LPIPS và xuất ảnh dự đoán
├── render_gsn.py           # Render chuỗi ảnh novel view
├── utils.py                # Hàm tính PSNR, SSIM, LPIPS, colorize depth và tiện ích ảnh
├── configs/
│   ├── transibr_bigger_full.txt
│   └── transibr_bigger_full_finetune.txt
├── ibrnet/
│   ├── model.py            # Quản lý degrad_net, feature_net, net_coarse/net_fine, ckpt
│   ├── degrad_network.py   # Kiến trúc DAM (sfnet, resnet18/34/50/101)
│   ├── feature_network.py  # ResUNet feature extractor
│   ├── transformer_network.py / mlp_network.py / prompt_block.py
│   ├── criterion.py        # MSE + VGGPerceptualLoss (load VGG16 1 lần, dynamic patch)
│   ├── runtime_utils.py    # Hàm dùng chung: device, logging, feature extraction, render view
│   ├── projection.py / sample_ray.py / render_ray.py / render_image.py
│   └── data_loaders/       # Các dataset loader (resolve path qua --data_root / <rootdir>/data)
├── data_generation/        # Script sinh dữ liệu suy giảm & ước lượng độ sâu (MiDaS)
├── eval_scripts/           # Các script đánh giá theo từng benchmark
├── run.sh / eval.sh / finetune.sh / render.sh
```

## Cài đặt môi trường

Các thư viện Python chính cần thiết:

```bash
pip install torch torchvision ConfigArgParse imageio imageio-ffmpeg \
  matplotlib numpy opencv-contrib-python Pillow scipy lpips \
  scikit-image natsort tensorboard
```

Nếu sử dụng công cụ sinh dữ liệu suy giảm cần depth map (`data_generation/`), đặt trọng số MiDaS vào `data_generation/MiDaS/weights/`.

## Tổ chức dữ liệu

Tất cả data loader tự động lấy thư mục gốc dữ liệu từ `--data_root` (nếu bỏ trống sẽ dùng `<rootdir>/data`):

```text
<data_root>/
├── ibrnet_collected_1/              # Train (IBRNet scenes)
├── ibrnet_collected_2/              # Train (IBRNet scenes)
├── real_iconic_noface/              # Train (LLFF iconic scenes)
├── nerf_llff_data/                  # Eval (LLFF)
├── eval_dataset/
│   ├── LOM_full/                    # aleth_nerf (Low-light)
│   ├── REVIDE_inside/               # revide (Haze)
│   ├── ScatterNerf/                 # scatter_nerf (Real haze)
│   ├── blur/                        # scene_test / deblursynmotion
│   ├── synthetic_defocus_blur/      # scene_test_defocus
│   ├── real_camera_motion_blur/     # deblurrealmotion
│   └── real_defocus_blur/           # deblurrealdefocus
└── real_data/
    ├── dark/llnerf/                 # llnerf
    ├── noise/                       # nannerf
    ├── rain/                        # realrain
    └── snow/                        # realsnow
```

## Các tham số CLI quan trọng

| Tham số | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `--config` | `None` | Đường dẫn file config trong `configs/` |
| `--rootdir` | thư mục `main_pipeline/` | Thư mục gốc lưu `out/<expname>/` và mặc định cho `data/` |
| `--data_root` | `""` (`<rootdir>/data`) | Thư mục gốc chứa toàn bộ datasets |
| `--expname` | `default_exp` | Tên thí nghiệm (lưu checkpoint & log tại `<rootdir>/out/<expname>`) |
| `--degrad_model` | `sfnet` | Backbone cho `degrad_net` (`sfnet`, `resnet18`, `resnet34`, `resnet50`, `resnet101`) |
| `--degrad_ckpt` | `sfnet_new_linear.pth` | Checkpoint DAM khởi tạo (tự tìm theo cwd hoặc `main_pipeline/`) |
| `--freeze_degrad` | `False` | Đóng băng trọng số `degrad_net` khi train |
| `--lrate_degrad` | `1e-5` | Learning rate riêng cho `degrad_net` |
| `--vgg_loss_weight` | `0.01` | Trọng số VGG perceptual loss (đặt `0` để tắt khi `N_rand` không phải số chính phương) |
| `--ckpt_path` | `""` | Chỉ định trực tiếp một file `.pth` để nạp khi train/eval/render |

## Hướng dẫn sử dụng

### 1. Huấn luyện (Training)

Đặt checkpoint DAM (`sfnet_new_linear.pth`) vào `main_pipeline/` hoặc truyền `--degrad_ckpt /path/to/dam.pth`, sau đó chạy:

```bash
cd main_pipeline
GPU_ID=0 ROOTDIR=. EXPNAME=bench_01 bash run.sh --data_root /path/to/data
```

Hoặc chạy trực tiếp:

```bash
CUDA_VISIBLE_DEVICES=0 python3 -W ignore train.py \
  --config configs/transibr_bigger_full.txt \
  --rootdir . \
  --data_root /path/to/data \
  --expname bench_01 \
  --degrad_model sfnet \
  --degrad_ckpt sfnet_new_linear.pth \
  --n_iters 300000 \
  --N_rand 324 \
  --i_img 10000 \
  --i_weights 10000 \
  --pretrained_allweights \
  --viewtrans_depth 8 \
  --rendtrans_depth 8 \
  --ft_corrup gen \
  --train_dataset llff_dyn+ibrnet_collected_dyn \
  --eval_dataset aleth_nerf \
  --sample_mode center \
  --N_samples 64 \
  --eval_scenes bike
```

### 2. Finetuning trên suy giảm mới

```bash
GPU_ID=0 ROOTDIR=. EXPNAME=finetune_defocus FT_CORRUP=defocus bash finetune.sh --data_root /path/to/data
```

### 3. Đánh giá (Evaluation)

Tính **PSNR**, **SSIM**, **LPIPS** và xuất ảnh phục hồi + depth map:

```bash
GPU_ID=0 \
ROOTDIR=. \
EXPNAME=bench_01 \
EVAL_DATASET=scene_test \
FOLDER_NAME=output_scene \
bash eval.sh --data_root /path/to/data --ckpt_path /path/to/model_870000.pth
```

### 4. Render Novel View

```bash
GPU_ID=0 \
ROOTDIR=. \
EXPNAME=bench_01 \
EVAL_DATASET=llff_render \
EVAL_SCENE=still \
FOLDER_NAME=render_video \
CKPT_PATH=out/bench_01/model_870000.pth \
bash render.sh --data_root /path/to/data
```

## Cấu trúc thư mục output

```text
<rootdir>/out/<expname>/
├── args.txt            # Toàn bộ tham số đã dùng
├── config.txt          # Bản sao file config
├── train.log           # Log huấn luyện dạng văn bản
├── tensorboard/        # Log TensorBoard (loss, lr, PSNR)
├── model_XXXXXX.pth    # Checkpoint định kỳ
└── <folder_name>/      # Ảnh kết quả evaluation / render
```

## Tham khảo

Pipeline này được phát triển kế thừa từ **GAURA**, **GNT** và **IBRNet**:

```bibtex
@inproceedings{gupta2024gaura,
  title={GAURA: Generalizable Approach for Unified Restoration and Rendering of Arbitrary Views},
  author={Gupta, Vinayak and Girish, Rongali Simhachala Venkata and Mukund Varma, T and Tewari, Ayush and Mitra, Kaushik},
  booktitle={ECCV},
  year={2024}
}
```