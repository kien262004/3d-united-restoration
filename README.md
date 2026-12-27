# 3D Degradation Restoration Pipeline

Repo này gồm 2 module chính:

- `DAM-module`: huấn luyện trước khối nhận diện/biểu diễn suy giảm ảnh (Degradation-Aware Module). Checkpoint sinh ra từ module này được dùng để lấy trọng số cho `degrad_net`.
- `main_pipeline`: pipeline phục hồi và render novel view. Pipeline dùng `degrad_net` để trích xuất đặc trưng suy giảm từ các source views, sau đó đưa đặc trưng này vào feature network và rendering network để trả ra kết quả ảnh phục hồi/render.

Luồng tổng quát:

```text
Ảnh suy giảm -> DAM-module pretrain -> checkpoint DAM
checkpoint DAM -> degrad_net trong main_pipeline
main_pipeline + dữ liệu posed multi-view -> ảnh kết quả
```

## Cấu trúc thư mục

```text
.
+-- DAM-module/
|   +-- main_supcon_new.py       # train DAM bằng supervised contrastive learning
|   +-- main_classifier.py       # linear probing/classifier cho DAM
|   +-- infer.py                 # suy luận DAM
|   +-- train.sh                 # lệnh train mẫu
|   +-- networks/                # backbone DAM
+-- main_pipeline/
    +-- train.py                 # train pipeline chính
    +-- eval_transibr.py         # evaluation/render kết quả
    +-- ibrnet/model.py          # khởi tạo degrad_net, feature_net, renderer
    +-- ibrnet/degrad_network.py # kiến trúc degrad_net tương ứng DAM
    +-- configs/                 # config train/eval
    +-- run.sh                   # lệnh train mẫu
    +-- eval.sh                  # lệnh eval mẫu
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

Train DAM:

```bash
cd DAM-module
bash train.sh
```

Lệnh mẫu trong `train.sh` hiện dùng:

```bash
CUDA_VISIBLE_DEVICES=0 python main_supcon_new.py \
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
  --model "resnet34" \
  --size 112
```

Checkpoint được lưu trong:

```text
DAM-module/save/SupCon/path_models/<experiment_name>/ckpt_epoch_*.pth
```

## 2. Đưa DAM checkpoint vào main_pipeline

Trong `main_pipeline/ibrnet/model.py`, `degrad_net` đang được khởi tạo như sau:

```python
self.degrad_net = LinearClassifier(name='resnet34')
self.load_degrad_model()
```

Hàm `load_degrad_model()` mặc định load file:

```text
main_pipeline/sfnet_new_linear.pth
```

Vì vậy sau khi train DAM, cần đặt checkpoint DAM phù hợp vào `main_pipeline`:

```bash
cp DAM-module/save/SupCon/path_models/<experiment_name>/ckpt_epoch_XX.pth main_pipeline/sfnet_new_linear.pth
```

Nếu muốn dùng tên file khác, sửa tham số mặc định trong `main_pipeline/ibrnet/model.py`:

```python
def load_degrad_model(self, filename='sfnet_new_linear.pth'):
```

`degrad_net` nhận source images, trả ra:

- `degrad_feat`: đặc trưng suy giảm dùng để điều kiện hóa `feature_net`.
- `regressed`: đầu ra classifier/regressor phụ trợ cho loại suy giảm.

Trong `train.py`, `finetune.py` và `eval_transibr.py`, luồng sử dụng chính là:

```python
degrad_feat, regressed = model.degrad_net(src_rgbs)
featmaps = model.feature_net(src_rgbs, embed_id=embed_id, degrad_feat=degrad_feat, regressed=regressed)
```

## 3. Train main_pipeline

Chuẩn bị dataset theo hướng dẫn chi tiết trong `main_pipeline/README.md`. Các dataset train/eval thường được đặt dưới thư mục `data/` trong root project hoặc theo `--rootdir`.

Chạy train mẫu:

```bash
cd main_pipeline
bash run.sh
```

Lệnh train chính trong `run.sh`:

```bash
CUDA_VISIBLE_DEVICES=4 python3 -W ignore train.py \
  --config configs/transibr_bigger_full.txt \
  --expname bench_01 \
  --n_iters 300000 \
  --N_rand 324 \
  --i_img 10000 \
  --i_weights 10000 \
  --typeofmodel yesstrgth_dyndeg_emb_wgt_strenc \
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

Checkpoint của pipeline được lưu tại:

```text
<rootdir>/out/<expname>/model_*.pth
```

`rootdir` mặc định trong `main_pipeline/config.py` đang là:

```text
/data/cilab4090/restoration_nerf
```

Khi chạy trên máy khác, nên truyền rõ:

```bash
--rootdir /path/to/project/root
```

## 4. Evaluation và xuất kết quả

Chạy eval mẫu:

```bash
cd main_pipeline
bash eval.sh
```

Hoặc chạy trực tiếp:

```bash
CUDA_VISIBLE_DEVICES=0 python3 -W ignore eval_transibr.py \
  --config configs/transibr_bigger_full.txt \
  --expname bench_01 \
  --run_val \
  --eval_dataset scene_test \
  --typeofmodel yesstrgth_dyndeg_emb_wgt_strenc \
  --viewtrans_depth 8 \
  --rendtrans_depth 8 \
  --N_samples 64 \
  --chunk_size 2000 \
  --folder_name output_scene
```

Kết quả render/evaluation được ghi theo cấu trúc output của `main_pipeline`, thường nằm dưới thư mục `out/<expname>` hoặc thư mục kết quả tương ứng với `--folder_name`.

## Ghi chú quan trọng

- DAM-module phải được train trước main_pipeline nếu muốn dùng đặc trưng suy giảm học được từ dữ liệu.
- Kiến trúc DAM dùng để train checkpoint phải khớp với kiến trúc `degrad_net` trong `main_pipeline`. Cấu hình hiện tại đang dùng `resnet34`.
- Nếu load checkpoint bị mismatch key, kiểm tra checkpoint có key `model` hay là state dict trực tiếp. Hàm `load_degrad_model()` hiện hỗ trợ cả hai dạng cơ bản.
- Với scene test tự thêm, cần kiểm tra lại loader tương ứng trong `main_pipeline/ibrnet/data_loaders/`, đặc biệt các biến như scene path, factor/resolution và `degradation_type`.

## README chi tiết theo module

- DAM-module: xem thêm `DAM-module/README.md`.
- Main pipeline: xem thêm `main_pipeline/README.md`.
