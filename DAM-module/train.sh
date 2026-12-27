# CUDA_VISIBLE_DEVICES=0 python main_supcon.py --batch_size 64 --learning_rate 0.001  --temp 0.1 --cosine --num_workers 4 --epochs 100 --lr_decay_epochs "50,80,90,95" \
# --dataset path \
# --data_folder ../datasets/train \
# --mean "(0.4914, 0.4822, 0.4465)" \
# --std "(0.2675, 0.2565, 0.2761)" \
# --method SupCon \
# --print_freq 1 \
# --save_freq 1 \
# --model "sfnet" \
# --temp 0.1 \
# --size 112


CUDA_VISIBLE_DEVICES=0 python main_supcon_new.py --batch_size 64 --learning_rate 0.001  --temp 0.1 --cosine --num_workers 4 --epochs 100 --lr_decay_epochs "50,80,90,95" \
--dataset path \
--data_folder ../datasets/train \
--val_folder ../datasets/small_val \
--mean "(0.4914, 0.4822, 0.4465)" \
--std "(0.2675, 0.2565, 0.2761)" \
--method SupCon \
--print_freq 1 \
--save_freq 5 \
--model "resnet34" \
--temp 0.1 \
--size 112

