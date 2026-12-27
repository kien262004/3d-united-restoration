#!/bin/bash

# 1. Định nghĩa đường dẫn gốc tới tập dữ liệu NeRF
# Thay đổi đường dẫn này cho khớp với thực tế trên DGX của bạn
DATASET_ROOT="../../../GNT/data/nerf_llff_data"
export PYTHONPATH=$PYTHONPATH:$(dirname $(pwd))
# 2. Duyệt qua từng scene (thư mục con) trong root
for scene in "$DATASET_ROOT"/*/; do
    if [ -d "$scene" ]; then
        scene_name=$(basename "$scene")
        echo "------------------------------------------------"
        echo "🚀 Đang xử lý Scene: $scene_name"
        
        # 3. Tìm các thư mục có tên bắt đầu là 'images' (images, images_4, images_8, ...)
        # và không phải là thư mục '_depth' đã có sẵn
        for img_dir in "$scene"images_4/; do
            # Kiểm tra nếu thư mục tồn tại và không kết thúc bằng '_depth'
            if [[ -d "$img_dir" && ! "$img_dir" == *"_depth/" ]]; then
                
                input_path=$(readlink -f "$img_dir")
                # Xóa dấu gạch chéo cuối cùng và thêm _depth
                output_path="${input_path%/}_depth"
                
                echo "📸 Folder: $(basename "$input_path")"
                echo "📂 Output: $(basename "$output_path")"

                # 4. Thực thi lệnh Python
                python3 run.py \
                    --model_type dpt_beit_large_512 \
                    --input_path "$input_path" \
                    --output_path "$output_path"
                
                if [ $? -eq 0 ]; then
                    echo "✅ Thành công: $scene_name/$(basename "$output_path")"
                else
                    echo "❌ Lỗi tại: $scene_name/$(basename "$input_path")"
                fi
            fi
        done
    fi
done

echo "--- HOÀN TẤT TẤT CẢ CÁC SCENE ---"