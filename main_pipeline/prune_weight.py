import torch
import argparse

def prune_ibrnet_checkpoint(ckpt_path, output_path, keep_ids):
    """
    Cắt gọt các tensor embeds trong net_coarse của checkpoint IBRNet.
    
    Args:
        ckpt_path (str): Đường dẫn tới file .pth cũ.
        output_path (str): Đường dẫn lưu file .pth mới.
        keep_ids (list of int): Danh sách các task_id (num_id) muốn giữ lại.
    """
    print(f"Loading checkpoint from: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    
    # Checkpoint của bạn được lưu qua hàm save_model() dưới dạng Dictionary
    # chứa: "optimizer", "scheduler", "net_coarse", "feature_net", v.v.
    if "net_coarse" not in checkpoint:
        raise ValueError("Checkpoint không chứa key 'net_coarse'. Bạn có đưa nhầm file không?")
    
    net_coarse_state = checkpoint["net_coarse"]
    
    # Định nghĩa các keys cần cắt gọt
    # Chú ý: Có thể file checkpoint lưu kèm prefix (ví dụ: 'module.q_embeds' nếu dùng DataParallel)
    # nên ta duyệt động để tìm các keys kết thúc bằng các đuôi này.
    target_suffixes = ["embeds"]
    
    modified_keys = 0
    for key in list(net_coarse_state.keys()):
        for suffix in target_suffixes:
            if key.endswith(suffix):
                old_tensor = net_coarse_state[key]
                old_num_ids = old_tensor.shape[0]
                
                # Kiểm tra hợp lệ
                max_keep_id = max(keep_ids)
                if max_keep_id >= old_num_ids:
                    raise IndexError(f"Error at {key}: ID muốn giữ ({max_keep_id}) vượt quá số lượng ID cũ ({old_num_ids}).")
                
                # Tiến hành slicing (chọn đúng các dòng index tương ứng)
                new_tensor = old_tensor[keep_ids]
                
                # Cập nhật lại vào state_dict
                net_coarse_state[key] = new_tensor
                modified_keys += 1
                
                print(f"Pruned '{key}': {old_tensor.shape} -> {new_tensor.shape}")
                
    if modified_keys == 0:
        print("Cảnh báo: Không tìm thấy bất kỳ key nào kết thúc bằng 'q_embeds', 'k_embeds' hoặc 'v_embeds' trong net_coarse.")
    else:
        print(f"Đã cập nhật {modified_keys} tensors.")

    # (Tuỳ chọn) Nếu bạn không muốn lỗi khi load optimizer/scheduler 
    # do mismatch size của các tham số đã bị cắt, ta nên xóa chúng đi
    # để IBRNetModel khởi tạo Optimizer mới từ đầu.
    if "optimizer" in checkpoint:
        print("Đang xóa 'optimizer' state để tránh lỗi mismatch tensor...")
        del checkpoint["optimizer"]
    if "scheduler" in checkpoint:
        print("Đang xóa 'scheduler' state...")
        del checkpoint["scheduler"]
        
    # Ghi lại thành file mới
    print(f"Saving pruned checkpoint to: {output_path}")
    torch.save(checkpoint, output_path)
    print("Xong!")

if __name__ == "__main__":
    # Ví dụ cách cấu hình
    parser = argparse.ArgumentParser(description="Prune embedding weights in IBRNet.")
    parser.add_argument("--ckpt", type=str, required=True, help="Đường dẫn file .pth cũ")
    parser.add_argument("--out", type=str, required=True, help="Đường dẫn lưu file .pth mới")
    parser.add_argument("--keep_ids", type=int, nargs="+", required=True, help="Danh sách ID (cách nhau bởi khoảng trắng). Vd: --keep_ids 0 2 5")
    
    args = parser.parse_args()
    
    prune_ibrnet_checkpoint(args.ckpt, args.out, args.keep_ids)