# import torch

# def convert_checkpoint_to_params(old_ckpt_path, new_ckpt_path):
#     print(f"Đang đọc checkpoint từ: {old_ckpt_path}")
#     checkpoint = torch.load(old_ckpt_path, map_location="cpu")
    
#     # Hàm hỗ trợ đổi tên key
#     def fix_state_dict(state_dict):
#         if not isinstance(state_dict, dict):
#             return state_dict
            
#         new_dict = {}
#         count = 0
#         for k, v in state_dict.items():
#             print(k, v)
#             if k.endswith("embeds.weight"):
#                 new_k = k.replace("embeds.weight", "embeds")
#                 new_dict[new_k] = v
#                 count += 1
#             else:
#                 new_dict[k] = v
#         print(f" -> Đã chuyển đổi {count} key 'embeds.weight' sang 'embeds'.")
#         return new_dict

#     # Xử lý các mạng trong checkpoint
#     if "net_coarse" in checkpoint:
#         print("Xử lý net_coarse...")
#         checkpoint["net_coarse"] = fix_state_dict(checkpoint["net_coarse"])
        
#     if "net_fine" in checkpoint and checkpoint["net_fine"] is not None:
#         print("Xử lý net_fine...")
#         checkpoint["net_fine"] = fix_state_dict(checkpoint["net_fine"])

#     # if "feature_net" in checkpoint:
#     #     print("Xử lý feature_net...")
#     #     checkpoint["feature_net"] = fix_state_dict(checkpoint["feature_net"])

#     # Lưu lại checkpoint mới
#     torch.save(checkpoint, new_ckpt_path)
#     print(f"✅ Đã lưu checkpoint định dạng mới tại: {new_ckpt_path}")

# # --- CHẠY CHUYỂN ĐỔI ---
# old_file = "out/model_1120000.pth"
# new_file = "model_converted_01.pth"
# convert_checkpoint_to_params(old_file, new_file)

import torch

# 1. Load checkpoint của toàn bộ mô hình (load lên CPU để tránh tốn VRAM)
checkpoint = torch.load('/datanas09/kiennh/nerf-gan/DR-learning/save/Linear/Linear_path_sfnet_lr_0.1/last.pth', map_location='cpu')

# Tùy cách bạn lưu trước đó, trọng số có thể nằm trong key 'state_dict' hoặc 'model'
state_dict = checkpoint.get('state_dict', checkpoint)

# 2. Định nghĩa tiền tố của module bạn muốn tách (ví dụ: module tên là 'generator')
module_prefix = 'degrad_net'
module_state_dict = {}
print(state_dict)
# 3. Lọc và đổi tên các keys
# for key in state_dict.keys():
#     print(key)
#     if key.startswith(module_prefix):
#         module_state_dict['model'] = state_dict[key]

# 4. Lưu lại dictionary mới thành một file checkpoint độc lập
# torch.save(module_state_dict, 'degrad_net.pth')
print(f"Đã trích xuất {len(module_state_dict)} tensors cho module.")