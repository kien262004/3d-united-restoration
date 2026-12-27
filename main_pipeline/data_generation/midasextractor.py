from MiDaS.midas.model_loader import default_models, load_model
import torch.nn.functional as F
from torchvision import transforms
import torch
import numpy as np


class MiDaSExtractor:
    def __init__(self, device=None):
        self.model, self.transform, net_w, net_h = load_model(device, "data_generation/MiDaS/weights/dpt_beit_large_512.pt", "dpt_beit_large_512", False, None, False)
        self.to_tensor = transforms.ToTensor()
        self.norm = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, img, bits=1):
        img = self.to_tensor(img)[None, :, :, :]
        orig_size = img.shape[2:] # (Height, Width)
        
        # Sửa lại index của img.shape:
        # img.shape[3] là Width, img.shape[2] là Height
        width, height = self.transform.transforms[0].get_size(
            img.shape[3], img.shape[2]
        )
        
        # Đảm bảo height và width luôn > 0 (phòng trường hợp ảnh quá dẹt hoặc logic transforms lỗi)
        height = max(32, height)
        width = max(32, width)

        img = F.interpolate(img, size=(height, width), mode="bicubic", align_corners=False)
        img = self.norm(img)
        
        # Đưa dữ liệu lên đúng device (cuda)
        depth = self.model.forward(img.to(self.device))
        
        if depth.ndim == 3:
            depth = depth[:, None, :, :]
            
        depth = F.interpolate(depth, size=orig_size, mode="bicubic", align_corners=False)
        depth = depth.squeeze().detach().cpu().numpy()

        depth_min = depth.min()
        depth_max = depth.max()
        # max_val = (2**(8*bits))-1
        max_val = 1
        if depth_max - depth_min > np.finfo("float").eps:
            out = max_val * (depth - depth_min) / (depth_max - depth_min)
        else:
            out = np.zeros(depth.shape, dtype=depth.dtype)
        # out = out * 0.2 + 0.4
        # out = depth
        # print(depth_min, depth_max)
        return out