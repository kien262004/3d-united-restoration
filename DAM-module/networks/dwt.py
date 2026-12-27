import torch
import torch.nn as nn
from pytorch_wavelets import DWTForward

class WaveletDownsample(nn.Module):
    """
    Khối Downsample dùng pytorch_wavelets thay thế cho Conv(stride=2) trong ResNet.
    """
    def __init__(self, in_channels, out_channels, wavelet_type='haar'):
        super().__init__()
        
        # J=1: Biến đổi 1 mức (giảm ảnh đi 1 nửa)
        # mode='zero': Cách xử lý padding ở viền ảnh (zero padding)
        # wave='haar': Bạn có thể đổi sang 'db2', 'bior1.3'... để thử nghiệm
        self.dwt = DWTForward(J=1, mode='zero', wave=wavelet_type)
        
        # Ép 4 kênh tần số (1 từ Yl, 3 từ Yh) về đúng số kênh yêu cầu của ResNet
        self.channel_compress = nn.Conv2d(
            in_channels * 4, 
            out_channels, 
            kernel_size=1, 
            stride=1, 
            padding=0, 
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        # 1. Đi qua biến đổi Wavelet
        Yl, Yh = self.dwt(x)
        
        # Yl shape   : [B, C, H/2, W/2]
        # Yh[0] shape: [B, C, 3, H/2, W/2]

        # 2. Xử lý phần tần số cao (Yh)
        # Lấy thông tin kích thước để reshape
        B, C, _, H_half, W_half = Yh[0].shape
        
        # Gộp chiều Channel (C) và chiều 3 dải tần (3) lại với nhau
        Yh_reshaped = Yh[0].view(B, C * 3, H_half, W_half)
        
        # 3. Nối Yl và Yh lại
        # Kết quả sẽ có shape: [B, C * 4, H/2, W/2]
        out = torch.cat([Yl, Yh_reshaped], dim=1)
        
        # 4. Đưa qua Conv 1x1 để điều chỉnh số Channel về out_channels
        out = self.channel_compress(out)
        out = self.bn(out)
        
        return out

# --- Test thử xem code chạy đúng không ---
if __name__ == "__main__":
    # Giả sử đầu vào từ lớp ResNet trước đó có 64 channels, kích thước 128x128
    dummy_input = torch.randn(1, 64, 128, 128).cuda()
    
    # Khối ResNet tiếp theo yêu cầu đầu vào là 128 channels, kích thước 64x64
    downsample_block = WaveletDownsample(in_channels=64, out_channels=128).cuda()
    
    output = downsample_block(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}") 
    # Kết quả kỳ vọng: Output shape: torch.Size([1, 128, 64, 64])