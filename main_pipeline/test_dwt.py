import torch
import torch.nn as nn
import time
from pytorch_wavelets import DWTForward

# --- 1. Bản MỚI (Chỉ tính DWT bằng Conv2d, không có Fusion) ---
class CustomDWTForward(nn.Module):
    def __init__(self, planes):
        super(CustomDWTForward, self).__init__()
        self.dwt_conv = nn.Conv2d(
            in_channels=planes, out_channels=planes * 4, 
            kernel_size=2, stride=2, padding=0, groups=planes, bias=False
        )
        
        # Hệ số Haar Wavelet 2D chuẩn
        ll = torch.tensor([[ 0.5,  0.5], 
                           [ 0.5,  0.5]])
        
        # Dải tần số cao LH (High trên trục Y, Low trên trục X)
        lh = torch.tensor([[ 0.5,  0.5], 
                           [-0.5, -0.5]])
                           
        # Dải tần số cao HL (Low trên trục Y, High trên trục X)
        hl = torch.tensor([[ 0.5, -0.5], 
                           [ 0.5, -0.5]])
                           
        # Dải tần số cao HH (High trên trục Y, High trên trục X)
        hh = torch.tensor([[ 0.5, -0.5], 
                           [-0.5,  0.5]])
        
        weight = torch.zeros(planes * 4, 1, 2, 2)
        for i in range(planes):
            weight[i*4 + 0, 0] = ll
            weight[i*4 + 1, 0] = lh
            weight[i*4 + 2, 0] = hl
            weight[i*4 + 3, 0] = hh
            
        self.dwt_conv.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x):
        import torch.nn.functional as F
        B, C, H, W = x.shape
        if H % 2 != 0 or W % 2 != 0:
            x = F.pad(x, (0, W % 2, 0, H % 2))
            
        out = self.dwt_conv(x)
        B, _, H2, W2 = out.shape
        out = out.view(B, C, 4, H2, W2)
        
        yl = out[:, :, 0, :, :]      # Tần số thấp (LL)
        yh = out[:, :, 1:, :, :]     # Tần số cao (LH, HL, HH)
        
        # Trả về format giống hệt pytorch_wavelets (tuple gồm yl và list[yh])
        return yl, [yh]

# --- 2. Hàm kiểm tra tính chính xác ---
def verify_correctness(old_module, new_module, x):
    print("=== 1. KIỂM TRA ĐỘ CHÍNH XÁC ===")
    with torch.no_grad():
        yl_old, yh_old_list = old_module(x)
        yl_new, yh_new_list = new_module(x)
        
    diff_yl = torch.abs(yl_old - yl_new).max().item()
    diff_yh = torch.abs(yh_old_list[0] - yh_new_list[0]).max().item()
    
    print(f"Sai số lớn nhất dải Low (LL) : {diff_yl:.10f}")
    print(f"Sai số lớn nhất dải High   : {diff_yh:.10f}")
    if diff_yl < 1e-5 and diff_yh < 1e-5:
        print("✅ Kết quả: Hai module tính toán giống hệt nhau!\n")
    else:
        print("❌ Cảnh báo: Có sự khác biệt lớn!\n")

# --- 3. Hàm Benchmark ---
def benchmark_module(name, module, x, num_warmup=100, num_iters=1000):
    module.eval()
    
    # Warm-up (Khởi động GPU)
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = module(x)
    torch.cuda.synchronize()
    
    # Bắt đầu đo
    start_time = time.time()
    with torch.no_grad():
        for _ in range(num_iters):
            _ = module(x)
    torch.cuda.synchronize()
    end_time = time.time()
    
    total_time = end_time - start_time
    time_per_pass = (total_time / num_iters) * 1000 # Đổi ra ms
    
    print(f"[{name}]")
    print(f"  - Thời gian chạy 1 pass : {time_per_pass:.4f} ms")
    print("-" * 50)
    return time_per_pass

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Thiết bị đang test: {device}\n")
    
    # Giả lập đầu vào: Batch 32, Channels 64, Resolution 112x112
    planes = 64
    x = torch.randn(32, planes, 400, 600).to(device)
    
    # Khởi tạo 2 module
    old_dwt = DWTForward(J=1, mode='zero', wave='haar').to(device)
    new_dwt = CustomDWTForward(planes).to(device)
    
    # Chạy kiểm tra
    verify_correctness(old_dwt, new_dwt, x)
    
    print("=== 2. KẾT QUẢ BENCHMARK (1000 vòng lặp) ===")
    time_old = benchmark_module("DWTForward (pytorch_wavelets)", old_dwt, x)
    time_new = benchmark_module("CustomDWTForward (Conv2d thuần)", new_dwt, x)
    
    if time_new < time_old:
        speedup = time_old / time_new
        print(f"🚀 KẾT LUẬN: Bản Conv2d nhanh hơn {speedup:.2f} lần so với bản gốc!")
    else:
        print("⚠️ KẾT LUẬN: Không có sự cải thiện về tốc độ trên thiết bị này.")