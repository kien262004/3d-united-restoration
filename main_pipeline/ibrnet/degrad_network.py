"""ResNet in PyTorch.
ImageNet-Style ResNet
[1] Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
    Deep Residual Learning for Image Recognition. arXiv:1512.03385
Adapted from: https://github.com/bearpaw/pytorch-classification
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWTForward, DWTInverse
from torchvision import transforms

class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.register_parameter('weight', nn.Parameter(torch.ones(channels)))
        self.register_parameter('bias', nn.Parameter(torch.zeros(channels)))
        self.eps = eps

    def forward(self, x):
        # x: (B, C, H, W)
        # Tính mean và var trên chiều Channel
        mean = x.mean(1, keepdim=True)
        var = (x - mean).pow(2).mean(1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        # Áp dụng weight và bias (reshape để broadcast đúng channel)
        x = x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)
        return x


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, is_last=False):
        super(BasicBlock, self).__init__()
        self.is_last = is_last
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        preact = out
        out = F.relu(out)
        if self.is_last:
            return out, preact
        else:
            return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, is_last=False):
        super(Bottleneck, self).__init__()
        self.is_last = is_last
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        preact = out
        out = F.relu(out)
        if self.is_last:
            return out, preact
        else:
            return out
        

class DWConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(DWConv, self).__init__()
        
        # 1. Depthwise Convolution: dùng groups=in_channels
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size, 
            stride=stride, padding=padding, groups=in_channels, bias=False
        )
        # self.bn1 = LayerNorm2d(in_channels)
        self.bn1 = nn.BatchNorm2d(in_channels)
        
        # 2. Pointwise Convolution: dùng kernel 1x1
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False
        )
        # self.bn2 = LayerNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # Bước 1: Trích xuất không gian (Spatial features)
        x = self.depthwise(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        # Bước 2: Kết hợp kênh (Channel features)
        x = self.pointwise(x)
        x = self.bn2(x)
        x = self.relu(x)
        
        return x

class LowBranch(nn.Module):
    def __init__(self, planes):
        super(LowBranch, self).__init__()
        self.conv1 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.ln1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.ln2 = nn.BatchNorm2d(planes)

    def forward(self, x):
        out = F.relu(self.ln1(self.conv1(x)))
        out = self.ln2(self.conv2(out))
        out += x
        return out
    
class HighBranch(nn.Module):
    def __init__(self, planes):
        super(HighBranch, self).__init__()
        self.conv1 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.ln1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.ln2 = nn.BatchNorm2d(planes)

    def forward(self, x):
        out = F.relu(self.ln1(self.conv1(x)))
        out = self.ln2(self.conv2(out))
        out += x
        return out
    
class Block(nn.Module):
    
    def __init__(self, planes, is_first=False, is_last=False):
        super(Block, self).__init__()
        self.is_first = is_first
        self.is_last = is_last
        self.low_branch = LowBranch(planes)
        if not is_first:
            self.high_branch = HighBranch(planes)
        
        if is_last:
            self.conv1 = nn.Conv2d(planes*2, planes*2, kernel_size=3, stride=1, padding=1, bias=False)
            self.ln1 = nn.BatchNorm2d(planes*2)
            self.conv2 = nn.Conv2d(planes*2, planes*2, kernel_size=3, stride=1, padding=1, bias=False)
            self.ln2 = nn.BatchNorm2d(planes*2)


        
    def forward(self, x, x_high=None):
        out = self.low_branch(x)
        if not self.is_first:
            out_high = self.high_branch(x_high)
            if self.is_last:
                out = F.relu(self.ln1(self.conv1(torch.concat([out, out_high], dim=1))))
                out = self.ln2(self.conv2(out))
                return out
            return out, out_high
        return out
    
class DWTDown(nn.Module):
    def __init__(self, planes):
        super(DWTDown, self).__init__()
        self.xfm = DWTForward(J=1, mode='zero', wave='haar')
        self.fusion_high = DWConv(planes*3, planes)
    
    def forward(self, x):
        x_low, x_high = self.xfm(x)
        x_high = x_high[0]
        b, c, n, h, w = x_high.shape
        x_high = x_high.view(b, c*n, h, w)
        x_high = self.fusion_high(x_high)
        return x_low, x_high

# class DWTDown(nn.Module):
#     def __init__(self, planes):
#         super(DWTDown, self).__init__()
        
#         # 1. Dùng Conv2d để thực hiện Haar DWT
#         # Số channel đầu ra = planes * 4 (Tương ứng với 4 sub-bands: LL, LH, HL, HH)
#         self.dwt_conv = nn.Conv2d(
#             in_channels=planes, 
#             out_channels=planes * 4, 
#             kernel_size=2, 
#             stride=2, 
#             padding=0, 
#             groups=planes, 
#             bias=False
#         )

#         ll = torch.tensor([[ 0.5,  0.5], 
#                            [ 0.5,  0.5]])

#         lh = torch.tensor([[ 0.5,  0.5], 
#                            [-0.5, -0.5]])

#         hl = torch.tensor([[ 0.5, -0.5], 
#                            [ 0.5, -0.5]])

#         hh = torch.tensor([[ 0.5, -0.5], 
#                            [-0.5,  0.5]])
        
#         # Build tensor weights cho Conv2d
#         weight = torch.zeros(planes * 4, 1, 2, 2)
#         for i in range(planes):
#             weight[i*4 + 0, 0] = ll
#             weight[i*4 + 1, 0] = lh
#             weight[i*4 + 2, 0] = hl
#             weight[i*4 + 3, 0] = hh
            
#         # Gán weights và đóng băng (không cập nhật gradient cho lớp này)
#         self.dwt_conv.weight = nn.Parameter(weight, requires_grad=False)
        
#         # 3. Lớp nén đặc trưng (giữ nguyên như thiết kế của bạn)
#         self.fusion_high = DWConv(planes * 3, planes)

#     def forward(self, x):
#         B, C, H, W = x.shape
        
#         # Xử lý padding nếu ảnh có kích thước lẻ (tránh lỗi khi stride=2)
#         if H % 2 != 0 or W % 2 != 0:
#             x = F.pad(x, (0, W % 2, 0, H % 2))
            
#         # Áp dụng Haar Wavelet bằng Convolution
#         out = self.dwt_conv(x)  # Shape: (B, planes * 4, H/2, W/2)
        
#         # Tách các sub-bands
#         B, _, H2, W2 = out.shape
#         out = out.view(B, C, 4, H2, W2)
        
#         # x_low là dải tần số thấp (LL)
#         x_low = out[:, :, 0, :, :].contiguous()  # Shape: (B, C, H/2, W/2)
        
#         # x_high chứa LH, HL, HH
#         x_high = out[:, :, 1:, :, :].contiguous()  # Shape: (B, C, 3, H/2, W/2)
        
#         # Nén kênh tần số cao bằng DWConv giống ý tưởng ban đầu của bạn
#         x_high = x_high.view(B, C * 3, H2, W2)
#         x_high = self.fusion_high(x_high)
        
#         return x_low, x_high
    
class SFNet(nn.Module):
    def __init__(self, block, num_blocks, in_channel=3):
        super(SFNet, self).__init__()
        
        self.in_planes = 64
        self.conv1 = nn.Conv2d(in_channel, 64, kernel_size=3, stride=1, padding=1,
                               bias=False)
        self.ln1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], is_first=True)
        self.layer2 = self._make_layer(block, 64, num_blocks[1])
        self.layer3 = self._make_layer(block, 128, num_blocks[2])
        self.layer4 = self._make_layer(block, 256, num_blocks[3])
        self.down1 = DWTDown(64)
        self.down2 = DWTDown(128)
        self.down3 = DWTDown(256)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def _make_layer(self, block, planes, num_blocks, is_first=False):
        layers = []
        for i in range(num_blocks):
            is_last = True if (not is_first and i == num_blocks - 1) else False
            layers.append(block(planes, is_first=is_first, is_last=is_last))
        return nn.ModuleList(layers)
    
    def run_layer(self, layer, x, x_high=None):
        for idx, block in enumerate(layer):
            if x_high is None:
                x = block(x)
            else:
                if idx != len(layer) - 1:
                    x, x_high = block(x, x_high)
                else:
                    x = block(x, x_high)
        return x
    
    def forward(self, x):
        spatial_feats = []
        out = F.relu(self.ln1(self.conv1(x)))
        out = self.run_layer(self.layer1, out)
        # print(out[:,:,0,0])
        out, out_high = self.down1(out)
        out = self.run_layer(self.layer2, out, out_high)
        # spatial_feats.append(out)
        
        out, out_high = self.down2(out)
        out = self.run_layer(self.layer3, out, out_high)
        spatial_feats.append(out)
        
        out, out_high = self.down3(out)
        out = self.run_layer(self.layer4, out, out_high)
        spatial_feats.append(out)
        
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        return out, spatial_feats

class ResNet(nn.Module):
    def __init__(self, block, num_blocks, in_channel=3, zero_init_residual=False):
        super(ResNet, self).__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(in_channel, 64, kernel_size=3, stride=1, padding=1,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves
        # like an identity. This improves the model by 0.2~0.3% according to:
        # https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for i in range(num_blocks):
            stride = strides[i]
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x, layer=100):
        spatial_feats = []

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        # spatial_feats.append(out)
        out = self.layer2(out)
        # spatial_feats.append(out)
        out = self.layer3(out)
        spatial_feats.append(out)

        out = self.layer4(out)
        spatial_feats.append(out)

        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        return out, spatial_feats


def resnet18(**kwargs):
    return ResNet(BasicBlock, [2, 2, 2, 2], **kwargs)


def resnet34(**kwargs):
    return ResNet(BasicBlock, [3, 4, 6, 3], **kwargs)


def resnet50(**kwargs):
    return ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)


def resnet101(**kwargs):
    return ResNet(Bottleneck, [3, 4, 23, 3], **kwargs)

def sfnet(**kwargs):
    return SFNet(Block, [2, 2, 2, 2], **kwargs)


model_dict = {
    'sfnet': [sfnet, 512],
    'resnet18': [resnet18, 512],
    'resnet34': [resnet34, 512],
    'resnet50': [resnet50, 2048],
    'resnet101': [resnet101, 2048],
}


class SupConResNet(nn.Module):
    """backbone + projection head"""
    def __init__(self, name='resnet50', head='mlp', feat_dim=128):
        super(SupConResNet, self).__init__()
        self.transform = transforms.Compose([
            transforms.Normalize(
                mean=(0.4914, 0.4822, 0.4465),
                std=(0.2675, 0.2565, 0.2761)
            )
        ])
        model_fun, dim_in = model_dict[name]
        self.encoder = model_fun()
        if head == 'linear':
            self.head = nn.Linear(dim_in, feat_dim)
        elif head == 'mlp':
            self.head = nn.Sequential(
                nn.Linear(dim_in, dim_in),
                nn.ReLU(inplace=True),
                nn.Linear(dim_in, feat_dim)
            )
        else:
            raise NotImplementedError(
                'head not supported: {}'.format(head))

    def forward(self, x):
        x = self.transform(x)
        raw_feat, spatial_feats = self.encoder(x)
        # print(feat.shape)
        feat = F.normalize(self.head(raw_feat), dim=1)
        return raw_feat, spatial_feats

class LinearClassifier(nn.Module):
    def __init__(self, name='resnet50', num_classes=6):
        super(LinearClassifier, self).__init__()
        self.transform = transforms.Compose([
            transforms.Normalize(
                mean=(0.4914, 0.4822, 0.4465),
                std=(0.2675, 0.2565, 0.2761)
            )
        ])
        model_fun, feat_dim = model_dict[name]
        self.encoder = model_fun()
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        # Đóng băng encoder ở mức forward để tiết kiệm bộ nhớ
        # print(x[:,:,0, 0])
        x = self.transform(x)
        # print(x.shape)
        # with torch.no_grad():
        raw_feat, spatial_feats = self.encoder(x)
            # print(raw_feat)

        # print(self.fc(raw_feat))
        return raw_feat, self.fc(raw_feat.mean(0).unsqueeze(0))
        
import time
if __name__ == "__main__":
    # --- 1. Cấu hình ban đầu ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 16  # Nên tăng batch_size (ví dụ 16 hoặc 32) để GPU chạy hết công suất
    input_channels = 3
    height, width = 400, 600
    
    print(f"Đang test tốc độ trên thiết bị: {device} | Batch size: {batch_size}")
    
    dummy_input = torch.randn(batch_size, input_channels, height, width).to(device)
    model = SupConResNet('sfnet').to(device)
    
    num_warmup = 50
    num_iters = 200

    # ==========================================
    # PHẦN 1: ĐO TỐC ĐỘ INFERENCE (CHỈ FORWARD)
    # ==========================================
    model.eval()
    
    # Warm-up
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_input)
    if device.type == 'cuda': torch.cuda.synchronize()
    
    # Benchmark
    start_time = time.time()
    with torch.no_grad():
        for _ in range(num_iters):
            _ = model(dummy_input)
    if device.type == 'cuda': torch.cuda.synchronize()
    
    time_infer = (time.time() - start_time) / num_iters
    fps_infer = batch_size / time_infer
    
    # ==========================================
    # PHẦN 2: ĐO TỐC ĐỘ TRAINING (FORWARD + BACKWARD)
    # ==========================================
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()
    
    # Dummy target cho loss
    dummy_target = torch.randn(batch_size, 128).to(device) # Giả sử feat_dim = 128
    
    # Warm-up
    for _ in range(num_warmup):
        optimizer.zero_grad()
        out = model(dummy_input)
        loss = loss_fn(out[0], dummy_target)
        loss.backward()
        optimizer.step()
    if device.type == 'cuda': torch.cuda.synchronize()
    
    # Benchmark
    start_time = time.time()
    for _ in range(num_iters):
        optimizer.zero_grad()
        out = model(dummy_input)
        loss = loss_fn(out[0], dummy_target)
        loss.backward()
        optimizer.step()
    if device.type == 'cuda': torch.cuda.synchronize()
    
    time_train = (time.time() - start_time) / num_iters
    fps_train = batch_size / time_train

    # ==========================================
    # IN KẾT QUẢ
    # ==========================================
    print("\n" + "="*50)
    print(f"{'CHẾ ĐỘ':<15} | {'Thời gian/Batch':<15} | {'Throughput (FPS)':<15}")
    print("="*50)
    print(f"{'Inference':<15} | {time_infer*1000:>10.2f} ms | {fps_infer:>10.2f} ảnh/s")
    print(f"{'Training':<15} | {time_train*1000:>10.2f} ms | {fps_train:>10.2f} ảnh/s")
    print("="*50)