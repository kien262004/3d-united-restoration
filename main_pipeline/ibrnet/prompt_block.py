## PromptIR: Prompting for All-in-One Blind Image Restoration
## Vaishnav Potlapalli, Syed Waqas Zamir, Salman Khan, and Fahad Shahbaz Khan
## https://arxiv.org/abs/2306.13090


import torch
# print(torch.__version__)
import torch.nn as nn
import torch.nn.functional as F
from pdb import set_trace as stx
import numbers

from einops import rearrange
from einops.layers.torch import Rearrange
import time
import numpy as np
import math

##########################################################################
## Layer Norm

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x,h,w):
    return rearrange(x, 'b (h w) c -> b c h w',h=h,w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight
    

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type =='BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)



##########################################################################
## Gated-Dconv Feed-Forward Network (GDFN)
# class FeedForward(nn.Module):
#     def __init__(self, dim, ffn_expansion_factor, bias):
#         super(FeedForward, self).__init__()

#         hidden_features = int(dim*ffn_expansion_factor)

#         self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)

#         self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)

#         self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

#     def forward(self, x):
#         x = self.project_in(x)
#         x1, x2 = self.dwconv(x).chunk(2, dim=1)
#         x = F.gelu(x1) * x2
#         x = self.project_out(x)
#         return x

# class FeedForward_Emb(nn.Module):
#     def __init__(self, dim, hid_dim, dp_rate):
#         super(FeedForward_Emb, self).__init__()
#         self.fc1 = nn.Linear(dim, hid_dim)
#         self.fc2 = nn.Linear(hid_dim, dim)
#         self.dp = nn.Dropout(dp_rate)
#         self.activ = nn.ReLU()

#     def forward(self, x):
#         x = self.dp(self.activ(self.fc1(x)))
#         x = self.dp(self.fc2(x))
#         return x

class FeedForward_Emb(nn.Module):
    def __init__(self, dim, hid_dim, dp_rate=0.1):
        super(FeedForward_Emb, self).__init__()
        self.fc1 = nn.Linear(dim, hid_dim)
        self.activ = nn.GELU()
        self.fc2 = nn.Linear(hid_dim, dim)
        self.dp = nn.Dropout(dp_rate)

    def forward(self, x):
        x = self.fc1(x)
        x = self.activ(x)
        x = self.dp(x)
        
        x = self.fc2(x)
        x = self.dp(x)
        return x

class FeedForward_Enc(nn.Module):
    def __init__(self, dim, hidden_features, bias, dp_rate):
        super(FeedForward_Enc, self).__init__()

        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)
        self.dp = nn.Dropout(dp_rate)
    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        # x = self.dp(x)
        return x

class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


##########################################################################
## Multi-DConv Head Transposed Self-Attention (MDTA)
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias, dp_rate=0.1):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.dp = nn.Dropout(dp_rate)

    def forward(self, x):
        b,c,h,w = x.shape
        num_heads = self.num_heads
        head_dim = c // num_heads
        
        qkv = self.qkv_dwconv(self.qkv(x))
        q,k,v = qkv.chunk(3, dim=1)   
        
        q = q.view(b, num_heads, head_dim, h * w)
        k = k.view(b, num_heads, head_dim, h * w)
        v = v.view(b, num_heads, head_dim, h * w)
        
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        # attn = self.dp(attn)
        out = (attn @ v)
        out = out.view(b, num_heads * head_dim, h, w)
        out = self.project_out(out)
        
        return out

class FusionMap(nn.Module):
    def __init__(self, dim, degrad_dim):
        super(FusionMap, self).__init__()
        self.conv = nn.Sequential(nn.Conv2d(dim + degrad_dim, dim * 4, 1, 1),
                                  nn.Conv2d(dim * 4, dim * 4, 3, 1, 1, groups=dim * 4),
                                  nn.GELU(),
                                  nn.Conv2d(dim * 4, dim * 4, 3, 1, 1, groups=dim * 4),
                                  nn.Conv2d(dim * 4, dim * 2, 1, 1))
        

    def forward(self, x, degrad_feat):
        if x.shape[-2:] != degrad_feat.shape[-2:]:
            degrad_feat = F.interpolate(degrad_feat, size=x.shape[-2:], mode='bilinear')
        
        # Tạo ra 2 luồng: 1 luồng thông tin và 1 luồng "cổng"
        feat_map = self.conv(torch.cat([x, degrad_feat], dim=1))
        info, gate = torch.chunk(feat_map, 2, dim=1)
        
        # Dùng sigmoid để tạo cổng (0 đến 1)
        # Chỉ những thông tin thực sự hữu ích mới được cộng vào x
        return x + info * (1 + torch.tanh(gate))
    
class Attention_Enc(nn.Module):
    def __init__(self, dim, degrad_dim, n_heads, dp_rate, num_ids=None):
        super(Attention_Enc, self).__init__()
        
        self.q_conv = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, bias=False),
                                  nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False))
        self.kv = nn.Conv2d(degrad_dim, dim*2, kernel_size=1, bias=False)
        self.kv_dwconv = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim*2, bias=False)
        self.dim = dim
        self.num_heads = n_heads
        self.out_fc = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.dp = nn.Dropout(dp_rate)
        self.temperature = nn.Parameter(torch.ones(n_heads, 1, 1))

    def forward(self, x, degrad_feat=None):
        b, c, h, w = x.shape # Lấy h, w ở đây
        num_heads = self.num_heads
        head_dim = c // num_heads
        # print(degrad_feat.shape)
        degrad_feat = F.interpolate(degrad_feat, size=(h, w), mode='bilinear', align_corners=False)
        # print(degrad_feat.shape)

        q = self.q_conv(x)
        kv = self.kv_dwconv(self.kv(degrad_feat))
        k,v = kv.chunk(2, dim=1)   

        q = q.view(b, num_heads, head_dim, h * w)
        k = k.view(b, num_heads, head_dim, h * w)
        v = v.view(b, num_heads, head_dim, h * w)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.temperature
        attn = torch.softmax(attn, dim=-1)
        attn = self.dp(attn)

        out = torch.matmul(attn, v)
        out = out.view(b, num_heads * head_dim, h, w)
        out = self.dp(self.out_fc(out))
        return out

class PromptGenBlock(nn.Module):
    def __init__(self, dim, d_dim=512, n_prompts=32, prompt_size=64):
        super(PromptGenBlock,self).__init__()
        self.n_prompts = n_prompts
        self.dim = dim
        
        # 1. Khởi tạo prompt base
        self.p_base = nn.Parameter(torch.empty(1, n_prompts, dim, prompt_size, prompt_size))
        nn.init.trunc_normal_(self.p_base, std=0.02)
        
        # 2. Modulator tạo ra tham số điều biến cho X và các Prompts
        self.modulator = nn.Sequential(
            nn.Linear(d_dim, dim + n_prompts),
        )
        
        self.conv3x3 = nn.Conv2d(dim,dim,kernel_size=3,stride=1,padding=1,bias=False)
        

    def forward(self, x, global_guide):
        B, C, H, W = x.shape
        # --- Bước 1: Modulation ---
        mod_params = self.modulator(global_guide) # [B, dim + n_prompts]
        # Tách chính xác phần cho X và phần cho Prompts
        mod_x, mod_p = torch.split(mod_params, [self.dim, self.n_prompts], dim=-1)
        mod_p = F.softmax(mod_p,dim=1)
        mod_x = F.sigmoid(mod_x)
        # Tính p_final: Áp dụng trọng số mod_p vào từng prompt trong n_prompts
        # mod_p: [B, n_prompts] -> [B, n_prompts, 1, 1, 1] để nhân với p_base
        p_final = (self.p_base * mod_p.view(B, self.n_prompts, 1, 1, 1)).sum(1) # Kết quả: [B, C, S, S]
        p_final = F.interpolate(p_final, (H, W), mode="bilinear", align_corners=False)
        p_final = self.conv3x3(p_final)
        # Áp dụng scale lên x: [B, C, 1, 1]
        x_mod = x * mod_x.view(B, C, 1, 1) + x
        
        # Concat theo chiều channel: [B, 2*C, H, W]
        x_in = torch.cat([x_mod, p_final], dim=1)
        return x_in

# class Attention_Emb(nn.Module):
#     def __init__(self, dim, d_dim=512, n_heads=4, n_prompts=32, attn_dp=0.1):
#         super(Attention_Emb, self).__init__()
#         self.n_prompts = n_prompts
#         self.dim = dim
#         self.n_heads = n_heads
        
#         self.p_base = nn.Parameter(torch.empty(1, n_prompts, dim))
#         nn.init.trunc_normal_(self.p_base, std=0.05)
        
#         self.modulator = nn.Sequential(
#             nn.Linear(d_dim, dim * 2),
#             nn.Sigmoid()
#         )
        
#         # 3. Projections
#         self.qkv = nn.Linear(dim, dim * 3)
#         self.attn_dp = nn.Dropout(attn_dp) # Dropout ma trận attention
#         self.out_fc = nn.Linear(dim, dim)

#     def forward(self, x, global_guide):
#         B, L, C = x.shape
        
#         # Bước 1: Điều biến (Modulation)
#         mod_params = self.modulator(global_guide).unsqueeze(1) # [B, 1, 2*C]
#         mod_x, mod_p = mod_params.chunk(2, dim=-1)
        
#         p_final = self.p_base * mod_p # [B, n_prompts, C]
#         x_mod = x * mod_x            # [B, L, C]
        
#         # Bước 2: Tính Q, K, V
#         qkv_x = self.qkv(x_mod) # [B, L, 3*C]
#         q = qkv_x[:, :, :C]
#         k_x, v_x = qkv_x[:, :, C:].chunk(2, dim=-1)
        
#         # Prompt chỉ đóng vai trò Key và Value
#         kv_p = F.linear(p_final, self.qkv.weight[C:], self.qkv.bias[C:]) # [B, n_prompts, 2*C]
#         k_p, v_p = kv_p.chunk(2, dim=-1)
        
#         # Hợp nhất Key và Value
#         k = torch.cat([k_x, k_p], dim=1) # [B, L + n_prompts, C]
#         v = torch.cat([v_x, v_p], dim=1) # [B, L + n_prompts, C]
        
#         # Bước 3: Multi-head Attention
#         q = q.reshape(B, L, self.n_heads, C // self.n_heads).permute(0, 2, 1, 3)
#         k = k.reshape(B, -1, self.n_heads, C // self.n_heads).permute(0, 2, 1, 3)
#         v = v.reshape(B, -1, self.n_heads, C // self.n_heads).permute(0, 2, 1, 3)
        
#         out = F.scaled_dot_product_attention(
#             q, k, v, 
#             dropout_p=self.attn_dp.p if self.training else 0,
#             is_causal=False
#         )
    
#         out = out.transpose(1, 2).reshape(B, L, C)
#         return self.out_fc(out)

class Attention_Emb(nn.Module):
    def __init__(self, dim, d_dim=512, n_heads=4, n_prompts=32, prompt_size=64, attn_dp=0.1, bias=False):
        super(Attention_Emb, self).__init__()
        self.n_prompts = n_prompts
        self.dim = dim
        self.n_heads = n_heads
        
        # 1. Khởi tạo prompt base
        self.p_base = nn.Parameter(torch.empty(1, n_prompts, dim, prompt_size, prompt_size))
        nn.init.trunc_normal_(self.p_base, std=0.05)
        
        # 2. Modulator tạo ra tham số điều biến cho X và các Prompts
        self.modulator = nn.Sequential(
            nn.Linear(d_dim, dim + n_prompts),
            nn.Sigmoid()
        )
        
        self.temperature = nn.Parameter(torch.ones(n_heads, 1, 1))
        self.conv3x3 = nn.Conv2d(dim,dim,kernel_size=3,stride=1,padding=1,bias=False)
        # C=dim, sau khi concat x và prompt sẽ là dim*2
        inner_dim = dim * 2
        self.qkv = nn.Conv2d(inner_dim, inner_dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(inner_dim * 3, inner_dim * 3, kernel_size=3, stride=1, padding=1, groups=inner_dim * 3, bias=bias)
        
        self.project_out = nn.Conv2d(inner_dim, inner_dim, kernel_size=1, bias=bias)
        self.dp = nn.Dropout(attn_dp)

    def forward(self, x, global_guide):
        B, C, H, W = x.shape
        
        # --- Bước 1: Modulation ---
        mod_params = self.modulator(global_guide) # [B, dim + n_prompts]
        # Tách chính xác phần cho X và phần cho Prompts
        mod_x, mod_p = torch.split(mod_params, [self.dim, self.n_prompts], dim=-1)
        
        # Tính p_final: Áp dụng trọng số mod_p vào từng prompt trong n_prompts
        # mod_p: [B, n_prompts] -> [B, n_prompts, 1, 1, 1] để nhân với p_base
        p_final = (self.p_base * mod_p.view(B, self.n_prompts, 1, 1, 1)).sum(1) # Kết quả: [B, C, S, S]
        p_final = F.interpolate(p_final, (H, W), mode="bilinear", align_corners=False)
        p_final = self.conv3x3(p_final)
        # Áp dụng scale lên x: [B, C, 1, 1]
        x_mod = x * mod_x.view(B, C, 1, 1)
        
        # Concat theo chiều channel: [B, 2*C, H, W]
        x_in = torch.cat([x_mod, p_final], dim=1)
        
        # --- Bước 2: Tính Q, K, V ---
        qkv = self.qkv_dwconv(self.qkv(x_in))
        q, k, v = qkv.chunk(3, dim=1)   
        
        # --- Bước 3: Attention (Channel-wise Attention/Transposed Attention) ---
        inner_dim = C * 2
        head_dim = inner_dim // self.n_heads
        
        # Reshape: [B, Heads, Head_dim, N] với N = H*W
        q = q.view(B, self.n_heads, head_dim, H * W)
        k = k.view(B, self.n_heads, head_dim, H * W)
        v = v.view(B, self.n_heads, head_dim, H * W)
        
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        
        # Ma trận tương quan giữa các channels (nhẹ hơn spatial attention khi H, W lớn)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        attn = self.dp(attn)
        
        out = (attn @ v) 
        out = out.view(B, inner_dim, H, W)
        out = self.dp(self.project_out(out))
        
        return out

class Transformer(nn.Module):
    def __init__(
        self, dim, degrad_dim, ff_hid_dim, ff_dp_rate, n_heads, attn_dp_rate):
        super(Transformer, self).__init__()
        self.attn_norm = LayerNorm(dim, "WithBias")
        self.degrad_norm = LayerNorm(degrad_dim, "WithBias")
        self.ff_norm = LayerNorm(dim, "WithBias")
        self.dim = dim
        self.ff = FeedForward_Enc(dim, ff_hid_dim, False, ff_dp_rate)
        self.attn = Attention_Enc(dim, degrad_dim, n_heads, attn_dp_rate)

    def forward(self, x, degrad_feat):
        residue = x

        x = self.attn_norm(x)
        degrad_feat = self.degrad_norm(degrad_feat)
        x = self.attn(x, degrad_feat)
        x = x + residue
        residue = x
        x = self.ff_norm(x)
        x = self.ff(x)
        x = x + residue
        return x


class TransformerDecode(nn.Module):
    def __init__(self, dim, degrad_dim, n_prompts, ff_hid_dim, ff_dp_rate, n_heads, attn_dp_rate):
        super(TransformerDecode, self).__init__()
        self.dim = dim
        self.attn_norm = nn.LayerNorm(dim)
        self.ff_norm = nn.LayerNorm(dim)
        self.degrad_norm = nn.LayerNorm(degrad_dim)

        self.attn = Attention_Emb(
            dim=dim, n_heads=n_heads, n_prompts=n_prompts, 
            d_dim=degrad_dim, attn_dp=attn_dp_rate
        )
        self.ff = FeedForward_Enc(dim, ff_hid_dim, False, ff_dp_rate)
        
    def forward(self, x, degrad_feat):
        """
        x: Feature Map [B, C, H, W]
        degrad_feat: Vector dẫn đường [B, degrad_dim]
        """
        B, C, H, W = x.shape        
        residue = x
        x = self.attn_norm(x)
        degrad_feat = self.degrad_norm(degrad_feat)
        x = self.attn(x, degrad_feat)
        x = x + residue

        residue = x
        x = self.ff_norm(x)
        x = self.ff(x)
        x = x + residue
        
        return x



# Transformer Block
class TransformerBlock(nn.Module):
    def __init__(self, dim, ff_hid_dim, ff_dp_rate, n_heads, attn_dp_rate):
        super(TransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, "WithBias")
        self.attn = Attention(dim, n_heads, attn_dp_rate)
        self.norm2 = LayerNorm(dim, "WithBias")
        self.ffn = FeedForward(dim, 2.66, False)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x


##########################################################################
##---------- Prompt Gen Module -----------------------
# class PromptGenBlock(nn.Module):
#     def __init__(self, prompt_dim=128, lin_dim = 192, num_ids = 5):
#         super(PromptGenBlock,self).__init__()
#         self.prompt_param = nn.Embedding(num_ids, lin_dim, )
#         # self.new_prompt_param = nn.Parameter(torch.randn(lin_dim), requires_grad=True)
#         # self.linear_layer = nn.Linear(lin_dim, lin_dim)
#         self.linear_layer = nn.Conv2d(lin_dim, lin_dim, kernel_size=1, stride=1, padding=0, bias=False)
#         self.conv3x3 = nn.Conv2d(lin_dim, lin_dim, kernel_size=3, stride=1, padding=1, bias=False)
#         self.prompt_dim = lin_dim
#         self.transform_embed = nn.Linear(256, lin_dim)

#     def forward(self, x, embed_id):
#         B, C, H, W = x.shape
#         # x = x.mean(dim=(-2,-1))
#         prompt_weights = F.sigmoid(self.linear_layer(x))

#         embedding = self.prompt_param(torch.LongTensor([embed_id.item()]).to("cuda"))
#         prompt = prompt_weights * embedding.view(self.prompt_dim).unsqueeze(-1).unsqueeze(-1).unsqueeze(0).repeat(B,1,1,1)
        
#         prompt = F.interpolate(prompt, (H,W), mode="bilinear")
#         prompt = self.conv3x3(prompt)

#         return prompt

class FiLMLayer(nn.Module):
    """
    Lớp FiLM dùng để inject Global Vector vào Feature Map
    """
    def __init__(self, input_dim, feature_dim):
        super().__init__()
        # Từ Global Vector (input_dim), dự đoán ra gamma và beta cho mỗi kênh (feature_dim)
        self.modulation = nn.Linear(input_dim, feature_dim * 2)

    def forward(self, x, global_vector):
        # global_vector: (B, input_dim)
        # x: (B, C, H, W)
        
        # Dự đoán gamma và beta
        stats = self.modulation(global_vector).view(global_vector.size(0), -1, 1, 1)
        gamma, beta = torch.chunk(stats, 2, dim=1)
        
        # Áp dụng công thức: FiLM(x) = gamma * x + beta
        return gamma * x + beta

class EncodeBlock(nn.Module):
    def __init__(self, bias = False, lin_dim = 192, degrad_dim = 256):
        super(EncodeBlock,self).__init__()
        # self.prompt1 = PromptGenBlock(prompt_dim = prompt_dim, lin_dim = lin_dim, num_ids = num_ids)
        # self.noise_level1 = TransformerBlock(dim = lin_dim, num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        # self.noise_level1 = Transformer(dim=lin_dim, ff_hid_dim=int(lin_dim * 2.66), degrad_dim=degrad_dim,        n_heads=4, ff_dp_rate=0.1, attn_dp_rate=0.1)
        # self.fusion_degrad = FusionMap(lin_dim, degrad_dim)
        self.noise_level1 = TransformerBlock(dim=lin_dim, ff_hid_dim=int(lin_dim * 2.66), n_heads=4, ff_dp_rate=0, attn_dp_rate=0)
        # self.reduce_noise_level1 = nn.Conv2d(lin_dim, lin_dim, kernel_size=1, bias=bias)
        self.noise_level2 = TransformerBlock(dim=lin_dim, ff_hid_dim=int(lin_dim * 2.66), n_heads=4, ff_dp_rate=0, attn_dp_rate=0)
        # self.reduce_noise_level2 = nn.Conv2d(lin_dim, lin_dim, kernel_size=1, bias=bias)
        # self.noise_level3 = TransformerBlock(dim=lin_dim, ff_hid_dim=int(lin_dim * 2.66), n_heads=4, ff_dp_rate=0.1, attn_dp_rate=0.1)

    def forward(self, x, degrad_feat):
        residual = x
        # x = self.fusion_degrad(x, degrad_feat)
        x = self.noise_level1(x)
        x = self.noise_level2(x)
        # x = self.noise_level3(x)
        return x 

class PromptBlock(nn.Module):
    def __init__(self, bias = False, lin_dim = 192, degrad_dim = 256, n_prompts=32):
        super(PromptBlock,self).__init__()
        # self.prompt1 = PromptGenBlock(prompt_dim = prompt_dim, lin_dim = lin_dim, num_ids = num_ids)
        # self.noise_level1 = TransformerBlock(dim = lin_dim, num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        # self.noise_level1 = TransformerDecode(dim=lin_dim, ff_hid_dim=int(lin_dim * 2.66), n_prompts=n_prompts, degrad_dim=degrad_dim, n_heads=4, ff_dp_rate=0.1, attn_dp_rate=0.1)
        self.enject_prompt = PromptGenBlock(dim=lin_dim, d_dim=degrad_dim, n_prompts=n_prompts, prompt_size=64) 
        self.noise_level1 = TransformerBlock(dim=lin_dim, ff_hid_dim=int(lin_dim * 2.66), n_heads=4, ff_dp_rate=0, attn_dp_rate=0)
        self.reduce_noise_level1 = nn.Conv2d(lin_dim*2, lin_dim, kernel_size=1, bias=bias)
        self.noise_level2 = TransformerBlock(dim=lin_dim, ff_hid_dim=int(lin_dim * 2.66), n_heads=4, ff_dp_rate=0, attn_dp_rate=0)
        # self.reduce_noise_level2 = nn.Conv2d(lin_dim, lin_dim, kernel_size=1, bias=bias)
        # self.noise_level3 = TransformerBlock(dim=lin_dim, ff_hid_dim=int(lin_dim * 2.66), n_heads=4, ff_dp_rate=0.1, attn_dp_rate=0.1)
        # self.noise_level4 = TransformerBlock(dim=lin_dim, ff_hid_dim=int(lin_dim * 2.66), n_heads=4, ff_dp_rate=0.1, attn_dp_rate=0.1)

    def forward(self, x, degrad_feat):
        x = self.noise_level1(self.reduce_noise_level1(self.enject_prompt(x, degrad_feat)) + x)
        # x = self.noise_level1(x)
        x = self.noise_level2(x)
        return x 

class NewBlock(nn.Module):
    def __init__(self, bias = True, lin_dim = 192):
        super(NewBlock,self).__init__()
        # self.prompt1 = PromptGenBlock(prompt_dim = prompt_dim, lin_dim = lin_dim, num_ids = num_ids)
        # self.noise_level1 = TransformerBlock(dim = lin_dim, num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        # self.noise_level1 = TransformerDecode(dim=lin_dim, ff_hid_dim=int(lin_dim * 2.66), n_prompts=n_prompts, degrad_dim=degrad_dim, n_heads=4, ff_dp_rate=0.1, attn_dp_rate=0.1)
        # self.noise_level1 = TransformerBlock(dim=lin_dim, ff_hid_dim=int(lin_dim * 2.66), n_heads=4, ff_dp_rate=0.1, attn_dp_rate=0.1)
        self.noise_level1 = nn.Sequential(*[TransformerBlock(dim=lin_dim, num_heads=4, ffn_expansion_factor=2.6, bias=bias, LayerNorm_type="WithBias") for i in range(2)])
        # self.reduce_noise_level1 = nn.Conv2d(lin_dim, lin_dim, kernel_size=1, bias=bias)
        # self.noise_level2 = TransformerBlock(lin_dim, 4, 2.66, bias, "WithBias")
        # self.reduce_noise_level2 = nn.Conv2d(lin_dim, lin_dim, kernel_size=1, bias=bias)
        # self.noise_level3 = TransformerBlock(dim=lin_dim, ff_hid_dim=int(lin_dim * 2.66), n_heads=4, ff_dp_rate=0.1, attn_dp_rate=0.1)
        # self.noise_level4 = TransformerBlock(dim=lin_dim, ff_hid_dim=int(lin_dim * 2.66), n_heads=4, ff_dp_rate=0.1, attn_dp_rate=0.1)

    def forward(self, x):
        out = self.noise_level1(x)
        # out = self.noise_level2(out)
        return out 
        
# if __name__ == '__main__':
#     batch_size = 2
#     channels = 192  # Phải khớp với lin_dim
#     height, width = 64, 64
#     degrad_dim = 256
    
#     # 2. Tạo thiết bị (CPU hoặc GPU)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
#     # 3. Khởi tạo model
#     model = PromptBlock(lin_dim=channels, degrad_dim=degrad_dim).to(device)
#     model.eval() # Chuyển sang chế độ inference
    
#     # 4. Tạo Dummy Inputs
#     # x: Tensor hình ảnh/feature map (B, C, H, W)
#     dummy_x = torch.randn(batch_size, channels, height, width).to(device)
#     dummy_y = torch.randn(batch_size, degrad_dim, height, width).to(device)
    
#     # 5. Chạy thử và kiểm tra output
#     try:
#         with torch.no_grad():
#             output = model(dummy_x, dummy_y)
        
#         print("--- Test PromptBlock thành công ---")
#         print(f"Input shape:  {dummy_x.shape}")
#         print(f"Input shape:  {dummy_y.shape}")
#         print(f"Output shape: {output.shape}")
        
#         # Kiểm tra xem output có bị lỗi NaN không
#         if torch.isnan(output).any():
#             print("Cảnh báo: Output chứa giá trị NaN!")
#         else:
#             print("Giá trị output ổn định.")
    
#     except Exception as e:
#         print(f"Lỗi khi chạy model: {e}")

def dump_test():
    # Tham số
    B, C, H, W = 2, 192, 32, 32
    D_DIM = 256
    N_PROMPTS = 32
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"🚀 Đang kiểm thử trên thiết bị: {device}")
    print(f"--- THÔNG SỐ ĐẦU VÀO ---")
    x = torch.randn(B, C, H, W).to(device)
    degrad_feat = torch.randn(B, D_DIM).to(device)
    
    print(f"Input Feature Map: {x.shape}")
    print(f"Degradation Vector: {degrad_feat.shape}")
    print(f"Số lượng Prompt Tokens: {N_PROMPTS}")
    print("-" * 40)

    # Khởi tạo mô hình
    model = PromptBlock(lin_dim=C, degrad_dim=D_DIM, n_prompts=N_PROMPTS).to(device)
    model.eval() # Chế độ eval để dropout không nhảy ngẫu nhiên khi test shape

    with torch.no_grad():
        output = model(x, degrad_feat)

    print(f"--- KẾT QUẢ KIỂM TRA ---")
    print(f"Output Shape: {output.shape}")
    
    # Kiểm tra tính toàn vẹn của Shape
    assert output.shape == x.shape, "❌ Lỗi: Shape đầu ra không khớp đầu vào!"
    
    # Kiểm tra NaN
    if torch.isnan(output).any():
        print("⚠️ CẢNH BÁO: Phát hiện giá trị NaN!")
    else:
        print("✅ Thành công: Shape chuẩn [B, C, H, W] và dữ liệu sạch.")

if __name__ == "__main__":
    dump_test()