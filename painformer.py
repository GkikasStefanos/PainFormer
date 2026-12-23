# PainFormer: A Vision Foundation Model for Facial and Biosignal Analysis

import torch
import torch.nn as nn
from transformers import PretrainedConfig, PreTrainedModel


#%% Layers
class SpectralGating(nn.Module):
    def __init__(self, dim, size):
        super().__init__()
        self.complex_weight = nn.Parameter(torch.randn(size, size // 2 + 1, dim, 2) * 0.02)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.view(B, H, W, C).to(torch.float32)
        x = torch.fft.rfft2(x, dim=(1, 2), norm='ortho')
        x = x * torch.view_as_complex(self.complex_weight.float())
        x = torch.fft.irfft2(x, s=(H, W), dim=(1, 2), norm='ortho')
        return x.reshape(B, N, C).to(self.complex_weight.dtype)


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k, v = self.kv(x).reshape(B, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class ClassAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.kv = nn.Linear(dim, dim * 2)
        self.q = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        k, v = self.kv(x).reshape(B, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q = self.q(x[:, :1]).reshape(B, self.num_heads, 1, C // self.num_heads)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, 1, C)
        return self.proj(x)


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        return self.dwconv(x).flatten(2).transpose(1, 2)


class ConvFFN(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.dwconv = DWConv(hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x, H, W):
        x = self.dwconv(self.fc1(x), H, W)
        return self.fc2(self.act(x))


class FFN(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


#%% Blocks
class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, size, spectral):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = SpectralGating(dim, size) if spectral else Attention(dim, num_heads)
        self.mlp = ConvFFN(dim, dim * mlp_ratio)

    def forward(self, x, H, W):
        x = x + self.attn(self.norm1(x), H, W)
        x = x + self.mlp(self.norm2(x), H, W)
        return x


class ClassBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = ClassAttention(dim, num_heads)
        self.mlp = FFN(dim, dim * mlp_ratio)

    def forward(self, x):
        cls = x[:, :1]
        cls = cls + self.attn(self.norm1(x))
        cls = cls + self.mlp(self.norm2(cls))
        return cls


class Stem(nn.Module):
    def __init__(self, hidden_dim, out_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, hidden_dim, 7, 2, 3, bias=False), nn.BatchNorm2d(hidden_dim), nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, bias=False), nn.BatchNorm2d(hidden_dim), nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, bias=False), nn.BatchNorm2d(hidden_dim), nn.ReLU())
        self.proj = nn.Conv2d(hidden_dim, out_dim, 3, 2, 1)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        x = self.proj(self.conv(x))
        H, W = x.shape[2:]
        return self.norm(x.flatten(2).transpose(1, 2)), H, W


class DownSample(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Conv2d(in_dim, out_dim, 3, 2, 1)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        x = self.proj(x)
        H, W = x.shape[2:]
        return self.norm(x.flatten(2).transpose(1, 2)), H, W


#%% Model
class PainFormerConfig(PretrainedConfig):
    model_type = 'painformer'


class PainFormer(PreTrainedModel):
    config_class = PainFormerConfig
    _no_split_modules = ['Stem', 'DownSample', 'Block', 'ClassBlock']  # each of these stays on one GPU

    def __init__(self, config):
        super().__init__(config)
        dims, heads, ratios, depths = [64, 128, 320, 160], [2, 4, 10, 16], [8, 8, 4, 4], [3, 4, 12, 3]
        for i in range(4):
            patch_embed = Stem(64, dims[0]) if i == 0 else DownSample(dims[i - 1], dims[i])
            block = nn.ModuleList([Block(dims[i], heads[i], ratios[i], size=56 // 2 ** i, spectral=i < 2)
                                   for _ in range(depths[i])])
            setattr(self, f'patch_embed{i + 1}', patch_embed)
            setattr(self, f'block{i + 1}', block)
            setattr(self, f'norm{i + 1}', nn.LayerNorm(dims[i], eps=1e-6))
        self.post_network = nn.ModuleList([ClassBlock(dims[-1], heads[-1], ratios[-1])])
        self.post_init()

    def forward(self, pixel_values):  # [B, 3, 224, 224]
        x = pixel_values
        B = x.shape[0]
        for i in range(4):
            x, H, W = getattr(self, f'patch_embed{i + 1}')(x)
            for blk in getattr(self, f'block{i + 1}'):
                x = blk(x, H, W)
            if i < 3:
                x = getattr(self, f'norm{i + 1}')(x)
                x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        x = torch.cat((x.mean(dim=1, keepdim=True), x), dim=1)
        x = self.post_network[0](x)
        return self.norm4(x[:, 0])  # [B, 160]
