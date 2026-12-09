"""Semantic local-global U-Net used by the isolated DINOtxt SMD experiment."""

import torch
from torch import nn
from torch.nn import functional as F


def smd_group_count(channels, maximum=32):
    if channels <= 0 or maximum <= 0:
        raise ValueError('channels and maximum must be positive')
    for groups in range(min(channels, maximum), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class SMDResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.norm1 = nn.GroupNorm(smd_group_count(in_channels), in_channels)
        self.norm2 = nn.GroupNorm(smd_group_count(out_channels), out_channels)
        self.act = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.shortcut = (nn.Conv2d(in_channels, out_channels, kernel_size=1)
                         if in_channels != out_channels else nn.Identity())

    def forward(self, x):
        h = self.conv1(self.act(self.norm1(x)))
        h = self.conv2(self.act(self.norm2(h)))
        return h + self.shortcut(x)


class SMDDownsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.norm = nn.GroupNorm(smd_group_count(out_channels), out_channels)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class SMDUpsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(smd_group_count(out_channels), out_channels)
        self.act = nn.SiLU()

    def forward(self, x, target_size):
        x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
        return self.act(self.norm(self.conv(x)))


class SMDLinearAttention2d(nn.Module):
    def __init__(self, channels, heads=4):
        super().__init__()
        if channels <= 0 or heads <= 0 or channels % heads:
            raise ValueError('channels must be positive and divisible by heads')
        self.channels = channels
        self.heads = heads
        self.dim_head = channels // heads
        self.norm = nn.GroupNorm(smd_group_count(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.scale = self.dim_head ** -0.5
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f'expected [B,{self.channels},H,W] input')
        batch, channels, height, width = x.shape
        positions = height * width
        qkv = self.qkv(self.norm(x)).reshape(
            batch, 3, self.heads, self.dim_head, positions
        )
        q, k, v = (part.transpose(-2, -1).float() for part in qkv.unbind(dim=1))
        q = q.softmax(dim=-1) * self.scale
        k = k.softmax(dim=-2)
        context = torch.einsum('bhnd,bhne->bhde', k, v)
        out = torch.einsum('bhnd,bhde->bhne', q, context)
        out = out.transpose(-2, -1).reshape(batch, channels, height, width)
        out = self.proj(out.to(dtype=x.dtype))
        return x + self.gamma.to(dtype=x.dtype) * out


class LocalGlobalSMD(nn.Module):
    """256/128/64 semantic U-Net; spatial sizes are inferred from the input."""

    def __init__(self, input_channels, output_channels=1, base_channels=32,
                 n_blocks=2, attention_heads=4):
        super().__init__()
        if input_channels <= 0 or output_channels <= 0 or base_channels <= 0 or n_blocks <= 0:
            raise ValueError('channel counts and n_blocks must be positive')
        if base_channels % 8:
            raise ValueError('base_channels must be divisible by 8 for semantic projection')
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.input_channels = input_channels
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, c1, kernel_size=1),
            nn.GroupNorm(8, c1),
            nn.SiLU(),
        )
        self.enc256 = nn.Sequential(*(SMDResidualBlock(c1, c1) for _ in range(n_blocks)))
        self.down128 = SMDDownsample(c1, c2)
        self.enc128 = nn.Sequential(*(SMDResidualBlock(c2, c2) for _ in range(n_blocks)))
        self.down64 = SMDDownsample(c2, c3)
        self.middle = nn.Sequential(
            SMDResidualBlock(c3, c3),
            SMDLinearAttention2d(c3, heads=attention_heads),
            SMDResidualBlock(c3, c3),
        )
        self.up128 = SMDUpsample(c3, c2)
        self.dec128 = nn.Sequential(SMDResidualBlock(c2 * 2, c2), SMDResidualBlock(c2, c2))
        self.up256 = SMDUpsample(c2, c1)
        self.dec256 = nn.Sequential(SMDResidualBlock(c1 * 2, c1), SMDResidualBlock(c1, c1))
        self.final_norm = nn.GroupNorm(smd_group_count(c1), c1)
        self.final_act = nn.SiLU()
        self.final = nn.Conv2d(c1, output_channels, kernel_size=3, padding=1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.input_channels:
            raise ValueError(f'expected [B,{self.input_channels},H,W] input')
        if x.shape[0] <= 0 or x.shape[-2] < 4 or x.shape[-1] < 4:
            raise ValueError('batch and spatial dimensions must be non-empty; H and W must be >= 4')
        skip256 = self.enc256(self.stem(x))
        skip128 = self.enc128(self.down128(skip256))
        x = self.middle(self.down64(skip128))
        x = self.dec128(torch.cat((self.up128(x, skip128.shape[-2:]), skip128), dim=1))
        x = self.dec256(torch.cat((self.up256(x, skip256.shape[-2:]), skip256), dim=1))
        return self.final(self.final_act(self.final_norm(x)))
