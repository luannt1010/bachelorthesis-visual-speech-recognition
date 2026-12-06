"""Visual frontend dùng Video ViT (tubelet embedding + spatial Transformer) cho nhánh P1 (T2-6).

Thay thế drop-in cho ``Conv3D2DFrontend`` trong ``VSRSeq2Seq``:
- Nhận ``videos (B, 1, T, H, W)`` và ``video_lens (B,)``
- Trả về ``feats (B, T', out_dim)`` và ``out_lens (B,)``
"""

import math

import torch
from torch import nn
import torch.nn.functional as F


class VideoViTFrontend(nn.Module):
    """Frontend Video ViT với tubelet Conv3D và self-attention không gian theo từng bước."""

    def __init__(
        self,
        in_channels: int = 1,
        img_size: int = 88,
        patch_size: int = 8,
        tubelet_size: int = 3,
        temporal_stride: int = 1,
        embed_dim: int = 256,
        out_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        pool: str = "cls",
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError("in_channels must be positive")
        if patch_size < 1 or img_size < patch_size:
            raise ValueError("patch_size must be positive and <= img_size")
        if tubelet_size < 1 or tubelet_size % 2 == 0:
            raise ValueError("tubelet_size must be a positive odd integer")
        if temporal_stride < 1:
            raise ValueError("temporal_stride must be positive")
        if embed_dim < 1 or out_dim < 1:
            raise ValueError("embed_dim and out_dim must be positive")
        if num_layers < 1 or num_heads < 1 or embed_dim % num_heads != 0:
            raise ValueError("num_layers >= 1 and embed_dim must be divisible by num_heads")
        if mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive")
        if pool not in ("cls", "mean"):
            raise ValueError(f"pool must be 'cls' or 'mean', got {pool!r}")

        self.in_channels = in_channels
        self.img_size = img_size
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        self.temporal_stride = temporal_stride
        self.temporal_padding = tubelet_size // 2
        self.embed_dim = embed_dim
        self.out_dim = out_dim
        self.pool = pool

        self.base_gh = math.ceil(img_size / patch_size)
        self.base_gw = self.base_gh

        self.tubelet_embed = nn.Conv3d(
            in_channels,
            embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(temporal_stride, patch_size, patch_size),
            padding=(self.temporal_padding, 0, 0),
        )
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.base_gh * self.base_gw, embed_dim)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        if self.pool == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.cls_pos_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            nn.init.trunc_normal_(self.cls_pos_embed, std=0.02)
        else:
            self.register_parameter("cls_token", None)
            self.register_parameter("cls_pos_embed", None)

        self.pos_drop = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = (
            nn.Linear(embed_dim, out_dim) if embed_dim != out_dim else nn.Identity()
        )

    def _get_pos_embed(self, gh: int, gw: int) -> torch.Tensor:
        if gh == self.base_gh and gw == self.base_gw:
            return self.pos_embed
        grid = (
            self.pos_embed.transpose(1, 2)
            .reshape(1, self.embed_dim, self.base_gh, self.base_gw)
        )
        resized = F.interpolate(
            grid, size=(gh, gw), mode="bilinear", align_corners=False
        )
        return resized.flatten(2).transpose(1, 2)

    def _compute_out_lens(
        self, video_lens: torch.Tensor, max_out_len: int
    ) -> torch.Tensor:
        out_lens = (
            torch.div(
                video_lens + 2 * self.temporal_padding - self.tubelet_size,
                self.temporal_stride,
                rounding_mode="floor",
            )
            + 1
        )
        return out_lens.clamp(min=1, max=max_out_len).to(dtype=torch.long)

    def forward(
        self, videos: torch.Tensor, video_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if videos.ndim != 5:
            raise ValueError(
                f"Expected videos of shape (B, C, T, H, W), got {tuple(videos.shape)}"
            )
        batch_size, channels, t_in, height, width = videos.shape
        if channels != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {channels}"
            )
        if video_lens.ndim != 1 or video_lens.size(0) != batch_size:
            raise ValueError(
                f"Expected video_lens of shape ({batch_size},), got {tuple(video_lens.shape)}"
            )
        if t_in < 1:
            raise ValueError("Input video sequence length T must be positive")

        lens_on_dev = video_lens.to(device=videos.device, dtype=torch.long)
        if (lens_on_dev < 1).any() or (lens_on_dev > t_in).any():
            raise ValueError(
                f"video_lens values must be within [1, {t_in}], got {video_lens.tolist()}"
            )

        # Đặt frame padding về 0 trước tubelet Conv3D để không rò rỉ sang bước thật.
        in_steps = torch.arange(t_in, device=videos.device)
        in_mask = in_steps[None, :] < lens_on_dev[:, None]
        x = videos.masked_fill(~in_mask[:, None, :, None, None], 0.0)

        pad_h = (self.patch_size - height % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - width % self.patch_size) % self.patch_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        x = self.tubelet_embed(x)  # (B, embed_dim, T', Gh, Gw)
        b, embed_dim, t_out, gh, gw = x.shape
        tokens = x.permute(0, 2, 3, 4, 1).reshape(b * t_out, gh * gw, embed_dim)

        pos = self._get_pos_embed(gh, gw).to(dtype=tokens.dtype)
        tokens = tokens + pos

        if self.pool == "cls":
            cls_tok = (self.cls_token + self.cls_pos_embed).to(dtype=tokens.dtype)
            tokens = torch.cat((cls_tok.expand(b * t_out, -1, -1), tokens), dim=1)

        tokens = self.pos_drop(tokens)
        encoded = self.norm(self.encoder(tokens))
        pooled = encoded[:, 0] if self.pool == "cls" else encoded.mean(dim=1)

        feats = self.proj(pooled).reshape(b, t_out, self.out_dim)
        out_lens = self._compute_out_lens(lens_on_dev, max_out_len=t_out)
        out_steps = torch.arange(t_out, device=videos.device)
        out_mask = out_steps[None, :] < out_lens[:, None]
        feats = feats.masked_fill(~out_mask.unsqueeze(-1), 0.0)

        return feats, out_lens
