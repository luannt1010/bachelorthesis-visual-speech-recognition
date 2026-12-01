"""Visual frontend kết hợp Conv3D và CNN 2D (ResNet rút gọn) cho VSR (T2-1).

Nhận chuỗi khung hình ROI môi dạng ``(B, 1, T, H, W)`` cùng độ dài thật
``video_lens (B,)`` và trích xuất chuỗi đặc trưng thị giác ``(B, T', D_vis)``
cùng ``out_lens (B,)``.
"""

from collections.abc import Sequence

import torch
from torch import nn


class _ResBlock2D(nn.Module):
    """Khối Residual 2D gọn nhẹ cho nhánh trích đặc trưng theo từng frame."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class Conv3D2DFrontend(nn.Module):
    """Frontend Conv3D (không gian–thời gian) nối tiếp CNN 2D theo từng frame.

    Dùng ``AdaptiveAvgPool2d((1, 1))`` ở cuối để không phụ thuộc cứng vào kích
    thước ROI ``88x88``, thuận tiện khi thử nghiệm kích thước đầu vào khác nhau.
    """

    def __init__(
        self,
        in_channels: int = 1,
        stem_channels: int = 64,
        stage_channels: Sequence[int] = (64, 128, 256),
        out_dim: int = 256,
        temporal_kernel: int = 5,
        temporal_stride: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not stage_channels:
            raise ValueError("stage_channels must contain at least one channel size")
        if temporal_kernel < 1 or temporal_kernel % 2 == 0:
            raise ValueError("temporal_kernel must be a positive odd integer")
        if temporal_stride < 1:
            raise ValueError("temporal_stride must be positive")

        self.in_channels = in_channels
        self.out_dim = out_dim
        self.temporal_kernel = temporal_kernel
        self.temporal_stride = temporal_stride
        self.temporal_padding = temporal_kernel // 2

        self.stem3d = nn.Sequential(
            nn.Conv3d(
                in_channels,
                stem_channels,
                kernel_size=(temporal_kernel, 7, 7),
                stride=(temporal_stride, 2, 2),
                padding=(self.temporal_padding, 3, 3),
                bias=False,
            ),
            nn.BatchNorm3d(stem_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(
                kernel_size=(1, 3, 3),
                stride=(1, 2, 2),
                padding=(0, 1, 1),
            ),
        )

        blocks = []
        prev_ch = stem_channels
        for idx, ch in enumerate(stage_channels):
            stride = 1 if idx == 0 else 2
            blocks.append(_ResBlock2D(prev_ch, ch, stride=stride))
            prev_ch = ch
        self.backbone2d = nn.Sequential(*blocks)
        self.pool2d = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.proj = (
            nn.Linear(prev_ch, out_dim) if prev_ch != out_dim else nn.Identity()
        )

    def _compute_out_lens(
        self, video_lens: torch.Tensor, max_out_len: int
    ) -> torch.Tensor:
        out_lens = (
            torch.div(
                video_lens + 2 * self.temporal_padding - self.temporal_kernel,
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
        batch_size, _, t_in, _, _ = videos.shape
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

        # Đặt frame padding về 0 trước Conv3D để tránh rò rỉ dữ liệu đệm vào biên hợp lệ.
        in_steps = torch.arange(t_in, device=videos.device)
        in_mask = in_steps[None, :] < lens_on_dev[:, None]
        masked_videos = videos.masked_fill(~in_mask[:, None, :, None, None], 0.0)

        x = self.stem3d(masked_videos)  # (B, C_stem, T', H', W')
        b, c, t_out, h_out, w_out = x.shape

        x = x.permute(0, 2, 1, 3, 4).reshape(b * t_out, c, h_out, w_out)
        x = self.backbone2d(x)
        x = self.pool2d(x).flatten(1)  # (B * T', C_last)
        x = self.proj(self.dropout(x)).reshape(b, t_out, self.out_dim)

        out_lens = self._compute_out_lens(lens_on_dev, max_out_len=t_out)
        out_steps = torch.arange(t_out, device=videos.device)
        out_mask = out_steps[None, :] < out_lens[:, None]
        feats = x.masked_fill(~out_mask.unsqueeze(-1), 0.0)

        return feats, out_lens
