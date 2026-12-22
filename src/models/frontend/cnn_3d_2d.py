"""Visual frontend kết hợp Conv3D và ResNet-18 2D cho VSR (T2-1, P2).

Nhận chuỗi khung hình ROI môi dạng ``(B, 1, T, H, W)`` cùng độ dài thật
``video_lens (B,)`` và trích xuất chuỗi đặc trưng thị giác ``(B, T', D_vis)``
cùng ``out_lens (B,)``.

Cải tiến P2:
- Nâng cấp backbone 2D lên chuẩn ResNet-18 (4 stage ``[2, 2, 2, 2]`` block, kênh ``(64, 128, 256, 512)``).
- ``stem3d`` conv3d chạy trên input đã zero-mask frame padding; bước norm/pool của ``stem3d`` và toàn bộ
  ``backbone2d`` lọc chỉ chạy trên các frame hợp lệ theo ``out_mask`` (kể cả khi ``eval``), đồng thời
  hỗ trợ ``norm_type`` (``batch`` | ``group`` | ``layer``) để đảm bảo đầu ra bất biến theo lượng padding
  trong batch.
"""

from collections.abc import Sequence

import torch
from torch import nn


def _make_norm2d(num_channels: int, norm_type: str = "batch") -> nn.Module:
    norm = norm_type.lower()
    if norm == "batch":
        return nn.BatchNorm2d(num_channels)
    if norm == "group":
        groups = min(32, num_channels)
        while groups > 1 and num_channels % groups != 0:
            groups //= 2
        return nn.GroupNorm(groups, num_channels)
    if norm == "layer":
        return nn.GroupNorm(1, num_channels)
    raise ValueError(f"Unsupported norm_type: {norm_type!r} (expected 'group', 'batch', or 'layer')")


def _make_norm3d(num_channels: int, norm_type: str = "batch") -> nn.Module:
    norm = norm_type.lower()
    if norm == "batch":
        return nn.BatchNorm3d(num_channels)
    if norm in ("group", "layer"):
        groups = 1 if norm == "layer" else min(32, num_channels)
        while groups > 1 and num_channels % groups != 0:
            groups //= 2
        return nn.GroupNorm(groups, num_channels)
    raise ValueError(f"Unsupported norm_type: {norm_type!r} (expected 'group', 'batch', or 'layer')")


class _ResBlock2D(nn.Module):
    """Khối Residual 2D chuẩn ResNet BasicBlock cho nhánh trích đặc trưng theo từng frame."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        norm_type: str = "batch",
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = _make_norm2d(out_channels, norm_type=norm_type)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = _make_norm2d(out_channels, norm_type=norm_type)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                _make_norm2d(out_channels, norm_type=norm_type),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class Conv3D2DFrontend(nn.Module):
    """Frontend Conv3D (không gian–thời gian) nối tiếp ResNet-18 2D theo từng frame hợp lệ.

    Dùng ``AdaptiveAvgPool2d((1, 1))`` ở cuối để không phụ thuộc cứng vào kích
    thước ROI ``88x88``, thuận tiện khi thử nghiệm kích thước đầu vào khác nhau.
    """

    def __init__(
        self,
        in_channels: int = 1,
        stem_channels: int = 64,
        stage_channels: Sequence[int] = (64, 128, 256),
        blocks_per_stage: Sequence[int] | None = None,
        out_dim: int = 256,
        temporal_kernel: int = 5,
        temporal_stride: int = 1,
        dropout: float = 0.0,
        norm_type: str = "batch",
    ) -> None:
        super().__init__()
        if not stage_channels:
            raise ValueError("stage_channels must contain at least one channel size")
        if temporal_kernel < 1 or temporal_kernel % 2 == 0:
            raise ValueError("temporal_kernel must be a positive odd integer")
        if temporal_stride < 1:
            raise ValueError("temporal_stride must be positive")

        if blocks_per_stage is None:
            if len(stage_channels) == 4:
                resolved_blocks = (2, 2, 2, 2)
            else:
                resolved_blocks = tuple(1 for _ in stage_channels)
        else:
            resolved_blocks = tuple(int(b) for b in blocks_per_stage)
            if len(resolved_blocks) != len(stage_channels):
                raise ValueError(
                    "blocks_per_stage must have the same length as stage_channels"
                )
            if any(b < 1 for b in resolved_blocks):
                raise ValueError("Each entry in blocks_per_stage must be >= 1")

        self.in_channels = in_channels
        self.out_dim = out_dim
        self.temporal_kernel = temporal_kernel
        self.temporal_stride = temporal_stride
        self.temporal_padding = temporal_kernel // 2
        self.norm_type = norm_type

        self.stem3d = nn.Sequential(
            nn.Conv3d(
                in_channels,
                stem_channels,
                kernel_size=(temporal_kernel, 7, 7),
                stride=(temporal_stride, 2, 2),
                padding=(self.temporal_padding, 3, 3),
                bias=False,
            ),
            _make_norm3d(stem_channels, norm_type=norm_type),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(
                kernel_size=(1, 3, 3),
                stride=(1, 2, 2),
                padding=(0, 1, 1),
            ),
        )

        blocks: list[nn.Module] = []
        prev_ch = stem_channels
        for stage_idx, (ch, num_blocks) in enumerate(
            zip(stage_channels, resolved_blocks, strict=True)
        ):
            for block_idx in range(num_blocks):
                stride = 2 if (stage_idx > 0 and block_idx == 0) else 1
                blocks.append(
                    _ResBlock2D(prev_ch, ch, stride=stride, norm_type=norm_type)
                )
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

        x = self.stem3d[0](masked_videos)  # (B, C_stem, T', H_s, W_s)
        b, _, t_out, _, _ = x.shape

        out_lens = self._compute_out_lens(lens_on_dev, max_out_len=t_out)
        out_steps = torch.arange(t_out, device=videos.device)
        out_mask = out_steps[None, :] < out_lens[:, None]  # (B, T')

        # Chỉ đưa các frame hợp lệ qua norm/pool của stem3d và backbone2d:
        # tránh frame padding 0.0 làm nhiễu thống kê BatchNorm/GroupNorm kể cả khi eval.
        valid_frames = x.permute(0, 2, 1, 3, 4)[out_mask]  # (N_valid, C_stem, H_s, W_s)
        valid_frames = self.stem3d[1](valid_frames.unsqueeze(2)).squeeze(2)
        valid_frames = self.stem3d[2](valid_frames)
        valid_frames = self.stem3d[3](valid_frames.unsqueeze(2)).squeeze(2)
        valid_feats = self.backbone2d(valid_frames)
        valid_feats = self.pool2d(valid_feats).flatten(1)
        valid_feats = self.proj(self.dropout(valid_feats))

        feats = valid_feats.new_zeros((b, t_out, self.out_dim))
        feats[out_mask] = valid_feats

        return feats, out_lens
