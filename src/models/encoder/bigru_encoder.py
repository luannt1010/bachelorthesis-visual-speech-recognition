"""Temporal Encoder dùng BiGRU 2 tầng cho cấu hình baseline B0 (T2-2).

Nhận đặc trưng thị giác ``feats (B, T', D_vis)`` và ``out_lens (B,)`` từ
Frontend, chạy BiGRU với ``pack_padded_sequence`` để bỏ qua padding, và trả về
``enc_out (B, T', 2 * hidden_size)`` cùng ``enc_mask (B, T')`` (``True`` tại
bước hợp lệ, ``False`` tại bước padding — khớp quy ước ``AdditiveAttention`` và
``RNNDecoder``).
"""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiGRUEncoder(nn.Module):
    """BiGRU encoder 2 tầng, hidden_size=128 mỗi chiều (D_enc=256)."""

    def __init__(
        self,
        input_dim: int = 256,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if input_dim < 1 or hidden_size < 1 or num_layers < 1:
            raise ValueError("input_dim, hidden_size, and num_layers must be positive")

        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.out_dim = 2 * hidden_size

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(
        self, feats: torch.Tensor, out_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if feats.ndim != 3:
            raise ValueError(
                f"Expected feats of shape (B, T', D_vis), got {tuple(feats.shape)}"
            )
        batch_size, t_max, feat_dim = feats.shape
        if feat_dim != self.input_dim:
            raise ValueError(
                f"Expected feature dim {self.input_dim}, got {feat_dim}"
            )
        if out_lens.ndim != 1 or out_lens.size(0) != batch_size:
            raise ValueError(
                f"Expected out_lens of shape ({batch_size},), got {tuple(out_lens.shape)}"
            )
        if t_max < 1:
            raise ValueError("Sequence length T' must be positive")

        lens_on_dev = out_lens.to(device=feats.device, dtype=torch.long)
        if (lens_on_dev < 1).any() or (lens_on_dev > t_max).any():
            raise ValueError(
                f"out_lens values must be within [1, {t_max}], got {out_lens.tolist()}"
            )

        steps = torch.arange(t_max, device=feats.device)
        enc_mask = steps[None, :] < lens_on_dev[:, None]

        # pack_padded_sequence yêu cầu lengths nằm trên CPU.
        packed = pack_padded_sequence(
            feats,
            lens_on_dev.to(device="cpu"),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.gru(packed)
        enc_out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=t_max,
        )
        enc_out = enc_out.masked_fill(~enc_mask.unsqueeze(-1), 0.0)

        return enc_out, enc_mask
