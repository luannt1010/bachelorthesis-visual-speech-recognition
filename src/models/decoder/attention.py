"""Attention cho RNNDecoder.

- ``AdditiveAttention`` (Bahdanau): điểm của mỗi bước encoder chỉ phụ thuộc
  hidden của decoder và đặc trưng tại bước đó. Giữ lại cho checkpoint B0 cũ.
- ``LocationAwareAttention`` (Chorowski 2015, kiểu location-sensitive của
  Tacotron 2): thêm đặc trưng vị trí lấy từ conv1d trên trọng số attention
  của bước trước và tổng trọng số các bước trước. Decoder biết mình đã "đọc"
  tới đâu nên ít nhảy ngược lại đoạn video đã đọc, giảm lặp từ.

Cả hai che vị trí padding bằng ``-inf`` trước softmax nên trọng số tại
padding bằng 0 và tổng trọng số mỗi hàng bằng 1.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdditiveAttention(nn.Module):
    def __init__(self, dec_dim=256, enc_dim=256, attn_dim=128):
        super().__init__()
        self.W_q = nn.Linear(dec_dim, attn_dim, bias=False)
        self.W_k = nn.Linear(enc_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def project_keys(self, enc_out: torch.Tensor) -> torch.Tensor:
        """W_k(enc_out) không đổi giữa các bước decode, tính một lần rồi dùng lại."""
        return self.W_k(enc_out)

    def forward(
        self,
        decoder_hidden: torch.Tensor,
        enc_out: torch.Tensor,
        enc_mask: torch.Tensor,
        keys: torch.Tensor | None = None,
    ):
        """
        decoder_hidden: (B, 256) -> (B, 1, 128)
        enc_out: (B, T', 256) -> (B, T', 128)
        keys: W_k(enc_out) đã tính sẵn (tùy chọn)
        Formula: V.T * tanh(Q + K)
        """
        query_projected = self.W_q(decoder_hidden).unsqueeze(1)
        key_projected = self.W_k(enc_out) if keys is None else keys

        scores = self.v(torch.tanh(query_projected + key_projected)).squeeze(-1) # -> (B, T')
        scores = scores.masked_fill(~enc_mask, float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)

        context = (attn_weights.unsqueeze(-1) * enc_out).sum(dim=1)

        return attn_weights, context


class LocationAwareAttention(nn.Module):
    """Attention cộng thêm đặc trưng vị trí: ``v^T tanh(W_q q + W_k k_t + W_f f_t)``.

    ``f = Conv1d([prev_weights, cum_weights])`` có shape ``(B, T', C)``, trong đó
    ``prev_weights`` là trọng số attention của bước trước và ``cum_weights`` là
    tổng trọng số của mọi bước trước. Ở bước đầu cả hai bằng 0.
    """

    def __init__(
        self,
        dec_dim=256,
        enc_dim=256,
        attn_dim=128,
        location_channels=10,
        location_kernel=31,
    ):
        super().__init__()
        if location_kernel < 1 or location_kernel % 2 == 0:
            raise ValueError("location_kernel must be a positive odd integer")
        if location_channels < 1:
            raise ValueError("location_channels must be positive")
        self.W_q = nn.Linear(dec_dim, attn_dim, bias=False)
        self.W_k = nn.Linear(enc_dim, attn_dim, bias=False)
        self.location_conv = nn.Conv1d(
            2,
            location_channels,
            kernel_size=location_kernel,
            padding=location_kernel // 2,
            bias=False,
        )
        self.W_f = nn.Linear(location_channels, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def project_keys(self, enc_out: torch.Tensor) -> torch.Tensor:
        return self.W_k(enc_out)

    def forward(
        self,
        decoder_hidden: torch.Tensor,
        enc_out: torch.Tensor,
        enc_mask: torch.Tensor,
        prev_weights: torch.Tensor,
        cum_weights: torch.Tensor,
        keys: torch.Tensor | None = None,
    ):
        """
        decoder_hidden: (B, dec_dim)
        enc_out: (B, T', enc_dim), enc_mask: (B, T') True tại bước thật
        prev_weights, cum_weights: (B, T'), bằng 0 tại padding
        Trả về attn_weights (B, T') và context (B, enc_dim).
        """
        query_projected = self.W_q(decoder_hidden).unsqueeze(1)
        key_projected = self.W_k(enc_out) if keys is None else keys
        location = torch.stack((prev_weights, cum_weights), dim=1).to(enc_out.dtype)
        location = self.location_conv(location).transpose(1, 2)  # (B, T', C)

        energy = torch.tanh(query_projected + key_projected + self.W_f(location))
        scores = self.v(energy).squeeze(-1)
        scores = scores.masked_fill(~enc_mask, float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)

        context = (attn_weights.unsqueeze(-1) * enc_out).sum(dim=1)
        return attn_weights, context
