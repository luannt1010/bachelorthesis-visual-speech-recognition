"""Dự đoán văn bản từ đặc trưng video, mỗi lần một token.

Decoder nhận `enc_out` chứa đặc trưng video và `enc_mask` đánh dấu
các vị trí hợp lệ. State ban đầu là các tensor số 0.

Ở mỗi bước, Attention dùng hidden từ state cũ để lấy một vector
`context` từ video. Decoder ghép `context` với embedding của token
đầu vào rồi đưa cả hai vào GRU/LSTM cùng state cũ. Đầu ra của RNN
được ghép với `context` (`concat_context=True`) rồi đổi thành điểm cho
từng token trong từ điển. State mới được truyền sang bước tiếp theo.
Kết hợp teacher forcing ở `tgt_in`.

State của decoder là tuple `(rnn_state, attn_prev, attn_cum)`:
- `rnn_state`: `h` (GRU) hoặc `(h, c)` (LSTM), shape `(num_layers, B, H)`.
- `attn_prev`, `attn_cum`: trọng số attention của bước trước và tổng trọng số
  các bước trước, shape `(B, T')`. Chỉ dùng khi `attention_type="location"`,
  còn lại là `None`.

Khi train, `forward()` lấy token đầu vào ở mỗi bước từ `tgt_in`
và trả về `logits` có shape `(B, L, vocab_size)`.

Khi suy luận, `greedy_decode()` bắt đầu bằng `<BOS>` rồi dùng token
vừa dự đoán làm đầu vào cho bước sau. Mỗi mẫu dừng khi đã sinh `<EOS>`
hoặc chạm giới hạn độ dài của riêng nó:
`min(max_len, ceil(max_len_ratio * số bước encoder hợp lệ) + max_len_margin)`.
Giới hạn theo độ dài video ngăn mô hình lặp từ tới `max_len` trên clip ngắn.
Beam search nằm ở `beam_search.py`.
"""

import torch
from torch import nn

from .attention import AdditiveAttention, LocationAwareAttention

ATTENTION_TYPES = ("location", "additive")


class RNNDecoder(nn.Module):
    def __init__(
        self,
        pad_id,
        bos_id,
        eos_id,
        vocab_size,
        hidden_dim=256,
        cell_type="gru",
        enc_dim=256,
        embed_dim=128,
        num_layers=2,
        decoder_dropout=0.2,
        attention_type="location",
        attn_dim=128,
        location_channels=10,
        location_kernel=31,
        concat_context=True,
        max_len_ratio=1.3,
        max_len_margin=5,
    ):
        super().__init__()
        cell_type = str(cell_type).lower()
        if cell_type not in ("gru", "lstm"):
            raise ValueError(f"Unsupported RNN cell_type: {cell_type!r}")
        attention_type = str(attention_type).lower()
        if attention_type not in ATTENTION_TYPES:
            raise ValueError(f"Unsupported attention_type: {attention_type!r}")
        if max_len_ratio is not None and not max_len_ratio > 0:
            raise ValueError("max_len_ratio must be positive or None")
        if max_len_margin < 0:
            raise ValueError("max_len_margin must be non-negative")

        self.cell_type = cell_type
        self.attention_type = attention_type
        self.concat_context = bool(concat_context)
        self.max_len_ratio = None if max_len_ratio is None else float(max_len_ratio)
        self.max_len_margin = int(max_len_margin)
        self.vocab_size = vocab_size
        self.pad_id, self.bos_id, self.eos_id = pad_id, bos_id, eos_id

        rnn_class = nn.GRU if cell_type == "gru" else nn.LSTM
        # Khởi tạo lớp Embedding: từ điển có N từ, mỗi từ biểu diễn bằng vector Embedded chiều
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.decoder = rnn_class(
            input_size=embed_dim + enc_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=decoder_dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        if attention_type == "location":
            self.attention = LocationAwareAttention(
                dec_dim=hidden_dim,
                enc_dim=enc_dim,
                attn_dim=attn_dim,
                location_channels=location_channels,
                location_kernel=location_kernel,
            )
        else:
            self.attention = AdditiveAttention(
                dec_dim=hidden_dim, enc_dim=enc_dim, attn_dim=attn_dim
            )
        fc_in = hidden_dim + enc_dim if self.concat_context else hidden_dim
        self.fc = nn.Linear(fc_in, vocab_size, bias=False)

    @property
    def uses_location(self) -> bool:
        return self.attention_type == "location"

    def _init_state(self, enc_out, enc_mask=None):
        shape = (self.decoder.num_layers, enc_out.size(0), self.decoder.hidden_size)
        h = enc_out.new_zeros(shape)
        rnn_state = (h, torch.zeros_like(h)) if self.cell_type == "lstm" else h
        if not self.uses_location:
            return rnn_state, None, None
        weights = enc_out.new_zeros(enc_out.shape[:2], dtype=torch.float32)
        return rnn_state, weights, weights.clone()

    def reorder_state(self, state, index):
        """Chọn lại các hàng của state theo ``index`` (dùng cho beam search)."""
        rnn_state, attn_prev, attn_cum = state
        if self.cell_type == "lstm":
            rnn_state = tuple(part.index_select(1, index) for part in rnn_state)
        else:
            rnn_state = rnn_state.index_select(1, index)
        if attn_prev is not None:
            attn_prev = attn_prev.index_select(0, index)
            attn_cum = attn_cum.index_select(0, index)
        return rnn_state, attn_prev, attn_cum

    def precompute_keys(self, enc_out):
        return self.attention.project_keys(enc_out)

    def _step(self, token_ids, state, enc_out, enc_mask, keys=None):
        rnn_state, attn_prev, attn_cum = state
        h = rnn_state[0] if self.cell_type == "lstm" else rnn_state
        if self.uses_location:
            weights, context = self.attention(
                h[-1], enc_out, enc_mask, attn_prev, attn_cum, keys=keys
            )
        else:
            weights, context = self.attention(h[-1], enc_out, enc_mask, keys=keys)
        embedded = self.embedding(token_ids)
        # (B, embed_dim) và (B, enc_dim) -> (B, 1, embed_dim + enc_dim)
        decoder_inp = torch.cat((embedded, context.to(embedded.dtype)), dim=-1).unsqueeze(1)
        output, new_rnn_state = self.decoder(decoder_inp, rnn_state)
        output = output.squeeze(1)
        if self.concat_context:
            output = torch.cat((output, context.to(output.dtype)), dim=-1)
        if self.uses_location:
            weights = weights.float()
            new_state = (new_rnn_state, weights, attn_cum + weights)
        else:
            new_state = (new_rnn_state, None, None)
        return self.fc(output), new_state

    def forward(self, enc_out, enc_mask, tgt_in):
        state = self._init_state(enc_out, enc_mask)
        keys = self.precompute_keys(enc_out)
        all_logits = []
        for token_ids in tgt_in.unbind(dim=1):
            logits, state = self._step(token_ids, state, enc_out, enc_mask, keys=keys)
            all_logits.append(logits)
        return torch.stack(all_logits, dim=1)  # (B, L, vocab_size)

    def decode_limits(self, enc_mask, max_len):
        """Số token tối đa của từng mẫu, shape ``(B,)``.

        ``min(max_len, ceil(max_len_ratio * số bước hợp lệ) + max_len_margin)``.
        ``max_len_ratio=None`` thì mọi mẫu dùng chung ``max_len``.
        """
        if max_len < 1:
            raise ValueError("max_len must be positive")
        limits = torch.full(
            (enc_mask.size(0),), int(max_len), dtype=torch.long, device=enc_mask.device
        )
        if self.max_len_ratio is not None:
            enc_lens = enc_mask.sum(dim=1).double()
            dynamic = torch.ceil(enc_lens * self.max_len_ratio).long() + self.max_len_margin
            limits = torch.minimum(limits, dynamic.clamp(min=1))
        return limits

    @torch.no_grad()
    def greedy_decode(self, enc_out, enc_mask, max_len):
        limits = self.decode_limits(enc_mask, max_len)
        state = self._init_state(enc_out, enc_mask)
        keys = self.precompute_keys(enc_out)
        # Khởi tạo 1 câu [] có enc_out.size(0) từ
        token_ids = torch.full((enc_out.size(0),), self.bos_id, dtype=torch.long, device=enc_out.device)
        finished = torch.zeros_like(token_ids, dtype=torch.bool)
        predictions = []

        for step in range(int(limits.max().item())):
            logits, state = self._step(token_ids, state, enc_out, enc_mask, keys=keys)
            next_ids = logits.argmax(dim=-1)
            # Nào kết thúc trước thì thêm PAD
            next_ids = next_ids.masked_fill(finished, self.pad_id)
            predictions.append(next_ids)
            finished = finished | next_ids.eq(self.eos_id) | limits.le(step + 1)
            if finished.all():
                break
            token_ids = next_ids

        return torch.stack(predictions, dim=1)  # (B, L_pred)

