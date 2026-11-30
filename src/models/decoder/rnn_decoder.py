"""Dự đoán văn bản từ đặc trưng video, mỗi lần một token.

Decoder nhận `enc_out` chứa đặc trưng video và `enc_mask` đánh dấu
các vị trí hợp lệ. State ban đầu là các tensor số 0.

Ở mỗi bước, Attention dùng hidden từ state cũ để lấy một vector
`context` từ video. Decoder ghép `context` với embedding của token
đầu vào rồi đưa cả hai vào GRU/LSTM cùng state cũ. Đầu ra của RNN
được đổi thành điểm cho từng token trong từ điển. State mới được
truyền sang bước tiếp theo. Kết hợp teacher forcing ở `tgt_in`.

Khi train, `forward()` lấy token đầu vào ở mỗi bước từ `tgt_in`
và trả về `logits` có shape `(B, L, vocab_size)`.

Khi suy luận, `greedy_decode()` bắt đầu bằng `<BOS>` rồi dùng token
vừa dự đoán làm đầu vào cho bước sau. Hàm trả về chuỗi ID dự đoán
khi mọi mẫu đã sinh `<EOS>` hoặc đã chạy đủ `max_len` bước.
"""

import torch
from torch import nn
from .attention import AdditiveAttention

class RNNDecoder(nn.Module):
    def __init__(self, pad_id, bos_id, eos_id, vocab_size, hidden_dim=256, cell_type="gru", enc_dim=256, embed_dim=128, num_layers=2, decoder_dropout=0.2):
        super().__init__()
        self.cell_type = cell_type.lower()
        _type = nn.GRU if cell_type == "gru" else nn.LSTM
        self.pad_id, self.bos_id, self.eos_id = pad_id, bos_id, eos_id
        # Khởi tạo lớp Embedding: từ điển có N từ, mỗi từ biểu diễn bằng vector Embedded chiều
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.decoder = _type(
            input_size=embed_dim+enc_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=decoder_dropout if num_layers > 1 else 0.0,
            batch_first=True
        )
        self.attention = AdditiveAttention(dec_dim=hidden_dim, enc_dim=enc_dim)
        self.fc = nn.Linear(hidden_dim, vocab_size, bias=False)

    def _init_state(self, enc_out):
        shape = (self.decoder.num_layers, enc_out.size(0), self.decoder.hidden_size)
        h = enc_out.new_zeros(shape)
        if self.cell_type == "lstm":
            return h, h
        return h

    def _step(self, token_ids, state, enc_out, enc_mask):
        h = state[0] if self.cell_type == "lstm" else state
        _, context = self.attention(h[-1], enc_out, enc_mask)
        embedded = self.embedding(token_ids)
        # (B, embed_dim) và (B, enc_dim) -> (B, 1, embed_dim + enc_dim)
        decoder_inp = torch.cat((embedded, context), dim=-1).unsqueeze(1)
        output, new_state = self.decoder(decoder_inp, state)
        return self.fc(output.squeeze(1)), new_state

    def forward(self, enc_out, enc_mask, tgt_in):
        state = self._init_state(enc_out)
        all_logits = []
        for token_ids in tgt_in.unbind(dim=1):
            logits, state = self._step(token_ids, state, enc_out, enc_mask)
            all_logits.append(logits)
        return torch.stack(all_logits, dim=1)  # (B, L, vocab_size)

    @torch.no_grad()
    def greedy_decode(self, enc_out, enc_mask, max_len):
        if max_len < 1:
            raise ValueError("max_len must be positive")

        state = self._init_state(enc_out)
        # Khởi tạo 1 câu [] có enc_out.size(0) từ
        token_ids = torch.full((enc_out.size(0),), self.bos_id, dtype=torch.long, device=enc_out.device)
        finished = torch.zeros_like(token_ids, dtype=torch.bool)
        predictions = []

        for _ in range(max_len):
            logits, state = self._step(token_ids, state, enc_out, enc_mask)
            next_ids = logits.argmax(dim=-1)\
            # Nào kết thúc trước thì thêm PAD
            next_ids = next_ids.masked_fill(finished, self.pad_id) 
            predictions.append(next_ids)
            finished = finished | next_ids.eq(self.eos_id)
            if finished.all():
                break
            token_ids = next_ids

        return torch.stack(predictions, dim=1)  # (B, L_pred)

