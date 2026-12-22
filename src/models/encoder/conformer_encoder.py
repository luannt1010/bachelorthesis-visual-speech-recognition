"""ConformerEncoder cho nhánh P0 (thay drop-in cho BiGRUEncoder).

Nhận ``feats (B, T, D_vis)`` và ``out_lens (B,)``, trả ``enc_out (B, T, D)`` và
``enc_mask (B, T)``. Mọi phép trộn theo thời gian đều bỏ qua frame padding:
MHA dùng ``key_padding_mask``, ConvModule đặt padding về 0 trước depthwise conv
và BatchNorm chỉ tính thống kê trên frame hợp lệ (``MaskedBatchNorm1d``), nên
đầu ra tại frame thật không phụ thuộc vào lượng padding trong batch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedBatchNorm1d(nn.BatchNorm1d):
    """BatchNorm1d cho ``x (B, C, T)`` chỉ tính mean/var trên các frame có ``mask=True``.

    Lúc train, mean/var của batch và running stats chỉ lấy từ frame hợp lệ.
    Lúc eval dùng running stats như ``nn.BatchNorm1d``. Không truyền ``mask``
    thì giống hệt ``nn.BatchNorm1d``. Tên tham số và buffer giữ nguyên nên
    checkpoint của ``nn.BatchNorm1d`` nạp được trực tiếp.
    """

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            return super().forward(x)
        if x.dim() != 3:
            raise ValueError("MaskedBatchNorm1d expects input of shape (B, C, T)")
        # Như nn.BatchNorm1d dưới autocast: tính thống kê bằng float32.
        input_dtype = x.dtype
        x = x.float()

        use_batch_stats = self.training or not self.track_running_stats
        if use_batch_stats:
            valid = mask[:, None, :].to(x.dtype)
            count = valid.sum()
            if count < 1:
                raise ValueError("MaskedBatchNorm1d needs at least one valid frame")
            mean = (x * valid).sum(dim=(0, 2)) / count
            var = (((x - mean[None, :, None]) * valid) ** 2).sum(dim=(0, 2)) / count
            if self.training and self.track_running_stats:
                self._update_running_stats(mean, var, count)
        else:
            mean, var = self.running_mean, self.running_var

        out = (x - mean[None, :, None]) / torch.sqrt(var[None, :, None] + self.eps)
        if self.affine:
            out = out * self.weight[None, :, None] + self.bias[None, :, None]
        return out.masked_fill(~mask[:, None, :], 0.0).to(input_dtype)

    @torch.no_grad()
    def _update_running_stats(self, mean, var, count):
        self.num_batches_tracked.add_(1)
        if self.momentum is None:
            factor = 1.0 / float(self.num_batches_tracked)
        else:
            factor = self.momentum
        # Giống nn.BatchNorm1d: running_var lưu phương sai không chệch.
        unbiased = var * (count / (count - 1)) if count > 1 else var
        self.running_mean.mul_(1 - factor).add_(mean.detach().to(self.running_mean.dtype), alpha=factor)
        self.running_var.mul_(1 - factor).add_(unbiased.detach().to(self.running_var.dtype), alpha=factor)

class FFN(nn.Module):
    def __init__(self, d_model=256, dropout_rate=0.3):
        super().__init__()
        self.layernorm = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, 4 * d_model)
        self.silu = nn.SiLU()
        self.dropout = nn.Dropout(p=dropout_rate)
        self.linear2 = nn.Linear(4 * d_model, d_model)

    def forward(self, x: torch.tensor):
        """
        x: (B, T, D)
        LayerNorm(D)          (B, T, D)
        Linear(D → 4D)        (B, T, 4D)
        SiLU                  (B, T, 4D)
        Dropout               (B, T, 4D)
        Linear(4D → D)        (B, T, D)
        Dropout               (B, T, D)

        Biến đổi từng vector thời gian riêng lẻ, giữ shape (B, T, D).

        LayerNorm chuẩn hóa theo chiều đặc trưng. Linear đầu mở rộng
        D lên 4D, rồi SiLU (Swish) tính u * sigmoid(u) cho từng phần tử.
        Sau dropout, Linear thứ hai đưa 4D về D, rồi áp dụng dropout
        lần nữa. ConformerBlock dùng đầu ra này để cộng residual.
        """
        out = self.dropout(self.linear2(self.dropout(self.silu(self.linear1(self.layernorm(x))))))
        return out

class ConvModule(nn.Module):
    def __init__(self, d_model=256, dropout_rate=0.3, kernel_size=15):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer (khuyến nghị 15-31)")
        self.layernorm = nn.LayerNorm(d_model)
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.depthwise_conv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, stride=1,
            padding=kernel_size // 2, groups=d_model,
        )

        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.batch_norm = MaskedBatchNorm1d(d_model)
        self.silu = nn.SiLU()
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.tensor, enc_mask: torch.tensor):
        """
        x: (B, T, D)
        enc_mask: (B, T)
        LayerNorm(D) + transpose(1, 2)         (B, D, T)
        PointWise(D → 2D)        (B, 2D, T)
        GLU                  (B, D, T)
        MASK                  (B, D, T)
        DepthWiseConv               (B, D, T)
        BN -> Silu -> PConv2 -> Dropout        (B, D, T)
        transpose               (B, T, D)

        Trộn thông tin từ các bước lân cận, giữ shape (B, T, D).

        Đổi x sang (B, D, T) để dùng Conv1d. Conv kernel 1 mở rộng
        D lên 2D. GLU chia kênh thành hai nửa a và b, rồi tính
        a * sigmoid(b) để trở về D kênh.

        Sau GLU, dùng ~enc_mask[:, None, :] để đặt padding về 0.
        Depthwise conv dùng một bộ lọc riêng cho từng kênh. Với
        kernel k, khi tính bước t nó đọc từ t-k//2 đến t+k//2. Mask giúp
        giá trị padding không lọt vào cửa sổ của bước thật sát biên.

        Sau depthwise conv, frame padding lại khác 0 (bias và giá trị tràn
        từ frame thật), nên BatchNorm chỉ lấy mean/var trên frame hợp lệ
        rồi đặt padding về 0.

        Sau BatchNorm, SiLU, conv kernel 1 và dropout, đổi lại shape
        (B, T, D) rồi cộng đầu vào ban đầu.
        """
        identity = x
        x = self.layernorm(x).transpose(1, 2)
        x = self.glu(self.pointwise_conv1(x))
        padding = x.masked_fill(~enc_mask[:, None, :], 0.0)
        normalized = self.batch_norm(self.depthwise_conv(padding), enc_mask)
        out = self.dropout(self.pointwise_conv2(self.silu(normalized)))
        return torch.add(out.transpose(1, 2), identity)

class MHA(nn.Module):
    def __init__(self, d_model=256, num_heads=4, dropout_rate=0.3):
        super().__init__()
        self.layernorm = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout_rate,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.tensor, enc_mask: torch.tensor):
        """
        x: (B, T, D)
        enc_mask: (B, T)

        Cho mỗi bước lấy thông tin từ các bước thật trong cùng clip.

        Sau LayerNorm, dùng cùng một chuỗi làm query, key và value.
        Với D=256 và 4 head, mỗi head có 64 chiều.

        enc_mask dùng True cho bước thật. PyTorch dùng True cho key
        cần bỏ qua, nên truyền ~enc_mask vào key_padding_mask.

        need_weights=False vẫn trả một tuple (attn_out, None).
        Lấy attn_out để áp dụng dropout rồi cộng đầu vào ban đầu.
        Đầu ra có shape (B, T, D). Các query padding được đưa về 0
        ở cuối ConformerBlock.
        """
        identity = x 
        x = self.layernorm(x)
        attn_out, _ = self.mha(query=x, key=x, value=x, key_padding_mask=~enc_mask, need_weights=False)
        return torch.add(self.dropout(attn_out), identity)

class ConformerBlock(nn.Module):
    def __init__(self, d_model=256, dropout_rate=0.3, num_head=4, conv_kernel_size=15):
        super().__init__()
        self.ffn1 = FFN(d_model=d_model, dropout_rate=dropout_rate)
        self.mha = MHA(d_model=d_model, num_heads=num_head, dropout_rate=dropout_rate)
        self.conv_module = ConvModule(
            d_model=d_model, dropout_rate=dropout_rate, kernel_size=conv_kernel_size
        )
        self.ffn2 = FFN(d_model=d_model, dropout_rate=dropout_rate)
        self.layernorm = nn.LayerNorm(d_model)

    def forward(self, x: torch.tensor, enc_mask: torch.tensor):
        """Thông số 0.5 như trên paper
        
        Chạy FFN đầu, attention, convolution, FFN cuối và LayerNorm.

        Hai FFN có trọng số riêng. Mỗi nhánh FFN dùng phép cộng
        x + 0.5 * FFN(x). MHA và ConvModule tự cộng residual trong
        forward của chúng.

        Sau LayerNorm cuối, đưa các vector padding về 0 theo enc_mask.
        Đầu vào và đầu ra đều có shape (B, T, D).
        """
        x = x + 0.5 * self.ffn1(x)
        x = self.mha(x, enc_mask)
        x = self.conv_module(x, enc_mask)
        x = x + 0.5 * self.ffn2(x)
        x = self.layernorm(x)
        return x.masked_fill(~enc_mask[..., None], 0.0)

class ConformerEncoder(nn.Module):
    def __init__(self, d_vis, d_model=256, num_layers=1, num_heads=4, dropout_rate=0.1,
                 conv_kernel_size=15):
        super().__init__()
        self.d_model = d_model
        self.conv_kernel_size = conv_kernel_size
        self.input_proj = nn.Linear(d_vis, d_model)
        self.blocks = nn.ModuleList([
            ConformerBlock(
                d_model=d_model, dropout_rate=dropout_rate, num_head=num_heads,
                conv_kernel_size=conv_kernel_size,
            )
            for _ in range(num_layers)
        ])

    def forward(self, feats, out_lens):
        """
        feats: các vector đặc trưng mà frontend trích ra từ video (feats[0, 1] -> vector của clip 0 tại step 1)
        out_lens: số bước thật của từng clip sau frontend (outlens[3,1] -> clip đầu có 3 real step sau có 1)
        
        Mã hóa đặc trưng video để đưa vào decoder.

        feats có shape (B, T, D_vis). feats[b, t] là vector đặc trưng
        của clip b tại bước t. D_vis là số đặc trưng frontend tạo ra
        cho mỗi bước, tức chiều cuối của feats.

        out_lens có shape (B,) và chứa số bước thật của từng clip sau
        frontend. Ví dụ, T=3 và out_lens=[3, 1] nghĩa là clip thứ hai
        có một bước thật và hai bước đệm.

        steps chứa các chỉ số từ 0 đến T-1. steps[None, :] tạo một hàng
        (1, T), còn out_lens[:, None] tạo một cột (B, 1). So sánh hàng
        với từng độ dài để tạo enc_mask (B, T). Trong ví dụ trên, mask
        của clip thứ hai là [True, False, False].

        input_proj đổi vector tại mỗi bước từ D_vis chiều sang D chiều,
        với D là d_model. D cần khớp enc_dim của decoder.

        Positional encoding tạo một vector sin/cos cho từng vị trí t.
        Ví dụ, D=4 cho channels=[0, 2], nên hai góc tại bước t là t/1
        và t/100. stack ghép sin và cos của từng góc, rồi flatten nối
        hai cặp thành một vector. Cùng một bảng vị trí được cộng vào
        mọi clip. Đây là mã vị trí tuyệt đối. Paper Conformer dùng mã
        vị trí tương đối bên trong self-attention.

        Từng block nhận đầu ra của block trước và cùng một enc_mask.
        Trả về enc_out (B, T, D) và enc_mask (B, T).
        """
        steps = torch.arange(feats.size(1), device=feats.device)
        enc_mask = steps[None, :] < out_lens.to(feats.device)[:, None]
        x = self.input_proj(feats) # (B, T, D_vis) -> (B, T, D)
        d_model = x.size(-1)
        channels = torch.arange(0, d_model, 2, device=x.device, dtype=torch.float32)
        angles = steps[:, None] / (10000 ** (channels / d_model))
        position = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
        x = x + position[None, :, :d_model].to(dtype=x.dtype)
        for block in self.blocks:
            x = block(x, enc_mask)
        return x, enc_mask

# import torch

# # Giả lập đầu ra của frontend.
# feats = torch.tensor([
#     [[0.2, 0.8], [0.3, 0.7], [0.6, 0.4]],  # Clip 0: 3 bước thật
#     [[0.9, 0.1], [0.0, 0.0], [0.0, 0.0]],  # Clip 1: 1 bước thật + 2 bước đệm
# ])
# print(feats.size())
# out_lens = torch.tensor([3, 1])

# T = feats.size(1)        # 3 vị trí trên trục thời gian
# print(T)
# steps = torch.arange(T)  # tensor([0, 1, 2])
# print(steps)

# print(steps[None, :])
# print(out_lens[:, None])

# enc_mask = steps[None, :] < out_lens[:, None]
# print(enc_mask)
