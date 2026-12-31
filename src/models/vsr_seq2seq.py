"""Model wrapper VSRSeq2Seq ghép Frontend, Encoder, Decoder và CTC head từ config (T2-3, P2).

Cho phép thay đổi linh hoạt giữa B0-G, B0-L, P0 (ConformerEncoder) và P1
(VideoViTFrontend) bằng cấu hình YAML mà không cần sửa vòng huấn luyện.

Cải tiến P2:
- Bổ sung ``ctc_head`` trên đầu ra Encoder để hỗ trợ Hybrid CTC/Attention
  (``L = ctc_weight * L_CTC + (1 - ctc_weight) * L_CE``) và chế độ ``CTC-only``
  (``ctc_weight = 1.0``) kèm ``ctc_greedy_decode``.
"""

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from src.models.decoder.beam_search import beam_search as _beam_search
from src.models.decoder.rnn_decoder import RNNDecoder
from src.models.encoder.bigru_encoder import BiGRUEncoder
from src.models.encoder.conformer_encoder import ConformerEncoder
from src.models.frontend.cnn_3d_2d import Conv3D2DFrontend


def _infer_out_dim(module: nn.Module, fallback: int) -> int:
    for attr in ("out_dim", "d_model"):
        value = getattr(module, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    return fallback


class VSRSeq2Seq(nn.Module):
    """Mô hình Seq2Seq hoàn chỉnh cho bài toán Visual Speech Recognition."""

    def __init__(
        self,
        frontend: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
        *,
        enc_dim: int | None = None,
        ctc_vocab_size: int | None = None,
        ctc_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.frontend = frontend
        self.encoder = encoder
        self.decoder = decoder

        resolved_enc_dim = (
            enc_dim if enc_dim is not None else _infer_out_dim(encoder, 256)
        )
        resolved_vocab_size = ctc_vocab_size
        if isinstance(resolved_vocab_size, int) and resolved_vocab_size > 0:
            self.ctc_dropout = (
                nn.Dropout(p=ctc_dropout) if ctc_dropout > 0.0 else nn.Identity()
            )
            self.ctc_head: nn.Module | None = nn.Linear(
                resolved_enc_dim, resolved_vocab_size
            )
        else:
            self.ctc_dropout = nn.Identity()
            self.ctc_head = None

    def encode(
        self, videos: torch.Tensor, video_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feats, out_lens = self.frontend(videos, video_lens)
        enc_out, enc_mask = self.encoder(feats, out_lens)
        return enc_out, enc_mask

    def encode_with_ctc(
        self, videos: torch.Tensor, video_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.ctc_head is None:
            raise RuntimeError("ctc_head is not initialized on this VSRSeq2Seq instance")
        enc_out, enc_mask = self.encode(videos, video_lens)
        ctc_logits = self.ctc_head(self.ctc_dropout(enc_out))
        return enc_out, enc_mask, ctc_logits

    def forward(
        self,
        videos: torch.Tensor,
        video_lens: torch.Tensor,
        tgt_in: torch.Tensor,
    ) -> torch.Tensor:
        enc_out, enc_mask = self.encode(videos, video_lens)
        return self.decoder(enc_out, enc_mask, tgt_in)

    def forward_with_ctc(
        self,
        videos: torch.Tensor,
        video_lens: torch.Tensor,
        tgt_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc_out, enc_mask, ctc_logits = self.encode_with_ctc(videos, video_lens)
        attn_logits = self.decoder(enc_out, enc_mask, tgt_in)
        return attn_logits, ctc_logits, enc_mask

    @torch.no_grad()
    def greedy_decode(
        self,
        videos: torch.Tensor,
        video_lens: torch.Tensor,
        max_len: int,
    ) -> torch.Tensor:
        enc_out, enc_mask = self.encode(videos, video_lens)
        return self.decoder.greedy_decode(enc_out, enc_mask, max_len=max_len)

    @torch.no_grad()
    def ctc_greedy_decode(
        self,
        videos: torch.Tensor,
        video_lens: torch.Tensor,
        blank_id: int = 0,
        pad_id: int = 0,
        eos_id: int = 2,
        bos_id: int = 1,
    ) -> torch.Tensor:
        """Giải mã tham lam trên nhánh CTC: mask ``bos_id``/``eos_id``, gộp lặp và bỏ blank."""
        _, enc_mask, ctc_logits = self.encode_with_ctc(videos, video_lens)
        return self.ctc_greedy_decode_from_logits(
            ctc_logits,
            enc_mask,
            blank_id=blank_id,
            pad_id=pad_id,
            eos_id=eos_id,
            bos_id=bos_id,
        )

    @staticmethod
    def ctc_greedy_decode_from_logits(
        ctc_logits: torch.Tensor,
        enc_mask: torch.Tensor,
        blank_id: int = 0,
        pad_id: int = 0,
        eos_id: int = 2,
        bos_id: int = 1,
    ) -> torch.Tensor:
        """Giải mã tham lam trực tiếp từ ``ctc_logits`` (tái sử dụng output encoder)."""
        masked_logits = ctc_logits.clone()
        vocab_size = masked_logits.size(-1)
        for special_id in (bos_id, eos_id):
            if 0 <= special_id < vocab_size:
                masked_logits[..., special_id] = float("-inf")
        pred_tokens = masked_logits.argmax(dim=-1)  # (B, T')
        enc_lens = enc_mask.sum(dim=1).tolist()
        skip_ids = {blank_id, pad_id, bos_id, eos_id}

        decoded_seqs: list[list[int]] = []
        for b_idx, seq_len in enumerate(enc_lens):
            prev = None
            seq: list[int] = []
            for tok in pred_tokens[b_idx, : int(seq_len)].tolist():
                if tok != prev and tok not in skip_ids:
                    seq.append(tok)
                prev = tok
            seq.append(eos_id)
            decoded_seqs.append(seq)

        max_out = max((len(s) for s in decoded_seqs), default=1)
        out = torch.full(
            (len(decoded_seqs), max_out),
            pad_id,
            dtype=torch.long,
            device=ctc_logits.device,
        )
        for b_idx, seq in enumerate(decoded_seqs):
            if seq:
                out[b_idx, : len(seq)] = torch.tensor(
                    seq, dtype=torch.long, device=ctc_logits.device
                )
        return out

    @torch.no_grad()
    def beam_search(
        self,
        videos: torch.Tensor,
        video_lens: torch.Tensor,
        max_len: int,
        beam_size: int = 5,
        ctc_weight: float = 0.0,
        length_penalty: float = 1.0,
        ctc_pre_beam: int | None = None,
    ) -> torch.Tensor:
        """Beam search trên decoder, cộng điểm CTC prefix khi ``ctc_weight > 0``.

        Nhánh CTC cần ``self.ctc_head`` (Linear ``enc_dim -> vocab``) và dùng
        ``blank = pad_id`` như ``nn.CTCLoss`` trong trainer.
        """
        enc_out, enc_mask = self.encode(videos, video_lens)
        ctc_log_probs = None
        if ctc_weight > 0.0:
            ctc_head = getattr(self, "ctc_head", None)
            if ctc_head is None:
                raise ValueError("ctc_weight > 0 requires a model with ctc_head")
            ctc_log_probs = torch.log_softmax(
                ctc_head(self.ctc_dropout(enc_out)).float(), dim=-1
            )
        return _beam_search(
            self.decoder,
            enc_out,
            enc_mask,
            max_len=max_len,
            beam_size=beam_size,
            ctc_log_probs=ctc_log_probs,
            ctc_weight=ctc_weight,
            length_penalty=length_penalty,
            ctc_pre_beam=ctc_pre_beam,
        )

    def count_parameters(self, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


def build_frontend(cfg: Mapping[str, Any]) -> nn.Module:
    frontend_type = str(cfg.get("type", "conv3d_2d")).lower()
    if frontend_type in ("conv3d_2d", "resnet18_3d_2d"):
        raw_blocks = cfg.get("blocks_per_stage")
        blocks_per_stage = (
            tuple(int(b) for b in raw_blocks) if raw_blocks is not None else None
        )
        default_stages = (64, 128, 256)
        return Conv3D2DFrontend(
            in_channels=int(cfg.get("in_channels", 1)),
            stem_channels=int(cfg.get("stem_channels", 64)),
            stage_channels=tuple(
                int(c) for c in cfg.get("stage_channels", default_stages)
            ),
            blocks_per_stage=blocks_per_stage,
            out_dim=int(cfg.get("out_dim", 256)),
            temporal_kernel=int(cfg.get("temporal_kernel", 5)),
            temporal_stride=int(cfg.get("temporal_stride", 1)),
            dropout=float(cfg.get("dropout", 0.0)),
            norm_type=str(cfg.get("norm_type", "batch")),
        )
    if frontend_type == "video_vit":
        from src.models.frontend.video_vit import VideoViTFrontend

        allowed_keys = {
            "in_channels",
            "img_size",
            "patch_size",
            "tubelet_size",
            "temporal_stride",
            "embed_dim",
            "out_dim",
            "num_layers",
            "num_heads",
            "mlp_ratio",
            "dropout",
            "pool",
            "pretrained_name",
            "pretrained_path",
            "freeze_warmup_epochs",
            "unfreeze_layers_per_epoch",
            "unfreeze_step_epochs",
        }
        unknown_keys = sorted(set(cfg.keys()) - allowed_keys - {"type"})
        if unknown_keys:
            raise ValueError(
                f"Unsupported video_vit frontend config keys: {unknown_keys}"
            )
        kwargs = {k: v for k, v in cfg.items() if k in allowed_keys}
        return VideoViTFrontend(**kwargs)
    raise ValueError(f"Unsupported frontend type: {frontend_type!r}")


def build_encoder(cfg: Mapping[str, Any], input_dim: int) -> nn.Module:
    encoder_type = str(cfg.get("type", "bigru")).lower()
    if encoder_type == "bigru":
        return BiGRUEncoder(
            input_dim=input_dim,
            hidden_size=int(cfg.get("hidden_size", 128)),
            num_layers=int(cfg.get("num_layers", 2)),
            dropout=float(cfg.get("dropout", 0.2)),
        )
    if encoder_type == "conformer":
        d_model = int(cfg.get("d_model", 256))
        encoder = ConformerEncoder(
            d_vis=input_dim,
            d_model=d_model,
            num_layers=int(cfg.get("num_layers", 4)),
            num_heads=int(cfg.get("num_heads", 4)),
            dropout_rate=float(cfg.get("dropout_rate", cfg.get("dropout", 0.1))),
            conv_kernel_size=int(cfg.get("conv_kernel_size", 15)),
        )
        encoder.out_dim = d_model
        return encoder
    raise ValueError(f"Unsupported encoder type: {encoder_type!r}")


def build_decoder(
    cfg: Mapping[str, Any],
    enc_dim: int,
    vocab_size: int,
    pad_id: int,
    bos_id: int,
    eos_id: int,
    frame_stride: int = 1,
) -> nn.Module:
    """``frame_stride``: số frame video gộp thành một bước encoder (``temporal_stride``
    của frontend). ``max_len_ratio`` trong config tính theo frame video nên được
    nhân với ``frame_stride`` trước khi đưa vào decoder."""
    decoder_type = str(cfg.get("type", "rnn")).lower()
    if decoder_type in ("rnn", "gru", "lstm"):
        default_cell = "gru" if decoder_type == "rnn" else decoder_type
        cell_type = str(cfg.get("cell_type", default_cell)).lower()
        if cell_type not in ("gru", "lstm"):
            raise ValueError(f"Unsupported RNN cell_type: {cell_type!r}")
        raw_ratio = cfg.get("max_len_ratio", 1.3)
        max_len_ratio = None if raw_ratio is None else float(raw_ratio) * max(int(frame_stride), 1)
        return RNNDecoder(
            pad_id=pad_id,
            bos_id=bos_id,
            eos_id=eos_id,
            vocab_size=vocab_size,
            hidden_dim=int(cfg.get("hidden_dim", 256)),
            cell_type=cell_type,
            enc_dim=enc_dim,
            embed_dim=int(cfg.get("embed_dim", 128)),
            num_layers=int(cfg.get("num_layers", 2)),
            decoder_dropout=float(cfg.get("decoder_dropout", cfg.get("dropout", 0.2))),
            attention_type=str(cfg.get("attention_type", "location")).lower(),
            attn_dim=int(cfg.get("attn_dim", 128)),
            location_channels=int(cfg.get("location_channels", 10)),
            location_kernel=int(cfg.get("location_kernel", 31)),
            concat_context=bool(cfg.get("concat_context", True)),
            max_len_ratio=max_len_ratio,
            max_len_margin=int(cfg.get("max_len_margin", 5)),
        )
    raise ValueError(f"Unsupported decoder type: {decoder_type!r}")


def build_vsr_seq2seq(
    model_cfg: Mapping[str, Any],
    vocab_size: int,
    pad_id: int,
    bos_id: int,
    eos_id: int,
) -> VSRSeq2Seq:
    """Lắp ghép VSRSeq2Seq hoàn chỉnh từ mục ``model`` trong file config."""
    frontend_cfg = model_cfg.get("frontend", {})
    encoder_cfg = model_cfg.get("encoder", {})
    decoder_cfg = model_cfg.get("decoder", {})

    frontend = build_frontend(frontend_cfg)
    d_vis = _infer_out_dim(frontend, int(frontend_cfg.get("out_dim", 256)))

    encoder = build_encoder(encoder_cfg, input_dim=d_vis)
    default_enc_dim = 2 * int(encoder_cfg.get("hidden_size", 128))
    d_enc = _infer_out_dim(encoder, int(encoder_cfg.get("d_model", default_enc_dim)))

    decoder = build_decoder(
        decoder_cfg,
        enc_dim=d_enc,
        vocab_size=vocab_size,
        pad_id=pad_id,
        bos_id=bos_id,
        eos_id=eos_id,
        frame_stride=int(getattr(frontend, "temporal_stride", 1) or 1),
    )
    use_ctc = bool(model_cfg.get("use_ctc", False))
    ctc_dropout = float(model_cfg.get("ctc_dropout", 0.0))
    return VSRSeq2Seq(
        frontend=frontend,
        encoder=encoder,
        decoder=decoder,
        enc_dim=d_enc,
        ctc_vocab_size=vocab_size if use_ctc else None,
        ctc_dropout=ctc_dropout,
    )
