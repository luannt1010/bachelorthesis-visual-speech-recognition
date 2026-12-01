"""Model wrapper VSRSeq2Seq ghép Frontend, Encoder và Decoder từ config (T2-3).

Cho phép thay đổi linh hoạt giữa B0-G, B0-L, P0 (ConformerEncoder) và P1
(VideoViTFrontend) bằng cấu hình YAML mà không cần sửa vòng huấn luyện.
"""

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from src.models.decoder.rnn_decoder import RNNDecoder
from src.models.encoder.bigru_encoder import BiGRUEncoder
from src.models.frontend.cnn_3d_2d import Conv3D2DFrontend


def _load_conformer_encoder_class():
    """Hỗ trợ cả vị trí hiện tại (decoder/) lẫn vị trí chuẩn trong TASK_P1 (encoder/)."""
    try:
        from src.models.encoder.conformer_encoder import ConformerEncoder

        return ConformerEncoder
    except ImportError:
        from src.models.decoder.conformer_encoder import ConformerEncoder

        return ConformerEncoder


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
    ) -> None:
        super().__init__()
        self.frontend = frontend
        self.encoder = encoder
        self.decoder = decoder

    def encode(
        self, videos: torch.Tensor, video_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feats, out_lens = self.frontend(videos, video_lens)
        enc_out, enc_mask = self.encoder(feats, out_lens)
        return enc_out, enc_mask

    def forward(
        self,
        videos: torch.Tensor,
        video_lens: torch.Tensor,
        tgt_in: torch.Tensor,
    ) -> torch.Tensor:
        enc_out, enc_mask = self.encode(videos, video_lens)
        return self.decoder(enc_out, enc_mask, tgt_in)

    @torch.no_grad()
    def greedy_decode(
        self,
        videos: torch.Tensor,
        video_lens: torch.Tensor,
        max_len: int,
    ) -> torch.Tensor:
        enc_out, enc_mask = self.encode(videos, video_lens)
        return self.decoder.greedy_decode(enc_out, enc_mask, max_len=max_len)

    def count_parameters(self, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


def build_frontend(cfg: Mapping[str, Any]) -> nn.Module:
    frontend_type = str(cfg.get("type", "conv3d_2d")).lower()
    if frontend_type == "conv3d_2d":
        return Conv3D2DFrontend(
            in_channels=int(cfg.get("in_channels", 1)),
            stem_channels=int(cfg.get("stem_channels", 64)),
            stage_channels=tuple(int(c) for c in cfg.get("stage_channels", (64, 128, 256))),
            out_dim=int(cfg.get("out_dim", 256)),
            temporal_kernel=int(cfg.get("temporal_kernel", 5)),
            temporal_stride=int(cfg.get("temporal_stride", 1)),
            dropout=float(cfg.get("dropout", 0.0)),
        )
    if frontend_type == "video_vit":
        from src.models.frontend.video_vit import VideoViTFrontend

        kwargs = {k: v for k, v in cfg.items() if k != "type"}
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
        conformer_cls = _load_conformer_encoder_class()
        d_model = int(cfg.get("d_model", 256))
        encoder = conformer_cls(
            d_vis=input_dim,
            d_model=d_model,
            num_layers=int(cfg.get("num_layers", 4)),
            num_heads=int(cfg.get("num_heads", 4)),
            dropout_rate=float(cfg.get("dropout_rate", cfg.get("dropout", 0.1))),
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
) -> nn.Module:
    decoder_type = str(cfg.get("type", "rnn")).lower()
    if decoder_type in ("rnn", "gru", "lstm"):
        default_cell = "gru" if decoder_type == "rnn" else decoder_type
        cell_type = str(cfg.get("cell_type", default_cell)).lower()
        if cell_type not in ("gru", "lstm"):
            raise ValueError(f"Unsupported RNN cell_type: {cell_type!r}")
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
    )
    return VSRSeq2Seq(frontend=frontend, encoder=encoder, decoder=decoder)
