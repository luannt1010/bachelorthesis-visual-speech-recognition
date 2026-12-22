"""Visual frontend dùng Video ViT (tubelet embedding + spatial Transformer) cho nhánh P1 (T2-6, P2).

Thay thế drop-in cho ``Conv3D2DFrontend`` trong ``VSRSeq2Seq``:
- Nhận ``videos (B, 1, T, H, W)`` và ``video_lens (B,)``
- Trả về ``feats (B, T', out_dim)`` và ``out_lens (B,)``

Cải tiến P2 (nhánh P1):
- Hỗ trợ nạp trọng số Pretrained ViT / Video ViT từ checkpoint local (``pretrained_path``)
  hoặc từ ``timm`` / ``transformers`` (``pretrained_name``), tự động chuyển đổi kênh
  RGB -> grayscale và nội suy ``pos_embed`` theo ``img_size / patch_size``.
- Hỗ trợ đóng băng backbone trong giai đoạn warmup (``freeze_warmup_epochs``) rồi
  unfreeze dần từng tầng Transformer từ trên xuống (``configure_finetune_epoch``).
"""

from collections.abc import Mapping
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


def _adapt_patch_weight(
    weight: torch.Tensor,
    target_shape: tuple[int, ...],
) -> torch.Tensor | None:
    """Chuyển trọng số patch_embed 2D/3D (ví dụ RGB 3 kênh) về đúng shape của ``tubelet_embed``."""
    if weight.shape == target_shape:
        return weight
    if weight.ndim == 4 and len(target_shape) == 5:
        # (D, C, H, W) -> (D, C, T, H, W) bằng cách lặp đều theo trục thời gian
        t_size = target_shape[2]
        weight = weight.unsqueeze(2).repeat(1, 1, t_size, 1, 1) / float(t_size)
    if weight.ndim != len(target_shape):
        return None
    if weight.shape[0] != target_shape[0]:
        return None
    if weight.shape[1] != target_shape[1]:
        if target_shape[1] == 1:
            weight = weight.sum(dim=1, keepdim=True)
        else:
            return None
    if weight.shape[2:] != target_shape[2:]:
        src_vol = float(math.prod(weight.shape[2:]))
        dst_vol = float(math.prod(target_shape[2:]))
        weight = F.interpolate(
            weight, size=target_shape[2:], mode="trilinear", align_corners=False
        )
        weight = weight * (src_vol / dst_vol)
    return weight


def _build_sincos_pos_embed(
    num_tokens: int,
    embed_dim: int,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Tạo bảng positional encoding sinusoidal 1D cố định (dùng cho checkpoint VideoMAE)."""
    pos = torch.arange(num_tokens, dtype=torch.float32).unsqueeze(1)
    half_dim = embed_dim // 2
    denom = torch.pow(
        10000.0, torch.arange(half_dim, dtype=torch.float32) / max(half_dim, 1)
    )
    angles = pos / denom.unsqueeze(0)
    pe = torch.zeros((num_tokens, embed_dim), dtype=torch.float32)
    pe[:, 0 : 2 * half_dim : 2] = torch.sin(angles)
    pe[:, 1 : 2 * half_dim : 2] = torch.cos(angles)
    return pe.unsqueeze(0).to(dtype=dtype)


def _adapt_pos_embed(
    pos_weight: torch.Tensor,
    target_tokens: int,
    embed_dim: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Tách ``cls_pos_embed`` (nếu có) và nội suy ``pos_embed`` về đúng số patch."""
    if pos_weight.ndim != 3 or pos_weight.shape[-1] != embed_dim:
        return None, None
    n_tok = pos_weight.shape[1]
    cls_pos: torch.Tensor | None = None
    patch_pos = pos_weight
    side_exact = math.isqrt(n_tok)
    side_minus_cls = math.isqrt(max(n_tok - 1, 0))
    if side_exact * side_exact != n_tok and side_minus_cls * side_minus_cls == n_tok - 1:
        cls_pos = pos_weight[:, :1, :]
        patch_pos = pos_weight[:, 1:, :]

    if patch_pos.shape[1] == target_tokens:
        return patch_pos, cls_pos

    src_side = math.isqrt(patch_pos.shape[1])
    dst_side = math.isqrt(target_tokens)
    if src_side * src_side != patch_pos.shape[1] or dst_side * dst_side != target_tokens:
        return None, cls_pos

    grid = patch_pos.transpose(1, 2).reshape(1, embed_dim, src_side, src_side)
    resized = F.interpolate(grid, size=(dst_side, dst_side), mode="bilinear", align_corners=False)
    return resized.flatten(2).transpose(1, 2), cls_pos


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
        pretrained_name: str | None = None,
        pretrained_path: str | None = None,
        freeze_warmup_epochs: int = 0,
        unfreeze_layers_per_epoch: int = 1,
        unfreeze_step_epochs: int = 1,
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
        if freeze_warmup_epochs < 0:
            raise ValueError("freeze_warmup_epochs must be >= 0")
        if freeze_warmup_epochs > 0 and pretrained_name is None and pretrained_path is None:
            raise ValueError(
                "freeze_warmup_epochs > 0 requires pretrained_name or pretrained_path "
                "to avoid freezing a randomly initialized ViT"
            )

        self.in_channels = in_channels
        self.img_size = img_size
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        self.temporal_stride = temporal_stride
        self.temporal_padding = tubelet_size // 2
        self.embed_dim = embed_dim
        self.out_dim = out_dim
        self.pool = pool
        self.pretrained_name = pretrained_name
        self.pretrained_path = pretrained_path
        self.freeze_warmup_epochs = int(freeze_warmup_epochs)
        self.unfreeze_layers_per_epoch = max(1, int(unfreeze_layers_per_epoch))
        self.unfreeze_step_epochs = max(1, int(unfreeze_step_epochs))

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

        if self.pretrained_path is not None or self.pretrained_name is not None:
            self.load_pretrained_weights(
                pretrained_name=self.pretrained_name,
                pretrained_path=self.pretrained_path,
            )

        if self.freeze_warmup_epochs > 0:
            self.freeze_backbone()

    def _backbone_modules(self) -> list[nn.Module]:
        return [self.tubelet_embed, self.encoder, self.norm]

    def _backbone_params(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = [self.pos_embed]
        if self.cls_token is not None:
            params.append(self.cls_token)
        if self.cls_pos_embed is not None:
            params.append(self.cls_pos_embed)
        return params

    def freeze_backbone(self) -> None:
        """Đóng băng toàn bộ backbone ViT, chỉ giữ ``proj`` trainable cho warmup."""
        for module in self._backbone_modules():
            for param in module.parameters():
                param.requires_grad = False
        for param in self._backbone_params():
            param.requires_grad = False
        for param in self.proj.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self, num_top_layers: int | None = None) -> None:
        """Mở khóa dần các tầng Transformer từ trên xuống (và ``tubelet_embed`` khi mở hết)."""
        for param in self.proj.parameters():
            param.requires_grad = True
        for param in self.norm.parameters():
            param.requires_grad = True

        total_layers = len(self.encoder.layers)
        if num_top_layers is None or num_top_layers >= total_layers:
            for module in self._backbone_modules():
                for param in module.parameters():
                    param.requires_grad = True
            for param in self._backbone_params():
                param.requires_grad = True
            return

        if num_top_layers <= 0:
            return

        for layer in self.encoder.layers[-num_top_layers:]:
            for param in layer.parameters():
                param.requires_grad = True

    def configure_finetune_epoch(self, epoch: int) -> None:
        """Cập nhật trạng thái đóng băng/mở khóa theo ``epoch`` (1-indexed)."""
        if self.freeze_warmup_epochs <= 0:
            return
        if epoch <= self.freeze_warmup_epochs:
            self.freeze_backbone()
            return
        steps = (epoch - self.freeze_warmup_epochs - 1) // self.unfreeze_step_epochs + 1
        self.unfreeze_backbone(num_top_layers=steps * self.unfreeze_layers_per_epoch)

    def load_pretrained_weights(
        self,
        *,
        pretrained_name: str | None = None,
        pretrained_path: str | None = None,
    ) -> dict[str, int]:
        """Nạp trọng số pretrained từ file local hoặc ``timm`` / ``transformers``."""
        raw_state: Mapping[str, Any]
        if pretrained_path is not None:
            ckpt_path = Path(pretrained_path)
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Pretrained ViT checkpoint not found: {ckpt_path}")
            loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            if isinstance(loaded, Mapping):
                for key in ("model_state_dict", "state_dict", "model"):
                    if key in loaded and isinstance(loaded[key], Mapping):
                        raw_state = loaded[key]
                        break
                else:
                    raw_state = loaded
            else:
                raise ValueError(f"Unsupported checkpoint format in {ckpt_path}")
        elif pretrained_name is not None:
            if "/" in pretrained_name:
                try:
                    from transformers import AutoModel
                except ImportError as exc:
                    raise ImportError(
                        "Loading HuggingFace pretrained Video ViT requires `transformers` installed."
                    ) from exc
                hf_model = AutoModel.from_pretrained(pretrained_name)
                raw_state = hf_model.state_dict()
            else:
                try:
                    import timm
                except ImportError as exc:
                    raise ImportError(
                        "Loading timm pretrained ViT requires `timm` installed."
                    ) from exc
                timm_model = timm.create_model(pretrained_name, pretrained=True)
                raw_state = timm_model.state_dict()
        else:
            return {"loaded_keys": 0, "skipped_keys": 0}

        own_state = self.state_dict()
        adapted: dict[str, torch.Tensor] = {}
        hf_qkv_buf: dict[int, dict[str, torch.Tensor]] = {}

        def _put_if_match(dst_key: str, tensor: torch.Tensor) -> None:
            if dst_key in own_state and own_state[dst_key].shape == tensor.shape:
                adapted[dst_key] = tensor

        for k, v in raw_state.items():
            if not isinstance(v, torch.Tensor):
                continue
            clean_k = k.removeprefix("frontend.")
            if clean_k in own_state and own_state[clean_k].shape == v.shape:
                adapted[clean_k] = v
                continue
            if clean_k in (
                "tubelet_embed.weight",
                "patch_embed.proj.weight",
                "embeddings.patch_embeddings.projection.weight",
            ):
                w = _adapt_patch_weight(v, tuple(self.tubelet_embed.weight.shape))
                if w is not None:
                    adapted["tubelet_embed.weight"] = w
            elif clean_k in (
                "tubelet_embed.bias",
                "patch_embed.proj.bias",
                "embeddings.patch_embeddings.projection.bias",
            ):
                _put_if_match("tubelet_embed.bias", v)
            elif clean_k in ("pos_embed", "embeddings.position_embeddings"):
                patch_pos, cls_pos = _adapt_pos_embed(
                    v, self.pos_embed.shape[1], self.embed_dim
                )
                if patch_pos is not None:
                    adapted["pos_embed"] = patch_pos
                if cls_pos is not None and self.cls_pos_embed is not None:
                    adapted["cls_pos_embed"] = cls_pos
            elif clean_k == "embeddings.cls_token":
                _put_if_match("cls_token", v)
            elif clean_k == "layernorm.weight":
                _put_if_match("norm.weight", v)
            elif clean_k == "layernorm.bias":
                _put_if_match("norm.bias", v)
            elif clean_k.startswith("blocks."):
                # timm ViT: blocks.{i}.* -> encoder.layers.{i}.*
                parts = clean_k.split(".", 2)
                if len(parts) == 3 and parts[1].isdigit():
                    prefix = f"encoder.layers.{parts[1]}"
                    suffix = parts[2]
                    timm_map = {
                        "norm1.weight": f"{prefix}.norm1.weight",
                        "norm1.bias": f"{prefix}.norm1.bias",
                        "norm2.weight": f"{prefix}.norm2.weight",
                        "norm2.bias": f"{prefix}.norm2.bias",
                        "attn.qkv.weight": f"{prefix}.self_attn.in_proj_weight",
                        "attn.qkv.bias": f"{prefix}.self_attn.in_proj_bias",
                        "attn.proj.weight": f"{prefix}.self_attn.out_proj.weight",
                        "attn.proj.bias": f"{prefix}.self_attn.out_proj.bias",
                        "mlp.fc1.weight": f"{prefix}.linear1.weight",
                        "mlp.fc1.bias": f"{prefix}.linear1.bias",
                        "mlp.fc2.weight": f"{prefix}.linear2.weight",
                        "mlp.fc2.bias": f"{prefix}.linear2.bias",
                    }
                    if suffix in timm_map:
                        _put_if_match(timm_map[suffix], v)
            elif clean_k.startswith("encoder.layer."):
                # HuggingFace ViT / VideoMAE: encoder.layer.{i}.* -> encoder.layers.{i}.*
                parts = clean_k.split(".", 3)
                if len(parts) == 4 and parts[2].isdigit():
                    layer_idx = int(parts[2])
                    prefix = f"encoder.layers.{layer_idx}"
                    suffix = parts[3]
                    hf_map = {
                        "layernorm_before.weight": f"{prefix}.norm1.weight",
                        "layernorm_before.bias": f"{prefix}.norm1.bias",
                        "layernorm_after.weight": f"{prefix}.norm2.weight",
                        "layernorm_after.bias": f"{prefix}.norm2.bias",
                        "attention.output.dense.weight": f"{prefix}.self_attn.out_proj.weight",
                        "attention.output.dense.bias": f"{prefix}.self_attn.out_proj.bias",
                        "intermediate.dense.weight": f"{prefix}.linear1.weight",
                        "intermediate.dense.bias": f"{prefix}.linear1.bias",
                        "output.dense.weight": f"{prefix}.linear2.weight",
                        "output.dense.bias": f"{prefix}.linear2.bias",
                    }
                    if suffix in hf_map:
                        _put_if_match(hf_map[suffix], v)
                    elif suffix.startswith("attention.attention."):
                        hf_qkv_buf.setdefault(layer_idx, {})[suffix] = v

        for layer_idx, qkv in hf_qkv_buf.items():
            prefix = f"encoder.layers.{layer_idx}.self_attn"
            q_w = qkv.get("attention.attention.query.weight")
            k_w = qkv.get("attention.attention.key.weight")
            v_w = qkv.get("attention.attention.value.weight")
            if q_w is not None and k_w is not None and v_w is not None:
                _put_if_match(f"{prefix}.in_proj_weight", torch.cat([q_w, k_w, v_w], dim=0))
            q_b = qkv.get("attention.attention.query.bias")
            k_b = qkv.get("attention.attention.key.bias")
            v_b = qkv.get("attention.attention.value.bias")
            if q_b is not None and k_b is not None and v_b is not None:
                _put_if_match(f"{prefix}.in_proj_bias", torch.cat([q_b, k_b, v_b], dim=0))
            else:
                # HuggingFace VideoMAE dùng q_bias / v_bias và không có bias cho key
                vm_q_b = qkv.get("attention.attention.q_bias")
                vm_v_b = qkv.get("attention.attention.v_bias")
                if vm_q_b is not None and vm_v_b is not None:
                    _put_if_match(
                        f"{prefix}.in_proj_bias",
                        torch.cat([vm_q_b, torch.zeros_like(vm_q_b), vm_v_b], dim=0),
                    )

        encoder_keys_loaded = sum(1 for k in adapted if k.startswith("encoder.layers."))
        if encoder_keys_loaded == 0:
            raise ValueError(
                "No pretrained Transformer encoder layers matched VideoViTFrontend "
                f"(embed_dim={self.embed_dim}, num_layers={len(self.encoder.layers)}). "
                "Check that the checkpoint architecture matches the config."
            )

        pos_embed_source = "checkpoint" if "pos_embed" in adapted else "sincos"
        if pos_embed_source == "sincos":
            adapted["pos_embed"] = _build_sincos_pos_embed(
                self.pos_embed.shape[1],
                self.embed_dim,
                dtype=self.pos_embed.dtype,
            )

        missing, unexpected = self.load_state_dict(adapted, strict=False)
        return {
            "loaded_keys": len(adapted),
            "encoder_keys_loaded": encoder_keys_loaded,
            "pos_embed_source": pos_embed_source,
            "missing_keys": len(missing),
            "unexpected_keys": len(unexpected),
        }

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
