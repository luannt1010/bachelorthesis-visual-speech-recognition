"""Vòng huấn luyện & xuất artifact thí nghiệm cho cấu hình B0/P0/P1 (T2-4, P2).

Hỗ trợ:
- Hybrid CTC/Attention loss: ``L = ctc_weight * L_CTC + (1 - ctc_weight) * L_CE``
  (mặc định ``ctc_weight = 0.3``, hỗ trợ ``CTC-only`` với ``ctc_weight = 1.0``)
- Label Smoothing (mặc định ``0.1``), Warmup + ``CosineAnnealingLR``, Early Stopping
- Lưu best checkpoint (``best.pt``) theo ``val_cer`` (hoặc ``val_loss`` / ``train_loss`` khi không có val)
- Gọi ``configure_finetune_epoch(epoch)`` trên frontend nếu có (đóng băng warmup & unfreeze dần cho P1)
- ``tqdm`` tùy chọn (fallback mượt mà khi không có ``tqdm`` để không gãy CI)
- Xuất ``config.yaml``, ``predictions_val.jsonl``, ``predictions_test.jsonl`` và ``resource.json``
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.eval.metrics import compute_cer
from src.train.config_io import save_yaml
from src.utils.io import write_json, write_jsonl
from src.utils.profiler import profile_phase

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None


DecodeFn = Callable[[list[int]], str]


def _iter_progress(
    loader: Iterable[Any],
    *,
    desc: str,
    enabled: bool = False,
) -> Iterable[Any]:
    if enabled and _tqdm is not None:
        return _tqdm(loader, desc=desc, leave=False)
    return loader


@dataclass
class TrainConfig:
    epochs: int = 1
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_accum_steps: int = 1
    grad_clip_norm: float | None = 5.0
    use_amp: bool = True
    max_decode_len: int = 64
    device: str = "auto"
    ctc_weight: float = 0.0
    label_smoothing: float = 0.0
    warmup_epochs: int = 0
    min_lr: float = 1e-6
    scheduler_type: str = "none"
    early_stopping_patience: int = 0
    select_best_by: str = "val_loss"
    val_max_decode_len: int | None = None
    show_progress: bool = False

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "TrainConfig":
        grad_clip = data.get("grad_clip_norm", 5.0)
        raw_val_max_len = data.get("val_max_decode_len")
        return cls(
            epochs=int(data.get("epochs", 1)),
            lr=float(data.get("lr", 3e-4)),
            weight_decay=float(data.get("weight_decay", 1e-4)),
            grad_accum_steps=int(data.get("grad_accum_steps", 1)),
            grad_clip_norm=None if grad_clip is None else float(grad_clip),
            use_amp=bool(data.get("use_amp", True)),
            max_decode_len=int(data.get("max_decode_len", 64)),
            device=str(data.get("device", "auto")),
            ctc_weight=float(data.get("ctc_weight", 0.0)),
            label_smoothing=float(data.get("label_smoothing", 0.0)),
            warmup_epochs=int(data.get("warmup_epochs", 0)),
            min_lr=float(data.get("min_lr", 1e-6)),
            scheduler_type=str(data.get("scheduler_type", "none")),
            early_stopping_patience=int(data.get("early_stopping_patience", 0)),
            select_best_by=str(data.get("select_best_by", "val_loss")),
            val_max_decode_len=None if raw_val_max_len is None else int(raw_val_max_len),
            show_progress=bool(data.get("show_progress", False)),
        )


def resolve_device(device_spec: str = "auto") -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def strip_special_tokens(
    token_ids: Iterable[int],
    pad_id: int,
    bos_id: int,
    eos_id: int,
) -> list[int]:
    """Cắt chuỗi token tại EOS đầu tiên và loại bỏ BOS/PAD."""
    cleaned: list[int] = []
    for idx in token_ids:
        token = int(idx)
        if token == eos_id:
            break
        if token in (pad_id, bos_id):
            continue
        cleaned.append(token)
    return cleaned


def default_decode_ids(
    token_ids: list[int],
    pad_id: int,
    bos_id: int,
    eos_id: int,
) -> str:
    cleaned = strip_special_tokens(token_ids, pad_id=pad_id, bos_id=bos_id, eos_id=eos_id)
    return " ".join(str(tok) for tok in cleaned)


def _unpack_batch(batch: Mapping[str, Any] | tuple[Any, ...]) -> dict[str, Any]:
    if isinstance(batch, Mapping):
        return {
            "videos": batch["videos"],
            "video_lens": batch["video_lens"],
            "tgt_in": batch["tgt_in"],
            "tgt_out": batch["tgt_out"],
            "tgt_lens": batch["tgt_lens"],
            "ids": batch.get("ids"),
            "refs": batch.get("refs", batch.get("transcripts")),
        }
    if len(batch) < 5:
        raise ValueError(
            "Batch tuple must contain at least 5 tensors: "
            "(videos, video_lens, tgt_in, tgt_out, tgt_lens)"
        )
    return {
        "videos": batch[0],
        "video_lens": batch[1],
        "tgt_in": batch[2],
        "tgt_out": batch[3],
        "tgt_lens": batch[4],
        "ids": batch[5] if len(batch) > 5 else None,
        "refs": batch[6] if len(batch) > 6 else None,
    }


def _count_model_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    epochs: int,
    warmup_epochs: int,
    min_lr: float,
    scheduler_type: str,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    sched = scheduler_type.lower()
    if sched == "none" or epochs <= 1:
        return None
    if sched != "cosine":
        raise ValueError(f"Unsupported scheduler_type: {scheduler_type!r}")

    effective_warmup = min(max(warmup_epochs, 0), max(epochs - 1, 0))
    cosine_epochs = max(1, epochs - effective_warmup)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cosine_epochs, eta_min=min_lr
    )
    if effective_warmup == 0:
        return cosine

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=effective_warmup,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[effective_warmup]
    )


class VSRTrainer:
    """Engine huấn luyện, đánh giá và xuất artifact cho mô hình VSRSeq2Seq."""

    def __init__(
        self,
        model: nn.Module,
        pad_id: int,
        bos_id: int,
        eos_id: int,
        run_dir: str | Path,
        train_cfg: TrainConfig | Mapping[str, Any] | None = None,
        full_config: Mapping[str, Any] | None = None,
        decode_fn: DecodeFn | None = None,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        if isinstance(train_cfg, TrainConfig):
            self.cfg = train_cfg
        elif isinstance(train_cfg, Mapping):
            self.cfg = TrainConfig.from_mapping(train_cfg)
        else:
            self.cfg = TrainConfig()

        if self.cfg.grad_accum_steps < 1:
            raise ValueError("grad_accum_steps must be >= 1")
        if self.cfg.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if not 0.0 <= self.cfg.ctc_weight <= 1.0:
            raise ValueError("ctc_weight must be in [0.0, 1.0]")
        if not 0.0 <= self.cfg.label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0.0, 1.0)")
        if self.cfg.select_best_by.lower() not in ("val_cer", "val_loss"):
            raise ValueError(
                f"select_best_by must be 'val_cer' or 'val_loss', got {self.cfg.select_best_by!r}"
            )

        self.device = resolve_device(self.cfg.device)
        self.model = model.to(self.device)
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.run_dir = Path(run_dir)
        self.full_config = dict(full_config) if full_config is not None else {}
        self.decode_fn: DecodeFn = (
            decode_fn
            if decode_fn is not None
            else (
                lambda ids: default_decode_ids(
                    ids, pad_id=self.pad_id, bos_id=self.bos_id, eos_id=self.eos_id
                )
            )
        )

        self.criterion = nn.CrossEntropyLoss(
            ignore_index=self.pad_id,
            label_smoothing=self.cfg.label_smoothing,
        )
        self.ctc_criterion = nn.CTCLoss(blank=self.pad_id, zero_infinity=True)

        self.optimizer = (
            optimizer
            if optimizer is not None
            else torch.optim.AdamW(
                self.model.parameters(),
                lr=self.cfg.lr,
                weight_decay=self.cfg.weight_decay,
            )
        )
        self.scheduler = (
            None
            if optimizer is not None
            else _build_lr_scheduler(
                self.optimizer,
                epochs=self.cfg.epochs,
                warmup_epochs=self.cfg.warmup_epochs,
                min_lr=self.cfg.min_lr,
                scheduler_type=self.cfg.scheduler_type,
            )
        )

        # Chỉ bật AMP/GradScaler khi chạy trên CUDA (CPU giữ FP32 ổn định).
        self.amp_enabled = bool(self.cfg.use_amp and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

    def _supports_ctc(self) -> bool:
        return (
            self.cfg.ctc_weight > 0.0
            and getattr(self.model, "ctc_head", None) is not None
            and hasattr(self.model, "encode_with_ctc")
            and hasattr(self.model, "forward_with_ctc")
        )

    def _compute_ctc_loss(
        self,
        ctc_logits: torch.Tensor,
        enc_mask: torch.Tensor,
        tgt_out: torch.Tensor,
    ) -> torch.Tensor:
        valid_mask = (
            tgt_out.ne(self.pad_id)
            & tgt_out.ne(self.eos_id)
            & tgt_out.ne(self.bos_id)
        )
        target_lens = valid_mask.sum(dim=1).to(dtype=torch.long)
        input_lens = enc_mask.sum(dim=1).to(dtype=torch.long)

        non_empty = target_lens > 0
        if not bool(non_empty.any().item()):
            return ctc_logits.sum() * 0.0

        log_probs = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)
        if not bool(non_empty.all().item()):
            log_probs = log_probs[:, non_empty, :]
            input_lens = input_lens[non_empty]
            valid_mask = valid_mask[non_empty]
            tgt_out = tgt_out[non_empty]
            target_lens = target_lens[non_empty]

        targets = tgt_out[valid_mask]
        return self.ctc_criterion(log_probs, targets, input_lens, target_lens)

    def _compute_batch_loss(
        self,
        videos: torch.Tensor,
        video_lens: torch.Tensor,
        tgt_in: torch.Tensor,
        tgt_out: torch.Tensor,
    ) -> torch.Tensor:
        if self._supports_ctc():
            if self.cfg.ctc_weight == 1.0:
                _, enc_mask, ctc_logits = self.model.encode_with_ctc(videos, video_lens)
                return self._compute_ctc_loss(ctc_logits, enc_mask, tgt_out)

            attn_logits, ctc_logits, enc_mask = self.model.forward_with_ctc(
                videos, video_lens, tgt_in
            )
            ce_loss = self.criterion(attn_logits.transpose(1, 2), tgt_out)
            ctc_loss = self._compute_ctc_loss(ctc_logits, enc_mask, tgt_out)
            return self.cfg.ctc_weight * ctc_loss + (1.0 - self.cfg.ctc_weight) * ce_loss

        logits = self.model(videos, video_lens, tgt_in)
        return self.criterion(logits.transpose(1, 2), tgt_out)

    def _decode_batch_ids(
        self,
        videos: torch.Tensor,
        video_lens: torch.Tensor,
        decode_limit: int,
    ) -> torch.Tensor:
        if self.cfg.ctc_weight == 1.0 and hasattr(self.model, "ctc_greedy_decode"):
            return self.model.ctc_greedy_decode(
                videos,
                video_lens,
                blank_id=self.pad_id,
                pad_id=self.pad_id,
                eos_id=self.eos_id,
                bos_id=self.bos_id,
            )
        return self.model.greedy_decode(videos, video_lens, max_len=decode_limit)

    def _optimizer_step(self) -> None:
        if self.cfg.grad_clip_norm is not None and self.cfg.grad_clip_norm > 0:
            if self.amp_enabled:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.grad_clip_norm
            )

        if self.amp_enabled:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def train_one_epoch(self, train_loader: Iterable[Any], *, epoch: int = 1) -> float:
        frontend = getattr(self.model, "frontend", None)
        if hasattr(frontend, "configure_finetune_epoch"):
            frontend.configure_finetune_epoch(epoch)

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        total_tokens = 0
        pending_steps = 0
        accum = self.cfg.grad_accum_steps

        iterator = _iter_progress(
            train_loader, desc=f"Train E{epoch}", enabled=self.cfg.show_progress
        )
        for batch in iterator:
            data = _unpack_batch(batch)
            videos = data["videos"].to(self.device, non_blocking=True)
            video_lens = data["video_lens"].to(self.device, non_blocking=True)
            tgt_in = data["tgt_in"].to(self.device, non_blocking=True)
            tgt_out = data["tgt_out"].to(self.device, non_blocking=True)

            with torch.amp.autocast(
                device_type=self.device.type, enabled=self.amp_enabled
            ):
                loss = self._compute_batch_loss(videos, video_lens, tgt_in, tgt_out)
                scaled_loss = loss / accum

            if self.amp_enabled:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            valid_tokens = int(tgt_out.ne(self.pad_id).sum().item())
            if valid_tokens > 0:
                total_loss += float(loss.detach().item()) * valid_tokens
                total_tokens += valid_tokens

            pending_steps += 1
            if pending_steps == accum:
                self._optimizer_step()
                pending_steps = 0

        if pending_steps > 0:
            self._optimizer_step()

        return total_loss / max(total_tokens, 1)

    @torch.no_grad()
    def evaluate_loss(self, loader: Iterable[Any]) -> float:
        val_loss, _ = self.evaluate_validation(loader, compute_cer_metric=False)
        return val_loss

    @torch.no_grad()
    def evaluate_validation(
        self,
        loader: Iterable[Any],
        *,
        compute_cer_metric: bool = True,
    ) -> tuple[float, float | None]:
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        refs: list[str] = []
        hyps: list[str] = []

        val_decode_limit = (
            self.cfg.val_max_decode_len
            if self.cfg.val_max_decode_len is not None
            else self.cfg.max_decode_len
        )
        can_reuse_encoder = (
            hasattr(self.model, "encode") and hasattr(self.model, "decoder")
        )

        for batch in loader:
            data = _unpack_batch(batch)
            videos = data["videos"].to(self.device, non_blocking=True)
            video_lens = data["video_lens"].to(self.device, non_blocking=True)
            tgt_in = data["tgt_in"].to(self.device, non_blocking=True)
            tgt_out = data["tgt_out"].to(self.device, non_blocking=True)

            with torch.amp.autocast(
                device_type=self.device.type, enabled=self.amp_enabled
            ):
                if can_reuse_encoder:
                    enc_out, enc_mask = self.model.encode(videos, video_lens)
                    ctc_logits = None
                    if self._supports_ctc():
                        ctc_logits = self.model.ctc_head(
                            self.model.ctc_dropout(enc_out)
                        )
                        if self.cfg.ctc_weight == 1.0:
                            loss = self._compute_ctc_loss(ctc_logits, enc_mask, tgt_out)
                        else:
                            attn_logits = self.model.decoder(enc_out, enc_mask, tgt_in)
                            ce_loss = self.criterion(attn_logits.transpose(1, 2), tgt_out)
                            ctc_loss = self._compute_ctc_loss(ctc_logits, enc_mask, tgt_out)
                            loss = (
                                self.cfg.ctc_weight * ctc_loss
                                + (1.0 - self.cfg.ctc_weight) * ce_loss
                            )
                    else:
                        attn_logits = self.model.decoder(enc_out, enc_mask, tgt_in)
                        loss = self.criterion(attn_logits.transpose(1, 2), tgt_out)

                    if compute_cer_metric:
                        if (
                            self.cfg.ctc_weight == 1.0
                            and ctc_logits is not None
                            and hasattr(self.model, "ctc_greedy_decode_from_logits")
                        ):
                            pred_ids = self.model.ctc_greedy_decode_from_logits(
                                ctc_logits,
                                enc_mask,
                                blank_id=self.pad_id,
                                pad_id=self.pad_id,
                                eos_id=self.eos_id,
                                bos_id=self.bos_id,
                            )
                        else:
                            pred_ids = self.model.decoder.greedy_decode(
                                enc_out, enc_mask, max_len=val_decode_limit
                            )
                else:
                    loss = self._compute_batch_loss(videos, video_lens, tgt_in, tgt_out)
                    if compute_cer_metric:
                        pred_ids = self._decode_batch_ids(
                            videos, video_lens, decode_limit=val_decode_limit
                        )

            valid_tokens = int(tgt_out.ne(self.pad_id).sum().item())
            if valid_tokens > 0:
                total_loss += float(loss.item()) * valid_tokens
                total_tokens += valid_tokens

            if compute_cer_metric:
                batch_refs = data["refs"]
                pred_cpu = pred_ids.detach().cpu().tolist()
                tgt_cpu = tgt_out.detach().cpu().tolist()
                for i in range(videos.size(0)):
                    ref_text = (
                        str(batch_refs[i])
                        if batch_refs is not None
                        else self.decode_fn(
                            strip_special_tokens(
                                tgt_cpu[i],
                                pad_id=self.pad_id,
                                bos_id=self.bos_id,
                                eos_id=self.eos_id,
                            )
                        )
                    )
                    hyp_text = self.decode_fn(
                        strip_special_tokens(
                            pred_cpu[i],
                            pad_id=self.pad_id,
                            bos_id=self.bos_id,
                            eos_id=self.eos_id,
                        )
                    )
                    refs.append(ref_text)
                    hyps.append(hyp_text)

        avg_loss = total_loss / max(total_tokens, 1)
        if not compute_cer_metric or not refs:
            return avg_loss, None

        try:
            cer_score = float(compute_cer(refs, hyps)["cer"])
        except ValueError:
            cer_score = None
        return avg_loss, cer_score

    @torch.no_grad()
    def predict_and_export(
        self,
        loader: Iterable[Any],
        output_path: str | Path,
        max_len: int | None = None,
    ) -> list[dict[str, Any]]:
        self.model.eval()
        decode_limit = self.cfg.max_decode_len if max_len is None else max_len
        rows: list[dict[str, Any]] = []
        sample_counter = 0

        for batch in loader:
            data = _unpack_batch(batch)
            videos = data["videos"].to(self.device, non_blocking=True)
            video_lens = data["video_lens"].to(self.device, non_blocking=True)
            tgt_out = data["tgt_out"]
            batch_ids = data["ids"]
            batch_refs = data["refs"]
            batch_size = videos.size(0)

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            with torch.amp.autocast(
                device_type=self.device.type, enabled=self.amp_enabled
            ):
                pred_ids = self._decode_batch_ids(
                    videos, video_lens, decode_limit=decode_limit
                )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            per_sample_ms = elapsed_ms / max(batch_size, 1)

            pred_ids_cpu = pred_ids.detach().cpu().tolist()
            tgt_out_cpu = tgt_out.detach().cpu().tolist()

            for i in range(batch_size):
                clip_id = (
                    str(batch_ids[i])
                    if batch_ids is not None
                    else f"sample_{sample_counter:05d}"
                )
                ref_text = (
                    str(batch_refs[i])
                    if batch_refs is not None
                    else self.decode_fn(
                        strip_special_tokens(
                            tgt_out_cpu[i],
                            pad_id=self.pad_id,
                            bos_id=self.bos_id,
                            eos_id=self.eos_id,
                        )
                    )
                )
                hyp_text = self.decode_fn(
                    strip_special_tokens(
                        pred_ids_cpu[i],
                        pad_id=self.pad_id,
                        bos_id=self.bos_id,
                        eos_id=self.eos_id,
                    )
                )
                rows.append(
                    {
                        "id": clip_id,
                        "ref": ref_text,
                        "hyp": hyp_text,
                        "infer_ms": round(per_sample_ms, 3),
                    }
                )
                sample_counter += 1

        write_jsonl(output_path, rows)
        return rows

    def save_checkpoint(self, path: str | Path, epoch: int, best_metric: float) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "epoch": epoch,
            "best_metric": best_metric,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "pad_id": self.pad_id,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "config": self.full_config,
        }
        if self.scheduler is not None:
            payload["scheduler_state_dict"] = self.scheduler.state_dict()
        torch.save(payload, target)

    def fit(
        self,
        train_loader: Iterable[Any],
        val_loader: Iterable[Any] | None = None,
        test_loader: Iterable[Any] | None = None,
        preprocess_sec: float | None = None,
        train_eval_loader: Iterable[Any] | None = None,
    ) -> dict[str, Any]:
        """Huấn luyện đủ số epoch, lưu best.pt theo val_cer và xuất đủ artifact."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.full_config:
            save_yaml(self.run_dir / "config.yaml", self.full_config)

        history: list[dict[str, Any]] = []
        best_metric = float("inf")
        best_tiebreak = float("inf")
        best_epoch = 0
        no_improve_epochs = 0
        best_ckpt_path = self.run_dir / "best.pt"
        monitor_cer = self.cfg.select_best_by.lower() == "val_cer"

        with profile_phase(self.device) as train_stats:
            for epoch in range(1, self.cfg.epochs + 1):
                epoch_start = time.perf_counter()
                current_lr = float(self.optimizer.param_groups[0]["lr"])
                train_loss = self.train_one_epoch(train_loader, epoch=epoch)

                if val_loader is not None:
                    val_loss, val_cer = self.evaluate_validation(
                        val_loader, compute_cer_metric=monitor_cer
                    )
                    if monitor_cer:
                        metric = val_cer
                    else:
                        metric = val_loss
                else:
                    val_loss = None
                    val_cer = None
                    metric = train_loss

                if self.scheduler is not None:
                    self.scheduler.step()

                epoch_sec = time.perf_counter() - epoch_start
                history.append(
                    {
                        "epoch": epoch,
                        "lr": current_lr,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "val_cer": val_cer,
                        "epoch_sec": round(epoch_sec, 3),
                    }
                )

                # Không so val_loss với best_metric đang giữ CER khi epoch bị val_cer=None.
                tiebreak = val_loss if val_loss is not None else float("inf")
                if metric is None:
                    is_better = False
                else:
                    is_better = (metric < best_metric) or (
                        metric == best_metric and tiebreak < best_tiebreak
                    )
                if is_better:
                    best_metric = metric
                    best_tiebreak = tiebreak
                    best_epoch = epoch
                    no_improve_epochs = 0
                    self.save_checkpoint(best_ckpt_path, epoch=epoch, best_metric=metric)
                elif epoch > self.cfg.warmup_epochs:
                    no_improve_epochs += 1

                val_str = f"{val_loss:.4f}" if val_loss is not None else "n/a"
                cer_str = f"{val_cer:.4f}" if val_cer is not None else "n/a"
                print(
                    f"[Epoch {epoch:03d}/{self.cfg.epochs:03d}] "
                    f"lr={current_lr:.2e} | train_loss={train_loss:.4f} "
                    f"| val_loss={val_str} | val_cer={cer_str} "
                    f"| best={best_metric:.4f} | {epoch_sec:.1f}s",
                    flush=True,
                )

                if (
                    self.cfg.early_stopping_patience > 0
                    and no_improve_epochs >= self.cfg.early_stopping_patience
                ):
                    print(
                        f"[EarlyStopping] No improvement for {no_improve_epochs} epochs; "
                        f"stopping at epoch {epoch}.",
                        flush=True,
                    )
                    break

        write_json(self.run_dir / "history.json", history)

        # Nạp lại best checkpoint trước khi xuất dự đoán val/test.
        if best_ckpt_path.exists():
            ckpt = torch.load(best_ckpt_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(ckpt["model_state_dict"])

        infer_sec = 0.0
        infer_peaks: list[float] = []

        if train_eval_loader is not None:
            with profile_phase(self.device) as train_infer_stats:
                self.predict_and_export(
                    train_eval_loader, self.run_dir / "predictions_train.jsonl"
                )
            infer_sec += float(train_infer_stats["elapsed_sec"])
            if train_infer_stats["peak_vram_mb"] is not None:
                infer_peaks.append(float(train_infer_stats["peak_vram_mb"]))

        if val_loader is not None:
            with profile_phase(self.device) as val_infer_stats:
                self.predict_and_export(val_loader, self.run_dir / "predictions_val.jsonl")
            infer_sec += float(val_infer_stats["elapsed_sec"])
            if val_infer_stats["peak_vram_mb"] is not None:
                infer_peaks.append(float(val_infer_stats["peak_vram_mb"]))

        if test_loader is not None:
            with profile_phase(self.device) as test_infer_stats:
                self.predict_and_export(
                    test_loader, self.run_dir / "predictions_test.jsonl"
                )
            infer_sec += float(test_infer_stats["elapsed_sec"])
            if test_infer_stats["peak_vram_mb"] is not None:
                infer_peaks.append(float(test_infer_stats["peak_vram_mb"]))

        vram_candidates: list[float] = list(infer_peaks)
        if train_stats["peak_vram_mb"] is not None:
            vram_candidates.append(float(train_stats["peak_vram_mb"]))
        peak_vram_mb = max(vram_candidates) if vram_candidates else None

        resource = {
            "peak_vram_mb": peak_vram_mb,
            "train_sec": float(train_stats["elapsed_sec"]),
            "preprocess_sec": preprocess_sec,
            "infer_sec": infer_sec,
            "params": _count_model_params(self.model),
        }
        write_json(self.run_dir / "resource.json", resource)

        return {
            "history": history,
            "best_epoch": best_epoch,
            "best_metric": best_metric,
            "best_checkpoint": str(best_ckpt_path),
            "resource": resource,
        }


class DummyVSRDataset(Dataset):
    """Dataset giả lập đúng chuẩn tensor mục 1.3 để smoke-test & test giảm loss."""

    def __init__(
        self,
        num_samples: int = 4,
        min_frames: int = 6,
        max_frames: int = 10,
        roi_size: int = 88,
        vocab_size: int = 32,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
        max_target_len: int = 6,
        seed: int = 42,
    ) -> None:
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.samples: list[dict[str, Any]] = []

        gen = torch.Generator().manual_seed(seed)
        first_valid_token = max(pad_id, bos_id, eos_id) + 1
        if first_valid_token >= vocab_size:
            raise ValueError("vocab_size must be larger than special token IDs")

        for idx in range(num_samples):
            t_len = int(
                torch.randint(min_frames, max_frames + 1, (1,), generator=gen).item()
            )
            video = torch.randn(1, t_len, roi_size, roi_size, generator=gen)
            seq_len = int(
                torch.randint(2, max_target_len + 1, (1,), generator=gen).item()
            )
            tokens = torch.randint(
                first_valid_token, vocab_size, (seq_len,), generator=gen
            ).tolist()
            self.samples.append(
                {
                    "id": f"dummy_{idx:03d}",
                    "video": video,
                    "tokens": tokens,
                    "ref": " ".join(str(t) for t in tokens),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.samples[index]


def _dummy_collate(
    batch: list[dict[str, Any]],
    pad_id: int,
    bos_id: int,
    eos_id: int,
) -> dict[str, Any]:
    batch_size = len(batch)
    max_t = max(item["video"].size(1) for item in batch)
    c, _, h, w = batch[0]["video"].shape

    videos = torch.zeros(batch_size, c, max_t, h, w, dtype=torch.float32)
    video_lens = torch.zeros(batch_size, dtype=torch.long)

    max_l = max(len(item["tokens"]) + 1 for item in batch)
    tgt_in = torch.full((batch_size, max_l), pad_id, dtype=torch.long)
    tgt_out = torch.full((batch_size, max_l), pad_id, dtype=torch.long)
    tgt_lens = torch.zeros(batch_size, dtype=torch.long)

    ids: list[str] = []
    refs: list[str] = []

    for i, item in enumerate(batch):
        vid = item["video"]
        t_len = vid.size(1)
        videos[i, :, :t_len] = vid
        video_lens[i] = t_len

        toks = item["tokens"]
        seq_in = [bos_id] + toks
        seq_out = toks + [eos_id]
        seq_len = len(seq_in)
        tgt_in[i, :seq_len] = torch.tensor(seq_in, dtype=torch.long)
        tgt_out[i, :seq_len] = torch.tensor(seq_out, dtype=torch.long)
        tgt_lens[i] = seq_len

        ids.append(item["id"])
        refs.append(item["ref"])

    return {
        "videos": videos,
        "video_lens": video_lens,
        "tgt_in": tgt_in,
        "tgt_out": tgt_out,
        "tgt_lens": tgt_lens,
        "ids": ids,
        "refs": refs,
    }


def build_dummy_dataloader(
    num_samples: int = 4,
    batch_size: int = 1,
    min_frames: int = 6,
    max_frames: int = 10,
    roi_size: int = 88,
    vocab_size: int = 32,
    pad_id: int = 0,
    bos_id: int = 1,
    eos_id: int = 2,
    max_target_len: int = 6,
    seed: int = 42,
    shuffle: bool = False,
) -> DataLoader:
    dataset = DummyVSRDataset(
        num_samples=num_samples,
        min_frames=min_frames,
        max_frames=max_frames,
        roi_size=roi_size,
        vocab_size=vocab_size,
        pad_id=pad_id,
        bos_id=bos_id,
        eos_id=eos_id,
        max_target_len=max_target_len,
        seed=seed,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda items: _dummy_collate(
            items, pad_id=pad_id, bos_id=bos_id, eos_id=eos_id
        ),
    )
