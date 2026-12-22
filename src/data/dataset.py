"""PyTorch Dataset và collate_fn cho chuỗi ROI môi trong VSR-VN (T1-5)."""

from __future__ import annotations

import csv
import math
import random
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from src.data.tokenizer import BaseTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_COLUMNS = (
    "id",
    "video_path",
    "roi_path",
    "num_frames",
    "duration_sec",
    "speaker_id",
    "transcript",
    "split",
)
VALID_SPLITS = ("train", "val", "test")
DEFAULT_CROP_SIZE = 88
DEFAULT_PIXEL_MEAN = 0.421
DEFAULT_PIXEL_STD = 0.165


class TimeMasking:
    """Che phủ ngẫu nhiên một số đoạn khung hình liên tiếp theo trục thời gian cho VSR."""

    def __init__(
        self,
        num_masks: int = 2,
        max_mask_ratio: float = 0.15,
        max_total_ratio: float = 0.30,
        fill_mode: str = "mean",
        p: float = 0.5,
        time_dim: int | None = None,
    ) -> None:
        if num_masks < 0:
            raise ValueError(f"num_masks must be >= 0, got {num_masks}")
        if not 0.0 <= max_mask_ratio <= 1.0:
            raise ValueError(f"max_mask_ratio must be in [0, 1], got {max_mask_ratio}")
        if not 0.0 <= max_total_ratio <= 1.0:
            raise ValueError(f"max_total_ratio must be in [0, 1], got {max_total_ratio}")
        if fill_mode not in ("mean", "zero"):
            raise ValueError(f"fill_mode must be 'mean' or 'zero', got {fill_mode!r}")
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        if time_dim is not None and time_dim not in (0, 1):
            raise ValueError(f"time_dim must be None, 0, or 1, got {time_dim}")

        self.num_masks = int(num_masks)
        self.max_mask_ratio = float(max_mask_ratio)
        self.max_total_ratio = float(max_total_ratio)
        self.fill_mode = fill_mode
        self.p = float(p)
        self.time_dim = time_dim

    def __call__(
        self,
        video: torch.Tensor,
        *,
        augment: bool | None = None,
        is_train: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if not isinstance(video, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor video, got {type(video).__name__}")
        if video.ndim not in (3, 4):
            raise ValueError(
                f"Expected 3D (T, H, W) or 4D (C, T, H, W) tensor, got shape {tuple(video.shape)}"
            )

        active = is_train if augment is None else bool(augment)
        if not active or self.p <= 0.0 or self.num_masks == 0:
            return video

        if self.p < 1.0:
            prob = float(torch.rand(1, generator=generator).item())
            if prob >= self.p:
                return video

        axis = (0 if video.ndim == 3 else 1) if self.time_dim is None else self.time_dim
        if video.ndim == 3 and axis != 0:
            raise ValueError(f"time_dim={axis} is invalid for 3D tensor")

        t_len = int(video.size(axis))
        if t_len <= 1:
            return video

        max_total_frames = min(t_len - 1, math.floor(t_len * self.max_total_ratio))
        max_single_frames = math.floor(t_len * self.max_mask_ratio)
        if max_total_frames <= 0 or max_single_frames <= 0:
            return video

        masked = torch.zeros(t_len, dtype=torch.bool)
        for _ in range(self.num_masks):
            remaining = max_total_frames - int(masked.sum().item())
            upper = min(max_single_frames, remaining)
            if upper <= 0:
                break
            width = int(torch.randint(1, upper + 1, (1,), generator=generator).item())
            start = int(torch.randint(0, t_len - width + 1, (1,), generator=generator).item())
            span = torch.zeros(t_len, dtype=torch.bool)
            span[start : start + width] = True
            combined = masked | span
            if int(combined.sum().item()) <= max_total_frames:
                masked = combined
            else:
                # Chỉ bổ sung đủ phần ngân sách còn lại để không vượt max_total_frames.
                need = max_total_frames - int(masked.sum().item())
                for pos in range(start, start + width):
                    if not masked[pos]:
                        masked[pos] = True
                        need -= 1
                        if need <= 0:
                            break

        if not bool(masked.any().item()):
            return video

        out = video.clone()
        mask_idx = masked.to(device=video.device)
        if self.fill_mode == "zero":
            if axis == 0:
                out[mask_idx] = 0
            else:
                out[:, mask_idx] = 0
        else:
            if video.ndim == 3:
                fill_val = video.to(dtype=torch.float32).mean().to(dtype=video.dtype)
                out[mask_idx] = fill_val
            elif axis == 1:
                fill_val = (
                    video.to(dtype=torch.float32)
                    .mean(dim=(1, 2, 3), keepdim=True)
                    .to(dtype=video.dtype)
                )
                out[:, mask_idx] = fill_val
            else:
                fill_val = (
                    video.to(dtype=torch.float32)
                    .mean(dim=(0, 2, 3), keepdim=True)
                    .to(dtype=video.dtype)
                )
                out[mask_idx] = fill_val
        return out


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Gom batch theo nhóm độ dài ``num_frames`` để giảm padding trong khi vẫn xáo trộn.

    Hợp đồng sử dụng: tương tự ``torch.utils.data.DistributedSampler``, vòng lặp huấn
    luyện cần gọi ``batch_sampler.set_epoch(epoch)`` ở đầu mỗi epoch để xáo trộn lại
    thứ tự mẫu và batch theo hạt giống xác định ``seed + epoch`` (nếu không gọi, các
    epoch sẽ lặp lại thứ tự của ``epoch = 0``).
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        bucket_multiplier: int = 8,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if bucket_multiplier < 1:
            raise ValueError(f"bucket_multiplier must be >= 1, got {bucket_multiplier}")

        self.lengths = [int(x) for x in lengths]
        if any(x < 0 for x in self.lengths):
            raise ValueError("lengths must be non-negative integers")

        self.batch_size = int(batch_size)
        self.bucket_multiplier = int(bucket_multiplier)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        n = len(self.lengths)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        n = len(self.lengths)
        if n == 0:
            return iter(())

        rng = random.Random(self.seed + self.epoch)
        indices = list(range(n))
        if self.shuffle:
            rng.shuffle(indices)

        pool_size = self.batch_size * self.bucket_multiplier
        batches: list[list[int]] = []
        for pool_start in range(0, n, pool_size):
            pool = indices[pool_start : pool_start + pool_size]
            pool.sort(key=lambda idx: self.lengths[idx])
            for b_start in range(0, len(pool), self.batch_size):
                batch = pool[b_start : b_start + self.batch_size]
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                batches.append(batch)

        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)


class VSRDataset(Dataset):
    """Dataset đọc manifest 8 cột, nạp ROI ``.npy`` uint8 và chuẩn bị mẫu VSR."""

    def __init__(
        self,
        manifest_path: str | Path,
        tokenizer: BaseTokenizer,
        split: str = "train",
        *,
        crop_size: int = DEFAULT_CROP_SIZE,
        mean: float = DEFAULT_PIXEL_MEAN,
        std: float = DEFAULT_PIXEL_STD,
        hflip_prob: float = 0.5,
        time_mask_prob: float = 0.0,
        time_mask_num_masks: int = 2,
        time_mask_max_ratio: float = 0.15,
        time_mask_max_total_ratio: float = 0.30,
        time_mask_fill_mode: str = "mean",
        time_mask: TimeMasking | None = None,
        root_dir: str | Path | None = None,
        verify_num_frames: bool = True,
        validate_paths: bool = True,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
        if crop_size <= 0:
            raise ValueError(f"crop_size must be positive, got {crop_size}")
        if std <= 0 or not math.isfinite(std):
            raise ValueError(f"std must be finite and positive, got {std}")
        if not math.isfinite(mean):
            raise ValueError(f"mean must be finite, got {mean}")
        if not 0.0 <= hflip_prob <= 1.0:
            raise ValueError(f"hflip_prob must be in [0, 1], got {hflip_prob}")
        if not 0.0 <= time_mask_prob <= 1.0:
            raise ValueError(f"time_mask_prob must be in [0, 1], got {time_mask_prob}")

        self.manifest_path = Path(manifest_path).resolve()
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Manifest file not found: {self.manifest_path}")

        self.tokenizer = tokenizer
        self.split = split
        self.is_train = split == "train"
        self.crop_size = int(crop_size)
        self.mean = float(mean)
        self.std = float(std)
        self.hflip_prob = float(hflip_prob)
        self.time_mask_prob = float(time_mask_prob)
        if time_mask is not None:
            self.time_masking: TimeMasking | None = time_mask
        elif self.time_mask_prob > 0.0:
            self.time_masking = TimeMasking(
                num_masks=time_mask_num_masks,
                max_mask_ratio=time_mask_max_ratio,
                max_total_ratio=time_mask_max_total_ratio,
                fill_mode=time_mask_fill_mode,
                p=self.time_mask_prob,
            )
        else:
            self.time_masking = None
        self.root_dir = (
            Path(root_dir).resolve() if root_dir is not None else REPO_ROOT
        )
        self.verify_num_frames = bool(verify_num_frames)

        self.samples = self._load_manifest(validate_paths=validate_paths)

    def get_frame_lengths(self) -> list[int]:
        """Trả về danh sách ``num_frames`` trực tiếp từ manifest mà không phải đọc ``.npy``."""
        return [int(sample["num_frames"]) for sample in self.samples]

    def _resolve_roi_path(self, raw_roi_path: str) -> Path:
        raw_path = Path(raw_roi_path)
        if raw_path.is_absolute():
            return raw_path
        normalized_rel = Path(raw_roi_path.replace("\\", "/"))
        repo_candidate = (self.root_dir / normalized_rel).resolve()
        if repo_candidate.exists():
            return repo_candidate
        manifest_candidate = (self.manifest_path.parent / normalized_rel).resolve()
        if manifest_candidate.exists():
            return manifest_candidate
        return repo_candidate

    def _load_manifest(self, *, validate_paths: bool) -> list[dict[str, Any]]:
        with self.manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file, delimiter="\t")
            fieldnames = list(reader.fieldnames or ())
            missing = [col for col in MANIFEST_COLUMNS if col not in fieldnames]
            if missing:
                raise ValueError(
                    f"{self.manifest_path}: missing required columns {missing}"
                )
            raw_rows = list(reader)

        samples: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for row in raw_rows:
            row_split = (row.get("split") or "").strip()
            if row_split not in VALID_SPLITS:
                raise ValueError(
                    f"{self.manifest_path}: invalid split {row_split!r}"
                )
            if row_split != self.split:
                continue

            clip_id = (row.get("id") or "").strip()
            if not clip_id:
                raise ValueError(f"{self.manifest_path}: empty clip id")
            if clip_id in seen_ids:
                raise ValueError(f"{self.manifest_path}: duplicate clip id {clip_id!r}")
            seen_ids.add(clip_id)

            raw_roi_path = (row.get("roi_path") or "").strip()
            if not raw_roi_path:
                raise ValueError(
                    f"{self.manifest_path}: missing roi_path for clip {clip_id!r}"
                )
            roi_path = self._resolve_roi_path(raw_roi_path)
            if validate_paths and not roi_path.is_file():
                raise FileNotFoundError(
                    f"{self.manifest_path}: ROI file not found for {clip_id!r}: {roi_path}"
                )

            try:
                num_frames = int(row["num_frames"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{self.manifest_path}: invalid num_frames for {clip_id!r}: {row['num_frames']!r}"
                ) from exc
            if num_frames <= 0:
                raise ValueError(
                    f"{self.manifest_path}: num_frames must be positive for {clip_id!r}, got {num_frames}"
                )

            try:
                duration_sec = float(row["duration_sec"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{self.manifest_path}: invalid duration_sec for {clip_id!r}: {row['duration_sec']!r}"
                ) from exc
            if not math.isfinite(duration_sec) or duration_sec < 0:
                raise ValueError(
                    f"{self.manifest_path}: duration_sec must be finite and >= 0 for {clip_id!r}"
                )

            raw_transcript = row.get("transcript")
            if raw_transcript is None:
                raise ValueError(
                    f"{self.manifest_path}: missing transcript field for {clip_id!r}"
                )
            transcript = unicodedata.normalize("NFC", raw_transcript.strip())

            samples.append(
                {
                    "id": clip_id,
                    "video_path": (row.get("video_path") or "").strip(),
                    "roi_path": roi_path,
                    "num_frames": num_frames,
                    "duration_sec": duration_sec,
                    "speaker_id": (row.get("speaker_id") or "").strip(),
                    "transcript": transcript,
                    "split": row_split,
                }
            )

        if not samples:
            raise ValueError(
                f"{self.manifest_path}: no samples found for split={self.split!r}"
            )
        return samples

    def _load_roi(self, roi_path: Path, expected_frames: int) -> np.ndarray:
        if not roi_path.is_file():
            raise FileNotFoundError(f"ROI file not found: {roi_path}")

        roi = np.load(roi_path, allow_pickle=False)
        if roi.ndim != 3:
            raise ValueError(
                f"{roi_path}: expected 3D grayscale ROI (T, H, W), got shape {roi.shape}"
            )
        if roi.dtype != np.uint8:
            raise ValueError(
                f"{roi_path}: expected uint8 ROI, got dtype {roi.dtype}"
            )
        if roi.shape[0] <= 0:
            raise ValueError(f"{roi_path}: expected T > 0 frames, got {roi.shape}")
        if roi.shape[1] < self.crop_size or roi.shape[2] < self.crop_size:
            raise ValueError(
                f"{roi_path}: spatial shape {roi.shape[1:]} is smaller than crop_size={self.crop_size}"
            )
        if self.verify_num_frames and roi.shape[0] != expected_frames:
            raise ValueError(
                f"{roi_path}: expected {expected_frames} frames from manifest, got {roi.shape[0]}"
            )
        return roi

    def _crop_and_augment(self, roi: np.ndarray) -> np.ndarray:
        _, height, width = roi.shape
        if self.is_train:
            max_top = height - self.crop_size
            max_left = width - self.crop_size
            top = (
                int(torch.randint(0, max_top + 1, (1,)).item())
                if max_top > 0
                else 0
            )
            left = (
                int(torch.randint(0, max_left + 1, (1,)).item())
                if max_left > 0
                else 0
            )
            # Áp dụng cùng tọa độ crop và flip đồng nhất trên toàn bộ T khung hình.
            cropped = roi[:, top : top + self.crop_size, left : left + self.crop_size]
            if self.hflip_prob > 0.0 and float(torch.rand(1).item()) < self.hflip_prob:
                cropped = cropped[:, :, ::-1]
        else:
            top = (height - self.crop_size) // 2
            left = (width - self.crop_size) // 2
            cropped = roi[:, top : top + self.crop_size, left : left + self.crop_size]
        return np.ascontiguousarray(cropped)

    def _normalize_video(self, cropped: np.ndarray) -> torch.Tensor:
        video = torch.from_numpy(cropped).to(dtype=torch.float32) / 255.0
        video = (video - self.mean) / self.std
        return video.unsqueeze(0)  # (1, T, crop_size, crop_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        roi = self._load_roi(sample["roi_path"], expected_frames=sample["num_frames"])
        cropped = self._crop_and_augment(roi)
        video = self._normalize_video(cropped)
        if self.is_train and self.time_masking is not None:
            video = self.time_masking(video, is_train=True)

        transcript = sample["transcript"]
        tokens = self.tokenizer.encode(transcript)
        tgt_in = torch.tensor([self.tokenizer.bos_id] + tokens, dtype=torch.long)
        tgt_out = torch.tensor(tokens + [self.tokenizer.eos_id], dtype=torch.long)

        return {
            "id": sample["id"],
            "video": video,
            "video_len": int(video.size(1)),
            "tgt_in": tgt_in,
            "tgt_out": tgt_out,
            "tgt_len": int(tgt_in.size(0)),
            "transcript": transcript,
            "pad_id": self.tokenizer.pad_id,
        }


def collate_fn(batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Gộp danh sách mẫu từ ``VSRDataset`` thành batch tensor chuẩn mục 1.3."""
    if not batch:
        raise ValueError("Cannot collate an empty batch")

    first_video = batch[0]["video"]
    if first_video.ndim != 4:
        raise ValueError(
            f"Expected item['video'] of shape (C, T, H, W), got {tuple(first_video.shape)}"
        )
    channels, _, height, width = first_video.shape
    pad_id = int(batch[0].get("pad_id", 0))

    max_t = max(int(item["video"].size(1)) for item in batch)
    max_l = max(int(item["tgt_in"].size(0)) for item in batch)
    batch_size = len(batch)

    videos = torch.zeros((batch_size, channels, max_t, height, width), dtype=torch.float32)
    video_lens = torch.zeros((batch_size,), dtype=torch.long)
    tgt_in = torch.full((batch_size, max_l), pad_id, dtype=torch.long)
    tgt_out = torch.full((batch_size, max_l), pad_id, dtype=torch.long)
    tgt_lens = torch.zeros((batch_size,), dtype=torch.long)

    ids: list[str] = []
    transcripts: list[str] = []

    for i, item in enumerate(batch):
        vid = item["video"]
        if vid.ndim != 4 or (vid.size(0), vid.size(2), vid.size(3)) != (channels, height, width):
            raise ValueError(
                f"Inconsistent video spatial shape in batch: expected ({channels}, T, {height}, {width}), "
                f"got {tuple(vid.shape)}"
            )
        t_len = int(vid.size(1))
        videos[i, :, :t_len] = vid.to(dtype=torch.float32)
        video_lens[i] = t_len

        seq_in = item["tgt_in"]
        seq_out = item["tgt_out"]
        if seq_in.size(0) != seq_out.size(0):
            raise ValueError(
                f"tgt_in length ({seq_in.size(0)}) != tgt_out length ({seq_out.size(0)})"
            )
        if int(item.get("pad_id", pad_id)) != pad_id:
            raise ValueError("All items in a batch must share the same pad_id")

        l_len = int(seq_in.size(0))
        tgt_in[i, :l_len] = seq_in.to(dtype=torch.long)
        tgt_out[i, :l_len] = seq_out.to(dtype=torch.long)
        tgt_lens[i] = l_len

        ids.append(str(item["id"]))
        transcripts.append(str(item["transcript"]))

    return {
        "videos": videos,
        "video_lens": video_lens,
        "tgt_in": tgt_in,
        "tgt_out": tgt_out,
        "tgt_lens": tgt_lens,
        "ids": ids,
        "transcripts": transcripts,
    }
