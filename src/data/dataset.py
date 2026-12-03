"""PyTorch Dataset và collate_fn cho chuỗi ROI môi trong VSR-VN (T1-5)."""

from __future__ import annotations

import csv
import math
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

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
        self.root_dir = (
            Path(root_dir).resolve() if root_dir is not None else REPO_ROOT
        )
        self.verify_num_frames = bool(verify_num_frames)

        self.samples = self._load_manifest(validate_paths=validate_paths)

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
