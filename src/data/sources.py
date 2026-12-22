"""Bộ đọc nguồn dữ liệu thô dùng chung cho inspect_data, build_manifest và extract_roi.

Hỗ trợ 3 cấu trúc dữ liệu theo giao thức Phương án A (`experiments/data_protocol.md`)
và `docs/TASK_P1.md`:
  - ViCocktail: WebDataset `.tar` (`.sample_id`, `.length`, `.label`, `.video`)
  - GRID: `<speaker_id>/.../<clip>.mpg|.mp4` + `<clip>.align`
  - LRS3: `trainval/` và `test/` (bỏ qua `pretrain/`) gồm `<clip>.mp4` + `<clip>.txt`

Mọi module trong tệp này thuần thư viện chuẩn Python để chạy 100% trên GitHub Actions CI.
"""

from __future__ import annotations

import csv
import json
import math
import re
import tarfile
import unicodedata
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from src.eval.metrics import normalize_text

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FPS = 25.0

MANIFEST_COLUMNS: tuple[str, ...] = (
    "id",
    "video_path",
    "roi_path",
    "num_frames",
    "duration_sec",
    "speaker_id",
    "transcript",
    "split",
)
VALID_SPLITS: tuple[str, ...] = ("train", "val", "test")
_INVALID_ID_CHARS = frozenset("\t\r\n:")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")


@dataclass(frozen=True)
class RawSampleRecord:
    """Bản ghi thô trích từ ViCocktail, GRID hoặc LRS3 trước khi lọc/chia tập."""

    dataset: str
    split: str
    clip_id: str
    video_path: str
    speaker_id: str
    transcript: str
    num_frames: int | None
    duration_sec: float | None
    source_fps: float = DEFAULT_FPS
    error_type: str | None = None
    error_detail: str = ""


def normalize_transcript(
    text: str | None,
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> str:
    """Chuẩn hóa câu theo bộ ``normalize_text`` (NFC + hạ chữ thường + bỏ dấu câu), giữ nguyên dấu tiếng Việt."""
    if text is None or not isinstance(text, str):
        return ""
    collapsed = normalize_text(
        text,
        lowercase=lowercase,
        strip_punctuation=strip_punctuation,
    )
    if not collapsed:
        return ""
    if not any(ch.isalnum() for ch in collapsed):
        return ""
    return collapsed


def is_valid_clip_id(clip_id: str) -> bool:
    """Kiểm tra ID clip hợp lệ theo hợp đồng `finetune_b1._read_manifest`."""
    if not clip_id or clip_id != clip_id.strip():
        return False
    return not any(ch in _INVALID_ID_CHARS for ch in clip_id)


def extract_vicocktail_group_id(sample_id: str) -> str:
    """Tách nhóm video nguồn của ViCocktail qua `sample_id.rsplit('_', 4)[0]`."""
    cleaned = (sample_id or "").strip()
    if not cleaned:
        return ""
    parts = cleaned.rsplit("_", 4)
    if len(parts) == 5 and parts[0]:
        return parts[0]
    return cleaned


def safe_filename_component(value: str) -> str:
    """Chuẩn hóa tên tệp/thư mục an toàn trên cả Windows và Linux."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (value or "").strip()).strip("._")
    return cleaned or "sample"


def is_noisy_vicocktail_tar(tar_path: Path) -> bool:
    """Nhận diện 8 shard test nhiễu `avvn-test_snr_*_interferer_*.tar` cần bỏ qua mặc định."""
    low = tar_path.name.lower()
    return "test_snr_" in low or ("snr" in low and "interferer" in low)


def infer_vicocktail_split(tar_path: Path, default_split: str | None = None) -> str:
    """Suy luận split (`train`, `val`, `test`) từ tên tệp shard `.tar`."""
    if default_split in VALID_SPLITS:
        return default_split
    low = tar_path.name.lower()
    if "test" in low:
        return "test"
    if any(tok in low for tok in ("val", "valid", "dev")):
        return "val"
    return "train"


def validate_relative_posix_path(path_str: str, *, allow_tar_member: bool = False) -> None:
    """Khẳng định đường dẫn là POSIX tương đối tính từ gốc repo (không có C:/, D:\\, /)."""
    if not path_str or not path_str.strip():
        raise ValueError("Path must be non-empty")
    if "\\" in path_str:
        raise ValueError(f"Path must use POSIX '/' separators, got {path_str!r}")
    if any(ch in path_str for ch in "\t\r\n"):
        raise ValueError(f"Path contains forbidden whitespace control chars: {path_str!r}")

    file_part = path_str
    if allow_tar_member and "::" in path_str:
        file_part, member = path_str.split("::", 1)
        if not member:
            raise ValueError(f"Empty tar member in {path_str!r}")
        if "::" in member or ":" in file_part:
            raise ValueError(f"Invalid tar reference format: {path_str!r}")
    elif ":" in path_str:
        raise ValueError(f"Path must not contain ':' or drive letters: {path_str!r}")

    if file_part.startswith("/") or _DRIVE_PREFIX_RE.match(file_part):
        raise ValueError(f"Path must be relative to repo root, got {path_str!r}")


def to_repo_relative_posix(
    file_path: Path,
    *,
    raw_root: Path,
    dataset: str,
    repo_root: Path = REPO_ROOT,
) -> str:
    """Chuyển đường dẫn tệp (kể cả ở ổ đĩa khác) thành đường dẫn POSIX tương đối từ gốc repo."""
    abs_file = file_path.resolve()
    abs_repo = repo_root.resolve()
    try:
        rel_posix = abs_file.relative_to(abs_repo).as_posix()
        validate_relative_posix_path(rel_posix)
        return rel_posix
    except ValueError:
        pass

    abs_raw = raw_root.resolve()
    try:
        rel_from_raw = abs_file.relative_to(abs_raw).as_posix()
    except ValueError:
        rel_from_raw = abs_file.name

    if not rel_from_raw or rel_from_raw == ".":
        rel_from_raw = abs_file.name

    if rel_from_raw.startswith((f"data/raw/{dataset}/", "data/raw/")):
        result = rel_from_raw
    elif rel_from_raw.startswith(f"{dataset}/"):
        result = f"data/raw/{rel_from_raw}"
    else:
        result = f"data/raw/{dataset}/{rel_from_raw}"

    validate_relative_posix_path(result)
    return result


def parse_tar_video_ref(video_path: str) -> tuple[str, str] | None:
    """Tách tham chiếu `<tar_path>::<member>` hoặc `tar://<tar_path>::<member>`."""
    cleaned = (video_path or "").strip().removeprefix("tar://")
    if "::" not in cleaned:
        return None
    tar_part, member_part = cleaned.rsplit("::", 1)
    if not tar_part or not member_part:
        return None
    return tar_part, member_part


def resolve_raw_file_path(
    rel_or_abs_path: str,
    *,
    raw_root: Path | None = None,
    repo_root: Path = REPO_ROOT,
) -> Path:
    """Tìm tệp nguồn thực tế trên đĩa từ đường dẫn tương đối trong manifest và `--raw-root`."""
    normalized = rel_or_abs_path.replace("\\", "/").strip()
    direct = Path(normalized)
    if direct.is_absolute():
        return direct

    candidates: list[Path] = [repo_root / normalized]
    if raw_root is not None:
        raw_base = Path(raw_root)
        candidates.append(raw_base / normalized)
        if normalized.startswith("data/raw/"):
            after_raw = normalized[len("data/raw/") :]
            candidates.append(raw_base / after_raw)
            if "/" in after_raw:
                _, after_dataset = after_raw.split("/", 1)
                candidates.append(raw_base / after_dataset)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


class TarMemberArchive:
    """Bộ đọc thành phần trong WebDataset `.tar` theo chỉ mục O(1) tránh quét lặp lại."""

    def __init__(self) -> None:
        self._indices: dict[Path, tuple[bool, dict[str, tuple[int, int, str]]]] = {}

    def _ensure_index(self, tar_path: Path) -> tuple[bool, dict[str, tuple[int, int, str]]]:
        resolved = tar_path.resolve()
        if resolved not in self._indices:
            with resolved.open("rb") as probe:
                magic = probe.read(6)
            is_compressed = magic.startswith((b"\x1f\x8b", b"BZh", b"\xfd7zXZ\x00"))
            index: dict[str, tuple[int, int, str]] = {}
            with tarfile.open(resolved, "r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    meta = (int(member.offset_data), int(member.size), member.name)
                    index[member.name] = meta
                    index.setdefault(member.name.lstrip("./"), meta)
            self._indices[resolved] = (is_compressed, index)
        return self._indices[resolved]

    def read_bytes(self, tar_path: Path, member_name: str) -> bytes:
        resolved = tar_path.resolve()
        is_compressed, index = self._ensure_index(resolved)
        meta = index.get(member_name) or index.get(member_name.lstrip("./"))
        if meta is None:
            raise FileNotFoundError(f"Tar member {member_name!r} not found in {tar_path}")
        offset_data, size, raw_name = meta
        if not is_compressed:
            with resolved.open("rb") as fh:
                fh.seek(offset_data)
                return fh.read(size)
        with tarfile.open(resolved, "r:*") as tf:
            stream = tf.extractfile(raw_name)
            if stream is None:
                raise OSError(f"Could not extract {member_name!r} from {tar_path}")
            return stream.read()

    def close(self) -> None:
        self._indices.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def iter_vicocktail_tar_samples(
    tar_path: Path,
    *,
    raw_root: Path,
    repo_root: Path = REPO_ROOT,
    default_split: str | None = None,
    fps: float = DEFAULT_FPS,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> Iterator[RawSampleRecord]:
    """Đọc toàn bộ mẫu trong một shard `.tar` của ViCocktail (kể cả mẫu lỗi thiếu trường)."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    split_name = infer_vicocktail_split(tar_path, default_split=default_split)
    tar_rel = to_repo_relative_posix(
        tar_path, raw_root=raw_root, dataset="vicocktail", repo_root=repo_root
    )

    grouped: dict[str, dict[str, Any]] = defaultdict(dict)
    key_order: list[str] = []

    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            clean_name = member.name.lstrip("./")
            if "." not in clean_name:
                continue
            key, ext = clean_name.rsplit(".", 1)
            ext = ext.lower()
            if ext not in {"sample_id", "length", "label", "video"}:
                continue

            if key not in grouped:
                key_order.append(key)
            entry = grouped[key]
            entry["present_exts"] = entry.get("present_exts", set()) | {ext}

            if ext in {"sample_id", "length", "label"}:
                fh = tf.extractfile(member)
                raw_bytes = fh.read() if fh is not None else b""
                try:
                    entry[ext] = raw_bytes.decode("utf-8")
                except UnicodeDecodeError as exc:
                    entry[f"{ext}_decode_err"] = str(exc)
                    entry[ext] = raw_bytes.decode("utf-8", errors="replace")
            elif ext == "video":
                entry["video_member"] = clean_name
                entry["video_size"] = int(member.size)

    for key in key_order:
        entry = grouped[key]
        raw_sample_id = str(entry.get("sample_id") or "").strip()
        clip_id = raw_sample_id or f"{tar_path.stem}/{key}"
        speaker_id = extract_vicocktail_group_id(raw_sample_id) if raw_sample_id else ""
        video_member = str(entry.get("video_member") or f"{key}.video")
        video_ref = f"{tar_rel}::{video_member}"
        video_size = int(entry.get("video_size") or 0)

        error_type: str | None = None
        error_detail = ""
        num_frames: int | None = None
        duration_sec: float | None = None
        transcript = ""

        if "video" not in entry.get("present_exts", ()):
            error_type = "missing_video"
            error_detail = "Missing .video member in tar shard"
        elif video_size <= 0:
            error_type = "empty_video"
            error_detail = f"Video stream has {video_size} bytes"
        elif "sample_id" not in entry.get("present_exts", ()) or not raw_sample_id:
            error_type = "missing_id"
            error_detail = "Missing or empty .sample_id member"
        elif not is_valid_clip_id(raw_sample_id):
            error_type = "invalid_id"
            error_detail = f"Invalid characters in sample_id={raw_sample_id!r}"
        elif entry.get("label_decode_err"):
            error_type = "encoding_error"
            error_detail = f"Invalid UTF-8 in .label: {entry['label_decode_err']}"
        elif "label" not in entry.get("present_exts", ()):
            error_type = "missing_transcript"
            error_detail = "Missing .label member"
        else:
            transcript = normalize_transcript(
                entry.get("label"),
                lowercase=lowercase,
                strip_punctuation=strip_punctuation,
            )
            if not transcript:
                error_type = "empty_transcript"
                error_detail = "Empty or non-alphanumeric .label"

        if error_type is None:
            raw_len = str(entry.get("length") or "").strip()
            try:
                parsed_frames = int(raw_len)
            except ValueError:
                error_type = "invalid_num_frames"
                error_detail = f"Non-integer .length={raw_len!r}"
            else:
                if parsed_frames <= 0:
                    error_type = "invalid_num_frames"
                    error_detail = f"num_frames={parsed_frames} <= 0"
                else:
                    num_frames = parsed_frames
                    duration_sec = round(parsed_frames / float(fps), 4)

        yield RawSampleRecord(
            dataset="vicocktail",
            split=split_name,
            clip_id=clip_id,
            video_path=video_ref,
            speaker_id=speaker_id,
            transcript=transcript,
            num_frames=num_frames,
            duration_sec=duration_sec,
            source_fps=float(fps),
            error_type=error_type,
            error_detail=error_detail,
        )


def scan_vicocktail_records(
    raw_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    fps: float = DEFAULT_FPS,
    include_noisy_test: bool = False,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> list[RawSampleRecord]:
    """Quét toàn bộ shard `.tar` hợp lệ trong thư mục thô ViCocktail."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"ViCocktail raw directory not found: {raw_dir}")

    tar_files = sorted(
        path
        for path in raw_dir.rglob("*")
        if path.is_file()
        and (path.suffix.lower() == ".tar" or path.name.lower().endswith((".tar.gz", ".tgz")))
    )
    if not tar_files:
        raise FileNotFoundError(f"No .tar shards found under {raw_dir}")

    records: list[RawSampleRecord] = []
    for tar_path in tar_files:
        if not include_noisy_test and is_noisy_vicocktail_tar(tar_path):
            continue
        records.extend(
            iter_vicocktail_tar_samples(
                tar_path,
                raw_root=raw_dir,
                repo_root=repo_root,
                fps=fps,
                lowercase=lowercase,
                strip_punctuation=strip_punctuation,
            )
        )
    return records


def parse_grid_align_file(
    align_path: Path,
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> tuple[str, int | None]:
    """Đọc tệp `.align` của GRID, lọc token `sil`/`sp` và suy ra `num_frames` tại 25 FPS."""
    lines = align_path.read_text(encoding="utf-8", errors="replace").splitlines()
    words: list[str] = []
    max_end = 0
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 3:
            continue
        try:
            start = int(parts[0])
            end = int(parts[1])
        except ValueError:
            continue
        if end < start or end < 0:
            continue
        max_end = max(max_end, end)
        token = " ".join(parts[2:]).strip()
        if token.lower() in {"sil", "sp"}:
            continue
        words.append(token)

    transcript = normalize_transcript(
        " ".join(words),
        lowercase=lowercase,
        strip_punctuation=strip_punctuation,
    )
    num_frames = math.ceil(max_end / 1000.0) if max_end > 0 else None
    return transcript, num_frames


def scan_grid_records(
    raw_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    fps: float = DEFAULT_FPS,
    lowercase: bool = True,
    strip_punctuation: bool = True,
    test_speakers: set[str] | None = None,
) -> list[RawSampleRecord]:
    """Quét dữ liệu GRID (hỗ trợ cả `<spk>/video/.../*.mpg` và `<spk>/*.mpg`)."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"GRID raw directory not found: {raw_dir}")

    test_spk_set = {s.strip().lower() for s in (test_speakers or set()) if s.strip()}
    video_by_key: dict[tuple[str, str, str], Path] = {}
    align_by_key: dict[tuple[str, str, str], Path] = {}

    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(raw_dir).parts
        if any(part.startswith(("_", ".")) for part in rel_parts):
            continue

        split = "train"
        speaker_id = ""
        if rel_parts[0].lower() in {"train", "val", "test"} and len(rel_parts) >= 3:
            split = rel_parts[0].lower()
            speaker_id = rel_parts[1]
        elif len(rel_parts) >= 2:
            speaker_id = rel_parts[0]
        else:
            continue

        if speaker_id.lower() in test_spk_set:
            split = "test"

        suffix = path.suffix.lower()
        key = (split, speaker_id, path.stem)
        if suffix in {".mpg", ".mp4"}:
            video_by_key.setdefault(key, path)
        elif suffix == ".align":
            align_by_key.setdefault(key, path)

    all_keys = sorted(set(video_by_key.keys()) | set(align_by_key.keys()))
    records: list[RawSampleRecord] = []

    for key in all_keys:
        split, speaker_id, stem = key
        clip_id = f"{speaker_id}/{stem}"
        video_file = video_by_key.get(key)
        align_file = align_by_key.get(key)
        video_rel = (
            to_repo_relative_posix(video_file, raw_root=raw_dir, dataset="grid", repo_root=repo_root)
            if video_file is not None
            else ""
        )

        error_type: str | None = None
        error_detail = ""
        transcript = ""
        num_frames: int | None = None
        duration_sec: float | None = None

        if video_file is None:
            error_type = "missing_video"
            error_detail = f"Orphan .align file without .mpg/.mp4 for {clip_id}"
            video_rel = to_repo_relative_posix(
                align_file, raw_root=raw_dir, dataset="grid", repo_root=repo_root
            )
        elif video_file.stat().st_size <= 0:
            error_type = "empty_video"
            error_detail = "Video file is 0 bytes"
        elif align_file is None:
            error_type = "missing_transcript"
            error_detail = f"Missing .align transcript for {clip_id}"
        else:
            transcript, num_frames = parse_grid_align_file(
                align_file,
                lowercase=lowercase,
                strip_punctuation=strip_punctuation,
            )
            if not transcript:
                error_type = "empty_transcript"
                error_detail = f"Empty transcript in {align_file.name}"
            elif num_frames is None or num_frames <= 0:
                error_type = "invalid_num_frames"
                error_detail = f"Invalid frame count from {align_file.name}: {num_frames!r}"
            else:
                duration_sec = round(num_frames / float(fps), 4)

        records.append(
            RawSampleRecord(
                dataset="grid",
                split=split,
                clip_id=clip_id,
                video_path=video_rel,
                speaker_id=speaker_id,
                transcript=transcript,
                num_frames=num_frames,
                duration_sec=duration_sec,
                source_fps=float(fps),
                error_type=error_type,
                error_detail=error_detail,
            )
        )

    return records


def parse_lrs3_txt_file(
    txt_path: Path,
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> tuple[str, int | None]:
    """Đọc tệp `.txt` của LRS3 (`Text:` và bảng `FRAME X Y W H`)."""
    lines = txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
    raw_text = ""
    in_frame_table = False
    frame_rows = 0

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("Text:"):
            raw_text = stripped.split(":", 1)[1].strip()
        elif stripped.upper().startswith("FRAME"):
            in_frame_table = True
        elif in_frame_table and stripped:
            parts = stripped.split()
            if len(parts) >= 5 and parts[0].isdigit():
                frame_rows += 1

    transcript = normalize_transcript(
        raw_text,
        lowercase=lowercase,
        strip_punctuation=strip_punctuation,
    )
    num_frames = frame_rows if frame_rows > 0 else None
    return transcript, num_frames


def scan_lrs3_records(
    raw_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    fps: float = DEFAULT_FPS,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> list[RawSampleRecord]:
    """Quét `trainval/` và `test/` của LRS3 (tuyệt đối bỏ qua `pretrain/`)."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"LRS3 raw directory not found: {raw_dir}")

    records: list[RawSampleRecord] = []
    for folder_name, split_name in (("trainval", "train"), ("test", "test")):
        split_dir = raw_dir / folder_name
        if not split_dir.is_dir():
            continue

        video_by_key: dict[tuple[str, str], Path] = {}
        txt_by_key: dict[tuple[str, str], Path] = {}

        for path in sorted(split_dir.rglob("*")):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(split_dir).parts
            if len(rel_parts) < 2:
                continue
            speaker_id = rel_parts[0]
            key = (speaker_id, path.stem)
            if path.suffix.lower() == ".mp4":
                video_by_key[key] = path
            elif path.suffix.lower() == ".txt":
                txt_by_key[key] = path

        for speaker_id, stem in sorted(set(video_by_key.keys()) | set(txt_by_key.keys())):
            clip_id = f"{folder_name}/{speaker_id}/{stem}"
            video_file = video_by_key.get((speaker_id, stem))
            txt_file = txt_by_key.get((speaker_id, stem))
            video_rel = (
                to_repo_relative_posix(video_file, raw_root=raw_dir, dataset="lrs3", repo_root=repo_root)
                if video_file is not None
                else to_repo_relative_posix(txt_file, raw_root=raw_dir, dataset="lrs3", repo_root=repo_root)
            )

            error_type: str | None = None
            error_detail = ""
            transcript = ""
            num_frames: int | None = None
            duration_sec: float | None = None

            if video_file is None:
                error_type = "missing_video"
                error_detail = f"Orphan .txt file without .mp4 for {clip_id}"
            elif video_file.stat().st_size <= 0:
                error_type = "empty_video"
                error_detail = "MP4 file is 0 bytes"
            elif txt_file is None:
                error_type = "missing_transcript"
                error_detail = f"Missing .txt transcript for {clip_id}"
            else:
                transcript, num_frames = parse_lrs3_txt_file(
                    txt_file,
                    lowercase=lowercase,
                    strip_punctuation=strip_punctuation,
                )
                if not transcript:
                    error_type = "empty_transcript"
                    error_detail = f"Missing or empty Text: line in {txt_file.name}"
                elif num_frames is not None and num_frames <= 0:
                    error_type = "invalid_num_frames"
                    error_detail = f"Invalid frame count in {txt_file.name}"
                elif num_frames is not None:
                    duration_sec = round(num_frames / float(fps), 4)

            records.append(
                RawSampleRecord(
                    dataset="lrs3",
                    split=split_name,
                    clip_id=clip_id,
                    video_path=video_rel,
                    speaker_id=speaker_id,
                    transcript=transcript,
                    num_frames=num_frames,
                    duration_sec=duration_sec,
                    source_fps=float(fps),
                    error_type=error_type,
                    error_detail=error_detail,
                )
            )

    return records


def read_manifest_tsv(manifest_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Đọc tệp manifest `.tsv` 8 cột và kiểm tra đủ cột bắt buộc."""
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = list(reader.fieldnames or ())
        missing = [col for col in MANIFEST_COLUMNS if col not in fieldnames]
        if missing:
            raise ValueError(f"{manifest_path}: missing required columns {missing}")
        rows = [dict(row) for row in reader]
    return fieldnames, rows


def write_manifest_tsv_rows(
    manifest_path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> Path:
    """Ghi nguyên tử tệp `.tsv` chuẩn UTF-8, xuống dòng LF `\\n`."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(manifest_path)
    return manifest_path


def _is_8col_manifest_tsv(path: Path) -> bool:
    if not path.is_file() or path.suffix.lower() != ".tsv":
        return False
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, delimiter="\t")
            header = next(reader, [])
    except OSError:
        return False
    return all(col in header for col in MANIFEST_COLUMNS)


def discover_manifest_files(
    paths: Sequence[Path | str],
    *,
    include_siblings: bool = True,
) -> list[Path]:
    """Chuẩn hóa danh sách tệp `.tsv` 8 cột và tự động gom các tệp anh em cùng thư mục."""
    ordered: list[Path] = []
    seen: set[Path] = set()
    parent_dirs: list[Path] = []

    for raw in paths:
        p = Path(raw).resolve()
        if p.is_dir():
            if p not in parent_dirs:
                parent_dirs.append(p)
            continue
        if p not in seen:
            seen.add(p)
            ordered.append(p)
        if include_siblings and p.parent not in parent_dirs:
            parent_dirs.append(p.parent)

    for folder in parent_dirs:
        if not folder.is_dir():
            continue
        for candidate in sorted(folder.glob("*.tsv")):
            resolved = candidate.resolve()
            if resolved not in seen and _is_8col_manifest_tsv(resolved):
                seen.add(resolved)
                ordered.append(resolved)
    return ordered


def compute_manifest_split_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Tính thống kê số mẫu, số speaker, tổng số khung hình và thời lượng của một manifest."""
    total_sec = math.fsum(float(row["duration_sec"]) for row in rows)
    total_frames = sum(int(row["num_frames"]) for row in rows)
    return {
        "num_samples": len(rows),
        "num_speakers": len({str(row["speaker_id"]).strip() for row in rows}),
        "total_frames": int(total_frames),
        "duration_sec": round(total_sec, 2),
        "duration_hr": round(total_sec / 3600.0, 4),
    }


def select_largest_train_split(splits: Mapping[str, Mapping[str, Any]]) -> str | None:
    """Chọn tên split train lớn nhất (ưu tiên ngân sách giờ lớn nhất, ví dụ `train_30h`)."""
    best_name: str | None = None
    best_key: tuple[float, float, int] = (-1.0, -1.0, -1)
    for name, info in splits.items():
        if not name.startswith("train_"):
            continue
        hour_budget = -1.0
        suffix = name.removeprefix("train_")
        if suffix.endswith("h"):
            try:
                hour_budget = float(suffix[:-1])
            except ValueError:
                hour_budget = -1.0
        duration_hr = float(info.get("duration_hr", 0.0))
        num_samples = int(info.get("num_samples", 0))
        key = (hour_budget, duration_hr, num_samples)
        if key > best_key:
            best_key = key
            best_name = name
    return best_name


def build_cleaned_manifest_summary(
    splits: Mapping[str, Mapping[str, Any]],
    *,
    rows_by_split: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Tổng hợp số mẫu, tổng giờ, số speaker sau lọc trên tập train lớn nhất, `val` và `test`."""
    included_names: list[str] = []
    largest_train = select_largest_train_split(splits)
    if largest_train is not None:
        included_names.append(largest_train)
    for extra in ("val", "test"):
        if extra in splits and extra not in included_names:
            included_names.append(extra)

    total_samples = sum(int(splits[name]["num_samples"]) for name in included_names)
    total_frames = sum(int(splits[name].get("total_frames", 0)) for name in included_names)

    if rows_by_split is not None and all(name in rows_by_split for name in included_names):
        total_sec = math.fsum(
            float(row["duration_sec"])
            for name in included_names
            for row in rows_by_split[name]
        )
        total_speakers = len(
            {
                str(row["speaker_id"]).strip()
                for name in included_names
                for row in rows_by_split[name]
            }
        )
    else:
        total_sec = math.fsum(float(splits[name]["duration_sec"]) for name in included_names)
        total_speakers = sum(int(splits[name]["num_speakers"]) for name in included_names)

    return {
        "scope": "post_filter_manifests",
        "splits_included": included_names,
        "num_samples": int(total_samples),
        "num_speakers": int(total_speakers),
        "total_frames": int(total_frames),
        "duration_sec": round(total_sec, 2),
        "duration_hr": round(total_sec / 3600.0, 4),
        "splits": {name: dict(splits[name]) for name in included_names},
    }


def update_manifest_summary_file(
    manifest_dir: Path,
    manifest_files: Sequence[Path] | None = None,
    *,
    create_if_missing: bool = False,
    filter_config: Mapping[str, Any] | None = None,
    total_train_pool_hours: float | None = None,
    inspect_scope: str | None = None,
    include_cleaned_summary: bool | None = None,
) -> Path | None:
    """Cập nhật `manifest_summary.json` từ các tệp `.tsv` thực tế trong `manifest_dir`."""
    summary_path = (manifest_dir / "manifest_summary.json").resolve()
    if not summary_path.is_file() and not create_if_missing:
        return None

    payload: dict[str, Any] = {}
    if summary_path.is_file():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            payload = {}

    if manifest_files is None:
        tsv_files = [
            p.resolve()
            for p in sorted(manifest_dir.glob("*.tsv"))
            if _is_8col_manifest_tsv(p)
        ]
    else:
        tsv_files = [
            Path(p).resolve()
            for p in manifest_files
            if Path(p).resolve().parent == manifest_dir.resolve() and _is_8col_manifest_tsv(Path(p))
        ]

    by_stem = {p.stem: p for p in tsv_files}
    existing_splits = payload.get("splits") if isinstance(payload.get("splits"), dict) else {}
    ordered_names = list(existing_splits.keys()) + [
        stem for stem in by_stem if stem not in existing_splits
    ]

    new_splits: dict[str, Any] = {}
    new_files: dict[str, str] = {}
    rows_by_split: dict[str, list[dict[str, str]]] = {}
    for name in ordered_names:
        tsv_path = by_stem.get(name) or (manifest_dir / f"{name}.tsv").resolve()
        if not _is_8col_manifest_tsv(tsv_path):
            continue
        _, rows = read_manifest_tsv(tsv_path)
        rows_by_split[name] = rows
        new_splits[name] = compute_manifest_split_stats(rows)
        new_files[name] = tsv_path.name

    payload["splits"] = new_splits
    payload["files"] = new_files

    if filter_config is not None:
        payload["filter_config"] = dict(filter_config)

    has_filter_meta = (
        filter_config is not None
        or "filter_config" in payload
        or "cleaned_summary" in payload
    )
    largest_train = select_largest_train_split(new_splits)
    if total_train_pool_hours is not None:
        payload["total_train_pool_hours"] = round(float(total_train_pool_hours), 4)
    elif has_filter_meta and largest_train is not None:
        payload["total_train_pool_hours"] = float(new_splits[largest_train]["duration_hr"])

    if isinstance(payload.get("inspect_summary"), dict):
        if inspect_scope is not None:
            payload["inspect_summary"]["scope"] = str(inspect_scope)
        elif has_filter_meta and "scope" not in payload["inspect_summary"]:
            payload["inspect_summary"]["scope"] = "pre_filter_raw_inspect"

    should_write_cleaned = (
        bool(include_cleaned_summary)
        if include_cleaned_summary is not None
        else has_filter_meta
    )
    if should_write_cleaned and new_splits:
        payload["cleaned_summary"] = build_cleaned_manifest_summary(
            new_splits,
            rows_by_split=rows_by_split,
        )

    tmp_path = summary_path.with_suffix(".tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(summary_path)
    return summary_path


def validate_manifest_consistency(
    manifest_paths: Sequence[Path | str],
    *,
    target_fps: float = DEFAULT_FPS,
    duration_tol: float = 1e-3,
    check_npy_shapes: bool = False,
    check_summary: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Kiểm tra nhất quán chéo `roi_path`, `num_frames`, `duration_sec`, `.npy` và `manifest_summary.json`."""
    if not manifest_paths:
        raise ValueError("At least one manifest path is required for consistency check")
    if target_fps <= 0 or not math.isfinite(target_fps):
        raise ValueError(f"target_fps must be finite and positive, got {target_fps}")

    resolved_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for raw in manifest_paths:
        resolved = Path(raw).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Manifest not found: {resolved}")
        if resolved not in seen_paths:
            seen_paths.add(resolved)
            resolved_paths.append(resolved)

    np_module = None
    if check_npy_shapes:
        import numpy as np_module  # local import keeps sources.py stdlib-only unless requested

    seen_by_roi: dict[str, list[tuple[str, tuple[int, str, str, str, str, str]]]] = defaultdict(list)
    checked_npy_shapes: dict[str, int] = {}
    rows_by_manifest: dict[Path, list[dict[str, str]]] = {}

    for m_path in resolved_paths:
        _, rows = read_manifest_tsv(m_path)
        if not rows:
            raise ValueError(f"{m_path}: manifest is empty")
        rows_by_manifest[m_path] = rows

        for row in rows:
            clip_id = (row.get("id") or "").strip()
            if not is_valid_clip_id(clip_id):
                raise ValueError(f"{m_path}: invalid clip id {row.get('id')!r}")

            split = (row.get("split") or "").strip()
            if split not in VALID_SPLITS:
                raise ValueError(f"{m_path}: invalid split {split!r} for {clip_id!r}")

            video_path = (row.get("video_path") or "").strip()
            roi_path = (row.get("roi_path") or "").strip()
            validate_relative_posix_path(video_path, allow_tar_member=True)
            validate_relative_posix_path(roi_path, allow_tar_member=False)

            try:
                num_frames = int(row["num_frames"])
                duration_sec = float(row["duration_sec"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{m_path}: invalid num_frames/duration_sec for {clip_id!r}"
                ) from exc

            if num_frames <= 0 or not math.isfinite(duration_sec) or duration_sec <= 0.0:
                raise ValueError(
                    f"{m_path}: num_frames ({num_frames}) and duration_sec ({duration_sec}) must be > 0"
                )

            expected_dur = num_frames / float(target_fps)
            if abs(duration_sec - expected_dur) > duration_tol:
                raise ValueError(
                    f"{m_path}: duration_sec={duration_sec:.4f} does not match "
                    f"num_frames/fps={expected_dur:.4f} for {roi_path!r}"
                )

            transcript = row.get("transcript") or ""
            if (
                not transcript
                or any(ch in transcript for ch in "\t\r\n")
                or not unicodedata.is_normalized("NFC", transcript)
            ):
                raise ValueError(
                    f"{m_path}: transcript must be non-empty single-line NFC for {clip_id!r}"
                )

            speaker_id = (row.get("speaker_id") or "").strip()
            if not speaker_id:
                raise ValueError(f"{m_path}: missing speaker_id for {clip_id!r}")

            if check_npy_shapes and np_module is not None:
                if roi_path not in checked_npy_shapes:
                    roi_abs = (repo_root / roi_path).resolve()
                    if roi_abs.is_file():
                        arr = np_module.load(roi_abs, mmap_mode="r", allow_pickle=False)
                        if arr.ndim != 3 or arr.dtype != np_module.uint8 or arr.shape[0] <= 0:
                            raise ValueError(
                                f"{roi_abs}: invalid ROI shape={arr.shape} dtype={arr.dtype}"
                            )
                        checked_npy_shapes[roi_path] = int(arr.shape[0])
                if roi_path in checked_npy_shapes and checked_npy_shapes[roi_path] != num_frames:
                    raise ValueError(
                        f"{m_path}: num_frames={num_frames} mismatches .npy shape[0]="
                        f"{checked_npy_shapes[roi_path]} for {roi_path!r}"
                    )

            meta_sig = (
                num_frames,
                f"{duration_sec:.4f}",
                speaker_id,
                transcript,
                split,
                clip_id,
            )
            seen_by_roi[roi_path].append((m_path.name, meta_sig))

    conflicts: list[str] = []
    for roi_path, entries in seen_by_roi.items():
        if len({meta for _, meta in entries}) > 1:
            detail = ", ".join(
                f"{fname}(frames={meta[0]}, dur={meta[1]}, spk={meta[2]}, split={meta[4]})"
                for fname, meta in entries
            )
            conflicts.append(f"{roi_path}: {detail}")

    if conflicts:
        preview = "\n  - ".join(conflicts[:20])
        suffix = f"\n  ... (+{len(conflicts) - 20} more)" if len(conflicts) > 20 else ""
        raise ValueError(
            f"Found {len(conflicts)} cross-manifest roi_path inconsistencies:\n  - {preview}{suffix}"
        )

    if check_summary:
        checked_dirs: set[Path] = set()
        for m_path in resolved_paths:
            m_dir = m_path.parent
            if m_dir in checked_dirs:
                continue
            checked_dirs.add(m_dir)
            summary_path = m_dir / "manifest_summary.json"
            if not summary_path.is_file():
                continue
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            splits_summary = summary.get("splits")
            if splits_summary is None:
                raise ValueError(f"{summary_path}: missing 'splits' dictionary")
            if not isinstance(splits_summary, dict):
                raise TypeError(f"{summary_path}: expected 'splits' to be a dict")

            for p in resolved_paths:
                if p.parent != m_dir:
                    continue
                if p.stem not in splits_summary:
                    raise ValueError(f"{summary_path}: missing split entry {p.stem!r}")
                expected = compute_manifest_split_stats(rows_by_manifest[p])
                actual = splits_summary[p.stem]
                if actual.get("num_samples") != expected["num_samples"]:
                    raise ValueError(
                        f"{summary_path} [{p.stem}]: num_samples={actual.get('num_samples')} "
                        f"!= {expected['num_samples']}"
                    )
                if actual.get("num_speakers") != expected["num_speakers"]:
                    raise ValueError(
                        f"{summary_path} [{p.stem}]: num_speakers={actual.get('num_speakers')} "
                        f"!= {expected['num_speakers']}"
                    )
                if "total_frames" in actual and actual["total_frames"] != expected["total_frames"]:
                    raise ValueError(
                        f"{summary_path} [{p.stem}]: total_frames={actual['total_frames']} "
                        f"!= {expected['total_frames']}"
                    )
                if abs(float(actual.get("duration_sec", -1.0)) - expected["duration_sec"]) > 0.02:
                    raise ValueError(
                        f"{summary_path} [{p.stem}]: duration_sec={actual.get('duration_sec')} "
                        f"!= {expected['duration_sec']}"
                    )
                if abs(float(actual.get("duration_hr", -1.0)) - expected["duration_hr"]) > 1e-4:
                    raise ValueError(
                        f"{summary_path} [{p.stem}]: duration_hr={actual.get('duration_hr')} "
                        f"!= {expected['duration_hr']}"
                    )

    return {
        "num_manifests": len(resolved_paths),
        "num_unique_roi_paths": len(seen_by_roi),
        "checked_npy_files": len(checked_npy_shapes),
        "status": "ok",
    }
