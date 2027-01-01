"""Pipeline tự động chuẩn bị dữ liệu Nguồn 2 (Video công khai chính diện >= 720p) cho TV2.

Quy trình 4 bước (đã tối ưu tốc độ, cache & resume):
  1. Đọc danh sách nguồn từ CSV (`url_or_path, speaker_id, ...`) -> tải video >= 720p
     bằng `yt-dlp` (hoặc đọc file local).
  2. Chạy `faster-whisper` (VAD + `large-v3` / `PhoWhisper`) trên GPU/CPU để tách câu
     `0.6s – 8.0s`, lọc confidence cao, chuẩn hóa transcript tiếng Việt thuần `NFC`,
     lưu cache JSON theo từng video để không phải chạy ASR lại khi resume.
  3. Cắt từng clip độc lập (`25 FPS`, tối đa 720p) + quét nhanh đơn người chính diện
     trên khung hình thu nhỏ (`width <= 480px`) để loại cảnh 2+ người & cắt góc.
  4. Trích ROI `(T, 96, 96)` uint8 @ 25 FPS song song đa luồng (`--workers 4`),
     lọc `missing_face_ratio < 0.05`, tự resume clip đã có sẵn `.npy`, ghi manifest
     sau mỗi video và dừng sớm khi đạt `--target-hours`.

Ví dụ chạy:
    python scripts/prepare_source2.py --sources data/raw/source2/sources_tv2.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_manifest import (
    _is_valid_vietnamese_syllable,
    is_clean_vietnamese_transcript as _build_manifest_clean_vi,
)
from src.data.sources import (
    MANIFEST_COLUMNS,
    safe_filename_component,
    write_manifest_tsv_rows,
)
from src.eval.metrics import normalize_text
from src.preprocess.mouth_roi import (
    DEFAULT_ROI_SIZE,
    DEFAULT_TARGET_FPS,
    extract_mouth_roi_from_video,
)
from src.utils.io import write_json

_PIPELINE_VERSION = 2
_VI_ALLOWED_CHARS = frozenset(
    " abcdeghiklmnopqrstuvxy"
    "àáâãèéêìíòóôõùúýăđĩũơư"
    "ạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ"
)
_SPLIT_PUNCT_CHARS = (",", ".", "?", "!", ";", ":")
_WHISPER_HALLUCINATION_RE = re.compile(
    r"(ghiền\s+mì\s+gõ|mì\s+gõ|lalaschool|la\s+la\s+school|"
    r"video\s+hấp\s+dẫn|đăng\s+k[íy]\s+cho\s+kênh|bỏ\s+lỡ\s+những\s+video|"
    r"hãy\s+subscribe|cảm\s+ơn\s+các\s+bạn\s+đã\s+theo\s+dõi)",
    re.IGNORECASE,
)
_YTDLP_INTERMEDIATE_RE = re.compile(r"\.f\d+\.[^.]+$", re.IGNORECASE)


def _resolve_path_from_repo(raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path.resolve()
    return (REPO_ROOT / path).resolve()


def _format_manifest_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _resolve_manifest_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def _normalize_source_ref(url_or_path: str) -> str:
    if url_or_path.startswith(("http://", "https://")):
        return url_or_path
    return _resolve_path_from_repo(url_or_path).as_posix()


def _video_identity(video_path: Path, url_or_path: str) -> str:
    if url_or_path.startswith(("http://", "https://")):
        return url_or_path
    return str(video_path.resolve())


def is_clean_vietnamese_transcript(text: str, *, min_words: int = 2) -> bool:
    """Kiểm tra transcript thuần tiếng Việt NFC (chỉ ký tự vocab và hợp lệ âm vị tiếng Việt)."""
    if not text:
        return False
    if not all(ch in _VI_ALLOWED_CHARS for ch in text):
        return False
    words = text.split()
    if len(words) < min_words:
        return False
    return _build_manifest_clean_vi(text)


def is_whisper_hallucination(text: str) -> bool:
    """Phát hiện ảo giác phổ biến của Whisper tiếng Việt từ intro/outro YouTube."""
    return bool(text and _WHISPER_HALLUCINATION_RE.search(text))


def _is_clean_vietnamese_word(raw_word: str) -> bool:
    """Kiểm tra một từ/token đơn lẻ từ Whisper có thuần tiếng Việt hợp lệ âm vị hay không."""
    norm = normalize_text(raw_word, lowercase=True, strip_punctuation=True)
    if not norm:
        return False
    tokens = norm.split()
    if not tokens:
        return False
    for tok in tokens:
        if not all(ch in _VI_ALLOWED_CHARS for ch in tok):
            return False
        if not _is_valid_vietnamese_syllable(tok):
            return False
    return True


def _normalize_word_entry(item: Any) -> dict[str, Any] | None:
    if isinstance(item, dict):
        raw_word = item.get("word")
        start = item.get("start")
        end = item.get("end")
        prob = item.get("probability")
    else:
        raw_word = getattr(item, "word", None)
        start = getattr(item, "start", None)
        end = getattr(item, "end", None)
        prob = getattr(item, "probability", None)
    if raw_word is None or start is None or end is None:
        return None
    word = str(raw_word).strip()
    if not word:
        return None
    try:
        s_val = float(start)
        e_val = float(end)
    except (TypeError, ValueError):
        return None
    if e_val < s_val:
        e_val = s_val
    entry: dict[str, Any] = {"start": s_val, "end": e_val, "word": word}
    if prob is not None:
        try:
            entry["probability"] = float(prob)
        except (TypeError, ValueError):
            pass
    return entry


def _recursive_split_word_chunk(
    chunk: list[dict[str, Any]],
    *,
    min_duration: float,
    max_duration: float,
) -> list[list[dict[str, Any]]]:
    if len(chunk) <= 1:
        return [chunk]
    t0 = chunk[0]["start"]
    t1 = chunk[-1]["end"]
    dur = t1 - t0
    if dur <= max_duration:
        return [chunk]

    mid = t0 + 0.5 * dur
    best_idx = -1
    best_score = -1e9
    for idx in range(1, len(chunk)):
        left_dur = chunk[idx - 1]["end"] - t0
        right_dur = t1 - chunk[idx]["start"]
        gap = max(0.0, chunk[idx]["start"] - chunk[idx - 1]["end"])
        prev_word = chunk[idx - 1]["word"].rstrip()
        punct_bonus = 0.35 if prev_word.endswith(_SPLIT_PUNCT_CHARS) else 0.0
        split_time = 0.5 * (chunk[idx - 1]["end"] + chunk[idx]["start"])
        balance_penalty = abs(split_time - mid) / max(dur, 1e-6)
        min_penalty = 0.0
        if left_dur < min_duration:
            min_penalty += 1.0
        if right_dur < min_duration:
            min_penalty += 1.0
        score = gap + punct_bonus - 0.5 * balance_penalty - min_penalty
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx <= 0 or best_idx >= len(chunk):
        best_idx = len(chunk) // 2
    left = _recursive_split_word_chunk(
        chunk[:best_idx], min_duration=min_duration, max_duration=max_duration
    )
    right = _recursive_split_word_chunk(
        chunk[best_idx:], min_duration=min_duration, max_duration=max_duration
    )
    return left + right


def split_whisper_words_to_segments(
    words: Sequence[Any],
    *,
    min_duration: float = 0.6,
    max_duration: float = 8.0,
    max_internal_pause: float = 0.25,
    target_chunk_sec: float = 3.0,
    punct_min_duration: float = 0.9,
    drop_non_vi_words: bool = False,
    pad_sec: float = 0.04,
    video_duration: float | None = None,
) -> list[dict[str, Any]]:
    """Tách danh sách từ có timestamp thực của Whisper thành các cụm ngắn không bị tròn giây."""
    cleaned: list[dict[str, Any]] = []
    for item in words:
        entry = _normalize_word_entry(item)
        if entry is not None:
            cleaned.append(entry)
    if not cleaned:
        return []

    # Step A: Optionally drop non-Vietnamese tokens as split barriers so clean spans survive.
    vi_spans: list[list[dict[str, Any]]] = []
    if drop_non_vi_words:
        cur: list[dict[str, Any]] = []
        for word in cleaned:
            if _is_clean_vietnamese_word(word["word"]):
                cur.append(word)
            else:
                if cur:
                    vi_spans.append(cur)
                    cur = []
        if cur:
            vi_spans.append(cur)
    else:
        vi_spans = [cleaned]

    # Step B: Split each span on short pauses or punctuation once accumulated duration >= punct_min_duration.
    pause_chunks: list[list[dict[str, Any]]] = []
    for span in vi_spans:
        cur = [span[0]]
        for word in span[1:]:
            prev = cur[-1]
            pause = word["start"] - prev["end"]
            cur_dur = prev["end"] - cur[0]["start"]
            ends_punct = prev["word"].rstrip().endswith(_SPLIT_PUNCT_CHARS)
            if pause >= max_internal_pause or (ends_punct and cur_dur >= punct_min_duration):
                pause_chunks.append(cur)
                cur = [word]
            else:
                cur.append(word)
        if cur:
            pause_chunks.append(cur)

    # Step C: Recursively split chunks exceeding min(max_duration, target_chunk_sec) at best internal gap.
    cap_dur = min(max_duration, target_chunk_sec) if target_chunk_sec > 0 else max_duration
    final_chunks: list[list[dict[str, Any]]] = []
    for chunk in pause_chunks:
        final_chunks.extend(
            _recursive_split_word_chunk(
                chunk, min_duration=min_duration, max_duration=cap_dur
            )
        )

    out: list[dict[str, Any]] = []
    for chunk in final_chunks:
        raw_text = " ".join(w["word"] for w in chunk)
        norm_text = normalize_text(raw_text, lowercase=True, strip_punctuation=True)
        start = max(0.0, float(chunk[0]["start"]) - pad_sec)
        end = float(chunk[-1]["end"]) + pad_sec
        if video_duration is not None and video_duration > 0:
            end = min(end, float(video_duration))
        if end < start:
            end = start
        out.append(
            {
                "start": start,
                "end": end,
                "raw_start": float(chunk[0]["start"]),
                "raw_end": float(chunk[-1]["end"]),
                "text": norm_text,
            }
        )

    for idx in range(1, len(out)):
        prev = out[idx - 1]
        curr = out[idx]
        if prev["end"] > curr["start"]:
            mid = 0.5 * (prev["raw_end"] + curr["raw_start"])
            prev["end"] = max(prev["start"], mid)
            curr["start"] = min(curr["end"], mid)

    for item in out:
        item["duration"] = max(0.0, item["end"] - item["start"])
        item.pop("raw_start", None)
        item.pop("raw_end", None)
    return out


def has_scene_cut(
    frame_diffs: Sequence[float],
    *,
    spike_abs: float = 18.0,
    spike_ratio: float = 4.0,
    hard_abs: float = 28.0,
) -> bool:
    """Phát hiện đổi cảnh đột ngột từ chuỗi MAE giữa các frame liên tiếp."""
    if not frame_diffs:
        return False
    arr = np.asarray(frame_diffs, dtype=np.float32)
    max_diff = float(arr.max())
    if max_diff > hard_abs:
        return True
    med_diff = float(np.median(arr))
    return bool(max_diff > spike_abs and (max_diff / max(med_diff, 1.0)) > spike_ratio)


def read_sources_csv(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Sources CSV not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "url_or_path" not in reader.fieldnames or "speaker_id" not in reader.fieldnames:
            raise ValueError(
                f"{csv_path}: CSV must contain columns 'url_or_path' and 'speaker_id'"
            )
        rows: list[dict[str, str]] = []
        seen_keys: set[tuple[str, str]] = set()
        for row in reader:
            url_or_path = (row.get("url_or_path") or "").strip()
            speaker_id = (row.get("speaker_id") or "").strip()
            if not url_or_path or url_or_path.startswith("#"):
                continue
            if not speaker_id:
                raise ValueError(f"{csv_path}: empty speaker_id for {url_or_path!r}")
            norm_speaker = safe_filename_component(speaker_id)
            canonical_ref = _normalize_source_ref(url_or_path)
            dedup_key = (canonical_ref, norm_speaker)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            rows.append(
                {
                    "url_or_path": url_or_path,
                    "speaker_id": norm_speaker,
                    "note": (row.get("note") or "").strip(),
                }
            )
        return rows


def _download_or_resolve_video(
    url_or_path: str,
    speaker_id: str,
    raw_videos_dir: Path,
    min_height: int = 720,
    cookies_from_browser: str | None = None,
    cookies_file: str | None = None,
) -> Path:
    if not url_or_path.startswith(("http://", "https://")):
        local = Path(url_or_path)
        if not local.is_absolute():
            local = (REPO_ROOT / local).resolve()
        if not local.is_file():
            raise FileNotFoundError(f"Local video not found: {local}")
        return local

    raw_videos_dir.mkdir(parents=True, exist_ok=True)
    video_exts = {".mp4", ".mkv", ".webm", ".mov"}
    url_hash = hashlib.sha1(url_or_path.encode()).hexdigest()[:10]
    out_template = raw_videos_dir / f"{speaker_id}_{url_hash}.%(ext)s"
    expected_mp4 = raw_videos_dir / f"{speaker_id}_{url_hash}.mp4"
    existing_candidates: list[Path] = []
    if expected_mp4.is_file():
        existing_candidates.append(expected_mp4)
    else:
        existing_candidates = sorted(
            p
            for p in raw_videos_dir.glob(f"{speaker_id}_{url_hash}.*")
            if p.suffix.lower() in video_exts
            and not _YTDLP_INTERMEDIATE_RE.search(p.name)
            and p.is_file()
        )
    if existing_candidates:
        existing = existing_candidates[0]
        try:
            cached_height = _check_video_height(existing)
        except Exception:  # noqa: BLE001 - corrupt cached file should be re-downloaded
            cached_height = 0
        if cached_height >= min_height:
            return existing
        existing.unlink(missing_ok=True)

    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "Thiếu `yt-dlp`. Cài đặt bằng: python -m pip install yt-dlp"
        ) from exc

    has_ffmpeg = shutil.which("ffmpeg") is not None
    if has_ffmpeg:
        # Dùng format không khóa container (`bv*+ba`) vì merge_output_format sẽ đóng gói sang mp4.
        fmt = (
            f"bv*[height>={min_height}][height<=720]+ba/"
            f"bv*[height>={min_height}]+ba/"
            f"b[height>={min_height}]"
        )
    else:
        # Không có ffmpeg thì không thể ghép bv*+ba; dùng luồng progressive đơn.
        fmt = f"b[height>={min_height}][height<=720]/b[height>={min_height}]/b"
    has_cookies = bool(cookies_from_browser or cookies_file)
    if has_cookies:
        client_strategies: list[tuple[dict[str, Any], bool]] = [
            ({}, True),
            ({"youtube": {"player_client": ["tv_simply", "web"]}}, True),
            ({"youtube": {"player_client": ["android", "web"]}}, False),
        ]
    else:
        client_strategies = [
            ({}, False),
            ({"youtube": {"player_client": ["android", "web"]}}, False),
            ({"youtube": {"player_client": ["tv_embedded", "web"]}}, False),
        ]

    last_err: Exception | None = None
    for extractor_args, use_cookies in client_strategies:
        # Dọn file tải dở (.part/.ytdl) và file trung gian (.fNNN.*) trước khi thử client khác.
        for leftover in raw_videos_dir.glob(f"{speaker_id}_{url_hash}.*"):
            if leftover.suffix.lower() not in video_exts or _YTDLP_INTERMEDIATE_RE.search(leftover.name):
                leftover.unlink(missing_ok=True)

        ydl_opts: dict[str, Any] = {
            "format": fmt,
            "outtmpl": str(out_template),
            "cachedir": False,
            "retries": 3,
            "fragment_retries": 3,
            "concurrent_fragment_downloads": 1,
            "quiet": True,
            "no_warnings": True,
        }
        if has_ffmpeg:
            ydl_opts["merge_output_format"] = "mp4"
        if extractor_args:
            ydl_opts["extractor_args"] = extractor_args
        if shutil.which("node") is not None:
            ydl_opts["js_runtimes"] = {"node": {}}
        if use_cookies and cookies_from_browser:
            ydl_opts["cookiesfrombrowser"] = (cookies_from_browser,)
        if use_cookies and cookies_file:
            ydl_opts["cookiefile"] = cookies_file

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url_or_path])
            if expected_mp4.is_file():
                return expected_mp4
            candidates = sorted(
                p
                for p in raw_videos_dir.glob(f"{speaker_id}_{url_hash}.*")
                if p.suffix.lower() in video_exts
                and not _YTDLP_INTERMEDIATE_RE.search(p.name)
                and p.is_file()
            )
            if candidates:
                return candidates[0]
        except Exception as exc:  # noqa: BLE001 - retry with next YouTube client strategy
            last_err = exc

    raise RuntimeError(
        f"yt-dlp failed to download {url_or_path}: {last_err or 'no output file'}"
    )


def _check_video_height(video_path: Path) -> int:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return height


def is_single_continuous_face_sequence(
    frame_boxes: list[list[tuple[int, int, int, int]]],
    frame_width: int,
    frame_height: int,
    *,
    max_center_jump_ratio: float = 0.25,
) -> tuple[bool, str]:
    """Kiểm tra chuỗi hộp mặt theo frame: chỉ có đúng 1 người và không bị nhảy/cắt góc giữa chừng."""
    prev_center: tuple[float, float] | None = None
    diag = max(1.0, float((frame_width ** 2 + frame_height ** 2) ** 0.5))

    for boxes in frame_boxes:
        if len(boxes) > 1:
            return False, "multi_face_frame"
        if len(boxes) == 1:
            x, y, w, h = boxes[0]
            cx = x + 0.5 * w
            cy = y + 0.5 * h
            if prev_center is not None:
                jump = ((cx - prev_center[0]) ** 2 + (cy - prev_center[1]) ** 2) ** 0.5 / diag
                if jump > max_center_jump_ratio:
                    return False, "camera_cut_or_face_jump"
            prev_center = (cx, cy)

    if prev_center is None:
        return False, "no_frontal_face"
    return True, "ok"


def _check_clip_single_frontal_face(
    clip_path: Path,
    *,
    sample_stride: int = 5,
    max_detect_width: int = 480,
    max_center_jump_ratio: float = 0.25,
    scene_cut_spike_abs: float = 18.0,
    scene_cut_spike_ratio: float = 4.0,
    scene_cut_hard_abs: float = 28.0,
) -> tuple[bool, str]:
    """Quét nhanh đổi cảnh (160x90 mỗi frame) và đơn người chính diện (<= 480px)."""
    import cv2

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    classifier = cv2.CascadeClassifier(str(cascade_path))
    if classifier.empty():
        raise RuntimeError(f"Failed to load OpenCV Haar cascade: {cascade_path}")

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return False, "unreadable_clip"

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1)
    scale = min(1.0, float(max_detect_width) / max(orig_w, 1))
    det_w = max(1, round(orig_w * scale))
    det_h = max(1, round(orig_h * scale))

    frame_boxes: list[list[tuple[int, int, int, int]]] = []
    scene_diffs: list[float] = []
    prev_small_gray: np.ndarray | None = None
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev_small_gray is not None:
                scene_diffs.append(float(np.abs(small_gray - prev_small_gray).mean()))
            prev_small_gray = small_gray

            if idx % max(1, sample_stride) == 0:
                if scale < 1.0:
                    det_frame = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_AREA)
                else:
                    det_frame = frame
                gray = cv2.cvtColor(det_frame, cv2.COLOR_BGR2GRAY)
                min_side = max(24, min(det_w, det_h) // 10)
                detected = classifier.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side)
                )
                boxes = [tuple(int(v) for v in box) for box in detected] if len(detected) > 0 else []
                frame_boxes.append(boxes)
            idx += 1
    finally:
        cap.release()

    if has_scene_cut(
        scene_diffs,
        spike_abs=scene_cut_spike_abs,
        spike_ratio=scene_cut_spike_ratio,
        hard_abs=scene_cut_hard_abs,
    ):
        return False, "scene_cut"

    return is_single_continuous_face_sequence(
        frame_boxes,
        det_w,
        det_h,
        max_center_jump_ratio=max_center_jump_ratio,
    )


def _cut_clip(
    src_video: Path,
    dst_clip: Path,
    start_sec: float,
    end_sec: float,
    target_fps: float = DEFAULT_TARGET_FPS,
    max_clip_height: int = 720,
) -> Path:
    dst_clip.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.0, end_sec - start_sec)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        # Scale xuống tối đa 720p (giữ nguyên nếu <= 720p) để cắt & trích ROI nhanh hơn >2x.
        vf = f"scale=-2:'min({max_clip_height},ih)'"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{start_sec:.3f}",
            "-i",
            str(src_video),
            "-t",
            f"{duration:.3f}",
            "-an",
            "-vf",
            vf,
            "-r",
            f"{target_fps:g}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "20",
            str(dst_clip),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return dst_clip

    import cv2

    cap = cv2.VideoCapture(str(src_video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for cutting: {src_video}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or target_fps)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, float(max_clip_height) / max(height, 1))
    out_w = max(2, (round(width * scale) // 2) * 2)
    out_h = max(2, (round(height * scale) // 2) * 2)
    cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dst_clip), fourcc, src_fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open VideoWriter for clip: {dst_clip}")
    end_ms = end_sec * 1000.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if pos_ms > end_ms:
                break
            if scale < 1.0:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            writer.write(frame)
    finally:
        writer.release()
        cap.release()
    return dst_clip


def _save_npy_atomic(target: Path, arr: np.ndarray) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".tmp")
    with tmp_path.open("wb") as handle:
        np.save(handle, np.ascontiguousarray(arr, dtype=np.uint8), allow_pickle=False)
    tmp_path.replace(target)


def _read_existing_roi_frames(roi_path: Path) -> int | None:
    if not roi_path.is_file():
        return None
    try:
        arr = np.load(roi_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError):
        return None
    if arr.ndim != 3 or arr.dtype != np.uint8 or arr.shape[0] <= 0 or arr.shape[1:] != DEFAULT_ROI_SIZE:
        return None
    return int(arr.shape[0])


def _decode_audio_16k(video_path: Path) -> np.ndarray:
    """Giải mã âm thanh 16kHz mono float32 (tránh lỗi `metadata_errors` của PyAV 19 + faster-whisper)."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()

    import av

    resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
    chunks: list[np.ndarray] = []
    with av.open(str(video_path), mode="r") as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1).astype(np.float32, copy=False))
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            chunks.append(arr.reshape(-1).astype(np.float32, copy=False))
    if not chunks:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(chunks)


def _transcribe_segments_cached(
    video_path: Path,
    cache_path: Path,
    *,
    whisper_model: Any,
    whisper_model_name: str,
    beam_size: int,
    min_duration: float,
    max_duration: float,
    min_avg_logprob: float,
    max_no_speech_prob: float,
    filter_non_vi: bool,
    max_no_speech_prob_confident: float = 0.85,
    confident_logprob: float = -0.25,
    filter_hallucinations: bool = True,
    min_wps: float = 1.5,
    max_wps: float = 6.5,
    max_internal_pause: float = 0.25,
    target_chunk_sec: float = 3.0,
    word_timestamps: bool = True,
    condition_on_previous_text: bool = False,
    batch_size: int = 8,
    video_identity: str | None = None,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    vid_id = video_identity or str(video_path.resolve())
    cache_meta = {
        "cache_version": _PIPELINE_VERSION,
        "video": vid_id,
        "whisper_model": whisper_model_name,
        "beam_size": beam_size,
        "batch_size": batch_size,
        "temperature": 0.0,
        "min_duration": min_duration,
        "max_duration": max_duration,
        "min_avg_logprob": min_avg_logprob,
        "max_no_speech_prob": max_no_speech_prob,
        "max_no_speech_prob_confident": max_no_speech_prob_confident,
        "confident_logprob": confident_logprob,
        "filter_hallucinations": filter_hallucinations,
        "filter_non_vi": filter_non_vi,
        "drop_non_vi_words": filter_non_vi,
        "word_timestamps": word_timestamps,
        "condition_on_previous_text": condition_on_previous_text,
        "min_wps": min_wps,
        "max_wps": max_wps,
        "max_internal_pause": max_internal_pause,
        "target_chunk_sec": target_chunk_sec,
    }
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("meta") == cache_meta:
                print(f"  [Cache] Loaded {len(cached['segments'])} segments from {cache_path.name}", flush=True)
                return cached["segments"], Counter(cached.get("rejected", {}))
        except (OSError, ValueError, KeyError):
            pass

    raw_cache_path = cache_path.with_name(f"{cache_path.stem.removesuffix('_segments')}_raw_words.json")
    raw_meta = {
        "video": vid_id,
        "whisper_model": whisper_model_name,
        "beam_size": beam_size,
        "batch_size": batch_size,
        "temperature": 0.0,
        "word_timestamps": word_timestamps,
        "condition_on_previous_text": condition_on_previous_text,
    }
    raw_segments: list[dict[str, Any]] | None = None
    video_duration: float | None = None
    if raw_cache_path.is_file():
        try:
            cached_raw = json.loads(raw_cache_path.read_text(encoding="utf-8"))
            if cached_raw.get("meta") == raw_meta and isinstance(cached_raw.get("segments"), list):
                raw_segments = cached_raw["segments"]
                vd = cached_raw.get("video_duration")
                video_duration = float(vd) if vd is not None else None
                print(f"  [RawCache] Loaded {len(raw_segments)} raw Whisper segments from {raw_cache_path.name}", flush=True)
        except (OSError, ValueError, KeyError, TypeError):
            raw_segments = None

    if raw_segments is None:
        t0 = time.perf_counter()
        audio_16k = _decode_audio_16k(video_path)
        video_duration = float(len(audio_16k)) / 16000.0 if len(audio_16k) > 0 else None
        is_batched = hasattr(whisper_model, "forward")
        if is_batched:
            segments_iter, _ = whisper_model.transcribe(
                audio_16k,
                language="vi",
                beam_size=beam_size,
                batch_size=batch_size,
                temperature=0.0,
                without_timestamps=True,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 400},
                word_timestamps=word_timestamps,
            )
        else:
            segments_iter, _ = whisper_model.transcribe(
                audio_16k,
                language="vi",
                beam_size=beam_size,
                temperature=0.0,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 400},
                word_timestamps=word_timestamps,
                condition_on_previous_text=condition_on_previous_text,
            )

        raw_segments = []
        for seg in segments_iter:
            if len(raw_segments) > 0 and len(raw_segments) % 200 == 0:
                print(f"  [ASR] Transcribed {len(raw_segments)} raw segments ({time.perf_counter() - t0:.0f}s)...", flush=True)
            seg_words = getattr(seg, "words", None) if word_timestamps else None
            word_dicts: list[dict[str, Any]] = []
            if seg_words:
                for w in seg_words:
                    norm_w = _normalize_word_entry(w)
                    if norm_w is not None:
                        word_dicts.append(norm_w)
            raw_segments.append(
                {
                    "start": round(float(seg.start), 3),
                    "end": round(float(seg.end), 3),
                    "text": str(seg.text),
                    "avg_logprob": round(float(seg.avg_logprob), 4),
                    "no_speech_prob": round(float(seg.no_speech_prob), 4),
                    "words": word_dicts,
                }
            )
        raw_cache_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(
            raw_cache_path,
            {"meta": raw_meta, "video_duration": video_duration, "segments": raw_segments},
        )
        print(f"  [ASR] Saved {len(raw_segments)} raw segments to {raw_cache_path.name} ({time.perf_counter() - t0:.0f}s)", flush=True)

    accepted: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()

    for seg in raw_segments:
        if filter_hallucinations and is_whisper_hallucination(seg.get("text", "")):
            rejected["hallucination"] += 1
            continue
        seg_avg_lp = float(seg["avg_logprob"])
        seg_no_speech = float(seg["no_speech_prob"])
        seg_words = seg.get("words") if word_timestamps else None
        if seg_words:
            candidates = split_whisper_words_to_segments(
                seg_words,
                min_duration=min_duration,
                max_duration=max_duration,
                max_internal_pause=max_internal_pause,
                target_chunk_sec=target_chunk_sec,
                drop_non_vi_words=filter_non_vi,
                video_duration=video_duration,
            )
        else:
            candidates = [
                {
                    "start": float(seg["start"]),
                    "end": float(seg["end"]),
                    "duration": float(seg["end"] - seg["start"]),
                    "text": normalize_text(seg["text"], lowercase=True, strip_punctuation=True),
                }
            ]

        for cand in candidates:
            dur = float(cand["duration"])
            if dur < min_duration or dur > max_duration:
                rejected["duration_out_of_bounds"] += 1
                continue
            is_low_conf = (
                seg_avg_lp < min_avg_logprob
                or seg_no_speech > max_no_speech_prob_confident
                or (seg_no_speech > max_no_speech_prob and seg_avg_lp < confident_logprob)
            )
            if is_low_conf:
                rejected["low_confidence"] += 1
                continue
            text = cand["text"]
            if not text:
                rejected["empty_transcript"] += 1
                continue
            if filter_hallucinations and is_whisper_hallucination(text):
                rejected["hallucination"] += 1
                continue
            if filter_non_vi and not is_clean_vietnamese_transcript(text):
                rejected["non_vietnamese"] += 1
                continue
            wps = len(text.split()) / max(dur, 1e-6)
            if wps < min_wps or wps > max_wps:
                rejected["speech_rate_out_of_bounds"] += 1
                continue
            accepted.append(
                {
                    "start": round(float(cand["start"]), 3),
                    "end": round(float(cand["end"]), 3),
                    "duration": round(dur, 3),
                    "transcript": text,
                    "avg_logprob": round(seg_avg_lp, 4),
                    "wps": round(wps, 3),
                }
            )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(cache_path, {"meta": cache_meta, "segments": accepted, "rejected": dict(rejected)})
    return accepted, rejected


def _process_single_segment(
    *,
    video_path: Path,
    speaker_id: str,
    clip_id: str,
    seg: dict[str, Any],
    clip_path: Path,
    roi_path: Path,
    allow_multi_face: bool,
    max_face_jump: float,
    max_missing_face_ratio: float,
    detector: str = "mediapipe",
    max_mouth_box_jump: float = 0.22,
    max_roi_diff: float = 22.0,
    max_roi_diff_ratio: float = 3.5,
    hard_roi_diff: float = 32.0,
    min_frame_std: float = 12.0,
    min_mar_std: float = 0.022,
    min_mar_range: float = 0.06,
    resume: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    seg_meta = {
        "pipeline_version": _PIPELINE_VERSION,
        "start": round(float(seg["start"]), 3),
        "end": round(float(seg["end"]), 3),
        "transcript": seg["transcript"],
        "allow_multi_face": bool(allow_multi_face),
        "max_face_jump": float(max_face_jump),
        "max_missing_face_ratio": float(max_missing_face_ratio),
        "detector": detector,
        "max_mouth_box_jump": float(max_mouth_box_jump),
        "max_roi_diff": float(max_roi_diff),
        "max_roi_diff_ratio": float(max_roi_diff_ratio),
        "hard_roi_diff": float(hard_roi_diff),
        "min_frame_std": float(min_frame_std),
        "min_mar_std": float(min_mar_std),
        "min_mar_range": float(min_mar_range),
    }
    meta_path = roi_path.with_suffix(".json")

    if resume and clip_path.is_file() and meta_path.is_file():
        existing_frames = _read_existing_roi_frames(roi_path)
        meta_matches = False
        try:
            meta_matches = json.loads(meta_path.read_text(encoding="utf-8")) == seg_meta
        except (OSError, ValueError):
            meta_matches = False
        if existing_frames is not None and meta_matches:
            duration_sec = round(existing_frames / DEFAULT_TARGET_FPS, 3)
            rel_video = _format_manifest_path(clip_path)
            rel_roi = _format_manifest_path(roi_path)
            return (
                {
                    "id": clip_id,
                    "video_path": rel_video,
                    "roi_path": rel_roi,
                    "num_frames": existing_frames,
                    "duration_sec": duration_sec,
                    "speaker_id": speaker_id,
                    "transcript": seg["transcript"],
                    "split": "train",
                },
                None,
            )

    def _reject(reason: str) -> tuple[None, str]:
        clip_path.unlink(missing_ok=True)
        roi_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        return None, reason

    _cut_clip(video_path, clip_path, seg["start"], seg["end"])
    if not allow_multi_face:
        ok_face, reason = _check_clip_single_frontal_face(
            clip_path, max_center_jump_ratio=max_face_jump
        )
        if not ok_face:
            return _reject(reason)

    roi, meta = extract_mouth_roi_from_video(
        clip_path,
        target_fps=DEFAULT_TARGET_FPS,
        roi_size=DEFAULT_ROI_SIZE,
        precropped_lip_roi=False,
        detector=detector,
    )
    if meta.get("edge_missing_face", False):
        return _reject("edge_missing_face")

    missing_ratio = float(meta.get("missing_face_ratio", 1.0))
    if missing_ratio >= max_missing_face_ratio or roi.shape[0] <= 0:
        return _reject("high_missing_face_ratio")

    if float(meta.get("min_frame_std", 255.0)) < min_frame_std:
        return _reject("flat_or_blank_frame")

    max_box_jump = float(meta.get("max_box_jump_ratio", 0.0))
    max_r_diff = float(meta.get("max_roi_frame_diff", 0.0))
    r_spike = float(meta.get("roi_diff_spike_ratio", 0.0))
    if (
        max_box_jump > max_mouth_box_jump
        or max_r_diff > hard_roi_diff
        or (max_r_diff > max_roi_diff and r_spike > max_roi_diff_ratio)
    ):
        return _reject("roi_jump_or_slip")

    mar_std = meta.get("mar_std")
    if mar_std is not None and min_mar_std > 0:
        mar_range = float(meta.get("mar_p95_p05") or 0.0)
        if float(mar_std) < min_mar_std or mar_range < min_mar_range:
            return _reject("closed_or_static_mouth")

    _save_npy_atomic(roi_path, roi)
    write_json(meta_path, seg_meta)
    num_frames = int(roi.shape[0])
    duration_sec = round(num_frames / DEFAULT_TARGET_FPS, 3)
    rel_video = _format_manifest_path(clip_path)
    rel_roi = _format_manifest_path(roi_path)
    return (
        {
            "id": clip_id,
            "video_path": rel_video,
            "roi_path": rel_roi,
            "num_frames": num_frames,
            "duration_sec": duration_sec,
            "speaker_id": speaker_id,
            "transcript": seg["transcript"],
            "split": "train",
        },
        None,
    )


def _source_cache_key(url_or_path: str, speaker_id: str) -> str:
    canonical_ref = _normalize_source_ref(url_or_path)
    url_hash = hashlib.sha1(canonical_ref.encode()).hexdigest()[:10]
    return f"{speaker_id}_{url_hash}"


def _write_progress_outputs(
    out_manifest: Path,
    manifest_rows: list[dict[str, Any]],
    speaker_sec: defaultdict[str, float],
    rejected_counts: Counter[str],
) -> dict[str, Any]:
    if manifest_rows or not out_manifest.is_file():
        write_manifest_tsv_rows(out_manifest, MANIFEST_COLUMNS, manifest_rows)
    else:
        print(
            f"[Source2] [Warn] No valid clips collected; preserving existing manifest {out_manifest}",
            flush=True,
        )
    total_hours = sum(speaker_sec.values()) / 3600.0
    n_clips = len(manifest_rows)
    if n_clips > 0:
        m25_ratio = sum(1 for r in manifest_rows if int(r["num_frames"]) % 25 == 0) / n_clips
        mean_dur = sum(float(r["duration_sec"]) for r in manifest_rows) / n_clips
        mean_wps = sum(
            len(str(r["transcript"]).split()) / max(float(r["duration_sec"]), 1e-6)
            for r in manifest_rows
        ) / n_clips
    else:
        m25_ratio = 0.0
        mean_dur = 0.0
        mean_wps = 0.0
    summary = {
        "pipeline_version": _PIPELINE_VERSION,
        "total_clips": n_clips,
        "total_hours": round(total_hours, 4),
        "target_hours_met": total_hours >= 4.0,
        "multiple_of_25_frames_ratio": round(m25_ratio, 4),
        "mean_duration_sec": round(mean_dur, 3),
        "mean_wps": round(mean_wps, 3),
        "speakers": {k: round(v / 3600.0, 4) for k, v in sorted(speaker_sec.items())},
        "rejected": dict(rejected_counts),
        "manifest": str(out_manifest),
    }
    write_json(out_manifest.with_name(f"{out_manifest.stem}_summary.json"), summary)
    return summary


def _export_audio_qa_clips(
    manifest_rows: Sequence[dict[str, Any]],
    source_videos_by_id: dict[str, Path],
    out_dir: Path,
    *,
    num_clips: int,
    seed: int = 42,
) -> Path | None:
    """Cắt N clip mẫu GIỮ ÂM THANH từ video gốc để nghe kiểm chứng thủ công (không đưa vào train)."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if num_clips <= 0 or not manifest_rows or ffmpeg_bin is None:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.mp4"):
        stale.unlink(missing_ok=True)

    by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in manifest_rows:
        if row["id"] in source_videos_by_id:
            by_spk[row["speaker_id"]].append(row)
    if not by_spk:
        return None

    rng = random.Random(seed)
    speakers = sorted(by_spk.keys())
    for spk in speakers:
        rng.shuffle(by_spk[spk])

    selected: list[dict[str, Any]] = []
    round_idx = 0
    while len(selected) < num_clips:
        added_any = False
        for spk in speakers:
            bucket = by_spk[spk]
            if round_idx < len(bucket):
                selected.append(bucket[round_idx])
                added_any = True
                if len(selected) >= num_clips:
                    break
        if not added_any:
            break
        round_idx += 1

    qa_tsv = out_dir / "audio_qa_manifest.tsv"
    qa_fields = ["id", "speaker_id", "qa_video", "start_sec", "end_sec", "duration_sec", "transcript"]
    qa_rows: list[dict[str, Any]] = []
    for row in selected:
        src_video = source_videos_by_id[row["id"]]
        meta_path = _resolve_manifest_path(row["roi_path"]).with_suffix(".json")
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        start_sec = float(meta["start"])
        end_sec = float(meta["end"])
        duration = max(0.0, end_sec - start_sec)
        dst = out_dir / f"{row['id']}.mp4"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{start_sec:.3f}",
            "-i",
            str(src_video),
            "-t",
            f"{duration:.3f}",
            "-vf",
            "scale=-2:'min(480,ih)'",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            str(dst),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        qa_rows.append(
            {
                "id": row["id"],
                "speaker_id": row["speaker_id"],
                "qa_video": _format_manifest_path(dst),
                "start_sec": round(start_sec, 3),
                "end_sec": round(end_sec, 3),
                "duration_sec": row["duration_sec"],
                "transcript": row["transcript"],
            }
        )

    write_manifest_tsv_rows(qa_tsv, qa_fields, qa_rows)
    print(f"[Source2] Exported {len(qa_rows)} audio QA clips to {out_dir}", flush=True)
    return qa_tsv


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Source 2 public frontal videos (>=720p) for VSR-VN."
    )
    parser.add_argument(
        "--sources",
        type=str,
        default="data/raw/source2/sources_tv2.csv",
        help="Path to CSV with columns: url_or_path, speaker_id.",
    )
    parser.add_argument(
        "--out-manifest",
        type=str,
        default="data/manifests/source2_tv2.tsv",
        help="Output 8-column manifest TSV path.",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data/raw/source2",
        help="Directory for downloaded videos, ASR cache, and cut clips.",
    )
    parser.add_argument(
        "--roi-dir",
        type=str,
        default="data/processed/roi/source2/train",
        help="Directory for extracted (T, 96, 96) .npy ROI files.",
    )
    parser.add_argument(
        "--whisper-model",
        type=str,
        default="large-v3",
        help="faster-whisper model name/path (e.g. large-v3, medium).",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="Whisper beam size (default: 5 for accurate Vietnamese ASR & timestamps).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="BatchedInferencePipeline batch size for faster GPU ASR (<=1 disables batching).",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel CPU workers for cutting & ROI extraction.")
    parser.add_argument(
        "--target-hours",
        type=float,
        default=4.2,
        help="Stop early once clean hours reach this target (0 = process all videos).",
    )
    parser.add_argument("--no-resume", action="store_true", help="Re-cut and re-extract existing clips/ROIs.")
    parser.add_argument("--min-height", type=int, default=720)
    parser.add_argument("--min-duration", type=float, default=0.6)
    parser.add_argument("--max-duration", type=float, default=8.0)
    parser.add_argument("--min-avg-logprob", type=float, default=-0.4)
    parser.add_argument("--max-no-speech-prob", type=float, default=0.4)
    parser.add_argument(
        "--max-no-speech-prob-confident",
        type=float,
        default=0.85,
        help="Allow archival speech with avg_logprob >= --confident-logprob up to this no_speech_prob.",
    )
    parser.add_argument(
        "--confident-logprob",
        type=float,
        default=-0.25,
        help="avg_logprob threshold qualifying a segment as confident speech despite moderate no_speech_prob.",
    )
    parser.add_argument("--min-wps", type=float, default=1.5, help="Min words/second for ASR sanity filter.")
    parser.add_argument("--max-wps", type=float, default=6.5, help="Max words/second for ASR sanity filter.")
    parser.add_argument(
        "--max-internal-pause",
        type=float,
        default=0.25,
        help="Split Whisper word chunks on pauses >= this duration (seconds).",
    )
    parser.add_argument(
        "--target-chunk-sec",
        type=float,
        default=3.0,
        help="Target max duration for short-phrase splitting (improves single-shot yield on podcasts).",
    )
    parser.add_argument("--max-missing-face-ratio", type=float, default=0.05)
    parser.add_argument(
        "--max-face-jump",
        type=float,
        default=0.25,
        help="Max normalized face-center jump between sampled frames (rejects camera cuts).",
    )
    parser.add_argument(
        "--max-mouth-box-jump",
        type=float,
        default=0.22,
        help="Max normalized frame-to-frame mouth box jump ratio from MediaPipe.",
    )
    parser.add_argument("--max-roi-diff", type=float, default=22.0)
    parser.add_argument("--max-roi-diff-ratio", type=float, default=3.5)
    parser.add_argument("--hard-roi-diff", type=float, default=32.0)
    parser.add_argument("--min-frame-std", type=float, default=12.0)
    parser.add_argument(
        "--min-mar-std",
        type=float,
        default=0.022,
        help="Min MAR std over valid MediaPipe frames (rejects closed/static listener clips).",
    )
    parser.add_argument(
        "--min-mar-range",
        type=float,
        default=0.06,
        help="Min MAR (p95 - p5) over valid MediaPipe frames.",
    )
    parser.add_argument(
        "--export-audio-qa",
        type=int,
        default=0,
        help="Export N stratified random clips WITH audio for manual spot-check (0 = disabled).",
    )
    parser.add_argument(
        "--allow-multi-face",
        action="store_true",
        help="Allow wide-shot frames with >=2 faces (disabled by default).",
    )
    parser.add_argument(
        "--detector",
        choices=("auto", "mediapipe", "opencv", "heuristic"),
        default="mediapipe",
        help="Face/mouth detector backend for ROI extraction (default: mediapipe).",
    )
    parser.add_argument("--no-filter-non-vi", action="store_true")
    parser.add_argument(
        "--cookies-from-browser",
        type=str,
        default=None,
        help="Optional browser name for yt-dlp cookies (e.g. edge, chrome, firefox).",
    )
    parser.add_argument(
        "--cookies",
        type=str,
        default=None,
        help="Optional path to Netscape cookies.txt for yt-dlp.",
    )
    return parser.parse_args(argv)


def _validate_mediapipe_available() -> None:
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            "Thiếu `mediapipe` cho --detector mediapipe. Cài bằng: python -m pip install mediapipe"
        ) from exc
    has_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
    has_tasks = hasattr(mp, "tasks")
    if not (has_solutions or has_tasks):
        raise RuntimeError(
            "Phiên bản `mediapipe` hiện tại không có `mp.solutions.face_mesh` hoặc `mp.tasks`. "
            "Hãy cài lại `mediapipe` hoặc truyền --detector auto / opencv."
        )


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    sources_path = _resolve_path_from_repo(args.sources)
    sources = read_sources_csv(sources_path)
    if not sources:
        raise ValueError(f"No active sources found in {args.sources}")

    if not args.allow_multi_face:
        import cv2

        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if cv2.CascadeClassifier(str(cascade_path)).empty():
            raise RuntimeError(f"Failed to load OpenCV Haar cascade: {cascade_path}")

    if args.detector == "mediapipe":
        _validate_mediapipe_available()

    import torch
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    print(
        f"[Source2] Loading faster-whisper ({args.whisper_model}) on {device} ({compute_type}) "
        f"| batch_size={args.batch_size} | workers={args.workers} | target_hours={args.target_hours}",
        flush=True,
    )
    base_whisper_model = WhisperModel(args.whisper_model, device=device, compute_type=compute_type)
    whisper_model: Any = (
        BatchedInferencePipeline(model=base_whisper_model)
        if args.batch_size > 1
        else base_whisper_model
    )

    raw_dir = _resolve_path_from_repo(args.raw_dir)
    raw_videos_dir = raw_dir / "videos"
    cache_dir = raw_dir / "cache"
    clips_dir = raw_dir / "clips"
    roi_root = _resolve_path_from_repo(args.roi_dir)
    out_manifest = _resolve_path_from_repo(args.out_manifest)

    manifest_rows: list[dict[str, Any]] = []
    source_videos_by_id: dict[str, Path] = {}
    rejected_counts: Counter[str] = Counter()
    speaker_sec: defaultdict[str, float] = defaultdict(float)
    resume = not args.no_resume
    processed_cache_keys: set[str] = set()

    for src_idx, src in enumerate(sources, start=1):
        current_hours = sum(speaker_sec.values()) / 3600.0
        if args.target_hours > 0 and current_hours >= args.target_hours:
            print(
                f"[Source2] Reached target {current_hours:.2f}h >= {args.target_hours:.2f}h. Stopping early.",
                flush=True,
            )
            break

        speaker_id = src["speaker_id"]
        canonical_ref = _normalize_source_ref(src["url_or_path"])
        is_url = src["url_or_path"].startswith(("http://", "https://"))
        cache_key = _source_cache_key(canonical_ref, speaker_id)
        if cache_key in processed_cache_keys:
            continue
        processed_cache_keys.add(cache_key)

        done_cache_path = cache_dir / f"{cache_key}_done.json"
        done_meta = {
            "pipeline_version": _PIPELINE_VERSION,
            "speaker_id": speaker_id,
            "url_or_path": canonical_ref,
            "whisper_model": args.whisper_model,
            "beam_size": args.beam_size,
            "batch_size": args.batch_size,
            "temperature": 0.0,
            "min_height": args.min_height,
            "min_duration": args.min_duration,
            "max_duration": args.max_duration,
            "min_avg_logprob": args.min_avg_logprob,
            "max_no_speech_prob": args.max_no_speech_prob,
            "max_no_speech_prob_confident": args.max_no_speech_prob_confident,
            "confident_logprob": args.confident_logprob,
            "filter_hallucinations": True,
            "min_wps": args.min_wps,
            "max_wps": args.max_wps,
            "max_internal_pause": args.max_internal_pause,
            "target_chunk_sec": args.target_chunk_sec,
            "word_timestamps": True,
            "condition_on_previous_text": False,
            "filter_non_vi": not args.no_filter_non_vi,
            "drop_non_vi_words": not args.no_filter_non_vi,
            "allow_multi_face": args.allow_multi_face,
            "max_face_jump": args.max_face_jump,
            "max_missing_face_ratio": args.max_missing_face_ratio,
            "detector": args.detector,
            "max_mouth_box_jump": args.max_mouth_box_jump,
            "max_roi_diff": args.max_roi_diff,
            "max_roi_diff_ratio": args.max_roi_diff_ratio,
            "hard_roi_diff": args.hard_roi_diff,
            "min_frame_std": args.min_frame_std,
            "min_mar_std": args.min_mar_std,
            "min_mar_range": args.min_mar_range,
            "roi_dir": str(roi_root),
            "clips_dir": str(clips_dir),
        }

        if resume and done_cache_path.is_file():
            try:
                cached_done = json.loads(done_cache_path.read_text(encoding="utf-8"))
                cached_rows = cached_done.get("rows", [])
                if cached_done.get("meta") == done_meta and all(
                    _resolve_manifest_path(r["roi_path"]).is_file() for r in cached_rows
                ):
                    manifest_rows.extend(cached_rows)
                    if args.export_audio_qa > 0:
                        cached_vid = Path(cached_done.get("video_path", ""))
                        if cached_vid.is_file():
                            for r in cached_rows:
                                source_videos_by_id[r["id"]] = cached_vid
                    for r in cached_rows:
                        speaker_sec[speaker_id] += float(r["duration_sec"])
                    rejected_counts.update(cached_done.get("rejected", {}))
                    vid_h = sum(float(r["duration_sec"]) for r in cached_rows) / 3600.0
                    print(
                        f"[{src_idx}/{len(sources)}] [DoneCache] Skipped {speaker_id} "
                        f"({len(cached_rows)} clips, {vid_h:.2f}h)",
                        flush=True,
                    )
                    continue
            except (OSError, ValueError, KeyError, TypeError):
                pass

        print(f"[{src_idx}/{len(sources)}] Processing {speaker_id}: {src['url_or_path']}", flush=True)
        try:
            video_path = _download_or_resolve_video(
                src["url_or_path"],
                speaker_id,
                raw_videos_dir,
                min_height=args.min_height,
                cookies_from_browser=args.cookies_from_browser,
                cookies_file=args.cookies,
            )
        except Exception as exc:  # noqa: BLE001 - skip failed URL and continue batch
            print(f"  [Skip] Download failed for {speaker_id}: {exc}", flush=True)
            rejected_counts["download_failed"] += 1
            continue

        try:
            height = _check_video_height(video_path)
        except Exception as exc:  # noqa: BLE001 - skip unreadable video and continue batch
            print(f"  [Skip] Cannot inspect video for {speaker_id}: {exc}", flush=True)
            if is_url:
                video_path.unlink(missing_ok=True)
            rejected_counts["video_open_failed"] += 1
            continue

        if height < args.min_height:
            print(f"  [Skip] Resolution height={height} < {args.min_height}p", flush=True)
            if is_url:
                video_path.unlink(missing_ok=True)
            rejected_counts["low_resolution"] += 1
            continue

        vid_identity = _video_identity(video_path, src["url_or_path"])
        vid_tag = hashlib.sha1(vid_identity.encode()).hexdigest()[:6]
        cache_path = cache_dir / f"{speaker_id}_{vid_tag}_segments.json"
        try:
            segments, seg_rejected = _transcribe_segments_cached(
                video_path,
                cache_path,
                whisper_model=whisper_model,
                whisper_model_name=args.whisper_model,
                beam_size=args.beam_size,
                min_duration=args.min_duration,
                max_duration=args.max_duration,
                min_avg_logprob=args.min_avg_logprob,
                max_no_speech_prob=args.max_no_speech_prob,
                max_no_speech_prob_confident=args.max_no_speech_prob_confident,
                confident_logprob=args.confident_logprob,
                filter_hallucinations=True,
                filter_non_vi=not args.no_filter_non_vi,
                min_wps=args.min_wps,
                max_wps=args.max_wps,
                max_internal_pause=args.max_internal_pause,
                target_chunk_sec=args.target_chunk_sec,
                word_timestamps=True,
                condition_on_previous_text=False,
                batch_size=args.batch_size,
                video_identity=vid_identity,
            )
        except Exception as exc:  # noqa: BLE001 - skip video with failed audio/ASR and continue batch
            print(f"  [Skip] ASR failed for {speaker_id}: {exc}", flush=True)
            rejected_counts["asr_failed"] += 1
            continue

        rejected_counts.update(seg_rejected)
        print(f"  Found {len(segments)} candidate segments after VAD/ASR filter.", flush=True)

        t_vid = time.perf_counter()
        vid_kept = 0
        vid_rejected = 0
        vid_rejected_counts: Counter[str] = Counter(seg_rejected)
        vid_results: dict[int, dict[str, Any]] = {}

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            future_to_meta = {}
            for seg_idx, seg in enumerate(segments):
                seg_hash = hashlib.sha1(
                    f"{seg['start']:.3f}_{seg['end']:.3f}".encode()
                ).hexdigest()[:6]
                clip_id = f"{speaker_id}_{vid_tag}_{seg_idx:04d}_{seg_hash}"
                clip_path = clips_dir / speaker_id / f"{clip_id}.mp4"
                roi_path = roi_root / speaker_id / f"{clip_id}.npy"
                fut = pool.submit(
                    _process_single_segment,
                    video_path=video_path,
                    speaker_id=speaker_id,
                    clip_id=clip_id,
                    seg=seg,
                    clip_path=clip_path,
                    roi_path=roi_path,
                    allow_multi_face=args.allow_multi_face,
                    max_face_jump=args.max_face_jump,
                    max_missing_face_ratio=args.max_missing_face_ratio,
                    detector=args.detector,
                    max_mouth_box_jump=args.max_mouth_box_jump,
                    max_roi_diff=args.max_roi_diff,
                    max_roi_diff_ratio=args.max_roi_diff_ratio,
                    hard_roi_diff=args.hard_roi_diff,
                    min_frame_std=args.min_frame_std,
                    min_mar_std=args.min_mar_std,
                    min_mar_range=args.min_mar_range,
                    resume=resume,
                )
                future_to_meta[fut] = (seg_idx, clip_path, roi_path)

            for done_count, fut in enumerate(as_completed(future_to_meta), start=1):
                seg_idx, clip_path, roi_path = future_to_meta[fut]
                try:
                    row, reject_reason = fut.result()
                except Exception as exc:  # noqa: BLE001 - isolate bad segment and keep batch running
                    clip_path.unlink(missing_ok=True)
                    roi_path.unlink(missing_ok=True)
                    roi_path.with_suffix(".json").unlink(missing_ok=True)
                    print(
                        f"  [Warn] Segment {seg_idx:04d} failed for {speaker_id}: {exc}",
                        flush=True,
                    )
                    row, reject_reason = None, "segment_error"

                if row is not None:
                    vid_results[seg_idx] = row
                    vid_kept += 1
                    speaker_sec[speaker_id] += float(row["duration_sec"])
                else:
                    vid_rejected += 1
                    if reject_reason:
                        rejected_counts[reject_reason] += 1
                        vid_rejected_counts[reject_reason] += 1

                if done_count % 50 == 0 or done_count == len(segments):
                    elapsed = time.perf_counter() - t_vid
                    tot_h = sum(speaker_sec.values()) / 3600.0
                    print(
                        f"  [{speaker_id}] {done_count}/{len(segments)} | kept={vid_kept} "
                        f"| rejected={vid_rejected} | total={tot_h:.2f}h | {elapsed:.0f}s",
                        flush=True,
                    )

        vid_rows = [vid_results[seg_idx] for seg_idx in sorted(vid_results)]
        manifest_rows.extend(vid_rows)
        for r in vid_rows:
            source_videos_by_id[r["id"]] = video_path

        # Chỉ lưu done-cache khi không có lỗi kỹ thuật segment_error để lần sau tự chạy lại.
        if vid_rejected_counts.get("segment_error", 0) == 0:
            cache_dir.mkdir(parents=True, exist_ok=True)
            write_json(
                done_cache_path,
                {
                    "meta": done_meta,
                    "video_path": str(video_path),
                    "rows": vid_rows,
                    "rejected": dict(vid_rejected_counts),
                },
            )
        else:
            print(
                f"  [Warn] Skipping done-cache for {speaker_id} due to "
                f"{vid_rejected_counts['segment_error']} segment_error(s).",
                flush=True,
            )

        # Lưu manifest & summary ngay sau mỗi video để an toàn nếu cần dừng giữa chừng.
        _write_progress_outputs(out_manifest, manifest_rows, speaker_sec, rejected_counts)

    summary = _write_progress_outputs(out_manifest, manifest_rows, speaker_sec, rejected_counts)
    if args.export_audio_qa > 0:
        qa_out_dir = roi_root.parent / "audio_qa"
        _export_audio_qa_clips(
            manifest_rows,
            source_videos_by_id,
            qa_out_dir,
            num_clips=args.export_audio_qa,
        )
    print(
        f"[Source2] Done: {summary['total_clips']} clips | {summary['total_hours']:.2f}h "
        f"| m25={summary['multiple_of_25_frames_ratio']*100:.1f}% "
        f"(target >= 4.0h: {'PASS' if summary['target_hours_met'] else 'NEED MORE'})",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    main()
