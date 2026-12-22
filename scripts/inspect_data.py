"""Script kiểm kê và quét lỗi dữ liệu thô VSR-VN (`T1-1`).

Hỗ trợ:
  - `--dataset vicocktail`: đọc trực tiếp WebDataset `.tar` (mặc định bỏ `test_snr_*`).
  - `--dataset grid`: đọc cặp `.mpg`/`.mp4` + `.align`.
  - `--dataset lrs3`: đọc `trainval/` và `test/` (bỏ qua `pretrain/`).

Phát hiện lỗi: thiếu/rỗng nhãn, `num_frames <= 0` hoặc vượt ngưỡng thời lượng, trùng `clip_id`,
rò rỉ `speaker_id` giữa `train`/`val` và `test`, video rỗng/hỏng (`--verify-decode` với OpenCV).
Xuất danh sách lỗi ra `data/manifests/error_list.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.sources import (
    DEFAULT_FPS,
    RawSampleRecord,
    TarMemberArchive,
    parse_tar_video_ref,
    resolve_raw_file_path,
    scan_grid_records,
    scan_lrs3_records,
    scan_vicocktail_records,
    validate_relative_posix_path,
)

ERROR_CSV_COLUMNS: tuple[str, ...] = (
    "dataset",
    "split",
    "id",
    "video_path",
    "speaker_id",
    "error_type",
    "detail",
)


def _configure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError, AttributeError):
            return


def _require_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Thiếu thư viện `opencv-python` (`cv2`) cho `--verify-decode`. Hãy cài đặt bằng:\n"
            "  python -m pip install opencv-python"
        ) from exc
    return cv2


def _decode_video_frame_count(
    video_path: str,
    *,
    raw_root: Path,
    repo_root: Path,
    tar_archive: TarMemberArchive,
    cv2_module: Any,
) -> tuple[int, float]:
    """Giải mã toàn bộ video bằng OpenCV để xác nhận không hỏng luồng hình."""
    tar_ref = parse_tar_video_ref(video_path)
    temp_file: str | None = None
    try:
        if tar_ref is not None:
            tar_rel, member_name = tar_ref
            tar_abs = resolve_raw_file_path(tar_rel, raw_root=raw_root, repo_root=repo_root)
            payload = tar_archive.read_bytes(tar_abs, member_name)
            if not payload:
                raise RuntimeError("Empty video byte stream in tar archive")
            fd, temp_file = tempfile.mkstemp(suffix=".mp4")
            try:
                os.write(fd, payload)
            finally:
                os.close(fd)
            target_path = Path(temp_file)
        else:
            target_path = resolve_raw_file_path(video_path, raw_root=raw_root, repo_root=repo_root)
            if not target_path.is_file():
                raise FileNotFoundError(f"Video file not found: {target_path}")

        cap = cv2_module.VideoCapture(str(target_path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"OpenCV VideoCapture failed to open {video_path}")
        try:
            fps = float(cap.get(cv2_module.CAP_PROP_FPS) or 0.0)
            decoded = 0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    break
                decoded += 1
            if decoded <= 0:
                raise RuntimeError("Decoded 0 video frames")
            return decoded, (fps if fps > 0 else DEFAULT_FPS)
        finally:
            cap.release()
    finally:
        if temp_file and os.path.exists(temp_file):
            os.unlink(temp_file)


def inspect_records(
    records: Iterable[RawSampleRecord],
    *,
    raw_root: Path,
    repo_root: Path = REPO_ROOT,
    min_duration_sec: float = 0.0,
    max_duration_sec: float = 25.0,
    verify_decode: bool = False,
) -> tuple[list[RawSampleRecord], list[dict[str, str]], dict[str, Any]]:
    """Kiểm tra toàn bộ bản ghi thô và trả về (valid_records, error_rows, summary)."""
    record_list = list(records)
    cv2_module = _require_cv2() if verify_decode else None

    test_speakers = {
        rec.speaker_id
        for rec in record_list
        if rec.split == "test" and rec.speaker_id
    }

    seen_ids: set[str] = set()
    valid_records: list[RawSampleRecord] = []
    error_rows: list[dict[str, str]] = []
    error_counts: Counter[str] = Counter()

    def _add_error(rec: RawSampleRecord, error_type: str, detail: str) -> None:
        if rec.video_path:
            validate_relative_posix_path(rec.video_path, allow_tar_member=True)
        error_counts[error_type] += 1
        error_rows.append(
            {
                "dataset": rec.dataset,
                "split": rec.split,
                "id": rec.clip_id,
                "video_path": rec.video_path,
                "speaker_id": rec.speaker_id,
                "error_type": error_type,
                "detail": detail,
            }
        )

    with TarMemberArchive() as tar_archive:
        for rec in record_list:
            if rec.video_path:
                validate_relative_posix_path(rec.video_path, allow_tar_member=True)

            if rec.error_type is not None:
                _add_error(rec, rec.error_type, rec.error_detail)
                continue

            if not rec.speaker_id:
                _add_error(rec, "missing_speaker_id", "Missing speaker_id")
                continue

            if rec.clip_id in seen_ids:
                _add_error(rec, "duplicate_clip_id", f"Duplicate clip_id={rec.clip_id!r}")
                continue
            seen_ids.add(rec.clip_id)

            if rec.split in {"train", "val"} and rec.speaker_id in test_speakers:
                _add_error(
                    rec,
                    "speaker_leakage",
                    f"speaker_id={rec.speaker_id!r} in split={rec.split!r} overlaps with test",
                )
                continue

            num_frames = rec.num_frames
            duration_sec = rec.duration_sec
            source_fps = rec.source_fps

            if verify_decode and cv2_module is not None:
                try:
                    decoded_frames, detected_fps = _decode_video_frame_count(
                        rec.video_path,
                        raw_root=raw_root,
                        repo_root=repo_root,
                        tar_archive=tar_archive,
                        cv2_module=cv2_module,
                    )
                except (OSError, ValueError, RuntimeError) as exc:
                    _add_error(rec, "corrupt_video", f"OpenCV decode failed: {exc}")
                    continue
                if num_frames is None:
                    num_frames = decoded_frames
                    source_fps = detected_fps
                    duration_sec = round(num_frames / float(source_fps), 4)

            if num_frames is None or num_frames <= 0:
                _add_error(rec, "invalid_num_frames", f"Invalid num_frames={num_frames!r}")
                continue

            if duration_sec is None:
                duration_sec = round(num_frames / float(source_fps or DEFAULT_FPS), 4)

            if duration_sec < min_duration_sec or duration_sec > max_duration_sec:
                _add_error(
                    rec,
                    "duration_out_of_bounds",
                    (
                        f"duration_sec={duration_sec:.3f} outside "
                        f"[{min_duration_sec:.3f}, {max_duration_sec:.3f}]"
                    ),
                )
                continue

            valid_records.append(
                RawSampleRecord(
                    dataset=rec.dataset,
                    split=rec.split,
                    clip_id=rec.clip_id,
                    video_path=rec.video_path,
                    speaker_id=rec.speaker_id,
                    transcript=rec.transcript,
                    num_frames=num_frames,
                    duration_sec=duration_sec,
                    source_fps=source_fps,
                )
            )

    by_split: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "val", "test"):
        split_items = [r for r in valid_records if r.split == split_name]
        if not split_items:
            continue
        total_sec = sum(float(r.duration_sec or 0.0) for r in split_items)
        by_split[split_name] = {
            "valid_clips": len(split_items),
            "speakers": len({r.speaker_id for r in split_items}),
            "duration_sec": round(total_sec, 2),
            "duration_hr": round(total_sec / 3600.0, 4),
        }

    summary = {
        "total_scanned": len(record_list),
        "valid_clips": len(valid_records),
        "error_clips": len(error_rows),
        "error_breakdown": dict(sorted(error_counts.items())),
        "splits": by_split,
        "verify_decode": bool(verify_decode),
    }
    return valid_records, error_rows, summary


def write_error_list_csv(path: Path, error_rows: Iterable[dict[str, str]]) -> Path:
    """Ghi `error_list.csv` chuẩn UTF-8 LF với đủ 7 cột."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ERROR_CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in error_rows:
            writer.writerow(row)
    return path


def load_dataset_records(
    dataset: str,
    raw_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    fps: float = DEFAULT_FPS,
    include_noisy_test: bool = False,
    lowercase: bool = True,
    strip_punctuation: bool = True,
    test_speakers: set[str] | None = None,
) -> list[RawSampleRecord]:
    if dataset == "vicocktail":
        return scan_vicocktail_records(
            raw_dir,
            repo_root=repo_root,
            fps=fps,
            include_noisy_test=include_noisy_test,
            lowercase=lowercase,
            strip_punctuation=strip_punctuation,
        )
    if dataset == "grid":
        return scan_grid_records(
            raw_dir,
            repo_root=repo_root,
            fps=fps,
            lowercase=lowercase,
            strip_punctuation=strip_punctuation,
            test_speakers=test_speakers,
        )
    if dataset == "lrs3":
        return scan_lrs3_records(
            raw_dir,
            repo_root=repo_root,
            fps=fps,
            lowercase=lowercase,
            strip_punctuation=strip_punctuation,
        )
    raise ValueError(f"Unsupported dataset: {dataset!r}")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kiểm kê dữ liệu thô (ViCocktail / GRID / LRS3) và ghi error_list.csv."
    )
    parser.add_argument(
        "--dataset",
        choices=("vicocktail", "grid", "lrs3"),
        default="vicocktail",
    )
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--out-csv", type=Path, default=Path("data/manifests/error_list.csv"))
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--min-duration-sec", type=float, default=0.0)
    parser.add_argument("--max-duration-sec", type=float, default=25.0)
    parser.add_argument("--include-noisy-test", action="store_true")
    parser.add_argument("--preserve-case", action="store_true")
    parser.add_argument("--test-speakers", nargs="*", default=None)
    parser.add_argument("--verify-decode", action="store_true")
    parser.add_argument("--fail-on-errors", action="store_true")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    _configure_utf8_stdout()
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    raw_dir = (
        args.raw_dir.resolve()
        if args.raw_dir is not None
        else (repo_root / "data" / "raw" / args.dataset).resolve()
    )
    out_csv = args.out_csv if args.out_csv.is_absolute() else (repo_root / args.out_csv)

    raw_records = load_dataset_records(
        args.dataset,
        raw_dir,
        repo_root=repo_root,
        fps=args.fps,
        include_noisy_test=bool(args.include_noisy_test),
        lowercase=not args.preserve_case,
        test_speakers=set(args.test_speakers or ()),
    )
    _, error_rows, summary = inspect_records(
        raw_records,
        raw_root=raw_dir,
        repo_root=repo_root,
        min_duration_sec=args.min_duration_sec,
        max_duration_sec=args.max_duration_sec,
        verify_decode=bool(args.verify_decode),
    )
    summary["dataset"] = args.dataset
    summary["raw_dir"] = raw_dir.as_posix()

    write_error_list_csv(out_csv, error_rows)
    if args.report_json is not None:
        report_path = (
            args.report_json if args.report_json.is_absolute() else (repo_root / args.report_json)
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print("=" * 72)
    print(f"[Inspect:{args.dataset}] Nguồn: {raw_dir.as_posix()}")
    print(
        f"- Tổng mẫu quét: {summary['total_scanned']:,} | Hợp lệ: {summary['valid_clips']:,} "
        f"| Lỗi: {summary['error_clips']:,}"
    )
    if summary["error_breakdown"]:
        print(f"- Chi tiết lỗi: {summary['error_breakdown']}")
    for split_name, info in summary["splits"].items():
        print(
            f"  * [{split_name:5s}]: {info['valid_clips']:,} clips | "
            f"{info['speakers']} speakers | {info['duration_hr']:.3f}h ({info['duration_sec']:.1f}s)"
        )
    print(f"- Đã ghi error_list.csv: {out_csv.as_posix()}")
    print("=" * 72)

    if args.fail_on_errors and summary["error_clips"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
