"""Trích xuất ROI môi `(T, 96, 96)` grayscale `uint8` @ `25.0 FPS` từ manifest (`T1-3`).

Tính năng chính:
  - Nhận 1 hoặc nhiều manifest `.tsv` 8 cột (`--manifests`), chống trích lặp các clip giao nhau.
  - Hỗ trợ `--raw-root` trỏ sang ổ đĩa chứa dữ liệu gốc (ví dụ `D:\\LEARNING\\THESIS\\vsr-vn\\data\\raw`)
    trong khi vẫn ghi `.npy` theo đúng `roi_path` tương đối trong repo hiện tại.
  - Hỗ trợ `--skip-existing` và `--update-manifest-frames` để đồng bộ `num_frames`, `duration_sec`
    khớp tuyệt đối `roi.shape[0]` theo hợp đồng `VSRDataset` và `scripts/finetune_b1.py`.
  - Dùng `src/utils/profiler.py` (`profile_phase`) đo riêng `preprocess_sec`, ghi `preprocess_stats.json`.
  - Tích hợp Visual QA (`--qa-samples 36 --qa-out <dir>`): xuất `qa_contact_sheet.png` + `qa_summary.json`.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.sources import (
    MANIFEST_COLUMNS,
    TarMemberArchive,
    parse_tar_video_ref,
    resolve_raw_file_path,
)
from src.preprocess.mouth_roi import (
    DEFAULT_ROI_SIZE,
    DEFAULT_TARGET_FPS,
    LOCKED_INPUT_MODALITY,
    LOCKED_STRIP_AUDIO,
    build_visual_qa_contact_sheet,
    extract_mouth_roi_from_video,
)
from src.utils.io import write_json
from src.utils.profiler import profile_phase
from src.utils.seed import seed_everything


def _configure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError, AttributeError):
            return


def _read_manifest_rows(manifest_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = list(reader.fieldnames or ())
        missing = [col for col in MANIFEST_COLUMNS if col not in fieldnames]
        if missing:
            raise ValueError(f"{manifest_path}: missing required columns {missing}")
        rows = [dict(row) for row in reader]
    return fieldnames, rows


def _write_manifest_rows(
    manifest_path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[dict[str, str]],
) -> None:
    tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(manifest_path)


def _save_npy_atomic(target: Path, arr: np.ndarray) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".tmp")
    with tmp_path.open("wb") as handle:
        np.save(handle, np.ascontiguousarray(arr, dtype=np.uint8), allow_pickle=False)
    tmp_path.replace(target)


def _read_valid_existing_roi_frames(
    roi_path: Path,
    *,
    expected_hw: tuple[int, int],
) -> int | None:
    if not roi_path.is_file():
        return None
    try:
        arr = np.load(roi_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError):
        return None
    if arr.ndim != 3 or arr.dtype != np.uint8 or arr.shape[0] <= 0 or arr.shape[1:] != expected_hw:
        return None
    return int(arr.shape[0])


def _resolve_precropped_mode(
    video_path: str,
    roi_path: str,
    explicit_mode: bool | None,
) -> bool:
    if explicit_mode is not None:
        return explicit_mode
    if parse_tar_video_ref(video_path) is not None:
        return True
    combined = f"{video_path} {roi_path}".lower()
    return "vicocktail" in combined


def _resolve_manifest_path(raw_path: Path, repo_root: Path) -> Path:
    return raw_path.resolve() if raw_path.is_absolute() else (repo_root / raw_path).resolve()


def _resolve_output_roi_path(raw_roi_path: str, repo_root: Path) -> Path:
    candidate = Path(raw_roi_path.replace("\\", "/"))
    if candidate.is_absolute():
        return candidate
    return (repo_root / candidate).resolve()


def run_extraction(
    manifest_paths: Sequence[Path],
    *,
    repo_root: Path = REPO_ROOT,
    raw_root: Path | None = None,
    precropped_lip_roi: bool | None = None,
    target_fps: float = DEFAULT_TARGET_FPS,
    roi_size: tuple[int, int] = DEFAULT_ROI_SIZE,
    detector: str = "auto",
    skip_existing: bool = False,
    update_manifest_frames: bool = False,
    stats_out: Path | None = None,
    qa_out: Path | None = None,
    qa_samples: int = 36,
    qa_only: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Chạy trích xuất ROI (hoặc Visual QA) trên danh sách manifest `.tsv`."""
    seed_everything(seed, deterministic=False)
    if not manifest_paths:
        raise ValueError("At least one manifest path is required")

    loaded_manifests: list[tuple[Path, list[str], list[dict[str, str]]]] = []
    unique_jobs: dict[str, dict[str, Any]] = {}

    for m_path in manifest_paths:
        resolved_m = _resolve_manifest_path(m_path, repo_root)
        if not resolved_m.is_file():
            raise FileNotFoundError(f"Manifest not found: {resolved_m}")
        fieldnames, rows = _read_manifest_rows(resolved_m)
        loaded_manifests.append((resolved_m, fieldnames, rows))

        for row in rows:
            roi_rel = row["roi_path"].strip()
            if roi_rel not in unique_jobs:
                unique_jobs[roi_rel] = {
                    "id": row["id"].strip(),
                    "video_path": row["video_path"].strip(),
                    "roi_path": roi_rel,
                    "roi_abs_path": _resolve_output_roi_path(roi_rel, repo_root),
                    "manifest_num_frames": int(row["num_frames"]),
                }

    extracted_frames_by_roi: dict[str, int] = {}
    missing_ratios_by_roi: dict[str, float] = {}
    num_extracted = 0
    num_skipped = 0
    num_failed = 0
    failures: list[dict[str, str]] = []
    preprocess_sec = 0.0

    if not qa_only:
        with profile_phase("cpu") as prof_stats, TarMemberArchive() as tar_archive:
            for roi_rel, job in unique_jobs.items():
                roi_abs: Path = job["roi_abs_path"]
                if skip_existing:
                    existing_t = _read_valid_existing_roi_frames(roi_abs, expected_hw=roi_size)
                    if existing_t is not None:
                        num_skipped += 1
                        extracted_frames_by_roi[roi_rel] = existing_t
                        missing_ratios_by_roi[roi_rel] = 0.0
                        continue

                use_precropped = _resolve_precropped_mode(
                    job["video_path"], roi_rel, precropped_lip_roi
                )
                try:
                    tar_ref = parse_tar_video_ref(job["video_path"])
                    if tar_ref is not None:
                        tar_rel, member_name = tar_ref
                        tar_abs = resolve_raw_file_path(
                            tar_rel, raw_root=raw_root, repo_root=repo_root
                        )
                        video_source: Path | bytes = tar_archive.read_bytes(tar_abs, member_name)
                    else:
                        video_source = resolve_raw_file_path(
                            job["video_path"], raw_root=raw_root, repo_root=repo_root
                        )

                    roi_arr, clip_stats = extract_mouth_roi_from_video(
                        video_source,
                        target_fps=target_fps,
                        roi_size=roi_size,
                        precropped_lip_roi=use_precropped,
                        detector=detector,
                        strip_audio=LOCKED_STRIP_AUDIO,
                        input_modality=LOCKED_INPUT_MODALITY,
                    )
                    _save_npy_atomic(roi_abs, roi_arr)
                    extracted_frames_by_roi[roi_rel] = int(roi_arr.shape[0])
                    missing_ratios_by_roi[roi_rel] = float(clip_stats["missing_face_ratio"])
                    num_extracted += 1
                except (OSError, ValueError, RuntimeError) as exc:
                    num_failed += 1
                    failures.append(
                        {"id": job["id"], "video_path": job["video_path"], "error": str(exc)}
                    )
        preprocess_sec = float(prof_stats["elapsed_sec"])
    else:
        for roi_rel, job in unique_jobs.items():
            existing_t = _read_valid_existing_roi_frames(job["roi_abs_path"], expected_hw=roi_size)
            if existing_t is not None:
                extracted_frames_by_roi[roi_rel] = existing_t
                missing_ratios_by_roi[roi_rel] = 0.0
                num_skipped += 1

    updated_manifests: list[str] = []
    if update_manifest_frames and extracted_frames_by_roi:
        for m_path, fieldnames, rows in loaded_manifests:
            changed = False
            for row in rows:
                roi_rel = row["roi_path"].strip()
                if roi_rel not in extracted_frames_by_roi:
                    continue
                actual_t = extracted_frames_by_roi[roi_rel]
                actual_dur = f"{round(actual_t / float(target_fps), 4):.4f}"
                if row["num_frames"] != str(actual_t) or row["duration_sec"] != actual_dur:
                    row["num_frames"] = str(actual_t)
                    row["duration_sec"] = actual_dur
                    changed = True
            if changed:
                _write_manifest_rows(m_path, fieldnames, rows)
                updated_manifests.append(m_path.as_posix())

    total_frames = sum(extracted_frames_by_roi.values())
    mean_missing = (
        round(sum(missing_ratios_by_roi.values()) / len(missing_ratios_by_roi), 6)
        if missing_ratios_by_roi
        else 0.0
    )
    max_missing = (
        round(max(missing_ratios_by_roi.values()), 6) if missing_ratios_by_roi else 0.0
    )

    stats_payload: dict[str, Any] = {
        "preprocess_sec": round(preprocess_sec, 4),
        "num_clips_unique": len(unique_jobs),
        "num_clips_extracted": num_extracted,
        "num_clips_skipped": num_skipped,
        "num_clips_failed": num_failed,
        "total_frames": total_frames,
        "total_hours": round(total_frames / float(target_fps) / 3600.0, 4),
        "mean_missing_face_ratio": mean_missing,
        "max_missing_face_ratio": max_missing,
        "precropped_lip_roi": precropped_lip_roi,
        "target_fps": float(target_fps),
        "roi_size": [int(roi_size[0]), int(roi_size[1])],
        "dtype": "uint8",
        "strip_audio": LOCKED_STRIP_AUDIO,
        "input_modality": LOCKED_INPUT_MODALITY,
        "updated_manifests": updated_manifests,
        "failures": failures[:50],
    }

    resolved_stats_out = (
        _resolve_manifest_path(stats_out, repo_root)
        if stats_out is not None
        else (repo_root / "data" / "processed" / "roi" / "preprocess_stats.json")
    )
    write_json(resolved_stats_out, stats_payload)
    stats_payload["stats_path"] = resolved_stats_out.as_posix()

    if qa_out is not None:
        resolved_qa_out = _resolve_manifest_path(qa_out, repo_root)
        qa_items = [
            {
                "id": job["id"],
                "roi_path": roi_rel,
                "roi_abs_path": job["roi_abs_path"],
                "missing_face_ratio": missing_ratios_by_roi.get(roi_rel, 0.0),
            }
            for roi_rel, job in unique_jobs.items()
            if job["roi_abs_path"].is_file()
        ]
        sheet_path, qa_summary_path, qa_summary = build_visual_qa_contact_sheet(
            qa_items,
            resolved_qa_out,
            num_samples=qa_samples,
            seed=seed,
        )
        stats_payload["qa_contact_sheet"] = sheet_path.as_posix()
        stats_payload["qa_summary_path"] = qa_summary_path.as_posix()
        stats_payload["qa_num_sampled"] = qa_summary["num_sampled"]

    return stats_payload


def _load_data_config(config_path: Path | None, repo_root: Path) -> dict[str, Any]:
    if config_path is None:
        return {}
    resolved = _resolve_manifest_path(config_path, repo_root)
    with resolved.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data if isinstance(data, dict) else {}


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trích xuất ROI (T, 96, 96) uint8 @ 25 FPS và chạy Visual QA (T1-3)."
    )
    parser.add_argument("--manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--mode",
        choices=("auto", "precropped", "face_crop"),
        default="auto",
    )
    parser.add_argument(
        "--precropped-lip-roi",
        dest="precropped_flag",
        action="store_true",
        default=None,
    )
    parser.add_argument(
        "--full-frame",
        dest="precropped_flag",
        action="store_false",
    )
    parser.add_argument(
        "--detector",
        choices=("auto", "mediapipe", "opencv", "heuristic"),
        default="auto",
    )
    parser.add_argument("--target-fps", type=float, default=None)
    parser.add_argument("--roi-size", type=int, nargs=2, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--update-manifest-frames", action="store_true")
    parser.add_argument("--stats-out", type=Path, default=None)
    parser.add_argument("--qa-out", type=Path, default=None)
    parser.add_argument("--qa-samples", type=int, default=36)
    parser.add_argument("--qa-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    _configure_utf8_stdout()
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    cfg = _load_data_config(args.config, repo_root)
    prep_cfg = cfg.get("preprocessing", {}) if isinstance(cfg.get("preprocessing"), dict) else {}

    precropped_mode: bool | None = args.precropped_flag
    if precropped_mode is None:
        if args.mode == "precropped":
            precropped_mode = True
        elif args.mode == "face_crop":
            precropped_mode = False
        elif "precropped_lip_roi" in prep_cfg:
            precropped_mode = bool(prep_cfg["precropped_lip_roi"])

    target_fps = float(
        args.target_fps
        if args.target_fps is not None
        else prep_cfg.get("target_fps", prep_cfg.get("fps", DEFAULT_TARGET_FPS))
    )
    raw_roi_size = (
        args.roi_size
        if args.roi_size is not None
        else prep_cfg.get("roi_size", list(DEFAULT_ROI_SIZE))
    )
    roi_size = (int(raw_roi_size[0]), int(raw_roi_size[1]))

    stats = run_extraction(
        args.manifests,
        repo_root=repo_root,
        raw_root=args.raw_root.resolve() if args.raw_root is not None else None,
        precropped_lip_roi=precropped_mode,
        target_fps=target_fps,
        roi_size=roi_size,
        detector=args.detector,
        skip_existing=bool(args.skip_existing),
        update_manifest_frames=bool(args.update_manifest_frames),
        stats_out=args.stats_out,
        qa_out=args.qa_out,
        qa_samples=args.qa_samples,
        qa_only=bool(args.qa_only),
        seed=args.seed,
    )

    print("=" * 72)
    print(
        f"[ExtractROI] unique={stats['num_clips_unique']} | extracted={stats['num_clips_extracted']} "
        f"| skipped={stats['num_clips_skipped']} | failed={stats['num_clips_failed']} "
        f"| preprocess_sec={stats['preprocess_sec']:.3f}s"
    )
    print(
        f"- Tổng khung hình: {stats['total_frames']:,} ({stats['total_hours']:.3f}h @ {target_fps:.1f} FPS) "
        f"| mean_missing_face_ratio={stats['mean_missing_face_ratio']:.4f}"
    )
    print(f"- preprocess_stats.json: {stats['stats_path']}")
    if "qa_contact_sheet" in stats:
        print(
            f"- Visual QA ({stats['qa_num_sampled']} mẫu): "
            f"{stats['qa_contact_sheet']} | {stats['qa_summary_path']}"
        )
    print("=" * 72)
    return 1 if stats["num_clips_failed"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
