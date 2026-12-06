"""Trích xuất ROI môi `(T, 96, 96)` grayscale `uint8` @ `25.0 FPS` từ manifest (`T1-3`).

Tính năng chính:
  - Nhận 1 hoặc nhiều manifest `.tsv` 8 cột (`--manifests`), chống trích lặp các clip giao nhau.
  - Hỗ trợ `--raw-root` trỏ sang ổ đĩa chứa dữ liệu gốc (ví dụ `D:\\LEARNING\\THESIS\\vsr-vn\\data\\raw`)
    trong khi vẫn ghi `.npy` theo đúng `roi_path` tương đối trong repo hiện tại.
  - Hỗ trợ `--skip-existing` và `--update-manifest-frames` để đồng bộ `num_frames`, `duration_sec`
    khớp tuyệt đối `roi.shape[0]` trên toàn bộ các manifest anh em cùng thư mục (hoặc `--sync-manifests`)
    và cập nhật `manifest_summary.json`, kèm `validate_manifest_consistency()` chống lệch metadata.
  - Dùng `src/utils/profiler.py` (`profile_phase`) đo riêng `preprocess_sec`, ghi `preprocess_stats.json`.
  - Tích hợp Visual QA (`--qa-samples 36 --qa-out <dir>`): xuất `qa_contact_sheet.png` + `qa_summary.json`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.sources import (
    TarMemberArchive,
    discover_manifest_files,
    parse_tar_video_ref,
    read_manifest_tsv,
    resolve_raw_file_path,
    update_manifest_summary_file,
    validate_manifest_consistency,
    write_manifest_tsv_rows,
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


def _resolve_repo_relative_path(raw_path: Path, repo_root: Path) -> Path:
    return raw_path.resolve() if raw_path.is_absolute() else (repo_root / raw_path).resolve()


def _resolve_output_roi_path(raw_roi_path: str, repo_root: Path) -> Path:
    candidate = Path(raw_roi_path.replace("\\", "/"))
    if candidate.is_absolute():
        return candidate
    return (repo_root / candidate).resolve()


def sync_manifests_from_rois(
    manifest_paths: Sequence[Path],
    *,
    frames_by_roi: Mapping[str, int] | None = None,
    repo_root: Path = REPO_ROOT,
    target_fps: float = DEFAULT_TARGET_FPS,
    roi_size: tuple[int, int] = DEFAULT_ROI_SIZE,
    sync_siblings: bool = True,
    extra_sync_manifests: Sequence[Path] = (),
    verify_consistency: bool = True,
) -> tuple[list[str], list[str], dict[str, Any] | None]:
    """Đồng bộ `num_frames`, `duration_sec`, `manifest_summary.json` và kiểm tra nhất quán chéo."""
    seed_paths = [
        _resolve_repo_relative_path(p, repo_root)
        for p in (*manifest_paths, *extra_sync_manifests)
    ]
    all_sync_paths = discover_manifest_files(seed_paths, include_siblings=sync_siblings)
    if not all_sync_paths:
        raise ValueError("No valid 8-column .tsv manifests found to synchronize")

    known_frames: dict[str, int] = dict(frames_by_roi or {})
    parsed_manifests: list[tuple[Path, list[str], list[dict[str, str]]]] = []
    for m_path in all_sync_paths:
        fieldnames, rows = read_manifest_tsv(m_path)
        parsed_manifests.append((m_path, fieldnames, rows))
        for row in rows:
            roi_rel = row["roi_path"].strip()
            if roi_rel not in known_frames:
                existing_t = _read_valid_existing_roi_frames(
                    _resolve_output_roi_path(roi_rel, repo_root),
                    expected_hw=roi_size,
                )
                if existing_t is not None:
                    known_frames[roi_rel] = existing_t

    updated_manifests: list[str] = []
    if known_frames:
        for m_path, fieldnames, rows in parsed_manifests:
            changed = False
            for row in rows:
                roi_rel = row["roi_path"].strip()
                if roi_rel not in known_frames:
                    continue
                actual_t = known_frames[roi_rel]
                actual_dur = f"{round(actual_t / float(target_fps), 4):.4f}"
                if row["num_frames"] != str(actual_t) or row["duration_sec"] != actual_dur:
                    row["num_frames"] = str(actual_t)
                    row["duration_sec"] = actual_dur
                    changed = True
            if changed:
                write_manifest_tsv_rows(m_path, fieldnames, rows)
                updated_manifests.append(m_path.as_posix())

    updated_summaries: list[str] = []
    seen_dirs: set[Path] = set()
    for m_path in all_sync_paths:
        m_dir = m_path.parent
        if m_dir in seen_dirs:
            continue
        seen_dirs.add(m_dir)
        summary_path = update_manifest_summary_file(m_dir)
        if summary_path is not None:
            updated_summaries.append(summary_path.as_posix())

    consistency_report: dict[str, Any] | None = None
    if verify_consistency:
        consistency_report = validate_manifest_consistency(
            all_sync_paths,
            target_fps=target_fps,
            check_npy_shapes=True,
            check_summary=True,
            repo_root=repo_root,
        )

    return updated_manifests, updated_summaries, consistency_report


def run_extraction(
    manifest_paths: Sequence[Path],
    *,
    repo_root: Path = REPO_ROOT,
    raw_root: Path | None = None,
    precropped_lip_roi: bool | None = None,
    mode: str | None = None,
    target_fps: float = DEFAULT_TARGET_FPS,
    roi_size: tuple[int, int] = DEFAULT_ROI_SIZE,
    detector: str = "auto",
    skip_existing: bool = False,
    update_manifest_frames: bool = False,
    sync_manifests: Sequence[Path] = (),
    sync_siblings: bool = True,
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

    resolved_input_paths = discover_manifest_files(
        [_resolve_repo_relative_path(m_path, repo_root) for m_path in manifest_paths],
        include_siblings=False,
    )
    unique_jobs: dict[str, dict[str, Any]] = {}

    for resolved_m in resolved_input_paths:
        if not resolved_m.is_file():
            raise FileNotFoundError(f"Manifest not found: {resolved_m}")
        _, rows = read_manifest_tsv(resolved_m)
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
    missing_ratios_by_roi: dict[str, float | None] = {}
    resolved_modes: set[bool] = set()
    num_extracted = 0
    num_skipped = 0
    num_failed = 0
    failures: list[dict[str, str]] = []
    preprocess_sec = 0.0

    if not qa_only:
        with profile_phase("cpu") as prof_stats, TarMemberArchive() as tar_archive:
            for roi_rel, job in unique_jobs.items():
                use_precropped = _resolve_precropped_mode(
                    job["video_path"], roi_rel, precropped_lip_roi
                )
                resolved_modes.add(use_precropped)
                roi_abs: Path = job["roi_abs_path"]
                if skip_existing:
                    existing_t = _read_valid_existing_roi_frames(roi_abs, expected_hw=roi_size)
                    if existing_t is not None:
                        num_skipped += 1
                        extracted_frames_by_roi[roi_rel] = existing_t
                        missing_ratios_by_roi[roi_rel] = None
                        continue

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
            resolved_modes.add(
                _resolve_precropped_mode(job["video_path"], roi_rel, precropped_lip_roi)
            )
            existing_t = _read_valid_existing_roi_frames(job["roi_abs_path"], expected_hw=roi_size)
            if existing_t is not None:
                extracted_frames_by_roi[roi_rel] = existing_t
                missing_ratios_by_roi[roi_rel] = None
                num_skipped += 1

    updated_manifests: list[str] = []
    updated_summaries: list[str] = []
    consistency_report: dict[str, Any] | None = None
    if update_manifest_frames:
        updated_manifests, updated_summaries, consistency_report = sync_manifests_from_rois(
            resolved_input_paths,
            frames_by_roi=extracted_frames_by_roi,
            repo_root=repo_root,
            target_fps=target_fps,
            roi_size=roi_size,
            sync_siblings=sync_siblings,
            extra_sync_manifests=sync_manifests,
            verify_consistency=True,
        )

    total_frames = sum(extracted_frames_by_roi.values())
    measured_missing = [val for val in missing_ratios_by_roi.values() if val is not None]
    mean_missing = (
        round(sum(measured_missing) / len(measured_missing), 6) if measured_missing else None
    )
    max_missing = round(max(measured_missing), 6) if measured_missing else None

    if mode is not None:
        mode_label = mode
    elif precropped_lip_roi is True:
        mode_label = "precropped"
    elif precropped_lip_roi is False:
        mode_label = "face_crop"
    else:
        mode_label = "auto"

    if precropped_lip_roi is not None:
        resolved_precropped: bool | str = bool(precropped_lip_roi)
    elif resolved_modes == {True}:
        resolved_precropped = True
    elif resolved_modes == {False}:
        resolved_precropped = False
    else:
        resolved_precropped = "auto"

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
        "mode": mode_label,
        "precropped_lip_roi": resolved_precropped,
        "target_fps": float(target_fps),
        "roi_size": [int(roi_size[0]), int(roi_size[1])],
        "dtype": "uint8",
        "strip_audio": LOCKED_STRIP_AUDIO,
        "input_modality": LOCKED_INPUT_MODALITY,
        "updated_manifests": updated_manifests,
        "updated_summaries": updated_summaries,
        "consistency_report": consistency_report,
        "failures": failures[:50],
    }

    resolved_stats_out = (
        _resolve_repo_relative_path(stats_out, repo_root)
        if stats_out is not None
        else (repo_root / "data" / "processed" / "roi" / "preprocess_stats.json")
    )
    write_json(resolved_stats_out, stats_payload)
    stats_payload["stats_path"] = resolved_stats_out.as_posix()

    if qa_out is not None:
        resolved_qa_out = _resolve_repo_relative_path(qa_out, repo_root)
        qa_items = [
            {
                "id": job["id"],
                "roi_path": roi_rel,
                "roi_abs_path": job["roi_abs_path"],
                "missing_face_ratio": missing_ratios_by_roi.get(roi_rel),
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
    resolved = _resolve_repo_relative_path(config_path, repo_root)
    with resolved.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data if isinstance(data, dict) else {}


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trích xuất ROI (T, 96, 96) uint8 @ 25 FPS và đồng bộ manifest (T1-3)."
    )
    parser.add_argument("--manifests", nargs="+", type=Path, default=None)
    parser.add_argument("--manifest-dir", type=Path, default=None)
    parser.add_argument("--sync-manifests", nargs="+", type=Path, default=())
    parser.add_argument("--no-sync-siblings", action="store_true")
    parser.add_argument("--sync-only", action="store_true")
    parser.add_argument("--check-consistency", action="store_true")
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
    mode_label = args.mode
    if precropped_mode is True:
        mode_label = "precropped"
    elif precropped_mode is False:
        mode_label = "face_crop"
    elif args.mode == "precropped":
        precropped_mode = True
        mode_label = "precropped"
    elif args.mode == "face_crop":
        precropped_mode = False
        mode_label = "face_crop"
    elif "precropped_lip_roi" in prep_cfg:
        precropped_mode = bool(prep_cfg["precropped_lip_roi"])
        mode_label = "precropped" if precropped_mode else "face_crop"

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

    input_paths: list[Path] = list(args.manifests or ())
    if args.manifest_dir is not None:
        input_paths.append(args.manifest_dir)
    if not input_paths:
        raise SystemExit("Cần truyền `--manifests ...` hoặc `--manifest-dir ...`.")

    if args.sync_only:
        seed_paths = [_resolve_repo_relative_path(p, repo_root) for p in input_paths]
        updated_manifests, updated_summaries, consistency = sync_manifests_from_rois(
            seed_paths,
            repo_root=repo_root,
            target_fps=target_fps,
            roi_size=roi_size,
            sync_siblings=not args.no_sync_siblings,
            extra_sync_manifests=args.sync_manifests,
            verify_consistency=True,
        )
        print("=" * 72)
        print(
            f"[SyncManifests] updated_tsv={len(updated_manifests)} | "
            f"updated_summary={len(updated_summaries)} | "
            f"unique_roi={consistency['num_unique_roi_paths'] if consistency else 0} | "
            f"checked_npy={consistency['checked_npy_files'] if consistency else 0}"
        )
        for path_str in updated_manifests:
            print(f"  * synced: {path_str}")
        for sum_str in updated_summaries:
            print(f"  * summary: {sum_str}")
        print("=" * 72)
        return 0

    if args.check_consistency and not args.update_manifest_frames and not args.qa_out:
        check_paths = discover_manifest_files(
            [_resolve_repo_relative_path(p, repo_root) for p in (*input_paths, *args.sync_manifests)],
            include_siblings=not args.no_sync_siblings,
        )
        report = validate_manifest_consistency(
            check_paths,
            target_fps=target_fps,
            check_npy_shapes=True,
            check_summary=True,
            repo_root=repo_root,
        )
        print("=" * 72)
        print(
            f"[CheckConsistency] OK | manifests={report['num_manifests']} | "
            f"unique_roi={report['num_unique_roi_paths']} | "
            f"checked_npy={report['checked_npy_files']}"
        )
        print("=" * 72)
        return 0

    stats = run_extraction(
        input_paths,
        repo_root=repo_root,
        raw_root=args.raw_root.resolve() if args.raw_root is not None else None,
        precropped_lip_roi=precropped_mode,
        mode=mode_label,
        target_fps=target_fps,
        roi_size=roi_size,
        detector=args.detector,
        skip_existing=bool(args.skip_existing),
        update_manifest_frames=bool(args.update_manifest_frames),
        sync_manifests=args.sync_manifests,
        sync_siblings=not args.no_sync_siblings,
        stats_out=args.stats_out,
        qa_out=args.qa_out,
        qa_samples=args.qa_samples,
        qa_only=bool(args.qa_only),
        seed=args.seed,
    )

    missing_str = (
        "N/A"
        if stats["mean_missing_face_ratio"] is None
        else f"{stats['mean_missing_face_ratio']:.4f}"
    )
    print("=" * 72)
    print(
        f"[ExtractROI] unique={stats['num_clips_unique']} | extracted={stats['num_clips_extracted']} "
        f"| skipped={stats['num_clips_skipped']} | failed={stats['num_clips_failed']} "
        f"| preprocess_sec={stats['preprocess_sec']:.3f}s"
    )
    print(
        f"- Tổng khung hình: {stats['total_frames']:,} ({stats['total_hours']:.3f}h @ {target_fps:.1f} FPS) "
        f"| mode={stats['mode']} | precropped_lip_roi={stats['precropped_lip_roi']} "
        f"| mean_missing_face_ratio={missing_str}"
    )
    if stats["updated_manifests"]:
        print(f"- Đã đồng bộ manifest: {len(stats['updated_manifests'])} tệp")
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
