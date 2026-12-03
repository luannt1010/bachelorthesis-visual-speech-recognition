"""Script tải dữ liệu chọn lọc theo giao thức Phương án A (`experiments/data_protocol.md`).

Các lệnh con:
  - inspect-vicocktail : Quét cây tệp kho Hugging Face ViCocktail (không tải tệp nặng).
  - download-vicocktail: Tải bản test sạch (`avvn-test-000000.tar`, mặc định bỏ 8 shard nhiễu
                         `avvn-test_snr_*_interferer_*.tar`) + các shard `avvn-train-*.tar`
                         theo `--target-train-hours` / `--max-train-shards`, bỏ qua tệp sẵn có.
  - download-grid      : Tải các speaker mẫu của GRID (`.mpg` + `.align`) để kiểm thử ROI.

Mọi thư viện ngoài CI (`huggingface_hub`, `requests`, `tqdm`, `dotenv`) được lazy-import trong hàm.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_VICOCKTAIL_REPO = "nguyenvulebinh/ViCocktail"
DEFAULT_VICOCKTAIL_DIR = Path("data/raw/vicocktail")
DEFAULT_GRID_DIR = Path("data/raw/grid")
DEFAULT_GRID_VIDEO_URL = (
    "https://spandh.dcs.shef.ac.uk/gridcorpus/{speaker}/video/{speaker}.mpg_vcd.zip"
)
DEFAULT_GRID_ALIGN_URL = (
    "https://spandh.dcs.shef.ac.uk/gridcorpus/{speaker}/align/{speaker}.tar"
)
USER_AGENT = "VSR-VN-OptionA-DataPrep/1.0"
LIGHTWEIGHT_META_EXTS = {".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".tsv", ".csv"}


def _configure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError, AttributeError):
            return


def _load_env_if_available(env_file: Path = Path(".env")) -> None:
    if not env_file.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        for raw_line in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
        return
    load_dotenv(dotenv_path=env_file, override=False)


def _require_huggingface_hub() -> tuple[Any, Any]:
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Thiếu thư viện `huggingface_hub`. Hãy cài đặt bằng:\n"
            "  python -m pip install huggingface-hub"
        ) from exc
    return HfApi, hf_hub_download


def _get_optional_requests() -> Any | None:
    try:
        import requests
    except ImportError:
        return None
    return requests


def _get_optional_tqdm() -> Any | None:
    try:
        from tqdm import tqdm
    except ImportError:
        return None
    return tqdm


def _format_bytes(num_bytes: int | None) -> str:
    if num_bytes is None or num_bytes < 0:
        return "N/A"
    mb = num_bytes / (1024 * 1024)
    gb = num_bytes / (1024 * 1024 * 1024)
    if gb >= 1.0:
        return f"{gb:.2f} GB ({mb:.1f} MB)"
    return f"{mb:.2f} MB ({num_bytes:,} B)"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.move(str(tmp_path), str(path))


def classify_repo_path(rel_path: str) -> str:
    """Phân loại đường dẫn tệp trong kho ViCocktail (`test`, `test_noisy`, `val`, `train`, `metadata`)."""
    low = rel_path.lower().replace("\\", "/")
    parts = [part for part in re.split(r"[/._\-]+", low) if part]
    name = Path(low).name

    if name in {"readme.md", "dataset_infos.json", ".gitattributes"}:
        return "metadata"
    if "snr" in parts and "interferer" in parts:
        return "test_noisy"
    if any(tok in parts for tok in ("test", "testset", "eval")):
        return "test"
    if any(tok in parts for tok in ("val", "valid", "validation", "dev")):
        return "val"
    if any(tok in parts for tok in ("train", "trainset")):
        return "train"
    if Path(low).suffix in LIGHTWEIGHT_META_EXTS:
        return "metadata"
    return "other"


def _list_hf_repo_files_with_sizes(
    api: Any,
    repo_id: str,
    revision: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Liệt kê cây tệp và kích thước trên Hugging Face mà không tải payload nặng."""
    entries: list[dict[str, Any]] = []
    if hasattr(api, "list_repo_tree"):
        for item in api.list_repo_tree(
            repo_id=repo_id, repo_type="dataset", revision=revision, recursive=True
        ):
            if hasattr(item, "size") and getattr(item, "rfilename", None) is not None:
                rel = item.rfilename
                size = int(item.size or 0)
            elif hasattr(item, "size") and getattr(item, "path", None) is not None:
                rel = item.path
                size = int(item.size or 0)
            else:
                continue
            entries.append(
                {
                    "path": rel,
                    "size_bytes": size,
                    "split": classify_repo_path(rel),
                    "ext": Path(rel).suffix.lower() or "<no_ext>",
                }
            )
    else:
        info = api.repo_info(
            repo_id=repo_id, repo_type="dataset", revision=revision, files_metadata=True
        )
        for sib in getattr(info, "siblings", []) or []:
            rel = sib.rfilename
            size = int(getattr(sib, "size", 0) or 0)
            entries.append(
                {
                    "path": rel,
                    "size_bytes": size,
                    "split": classify_repo_path(rel),
                    "ext": Path(rel).suffix.lower() or "<no_ext>",
                }
            )

    card_summary: dict[str, Any] = {}
    try:
        d_info = api.dataset_info(repo_id=repo_id, revision=revision, files_metadata=False)
        card_data = getattr(d_info, "card_data", None)
        if card_data is not None and hasattr(card_data, "to_dict"):
            card_summary = card_data.to_dict()
        elif isinstance(card_data, dict):
            card_summary = card_data
    except (OSError, ValueError, RuntimeError):
        card_summary = {}

    entries.sort(key=lambda entry: entry["path"])
    return entries, card_summary


def cmd_inspect_vicocktail(args: argparse.Namespace) -> int:
    HfApi, _ = _require_huggingface_hub()
    token = args.token or os.getenv("HF_TOKEN") or None
    api = HfApi(token=token)

    print(f"[Inspect] Đang quét kho HF: {args.repo_id} (revision={args.revision})...")
    entries, card_summary = _list_hf_repo_files_with_sizes(api, args.repo_id, args.revision)
    total_bytes = sum(e["size_bytes"] for e in entries)

    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ext_counts: Counter[str] = Counter()
    top_dirs: Counter[str] = Counter()
    for entry in entries:
        by_split[entry["split"]].append(entry)
        ext_counts[entry["ext"]] += 1
        parts = Path(entry["path"]).parts
        top_part = parts[0] if len(parts) > 1 else "<root>"
        top_dirs[top_part] += 1

    print("=" * 72)
    print(f"KHO DỮ LIỆU HF: {args.repo_id} (revision={args.revision})")
    print(f"- Tổng số tệp: {len(entries):,} | Tổng dung lượng: {_format_bytes(total_bytes)}")
    print(f"- Thư mục cấp 1: {dict(top_dirs.most_common(12))}")
    print(f"- Định dạng tệp: {dict(ext_counts.most_common(12))}")
    if card_summary.get("dataset_info"):
        print(f"- Dataset card: {json.dumps(card_summary['dataset_info'], ensure_ascii=False)[:400]}")

    for split_name in ("test", "test_noisy", "val", "train", "metadata", "other"):
        items = by_split.get(split_name, [])
        if not items:
            continue
        sp_bytes = sum(x["size_bytes"] for x in items)
        sp_exts = Counter(x["ext"] for x in items)
        print(
            f"  - [{split_name:10s}]: {len(items):5d} tệp | {_format_bytes(sp_bytes)} "
            f"| exts={dict(sp_exts.most_common(6))}"
        )
        for sample in items[: args.max_preview]:
            print(f"      * {sample['path']} ({_format_bytes(sample['size_bytes'])})")
        if len(items) > args.max_preview:
            print(f"      ... (+{len(items) - args.max_preview} tệp khác)")
    print("=" * 72)

    if args.json_out:
        payload = {
            "repo_id": args.repo_id,
            "revision": args.revision,
            "total_files": len(entries),
            "total_bytes": total_bytes,
            "splits": {
                sp: {
                    "count": len(items),
                    "total_bytes": sum(x["size_bytes"] for x in items),
                    "sample_paths": [x["path"] for x in items[:20]],
                }
                for sp, items in by_split.items()
            },
            "extensions": dict(ext_counts),
        }
        _atomic_write_json(args.json_out, payload)
        print(f"[Inspect] Đã lưu JSON tại: {args.json_out.as_posix()}")
    return 0


def _group_train_units(
    train_entries: list[dict[str, Any]],
    seed: int,
) -> tuple[list[list[dict[str, Any]]], str]:
    if not train_entries:
        return [], "empty"

    shard_like = sum(
        1
        for e in train_entries
        if re.search(r"(shard|part|chunk|-\d{4,}-of-\d{4,})", Path(e["path"]).name.lower())
        or Path(e["path"]).suffix.lower() in {".parquet", ".tar", ".tgz", ".gz", ".zip"}
    )
    if shard_like >= max(1, len(train_entries) // 2):
        sorted_entries = sorted(train_entries, key=lambda e: e["path"])
        return [[e] for e in sorted_entries], "shard_sequential"

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in train_entries:
        parts = Path(e["path"]).parts
        key = "/".join(parts[:-1]) if len(parts) >= 2 else e["path"]
        grouped[key].append(e)
    units = [sorted(v, key=lambda x: x["path"]) for _, v in sorted(grouped.items())]
    random.Random(seed).shuffle(units)
    return units, "speaker_or_dir_grouped"


def select_vicocktail_files(
    entries: list[dict[str, Any]],
    target_train_hours: float,
    total_train_hours_estimate: float = 269.0,
    max_metadata_bytes: int = 50 * 1024 * 1024,
    seed: int = 42,
    *,
    include_noisy_test: bool = False,
    max_train_shards: int | None = None,
) -> dict[str, Any]:
    """Chọn metadata, test sạch (bỏ 8 shard nhiễu mặc định) và các shard train đủ giờ mục tiêu."""
    metadata_files: list[dict[str, Any]] = []
    test_files: list[dict[str, Any]] = []
    skipped_noisy_test_files: list[dict[str, Any]] = []
    train_candidates: list[dict[str, Any]] = []

    for e in entries:
        sp = e["split"]
        ext = e["ext"]
        if sp == "test":
            test_files.append(e)
        elif sp == "test_noisy":
            if include_noisy_test:
                test_files.append(e)
            else:
                skipped_noisy_test_files.append(e)
        elif sp == "train":
            if ext in LIGHTWEIGHT_META_EXTS and e["size_bytes"] <= max_metadata_bytes:
                metadata_files.append(e)
            else:
                train_candidates.append(e)
        elif sp == "metadata" or (
            ext in LIGHTWEIGHT_META_EXTS and e["size_bytes"] <= max_metadata_bytes
        ):
            metadata_files.append(e)

    units, grouping_mode = _group_train_units(train_candidates, seed=seed)
    total_train_bytes = sum(e["size_bytes"] for e in train_candidates)
    ratio = (
        1.0
        if total_train_hours_estimate <= 0
        else min(1.0, max(0.0, target_train_hours / total_train_hours_estimate))
    )
    target_train_bytes = math.ceil(total_train_bytes * ratio)

    selected_units: list[list[dict[str, Any]]] = []
    selected_train_bytes = 0
    for unit in units:
        if max_train_shards is not None and len(selected_units) >= max(0, max_train_shards):
            break
        if selected_train_bytes >= target_train_bytes and len(selected_units) > 0:
            est_hrs = (
                total_train_hours_estimate * (selected_train_bytes / total_train_bytes)
                if total_train_bytes > 0
                else 0.0
            )
            if not (grouping_mode == "shard_sequential" and est_hrs < target_train_hours + 1.5):
                break
        selected_units.append(unit)
        selected_train_bytes += sum(x["size_bytes"] for x in unit)

    selected_train_files = [item for unit in selected_units for item in unit]
    est_selected_hours = (
        total_train_hours_estimate * (selected_train_bytes / total_train_bytes)
        if total_train_bytes > 0
        else 0.0
    )

    return {
        "grouping_mode": grouping_mode,
        "metadata_files": metadata_files,
        "test_files": test_files,
        "skipped_noisy_test_files": skipped_noisy_test_files,
        "selected_train_files": selected_train_files,
        "selected_train_units": len(selected_units),
        "total_train_units": len(units),
        "total_train_bytes": total_train_bytes,
        "selected_train_bytes": selected_train_bytes,
        "estimated_selected_train_hours": round(est_selected_hours, 2),
    }


def cmd_download_vicocktail(args: argparse.Namespace) -> int:
    HfApi, hf_hub_download = _require_huggingface_hub()
    tqdm = _get_optional_tqdm()
    token = args.token or os.getenv("HF_TOKEN") or None
    api = HfApi(token=token)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "download_log.json"

    print(f"[ViCocktail] Đang lấy danh sách tệp từ {args.repo_id} (revision={args.revision})...")
    entries, _ = _list_hf_repo_files_with_sizes(api, args.repo_id, args.revision)
    plan = select_vicocktail_files(
        entries,
        target_train_hours=args.target_train_hours,
        total_train_hours_estimate=args.total_train_hours_estimate,
        max_metadata_bytes=int(args.max_metadata_mb * 1024 * 1024),
        seed=args.seed,
        include_noisy_test=bool(args.include_noisy_test),
        max_train_shards=args.max_train_shards,
    )

    print(
        f"[Plan] mode={plan['grouping_mode']} | metadata={len(plan['metadata_files'])} | "
        f"test={len(plan['test_files'])} ({_format_bytes(sum(x['size_bytes'] for x in plan['test_files']))}) | "
        f"skipped_noisy_test={len(plan['skipped_noisy_test_files'])} | "
        f"train={len(plan['selected_train_files'])} shards (~{plan['estimated_selected_train_hours']:.1f}h)"
    )

    if args.dry_run:
        if plan["selected_train_files"]:
            print(
                f"[Dry-Run] Train shards: {plan['selected_train_files'][0]['path']} .. "
                f"{plan['selected_train_files'][-1]['path']}"
            )
        return 0

    existing_log: dict[str, Any] = {}
    if log_path.is_file() and not args.force:
        try:
            existing_log = json.loads(log_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_log = {}

    completed: dict[str, dict[str, Any]] = dict(existing_log.get("completed_files") or {})
    failed: dict[str, str] = {}
    skipped_existing = 0

    ordered_queue = (
        [("metadata", x) for x in plan["metadata_files"]]
        + [("test", x) for x in plan["test_files"]]
        + [("train", x) for x in plan["selected_train_files"]]
    )

    def _save_log() -> None:
        _atomic_write_json(
            log_path,
            {
                "updated_at_utc": datetime.now(UTC).isoformat(),
                "repo_id": args.repo_id,
                "revision": args.revision,
                "target_train_hours": args.target_train_hours,
                "include_noisy_test": bool(args.include_noisy_test),
                "max_train_shards": args.max_train_shards,
                "estimated_selected_train_hours": plan["estimated_selected_train_hours"],
                "grouping_mode": plan["grouping_mode"],
                "completed_count": len(completed),
                "skipped_existing_count": skipped_existing,
                "failed_count": len(failed),
                "completed_files": completed,
                "failed_files": failed,
            },
        )

    iterator = tqdm(ordered_queue, desc="ViCocktail HF", unit="file") if tqdm else ordered_queue
    for role, item in iterator:
        rel_path = item["path"]
        expected_size = int(item["size_bytes"] or 0)
        local_target = out_dir / rel_path
        local_matches = (
            local_target.is_file()
            and expected_size > 0
            and local_target.stat().st_size == expected_size
        )
        logged_matches = (
            rel_path in completed
            and local_target.is_file()
            and (expected_size == 0 or local_target.stat().st_size == expected_size)
        )
        if not args.force and (local_matches or logged_matches):
            skipped_existing += 1
            completed[rel_path] = {
                "role": role,
                "size_bytes": local_target.stat().st_size,
                "status": "completed",
                "source": "existing_local_match",
            }
            _save_log()
            continue

        try:
            hf_hub_download(
                repo_id=args.repo_id,
                repo_type="dataset",
                revision=args.revision,
                filename=rel_path,
                local_dir=str(out_dir),
                token=token,
                force_download=bool(args.force),
            )
            actual_size = local_target.stat().st_size if local_target.is_file() else expected_size
            completed[rel_path] = {
                "role": role,
                "size_bytes": actual_size,
                "status": "completed",
            }
            failed.pop(rel_path, None)
        except (OSError, ValueError, RuntimeError) as exc:
            failed[rel_path] = str(exc)[:300]
            print(f"  ! Lỗi tải {rel_path}: {exc}", file=sys.stderr)
        finally:
            _save_log()

    print(
        f"[ViCocktail] Hoàn tất: {len(completed)}/{len(ordered_queue)} tệp sẵn sàng "
        f"(bỏ qua sẵn có={skipped_existing}), {len(failed)} lỗi."
    )
    return 1 if failed else 0


def _normalize_grid_speaker(raw: str) -> str:
    cleaned = raw.strip().lower()
    if cleaned.isdigit():
        cleaned = f"s{cleaned}"
    if not re.fullmatch(r"s([1-9]|[12][0-9]|3[0-4])", cleaned):
        raise ValueError(f"Mã người nói GRID không hợp lệ: {raw!r} (hợp lệ: s1..s34).")
    return cleaned


def _download_with_resume(url: str, dest: Path, timeout: int, force: bool) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0 and not force:
        return dest

    requests = _get_optional_requests()
    tqdm = _get_optional_tqdm()
    part_path = dest.with_suffix(dest.suffix + ".part")
    existing_bytes = part_path.stat().st_size if (part_path.is_file() and not force) else 0
    if force and part_path.is_file():
        part_path.unlink()

    headers = {"User-Agent": USER_AGENT}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    if requests is not None:
        with requests.get(
            url, headers=headers, stream=True, allow_redirects=True, timeout=timeout
        ) as resp:
            if resp.status_code == 416 and part_path.is_file():
                shutil.move(str(part_path), str(dest))
                return dest
            resp.raise_for_status()
            mode = "ab" if (resp.status_code == 206 and existing_bytes > 0) else "wb"
            total = int(resp.headers.get("Content-Length") or 0)
            pbar = (
                tqdm(
                    total=(existing_bytes + total) if (mode == "ab" and total) else (total or None),
                    initial=existing_bytes if mode == "ab" else 0,
                    unit="B",
                    unit_scale=True,
                    desc=dest.name,
                )
                if tqdm is not None
                else None
            )
            try:
                with part_path.open(mode) as handle:
                    for chunk in resp.iter_content(chunk_size=128 * 1024):
                        if chunk:
                            handle.write(chunk)
                            if pbar is not None:
                                pbar.update(len(chunk))
            finally:
                if pbar is not None:
                    pbar.close()
    else:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp, part_path.open("wb") as handle:
            shutil.copyfileobj(resp, handle, length=128 * 1024)

    shutil.move(str(part_path), str(dest))
    return dest


def _safe_extract_archive(archive_path: Path, target_dir: Path) -> None:
    target_root = target_dir.resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                dest = (target_root / member.filename).resolve()
                if not (dest == target_root or str(dest).startswith(str(target_root) + os.sep)):
                    raise RuntimeError(f"Blocked unsafe zip path: {member.filename}")
            zf.extractall(target_root)
    elif tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                dest = (target_root / member.name).resolve()
                if not (dest == target_root or str(dest).startswith(str(target_root) + os.sep)):
                    raise RuntimeError(f"Blocked unsafe tar path: {member.name}")
            if sys.version_info >= (3, 12):
                tf.extractall(target_root, filter="data")
            else:
                tf.extractall(target_root)


def cmd_download_grid(args: argparse.Namespace) -> int:
    speakers = [_normalize_grid_speaker(s) for s in args.speakers]
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    archives_dir = out_dir / "_archives"

    report_speakers: dict[str, Any] = {}
    has_errors = False

    for spk in speakers:
        if spk == "s21":
            print("  ! Lưu ý: speaker s21 của GRID không có dữ liệu video gốc.", file=sys.stderr)
        video_url = args.video_url_template.format(speaker=spk)
        align_url = args.align_url_template.format(speaker=spk)
        video_archive = archives_dir / f"{spk}.mpg_vcd.zip"
        align_archive = archives_dir / f"{spk}.tar"
        spk_dir = out_dir / spk

        print(f"[GRID] Đang chuẩn bị speaker {spk} -> {spk_dir.as_posix()}...")
        try:
            _download_with_resume(video_url, video_archive, timeout=args.timeout, force=args.force)
            _download_with_resume(align_url, align_archive, timeout=args.timeout, force=args.force)
            if not args.skip_extract:
                _safe_extract_archive(video_archive, spk_dir / "video")
                _safe_extract_archive(align_archive, spk_dir / "align")
            video_count = len(list((spk_dir / "video").rglob("*.mpg"))) + len(
                list((spk_dir / "video").rglob("*.mp4"))
            )
            align_count = len(list((spk_dir / "align").rglob("*.align")))
            report_speakers[spk] = {
                "status": "completed",
                "video_files": video_count,
                "align_files": align_count,
            }
            print(f"  -> {spk}: {video_count} tệp video, {align_count} tệp align.")
        except (urllib.error.URLError, OSError, RuntimeError, ValueError) as exc:
            has_errors = True
            report_speakers[spk] = {"status": "failed", "error": str(exc)[:300]}
            print(f"  ! Lỗi tải/giải nén {spk}: {exc}", file=sys.stderr)

    log_path = out_dir / "download_log.json"
    _atomic_write_json(
        log_path,
        {
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "speakers": report_speakers,
        },
    )
    print(f"[GRID] Đã lưu log tại: {log_path.as_posix()}")
    return 1 if has_errors else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tải dữ liệu chọn lọc theo Phương án A (ViCocktail + GRID)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_insp = sub.add_parser(
        "inspect-vicocktail",
        help="Liệt kê cây tệp và dung lượng kho HF ViCocktail.",
    )
    p_insp.add_argument("--repo-id", default=DEFAULT_VICOCKTAIL_REPO)
    p_insp.add_argument("--revision", default="main")
    p_insp.add_argument("--token", default=None)
    p_insp.add_argument("--max-preview", type=int, default=8)
    p_insp.add_argument("--json-out", type=Path, default=None)

    p_dl_vi = sub.add_parser(
        "download-vicocktail",
        help="Tải test sạch (avvn-test-000000.tar) và các shard train theo giờ mục tiêu.",
    )
    p_dl_vi.add_argument("--repo-id", default=DEFAULT_VICOCKTAIL_REPO)
    p_dl_vi.add_argument("--revision", default="main")
    p_dl_vi.add_argument("--token", default=None)
    p_dl_vi.add_argument("--target-train-hours", type=float, default=35.0)
    p_dl_vi.add_argument("--total-train-hours-estimate", type=float, default=269.0)
    p_dl_vi.add_argument("--max-train-shards", type=int, default=None)
    p_dl_vi.add_argument("--include-noisy-test", action="store_true")
    p_dl_vi.add_argument("--max-metadata-mb", type=float, default=50.0)
    p_dl_vi.add_argument("--out-dir", type=Path, default=DEFAULT_VICOCKTAIL_DIR)
    p_dl_vi.add_argument("--seed", type=int, default=42)
    p_dl_vi.add_argument("--dry-run", action="store_true")
    p_dl_vi.add_argument("--force", action="store_true")

    p_dl_grid = sub.add_parser(
        "download-grid",
        help="Tải các speaker mẫu của GRID (video + align).",
    )
    p_dl_grid.add_argument("--speakers", nargs="+", default=["s1", "s2"])
    p_dl_grid.add_argument("--out-dir", type=Path, default=DEFAULT_GRID_DIR)
    p_dl_grid.add_argument("--video-url-template", default=DEFAULT_GRID_VIDEO_URL)
    p_dl_grid.add_argument("--align-url-template", default=DEFAULT_GRID_ALIGN_URL)
    p_dl_grid.add_argument("--skip-extract", action="store_true")
    p_dl_grid.add_argument("--force", action="store_true")
    p_dl_grid.add_argument("--timeout", type=int, default=180)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    _configure_utf8_stdout()
    _load_env_if_available()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "inspect-vicocktail":
        return cmd_inspect_vicocktail(args)
    if args.command == "download-vicocktail":
        return cmd_download_vicocktail(args)
    if args.command == "download-grid":
        return cmd_download_grid(args)
    parser.error(f"Unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
