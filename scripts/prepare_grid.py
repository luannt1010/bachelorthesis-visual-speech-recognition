"""Chuẩn bị GRID 4 speaker (s1–s4) cho kiểm tra hội tụ "seen speaker" (Gate 1, TASK_P2).

Các bước (chạy lại được, bước đã xong thì bỏ qua):

1. ``download``: tải video (bản normal ``.mpg_vcd.zip``, ~480 MB/speaker) và align
   (``.tar``) từ trang GRID chính thức https://spandh.dcs.shef.ac.uk/gridcorpus/
   vào ``data/raw/grid/_downloads/``. Corpus "freely available for research use";
   bản Zenodo (DOI 10.5281/zenodo.3625687) ghi CC BY 4.0.
2. ``unpack``: giải nén thành ``data/raw/grid/<spk>/<clip>.mpg`` và
   ``data/raw/grid/<spk>/align/<clip>.align``, đúng layout ``scan_grid_records`` đọc.
3. ``manifest``: quét bằng ``scan_grid_records``, bỏ clip lỗi, chia train/val/test
   **theo từng speaker** (cả 4 speaker có mặt ở cả 3 tập, mặc định 90/5/5, cố định theo
   seed) rồi ghi ``data/manifests/grid_seen4/{train,val,test,overfit_16}.tsv``,
   ``vocab.json`` và ``manifest_summary.json``. Khác ``build_manifest.py --dataset grid``
   (chia tách speaker): Gate 1 đo GRID *seen*.
4. ``roi`` (chỉ khi có ``--extract-roi``): gọi ``scripts/extract_roi.py`` để cắt ROI môi.

Ví dụ::

    python -m scripts.prepare_grid                       # tải + giải nén + manifest
    python -m scripts.prepare_grid --steps manifest roi --extract-roi
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE_URL = "https://spandh.dcs.shef.ac.uk/gridcorpus"
DEFAULT_SPEAKERS = ("s1", "s2", "s3", "s4")
STEPS = ("download", "unpack", "manifest", "roi")


def _utf8_stdout() -> None:
    """Windows ghi stdout ra file bằng cp1252; đổi sang UTF-8 để in được tiếng Việt."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def speaker_urls(speaker: str) -> dict[str, str]:
    return {
        "video": f"{BASE_URL}/{speaker}/video/{speaker}.mpg_vcd.zip",
        "align": f"{BASE_URL}/{speaker}/align/{speaker}.tar",
    }


def download(url: str, target: Path) -> Path:
    """Tải ``url`` về ``target`` (bỏ qua nếu đã có); ghi ``.part`` rồi đổi tên khi xong."""
    if target.is_file() and target.stat().st_size > 0:
        print(f"[grid] đã có {target.name}", flush=True)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "vsr-thesis-data-prep"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done, next_report = 0, 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if done >= next_report:
                size = f"/{total / 2**20:.0f}" if total else ""
                print(f"[grid] {target.name}: {done / 2**20:.0f}{size} MB", flush=True)
                next_report += 100 << 20
    if total and partial.stat().st_size != total:
        raise OSError(f"{url}: got {partial.stat().st_size} bytes, expected {total}")
    partial.replace(target)
    return target


def _copy_member(source, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name + ".part")
    with temp.open("wb") as out:
        shutil.copyfileobj(source, out)
    temp.replace(destination)


def unpack_speaker(speaker: str, downloads: Path, raw_dir: Path) -> dict[str, int]:
    """Chỉ lấy file ``.mpg``/``.align`` và chỉ dùng tên file (không theo đường dẫn trong archive)."""
    counts = {"mpg": 0, "align": 0}
    with zipfile.ZipFile(downloads / f"{speaker}.mpg_vcd.zip") as archive:
        for info in archive.infolist():
            name = Path(info.filename).name
            if info.is_dir() or not name.lower().endswith(".mpg") or name.startswith("."):
                continue
            target = raw_dir / speaker / name
            if not (target.is_file() and target.stat().st_size == info.file_size):
                with archive.open(info) as source:
                    _copy_member(source, target)
            counts["mpg"] += 1
    with tarfile.open(downloads / f"{speaker}.tar") as archive:
        for member in archive.getmembers():
            name = Path(member.name).name
            if not member.isfile() or not name.lower().endswith(".align") or name.startswith("."):
                continue
            target = raw_dir / speaker / "align" / name
            if not target.is_file():
                _copy_member(archive.extractfile(member), target)
            counts["align"] += 1
    return counts


def split_seen_speakers(records, ratios: tuple[float, float, float], seed: int):
    """Chia clip của từng speaker theo tỉ lệ train/val/test (mọi speaker có mặt ở cả 3 tập)."""
    by_speaker = defaultdict(list)
    for record in records:
        by_speaker[record.speaker_id].append(record)
    splits = {"train": [], "val": [], "test": []}
    for speaker in sorted(by_speaker):
        clips = sorted(by_speaker[speaker], key=lambda r: r.clip_id)
        random.Random(f"{seed}-{speaker}").shuffle(clips)
        n_test = max(1, round(len(clips) * ratios[2]))
        n_val = max(1, round(len(clips) * ratios[1]))
        if n_test + n_val >= len(clips):
            raise ValueError(f"{speaker}: too few clips ({len(clips)}) for the requested split")
        splits["test"].extend(clips[:n_test])
        splits["val"].extend(clips[n_test : n_test + n_val])
        splits["train"].extend(clips[n_test + n_val :])
    return splits


def build_manifests(raw_dir: Path, out_dir: Path, speakers, ratios, seed: int, overfit_size: int) -> dict:
    from dataclasses import replace

    from scripts.build_manifest import _records_to_manifest_rows, write_manifest_tsv
    from src.data.sources import scan_grid_records
    from src.data.tokenizer import CharTokenizer

    records = scan_grid_records(raw_dir, repo_root=ROOT)
    wanted = set(speakers)
    records = [r for r in records if r.speaker_id in wanted]
    errors = defaultdict(int)
    for record in records:
        if record.error_type:
            errors[record.error_type] += 1
    valid = [r for r in records if not r.error_type]
    missing = wanted - {r.speaker_id for r in valid}
    if missing:
        raise ValueError(f"No valid GRID clips for speakers {sorted(missing)} in {raw_dir}")

    splits = split_seen_speakers(valid, ratios, seed)
    manifests = {
        split: _records_to_manifest_rows([replace(r, split=split) for r in recs], dataset="grid", split=split)
        for split, recs in splits.items()
    }
    overfit = sorted(manifests["train"], key=lambda r: r.id)
    random.Random(seed).shuffle(overfit)
    manifests["overfit_16"] = sorted(overfit[:overfit_size], key=lambda r: r.id)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in manifests.items():
        write_manifest_tsv(out_dir / f"{name}.tsv", rows)
    # Chuẩn hóa nhãn giống configs/data/grid_seen4.yaml (lowercase: true).
    tokenizer = CharTokenizer.build_from_manifest(
        out_dir / "train.tsv", split="train", lowercase=True, collapse_whitespace=True
    )
    tokenizer.save(out_dir / "vocab.json")
    return write_summary(
        out_dir,
        list(manifests),
        {
            "dataset": "grid",
            "protocol": "seen_speakers",
            "speakers": sorted(wanted),
            "ratios": {"train": ratios[0], "val": ratios[1], "test": ratios[2]},
            "seed": seed,
            "errors": dict(errors),
            "vocab_size": len(tokenizer),
        },
    )


def write_summary(out_dir: Path, split_names, meta: dict) -> dict:
    """Ghi ``manifest_summary.json`` theo schema chung của repo.

    ``splits``/``files`` do ``update_manifest_summary_file`` (``compute_manifest_split_stats``)
    tính từ các TSV vừa ghi, nên ``validate_manifest_consistency(check_summary=True)`` đọc được.
    """
    from src.data.sources import update_manifest_summary_file

    summary_path = out_dir / "manifest_summary.json"
    summary_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    update_manifest_summary_file(out_dir, [out_dir / f"{name}.tsv" for name in split_names])
    return json.loads(summary_path.read_text(encoding="utf-8"))


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--speakers", nargs="+", default=list(DEFAULT_SPEAKERS))
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=["download", "unpack", "manifest"])
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/grid"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/manifests/grid_seen4"))
    parser.add_argument("--ratios", nargs=3, type=float, default=[0.9, 0.05, 0.05],
                        metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overfit-size", type=int, default=16)
    parser.add_argument("--extract-roi", action="store_true", help="Cho phép bước roi (chạy lâu)")
    parser.add_argument("--detector", default="mediapipe")
    args = parser.parse_args(argv)
    if abs(sum(args.ratios) - 1.0) > 1e-6 or min(args.ratios) <= 0:
        parser.error("--ratios must be positive and sum to 1")
    if "roi" in args.steps and not args.extract_roi:
        parser.error("step roi runs face/landmark detection on every clip; add --extract-roi")
    return args


def main(argv=None) -> dict:
    _utf8_stdout()
    args = parse_args(argv)
    raw_dir = (ROOT / args.raw_dir).resolve()
    downloads = raw_dir / "_downloads"
    out_dir = (ROOT / args.out_dir).resolve()
    result = {}

    if "download" in args.steps:
        for speaker in args.speakers:
            urls = speaker_urls(speaker)
            download(urls["align"], downloads / f"{speaker}.tar")
            download(urls["video"], downloads / f"{speaker}.mpg_vcd.zip")
    if "unpack" in args.steps:
        for speaker in args.speakers:
            counts = unpack_speaker(speaker, downloads, raw_dir)
            print(f"[grid] {speaker}: {counts['mpg']} video, {counts['align']} align", flush=True)
            result[speaker] = counts
    if "manifest" in args.steps:
        summary = build_manifests(raw_dir, out_dir, args.speakers, tuple(args.ratios), args.seed,
                                  args.overfit_size)
        print(json.dumps(summary["splits"], indent=2), flush=True)
        result["summary"] = summary
    if "roi" in args.steps:
        from scripts.extract_roi import main as extract_roi

        manifests = [out_dir / f"{name}.tsv" for name in ("train", "val", "test")]
        code = extract_roi([
            "--manifests", *map(str, manifests),
            "--config", "configs/data/grid_seen4.yaml",
            "--raw-root", str(raw_dir),
            "--mode", "face_crop", "--detector", args.detector,
            "--skip-existing", "--update-manifest-frames",
            "--stats-out", str(out_dir / "preprocess_stats.json"),
        ])
        if code:
            raise SystemExit(code)
    return result


if __name__ == "__main__":
    main()
