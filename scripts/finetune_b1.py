"""Fine-tune B1 (AV-HuBERT, chỉ video) trên manifest của dự án rồi xuất dự đoán val/test.

- Nhãn ``.wrd`` và câu dùng để train SentencePiece đều qua ``normalize_label``
  (NFC + chữ thường + gộp khoảng trắng), nên tokenizer và nhãn khớp nhau.
- ``avi_cache_dir``: ROI ``.npy`` được đổi sang ``.avi`` (FFV1) một lần, đặt theo
  đường dẫn ROI, rồi dùng lại cho mọi seed và mọi manifest (5h ⊂ 10h ⊂ 30h).
  File ``.avi`` được ghi lại khi ``.npy`` mới hơn. ``null`` thì ghi vào run dir như cũ.
- ``train.max_tokens``: số frame video tối đa mỗi batch (``dataset.max_tokens``
  của Fairseq), gom nhiều clip ngắn vào một batch thay vì ``batch_size`` cố định.

Script chạy trong môi trường ``avhubert`` (Python 3.8).
"""

import argparse
import csv
import hashlib
import os
import subprocess
import sys
import unicodedata
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from src.models.b1_avhubert.infer_wrapper import InferAVHuBert, load_config
from src.utils.io import read_json, write_json, write_jsonl
from src.utils.profiler import profile_phase
from src.utils.seed import seed_everything

ROOT = Path(__file__).resolve().parents[1]
ROI_ROOT = Path("data/processed/roi")


def normalize_label(text):
    """NFC + chữ thường + gộp khoảng trắng, dùng chung cho nhãn và SentencePiece."""
    text = unicodedata.normalize("NFC", text)
    return unicodedata.normalize("NFC", " ".join(text.lower().split()))


def _read_manifest(manifest_path, split=None, require_frames=False):
    fields = {"id", "roi_path", "transcript", "split"}
    if require_frames:
        fields.add("num_frames")

    with Path(manifest_path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        missing = fields - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{manifest_path}: missing columns {sorted(missing)}")
        rows = list(reader)

    splits = {row["split"] for row in rows}
    if len(splits) != 1 or not splits <= {"train", "val", "test"}:
        raise ValueError(f"{manifest_path}: expected one non-empty train, val, or test split")
    if split is not None and splits != {split}:
        raise ValueError(f"{manifest_path}: expected split {split}, got {splits}")

    ids = set()
    for row in rows:
        clip_id = row["id"]
        if not clip_id or not clip_id.strip() or any(char in clip_id for char in "\t\r\n:"):
            raise ValueError(f"{manifest_path}: invalid clip ID {clip_id!r}")
        if clip_id in ids:
            raise ValueError(f"{manifest_path}: duplicate clip ID {clip_id!r}")
        ids.add(clip_id)
        if not row["roi_path"] or not row["roi_path"].strip():
            raise ValueError(f"{manifest_path}: missing ROI path for {clip_id!r}")
        if row["transcript"] is None:
            raise ValueError(f"{manifest_path}: missing transcript field for {clip_id!r}")
    return rows


def write_roi_video(roi_path, video_path):
    import cv2

    roi = np.load(roi_path, allow_pickle=False)
    if roi.ndim != 3 or roi.shape[1:] != (96, 96) or roi.shape[0] == 0:
        raise ValueError(f"{roi_path}: expected a non-empty (T, 96, 96) ROI, got {roi.shape}")
    if roi.dtype != np.uint8:
        raise ValueError(f"{roi_path}: expected uint8 ROI, got {roi.dtype}")

    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"FFV1"), 25.0, (96, 96), isColor=False
    )
    try:
        if not writer.isOpened():
            raise RuntimeError(f"Could not open FFV1 video writer for {video_path}")
        for frame in roi:
            writer.write(frame)
    finally:
        writer.release()
    return roi.shape[0]


def _roi_frame_count(roi_path):
    """Đọc số frame từ header ``.npy`` (không nạp dữ liệu) và kiểm tra shape."""
    roi = np.load(roi_path, mmap_mode="r", allow_pickle=False)
    if roi.ndim != 3 or roi.shape[1:] != (96, 96) or roi.shape[0] == 0 or roi.dtype != np.uint8:
        raise ValueError(f"{roi_path}: expected a non-empty (T, 96, 96) uint8 ROI")
    return int(roi.shape[0])


def cache_video_name(roi_path):
    """Đường dẫn tương đối của ``.avi`` trong cache, suy ra từ đường dẫn ROI trong manifest."""
    path = Path(roi_path)
    if not path.is_absolute() and ".." not in path.parts:
        parts = path.parts
        if parts[: len(ROI_ROOT.parts)] == ROI_ROOT.parts:
            path = Path(*parts[len(ROI_ROOT.parts):])
        return path.with_suffix(".avi").as_posix()
    digest = hashlib.sha1(str((ROOT / path).resolve()).encode("utf-8")).hexdigest()[:16]
    return f"_external/{digest}.avi"


def cached_roi_video(roi_path, video_path):
    """Ghi ``.avi`` nếu chưa có, rỗng hoặc cũ hơn ROI, rồi trả về số frame."""
    roi_path, video_path = Path(roi_path), Path(video_path)
    if video_path.is_file():
        cached = video_path.stat()
        if cached.st_size > 0 and cached.st_mtime_ns >= roi_path.stat().st_mtime_ns:
            return _roi_frame_count(roi_path)
    # Ghi vào file tạm rồi đổi tên: lần chạy bị ngắt không để lại .avi dở dang.
    temp_path = video_path.with_name(f".{video_path.stem}.{os.getpid()}.tmp.avi")
    try:
        frame_count = write_roi_video(roi_path, temp_path)
        os.replace(str(temp_path), str(video_path))
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return frame_count


def prepare_split(manifest_path, split_name, data_dir, avi_cache_dir=None):
    if split_name not in {"train", "valid"}:
        raise ValueError(f"Unsupported Fairseq split: {split_name!r}")
    project_split = "val" if split_name == "valid" else "train"
    rows = _read_manifest(manifest_path, split=project_split, require_frames=True)
    data_dir = Path(data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    roi_dir = Path(avi_cache_dir).resolve() if avi_cache_dir else data_dir / "roi"
    roi_dir.mkdir(parents=True, exist_ok=True)

    tsv_lines = [roi_dir.as_posix()]
    transcripts = []
    for index, row in enumerate(rows):
        clip_id = row["id"]
        if "\n" in row["transcript"] or "\r" in row["transcript"]:
            raise ValueError(f"{manifest_path}: expected one transcript line for {clip_id!r}")
        transcript = normalize_label(row["transcript"])
        if not transcript:
            raise ValueError(f"{manifest_path}: expected one transcript line for {clip_id!r}")
        try:
            expected_frames = int(row["num_frames"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{manifest_path}: invalid num_frames for {clip_id!r}") from error

        roi_path = ROOT / row["roi_path"]
        if avi_cache_dir:
            video_name = cache_video_name(row["roi_path"])
            (roi_dir / video_name).parent.mkdir(parents=True, exist_ok=True)
            frame_count = cached_roi_video(roi_path, roi_dir / video_name)
        else:
            video_name = f"{split_name}/{index:06d}.avi"
            frame_count = write_roi_video(roi_path, roi_dir / video_name)
        if frame_count != expected_frames:
            raise ValueError(
                f"{manifest_path}: {clip_id!r} has {frame_count} ROI frames, "
                f"expected {expected_frames}"
            )
        # AV-HuBERT expects audio columns even when task.modalities contains only video.
        tsv_lines.append(f"{clip_id}\t{video_name}\tunused.wav\t{frame_count}\t0")
        transcripts.append(transcript)

    tsv_path = data_dir / f"{split_name}.tsv"
    wrd_path = data_dir / f"{split_name}.wrd"
    # The upstream loader computes label offsets in UTF-8 bytes, so use LF on Windows too.
    for path, lines in ((tsv_path, tsv_lines), (wrd_path, transcripts)):
        with path.open("w", encoding="utf-8", newline="\n") as file:
            file.write("\n".join(lines) + "\n")
    return tsv_path, wrd_path


def build_tokenizer(train_wrd, data_dir, vocab_size=1000):
    import sentencepiece as spm

    prefix = Path(data_dir) / "tokenizer"
    with Path(train_wrd).open(encoding="utf-8") as file:
        spm.SentencePieceTrainer.Train(
            sentence_iterator=(normalize_label(line) for line in file),
            model_prefix=str(prefix),
            model_type="unigram",
            vocab_size=vocab_size,
            character_coverage=1.0,
            hard_vocab_limit=False,
            shuffle_input_sentence=False,
            num_threads=1,
            bos_id=0,
            pad_id=1,
            eos_id=2,
            unk_id=3,
        )

    tokenizer_path = prefix.with_suffix(".model")
    tokenizer = spm.SentencePieceProcessor()
    tokenizer.Load(str(tokenizer_path))
    # Fairseq inserts these four symbols itself, in the same order.
    with (prefix.parent / "dict.wrd.txt").open("w", encoding="utf-8", newline="\n") as file:
        for index in range(4, tokenizer.GetPieceSize()):
            file.write(f"{tokenizer.IdToPiece(index)} 1\n")
    return tokenizer_path


def _write_config(path, cfg):
    with Path(path).open("w", encoding="utf-8") as file:
        yaml.safe_dump(cfg, file, sort_keys=False)


def run_training(cfg, data_dir, tokenizer_path, run_dir):
    device = torch.device(cfg["device"])
    train = cfg["train"]
    max_update = train["max_update"]
    warmup_steps = train["warmup_steps"]
    freeze_updates = train["freeze_finetune_updates"]
    if not 0 <= warmup_steps < max_update or not 0 <= freeze_updates < max_update:
        raise ValueError("Warmup and encoder freeze updates must be in [0, max_update)")
    batch_size = train.get("batch_size")
    max_tokens = train.get("max_tokens")
    if batch_size is None and max_tokens is None:
        raise ValueError("Set train.batch_size, train.max_tokens or both")
    for name, value in (("batch_size", batch_size), ("max_tokens", max_tokens)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            raise ValueError(f"train.{name} must be a positive integer or null, got {value!r}")

    user_dir = Path(cfg["avhubert_user_dir"])
    recipe_path = user_dir / "conf" / "finetune" / f"{cfg['fairseq_recipe']}.yaml"
    fairseq_cfg = load_config(recipe_path)
    fairseq_cfg.pop("hydra", None)
    fairseq_cfg["common"].update(
        user_dir=str(user_dir),
        seed=cfg["seed"],
        cpu=device.type == "cpu",
        fp16=train["fp16"] and device.type == "cuda",
        tensorboard_logdir=None,
    )
    fairseq_cfg["distributed_training"].update(
        distributed_world_size=1, distributed_num_procs=1, nprocs_per_node=1
    )
    fairseq_cfg["task"].update(
        data=str(data_dir),
        label_dir=str(data_dir),
        tokenizer_bpe_model=str(tokenizer_path),
        modalities=["video"],
        max_sample_size=None,
    )
    fairseq_cfg["dataset"].update(
        # max_tokens tính theo frame video; batch_size (nếu có) chặn thêm số clip mỗi batch.
        batch_size=batch_size,
        max_tokens=max_tokens,
        num_workers=train["num_workers"],
        required_batch_size_multiple=1,
        validate_interval=1,
    )
    fairseq_cfg["model"].update(
        w2v_path=cfg["encoder_checkpoint"], freeze_finetune_updates=freeze_updates
    )
    fairseq_cfg["optimization"].update(
        max_update=max_update, lr=[train["lr"]], update_freq=[train["grad_accum_steps"]]
    )
    fairseq_cfg["lr_scheduler"].update(
        warmup_steps=warmup_steps, hold_steps=0, decay_steps=max_update - warmup_steps
    )
    fairseq_cfg["checkpoint"].update(
        save_dir=str(data_dir),
        save_interval=1,
        best_checkpoint_metric="loss",
        maximize_best_checkpoint_metric=False,
        no_last_checkpoints=True,
        no_save_optimizer_state=True,
    )

    config_path = data_dir / "training.yaml"
    stats_path = data_dir / "train_stats.json"
    _write_config(config_path, fairseq_cfg)
    # UTF-8 mode matches the upstream manifest and label reader on Windows.
    subprocess.run(
        [
            sys.executable, "-X", "utf8", "-m", "scripts.finetune_b1",
            "--train_worker", str(config_path), str(stats_path), str(device),
        ],
        cwd=ROOT,
        check=True,
    )

    checkpoint_path = data_dir / "checkpoint_best.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Fairseq did not save a validation checkpoint at {checkpoint_path}")
    best_path = checkpoint_path.replace(run_dir / "best.pt")
    return best_path, read_json(stats_path)


def _train_worker(config_path, stats_path, device):
    from fairseq import utils
    from fairseq.dataclass.configs import FairseqConfig
    from fairseq.dataclass.initialize import add_defaults
    from fairseq_cli.train import main as train
    from omegaconf import OmegaConf

    device = torch.device(device)
    cfg = OmegaConf.merge(OmegaConf.structured(FairseqConfig), OmegaConf.load(config_path))
    utils.import_user_module(Namespace(user_dir=cfg.common.user_dir))
    add_defaults(cfg)
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True, enum_to_str=True))
    OmegaConf.set_struct(cfg, True)
    seed_everything(cfg.common.seed)

    if device.type == "cuda":
        torch.cuda.set_device(device)

    peak_before_reset = 0
    reset_peak = torch.cuda.reset_peak_memory_stats

    def record_and_reset_peak(device_arg=None):
        nonlocal peak_before_reset
        peak_before_reset = max(peak_before_reset, torch.cuda.max_memory_allocated(device))
        reset_peak(device_arg)

    # Fairseq resets its counter after each update. Keep the maximum across those intervals.
    track_peak = (
        patch.object(torch.cuda, "reset_peak_memory_stats", record_and_reset_peak)
        if device.type == "cuda" else nullcontext()
    )
    with profile_phase(device) as stats, track_peak:
        train(cfg)
    if stats["peak_vram_mb"] is not None:
        stats["peak_vram_mb"] = max(stats["peak_vram_mb"], peak_before_reset / 1024**2)
    write_json(stats_path, stats)


def export_predictions(wrapper, manifest_path, output_path):
    rows = []
    infer_sec = 0.0
    peaks = []
    for row in _read_manifest(manifest_path):
        roi = np.load(ROOT / row["roi_path"], allow_pickle=False)
        with profile_phase(wrapper.device) as stats:
            hyp = wrapper.predict_roi(roi)
        infer_sec += stats["elapsed_sec"]
        if stats["peak_vram_mb"] is not None:
            peaks.append(stats["peak_vram_mb"])
        rows.append({
            "id": row["id"],
            "ref": row["transcript"],
            "hyp": hyp,
            "infer_ms": stats["elapsed_sec"] * 1000,
        })

    write_jsonl(output_path, rows)
    return {"infer_sec": infer_sec, "peak_vram_mb": max(peaks, default=None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out_dir", type=Path, help="Override run_dir from the config")
    parser.add_argument("--train_worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.train_worker:
        _train_worker(*args.train_worker)
        return
    if args.config is None:
        parser.error("--config is required")

    cfg = load_config(args.config)
    for name in ("train_manifest", "val_manifest", "test_manifest", "encoder_checkpoint", "avhubert_user_dir"):
        cfg[name] = str((ROOT / cfg[name]).resolve())
    if cfg.get("avi_cache_dir"):
        cfg["avi_cache_dir"] = str((ROOT / cfg["avi_cache_dir"]).resolve())
    device = torch.device(cfg["device"])
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {device}")
    if device.type == "cuda":
        if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
            raise ValueError(f"CUDA device is not available: {device}")
        cfg["device"] = str(torch.device("cuda", device.index or 0))

    for name in ("encoder_checkpoint", "train_manifest", "val_manifest", "test_manifest"):
        if not Path(cfg[name]).is_file():
            raise FileNotFoundError(f"{name}: {cfg[name]}")
    _read_manifest(cfg["test_manifest"], split="test")

    run_dir = (ROOT / (args.out_dir or cfg["run_dir"])).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    cfg["run_dir"] = str(run_dir)
    seed_everything(cfg["seed"])

    data_dir = run_dir / "fairseq"
    with profile_phase("cpu") as preprocess_stats:
        avi_cache_dir = cfg.get("avi_cache_dir")
        _, train_wrd = prepare_split(cfg["train_manifest"], "train", data_dir, avi_cache_dir)
        prepare_split(cfg["val_manifest"], "valid", data_dir, avi_cache_dir)
        tokenizer_path = build_tokenizer(train_wrd, data_dir, cfg["vocab_size"])

    best_path, train_stats = run_training(cfg, data_dir, tokenizer_path, run_dir)
    cfg["checkpoint_path"] = str(best_path)
    config_path = run_dir / "config.yaml"
    _write_config(config_path, cfg)

    wrapper = InferAVHuBert(config_path)
    val_stats = export_predictions(wrapper, cfg["val_manifest"], run_dir / "predictions_val.jsonl")
    test_stats = export_predictions(wrapper, cfg["test_manifest"], run_dir / "predictions_test.jsonl")
    peaks = (phase["peak_vram_mb"] for phase in (train_stats, val_stats, test_stats))
    write_json(run_dir / "resource.json", {
        "peak_vram_mb": max((peak for peak in peaks if peak is not None), default=None),
        "train_sec": train_stats["elapsed_sec"],
        "preprocess_sec": preprocess_stats["elapsed_sec"],
        "infer_sec": val_stats["infer_sec"] + test_stats["infer_sec"],
        "params": sum(param.numel() for model in wrapper.models for param in model.parameters()),
    })
    print(f"B1 fine-tuning complete. Results: {run_dir}")


if __name__ == "__main__":
    main()
