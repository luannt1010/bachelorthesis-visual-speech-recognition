"""Decode lại checkpoint của một run B0/P0/P1 bằng greedy, beam search (± điểm CTC) hoặc CTC greedy.

Không cần train lại để so cách decode trên cùng checkpoint, ví dụ đo Insertions
giảm bao nhiêu khi dùng giới hạn độ dài theo video, beam search và CTC.

Kết quả ghi vào một run dir mới (mặc định ``<run_dir>_<tag>``) cùng cấu trúc run
gốc: ``config.yaml`` (thêm mục ``decode``), ``predictions_<split>.jsonl``,
``eval/<split>/eval_report.json`` và ``resource.json``. ``aggregate_benchmark.py``
đọc được thư mục này và tách nó khỏi run greedy bằng cột ``decode``.

Checkpoint cũ (Bahdanau attention, ``fc`` chỉ đọc hidden, Conformer kernel 5)
được nhận ra từ shape trong state dict và dựng lại đúng kiến trúc khi train.

Ví dụ::

    python -m scripts.decode --run-dir runs/benchmark_5h/b0_gru_seed42 --splits test \\
        --method beam --beam-size 5
    python -m scripts.decode --run-dir runs/benchmark_5h/b0_gru_seed42 --splits test \\
        --method greedy --max-len-ratio none    # tái tạo greedy cũ

Checkpoint CTC-only (``train.ctc_weight = 1``) không train decoder attention nên chỉ
dùng được ``--method ctc_greedy``.
"""

import argparse
import copy
import inspect
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.vsr_seq2seq import build_vsr_seq2seq
from src.train.config_io import load_yaml, save_yaml
from src.utils.io import read_json, write_json, write_jsonl
from src.utils.profiler import profile_phase

FROM_CONFIG = object()  # --max-len-ratio không truyền: lấy theo config của run


def _utf8_stdout() -> None:
    """Windows ghi stdout ra file bằng cp1252; đổi sang UTF-8 để in được tiếng Việt."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _ratio(value: str) -> float | None:
    if value.lower() in ("none", "off", "null"):
        return None
    ratio = float(value)
    if ratio <= 0:
        raise argparse.ArgumentTypeError("--max-len-ratio must be positive or 'none'")
    return ratio


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="Run dir có config.yaml và best.pt")
    parser.add_argument("--checkpoint", type=Path, help="Mặc định <run-dir>/best.pt")
    parser.add_argument("--splits", nargs="+", choices=("val", "test"), default=["test"])
    parser.add_argument("--method", choices=("greedy", "beam", "ctc_greedy"), default="beam")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--ctc-weight", type=float, default=0.0,
                        help="Trọng số CTC prefix trong beam search (cần checkpoint có ctc_head)")
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--ctc-pre-beam", type=int, default=None,
                        help="Số token ngoài EOS tính điểm CTC mỗi bước, >= 1 (mặc định cả từ điển)")
    parser.add_argument("--max-len", type=int, help="Mặc định train.max_decode_len của run")
    parser.add_argument("--max-len-ratio", type=_ratio, default=FROM_CONFIG,
                        help="Token tối đa / frame video; 'none' để tắt (mặc định theo config, 1.3)")
    parser.add_argument("--max-len-margin", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Chỉ decode N clip đầu (thử nhanh)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--out-dir", type=Path, help="Mặc định <run-dir>_<tag>")
    args = parser.parse_args(argv)
    if args.beam_size < 1 or args.batch_size < 1:
        parser.error("--beam-size and --batch-size must be positive")
    if not 0.0 <= args.ctc_weight <= 1.0:
        parser.error("--ctc-weight must be in [0, 1]")
    if args.ctc_pre_beam is not None and args.ctc_pre_beam < 1:
        parser.error("--ctc-pre-beam must be >= 1")
    if args.method != "beam" and args.ctc_weight > 0:
        parser.error("--ctc-weight needs --method beam")
    return args


def architecture_overrides(state: dict[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    """Suy ra các tùy chọn kiến trúc từ shape trong state dict của checkpoint."""
    decoder: dict[str, Any] = {}
    if "decoder.attention.location_conv.weight" in state:
        channels, _, kernel = state["decoder.attention.location_conv.weight"].shape
        decoder.update(attention_type="location", location_channels=int(channels), location_kernel=int(kernel))
    elif "decoder.attention.W_q.weight" in state:
        decoder["attention_type"] = "additive"
    if "decoder.fc.weight" in state and "decoder.decoder.weight_hh_l0" in state:
        hidden = state["decoder.decoder.weight_hh_l0"].shape[1]
        decoder["concat_context"] = int(state["decoder.fc.weight"].shape[1]) != int(hidden)

    encoder: dict[str, Any] = {}
    kernel_key = "encoder.blocks.0.conv_module.depthwise_conv.weight"
    if kernel_key in state:
        encoder["conv_kernel_size"] = int(state[kernel_key].shape[-1])
    return {"decoder": decoder, "encoder": encoder}


def train_ctc_weight(cfg: dict[str, Any]) -> float:
    """``train.ctc_weight`` của run; thiếu thì là 0.0 như ``TrainConfig`` trong trainer."""
    return float((cfg.get("train") or {}).get("ctc_weight") or 0.0)


def trained_with_ctc(cfg: dict[str, Any], state: dict[str, torch.Tensor]) -> bool:
    """Checkpoint có ctc_head đã được học: ``use_ctc: true`` tạo ctc_head dù ctc_weight = 0."""
    return "ctc_head.weight" in state and train_ctc_weight(cfg) > 0.0


def check_run_config(cfg: dict[str, Any], run_dir: Path) -> None:
    """Chỉ nhận run của ``train_b0``; run B1 (fairseq) có config và checkpoint khác hẳn."""
    if "encoder_checkpoint" in cfg or "checkpoint_path" in cfg:
        raise ValueError(f"{run_dir} is a B1 (AV-HuBERT) run; decode it with scripts/infer_b1.py")
    missing = [key for key in ("model", "data") if not cfg.get(key)]
    if missing:
        raise ValueError(f"{run_dir}/config.yaml is not a B0/P0/P1 run config: missing {missing}")


def check_method(args: argparse.Namespace, cfg: dict[str, Any], state: dict[str, torch.Tensor]) -> None:
    """Chặn việc decode bằng nhánh (CTC hoặc attention) chưa được train."""
    if (args.method == "ctc_greedy" or args.ctc_weight > 0) and not trained_with_ctc(cfg, state):
        raise ValueError(
            "--method ctc_greedy and --ctc-weight > 0 need a checkpoint trained with CTC "
            "(ctc_head.* and train.ctc_weight > 0)"
        )
    if args.method != "ctc_greedy" and train_ctc_weight(cfg) >= 1.0:
        raise ValueError(
            "This checkpoint is CTC-only (train.ctc_weight = 1): its attention decoder was never "
            "trained. Use --method ctc_greedy"
        )


def load_tokenizer(vocab_path: str | Path):
    try:
        from src.data.tokenizer import load_tokenizer as load_any
    except ImportError:
        from src.data.tokenizer import CharTokenizer

        return CharTokenizer.load(vocab_path)
    return load_any(vocab_path)


def build_model(cfg: dict[str, Any], state: dict[str, torch.Tensor], vocab_meta: dict[str, int],
                max_len_ratio: Any = FROM_CONFIG, max_len_margin: int | None = None
                ) -> tuple[nn.Module, dict[str, Any]]:
    model_cfg = copy.deepcopy(cfg.get("model", {}))
    for section, values in architecture_overrides(state).items():
        model_cfg.setdefault(section, {}).update(values)
    decoder_cfg = model_cfg.setdefault("decoder", {})
    if max_len_ratio is not FROM_CONFIG:
        decoder_cfg["max_len_ratio"] = max_len_ratio
    if max_len_margin is not None:
        decoder_cfg["max_len_margin"] = max_len_margin

    model = build_vsr_seq2seq(model_cfg, **vocab_meta)
    if "ctc_head.weight" in state and getattr(model, "ctc_head", None) is None:
        out_features, in_features = state["ctc_head.weight"].shape
        model.ctc_head = nn.Linear(in_features, out_features, bias="ctc_head.bias" in state)
    model.load_state_dict(state)
    return model, model_cfg


def make_loader(cfg: dict[str, Any], split: str, tokenizer, batch_size: int, limit: int | None):
    from src.data.dataset import VSRDataset, collate_fn

    data_cfg = cfg.get("data", {})
    manifest = data_cfg.get(f"{split}_manifest")
    if not manifest:
        raise ValueError(f"config has no data.{split}_manifest")
    accepted = inspect.signature(VSRDataset.__init__).parameters
    extra = {key: data_cfg[key] for key in ("crop_size", "mean", "std") if key in data_cfg and key in accepted}
    dataset = VSRDataset(ROOT / manifest, tokenizer=tokenizer, split=split, **extra)
    if limit is not None:
        dataset = torch.utils.data.Subset(dataset, range(min(limit, len(dataset))))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(data_cfg.get("num_workers", 0)),
        collate_fn=collate_fn,
    )


def decode_split(model, loader, tokenizer, device, args, max_len: int, use_amp: bool) -> list[dict[str, Any]]:
    rows = []
    for batch in loader:
        videos = batch["videos"].to(device)
        video_lens = batch["video_lens"].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.autocast(device_type=device.type, enabled=use_amp):
            if args.method == "greedy":
                pred = model.greedy_decode(videos, video_lens, max_len=max_len)
            elif args.method == "ctc_greedy":
                pred = model.ctc_greedy_decode(
                    videos, video_lens, blank_id=tokenizer.pad_id, pad_id=tokenizer.pad_id,
                    eos_id=tokenizer.eos_id, bos_id=tokenizer.bos_id,
                )
            else:
                pred = model.beam_search(
                    videos, video_lens, max_len=max_len, beam_size=args.beam_size,
                    ctc_weight=args.ctc_weight, length_penalty=args.length_penalty,
                    ctc_pre_beam=args.ctc_pre_beam,
                )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        per_clip_ms = (time.perf_counter() - start) * 1000.0 / videos.size(0)
        refs = batch.get("refs", batch.get("transcripts"))
        for clip_id, ref, ids in zip(batch["ids"], refs, pred.cpu().tolist()):
            rows.append({"id": str(clip_id), "ref": str(ref), "hyp": tokenizer.decode(ids),
                         "infer_ms": round(per_clip_ms, 3)})
    return rows


def decode_tag(args: argparse.Namespace, ratio: float | None) -> str:
    if args.method == "ctc_greedy":
        return "ctc_greedy"  # độ dài do số frame quyết định, không dùng max_len
    tag = "greedy" if args.method == "greedy" else f"beam{args.beam_size}"
    if args.method == "beam" and args.ctc_weight > 0:
        tag += f"_ctc{args.ctc_weight:g}"
    if args.method == "beam" and args.length_penalty != 1.0:
        tag += f"_lp{args.length_penalty:g}"
    tag += "_nolimit" if ratio is None else f"_r{ratio:g}"
    return tag


def _compare(source_report: Path, report: dict[str, Any], split: str) -> None:
    if not source_report.is_file():
        return
    old = read_json(source_report)
    old_i = old.get("i", old.get("word_errors", {}).get("insertions"))
    print(f"[decode:{split}] gốc : WER={old['wer']:.4f} CER={old['cer']:.4f} I={old_i}")
    print(f"[decode:{split}] mới : WER={report['wer']:.4f} CER={report['cer']:.4f} I={report['i']}")
    if old_i:
        print(f"[decode:{split}] Insertions giảm {100.0 * (old_i - report['i']) / old_i:.1f}%")


def main(argv: list[str] | None = None) -> dict[str, Any]:
    from scripts.evaluate import evaluate_predictions

    _utf8_stdout()
    args = parse_args(argv)
    run_dir = (ROOT / args.run_dir).resolve()
    cfg = load_yaml(run_dir / "config.yaml")
    check_run_config(cfg, run_dir)
    checkpoint = (ROOT / (args.checkpoint or run_dir / "best.pt")).resolve()
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = ckpt["model_state_dict"]
    check_method(args, cfg, state)

    tokenizer = load_tokenizer(ROOT / cfg["data"]["vocab_path"])
    vocab_meta = {"vocab_size": len(tokenizer), "pad_id": tokenizer.pad_id,
                  "bos_id": tokenizer.bos_id, "eos_id": tokenizer.eos_id}
    model, model_cfg = build_model(cfg, state, vocab_meta, args.max_len_ratio, args.max_len_margin)

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    model.to(device).eval()
    use_amp = device.type == "cuda" and not args.no_amp and bool(cfg.get("train", {}).get("use_amp", True))

    max_len = args.max_len or int(cfg.get("train", {}).get("max_decode_len", 320))
    ratio = model.decoder.max_len_ratio
    uses_max_len = args.method != "ctc_greedy"
    tag = decode_tag(args, ratio)
    out_dir = (ROOT / args.out_dir).resolve() if args.out_dir else run_dir.with_name(f"{run_dir.name}_{tag}")
    out_dir.mkdir(parents=True, exist_ok=False)

    decode_cfg = {
        "method": args.method, "beam_size": args.beam_size if args.method == "beam" else 1,
        "ctc_weight": args.ctc_weight, "length_penalty": args.length_penalty,
        "ctc_pre_beam": args.ctc_pre_beam, "max_len": max_len if uses_max_len else None,
        "max_len_ratio": ratio if uses_max_len else None,
        "max_len_margin": model.decoder.max_len_margin if uses_max_len else None, "limit": args.limit,
        "source_run": str(run_dir), "checkpoint": str(checkpoint),
    }
    out_cfg = copy.deepcopy(cfg)
    out_cfg["model"] = model_cfg
    out_cfg["decode"] = decode_cfg
    out_cfg.setdefault("experiment", {})["name"] = f"{cfg.get('experiment', {}).get('name', run_dir.name)}_{tag}"
    save_yaml(out_dir / "config.yaml", out_cfg)

    infer_sec, peaks, reports = 0.0, [], {}
    for split in args.splits:
        loader = make_loader(cfg, split, tokenizer, args.batch_size, args.limit)
        with profile_phase(device) as stats:
            rows = decode_split(model, loader, tokenizer, device, args, max_len, use_amp)
        infer_sec += float(stats["elapsed_sec"])
        if stats["peak_vram_mb"] is not None:
            peaks.append(float(stats["peak_vram_mb"]))
        pred_path = out_dir / f"predictions_{split}.jsonl"
        write_jsonl(pred_path, rows)
        report = evaluate_predictions(pred_path, out_dir / "eval" / split, split=split)
        reports[split] = report
        print(f"[decode:{split}] {tag} | n={report['n_samples']} | WER={report['wer']:.4f} "
              f"| CER={report['cer']:.4f} | S/D/I={report['s']}/{report['d']}/{report['i']}")
        if args.limit is None:
            _compare(run_dir / "eval" / split / "eval_report.json", report, split)

    source_resource = run_dir / "resource.json"
    resource = read_json(source_resource) if source_resource.is_file() else {
        "peak_vram_mb": None, "train_sec": None, "preprocess_sec": None, "params": None}
    resource["infer_sec"] = infer_sec
    resource["params"] = sum(p.numel() for p in model.parameters())
    resource["peak_vram_mb"] = max([v for v in [resource.get("peak_vram_mb"), *peaks] if v is not None], default=None)
    write_json(out_dir / "resource.json", resource)
    print(f"Wrote {out_dir}")
    return {"out_dir": out_dir, "reports": reports}


if __name__ == "__main__":
    main()
