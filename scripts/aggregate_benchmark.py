"""Gom eval_report.json + resource.json của nhiều run thành bảng so sánh (CSV + Markdown).

Tên model suy ra từ config đã lưu trong run dir:
- frontend CNN (``conv3d_2d``/``resnet18_3d_2d``) + encoder ``bigru``     -> ``B0``
- frontend CNN + encoder ``conformer``                                   -> ``P0``
- frontend ``video_vit``                                                 -> ``P1``
rồi thêm ``-G``/``-L`` theo ``decoder.cell_type``, ``+R18`` khi CNN 2D là ResNet-18
(``blocks_per_stage: [2, 2, 2, 2]``, khác CNN 3 stage của ``b0_*.yaml``), ``+CTC`` khi
``0 < train.ctc_weight < 1``, ``+CTC-only`` khi ``ctc_weight = 1`` và ``+P2`` khi
dùng ROI của preprocess P2. Config không có ``ctc_weight`` (run trước khi có CTC)
được coi là ``0``. B1 lấy từ config fine-tune/infer của AV-HuBERT.
Ba cột ``*_modality`` ghi dữ liệu vào lúc pretrain, fine-tune/train và suy luận.
Cột ``decode`` tách kết quả greedy và beam search (``scripts/decode.py``) của cùng model.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import yaml

from src.utils.io import read_json, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
MODALITY_FIELDS = ("pretraining_modality", "finetuning_input_modality", "inference_input_modality")
FIELDS = (
    "model", "experiment", "decode", "seed", "split", "train_manifest", "train_hours", "eval_manifest",
    "eval_set", "n_clips", "init_source", "pretraining_data", *MODALITY_FIELDS,
    "frontend", "encoder", "decoder",
    "ctc_weight", "wer", "cer", "s", "d", "i",
    "peak_vram_mb", "train_sec", "preprocess_sec", "infer_sec", "infer_ms_mean", "params", "run_dir",
)
GROUP_FIELDS = (
    "model", "experiment", "decode", "split", "train_manifest", "eval_manifest", "eval_set",
    "init_source", "pretraining_data", *MODALITY_FIELDS,
)
CNN_FRONTENDS = ("conv3d_2d", "resnet18_3d_2d")
_P2_NAME = re.compile(r"(^|[^a-z0-9])(roi_p2|p2)([^a-z0-9]|$)")


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Expected a finite non-negative number for {label}, got {value!r}")
    return value


def _manifest_hours(path):
    if not path:
        return None
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        if "duration_sec" not in (reader.fieldnames or []):
            raise ValueError(f"Missing duration_sec column in {path}")
        durations = [_number(float(row["duration_sec"]), f"duration_sec in {path}") for row in reader]
    if not durations:
        raise ValueError(f"Empty train manifest: {path}")
    return math.fsum(durations) / 3600


def _read_eval_report(run_dir, split):
    report_path = run_dir / "eval" / split / "eval_report.json"
    if not report_path.is_file():
        legacy_path = run_dir / "eval_report.json"
        if not legacy_path.is_file():
            raise FileNotFoundError(f"Missing {split} evaluation report: {report_path}")
        report = read_json(legacy_path)
        if "split" not in report and len(list(run_dir.glob("predictions_*.jsonl"))) != 1:
            raise ValueError(f"Ambiguous split in {legacy_path}. Put the report for {split} in {report_path}")
    else:
        report = read_json(report_path)
    if report.get("split", split) != split:
        raise ValueError(f"{run_dir}: evaluation report is for {report['split']!r}, expected {split!r}")

    metrics = {key.lower(): value for key, value in report.items()}
    counts = {key.lower(): value for key, value in metrics.get("word_errors", {}).items()}
    counts.update(metrics)
    result = {key: _number(metrics.get(key), f"{key} in {run_dir}") for key in ("wer", "cer")}
    for short, long in (("s", "substitutions"), ("d", "deletions"), ("i", "insertions")):
        value = counts.get(short, counts.get(long))
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{run_dir}: expected a non-negative integer for {short.upper()}")
        result[short] = value
    norm = metrics.get("normalization")
    if norm is not None and not isinstance(norm, dict):
        raise ValueError(f"{run_dir}: expected mapping for normalization, got {type(norm).__name__}")
    result["normalization"] = (
        None if norm is None else json.dumps(norm, sort_keys=True, ensure_ascii=False)
    )
    return result


def _ctc_weight(cfg):
    train = cfg.get("train") or {}
    value = train.get("ctc_weight", (cfg.get("model") or {}).get("ctc_weight", 0.0))
    value = 0.0 if value is None else float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"ctc_weight must be in [0, 1], got {value}")
    return value


def _uses_p2(cfg):
    data = cfg.get("data") or {}
    experiment = cfg.get("experiment") or {}
    if "p2" in (str(data.get("preprocess", "")).lower(), str(experiment.get("preprocess", "")).lower()):
        return True
    for key, value in data.items():
        if (
            isinstance(value, str)
            and key.endswith(("_manifest", "_dir", "_root"))
            and (_P2_NAME.search(Path(value).stem.lower()) or "roi_p2" in value.replace("\\", "/").lower())
        ):
            return True
    return False


def model_parts(cfg):
    """(tên model, frontend, encoder, cell) cho run B0/P0/P1 theo config đã lưu."""
    model = cfg.get("model") or {}
    frontend = str((model.get("frontend") or {}).get("type", "conv3d_2d")).lower()
    encoder = str((model.get("encoder") or {}).get("type", "bigru")).lower()
    cell = str((model.get("decoder") or {}).get("cell_type", "gru")).lower()
    if cell not in ("gru", "lstm"):
        raise ValueError(f"Unsupported decoder cell_type: {cell!r}")
    if frontend == "video_vit":
        base = "P1"
    elif frontend in CNN_FRONTENDS and encoder == "bigru":
        base = "B0"
    elif frontend in CNN_FRONTENDS and encoder == "conformer":
        base = "P0"
    else:
        raise ValueError(f"Unknown model: frontend={frontend!r}, encoder={encoder!r}")
    name = f"{base}-{cell[0].upper()}"
    if frontend in CNN_FRONTENDS and list((model.get("frontend") or {}).get("blocks_per_stage") or ()) == [2, 2, 2, 2]:
        name += "+R18"
    ctc_weight = _ctc_weight(cfg)
    if ctc_weight >= 1.0:
        name += "+CTC-only"
    elif ctc_weight > 0.0:
        name += "+CTC"
    if _uses_p2(cfg):
        name += "+P2"
    return name, frontend, encoder, cell


def _decode_label(cfg, ctc_weight):
    decode = cfg.get("decode") or {}
    method = str(decode.get("method", "ctc_greedy" if ctc_weight >= 1.0 else "greedy")).lower()
    if method != "beam":
        return method
    label = f"beam{int(decode.get('beam_size', 5))}"
    joint = float(decode.get("ctc_weight", 0.0) or 0.0)
    return f"{label}+ctc{joint:g}" if joint > 0 else label


def _pretraining(cfg):
    """(pretraining_data, pretraining_modality) của run B0/P0/P1.

    ``experiment.pretraining_data`` được ưu tiên; không có thì ghi tên hoặc đường dẫn
    checkpoint ViT, vì config không cho biết checkpoint đó học trên dữ liệu nào.
    """
    frontend = (cfg.get("model") or {}).get("frontend") or {}
    source = frontend.get("pretrained_path") or frontend.get("pretrained_name")
    data = cfg["experiment"].get("pretraining_data") or source or ""
    return str(data), "image" if source else "none"


def _run_metadata(cfg, split):
    if "experiment" in cfg:
        experiment = cfg["experiment"]
        data = cfg["data"]
        model, frontend, encoder, cell = model_parts(cfg)
        ctc_weight = _ctc_weight(cfg)
        pretraining_data, pretraining_modality = _pretraining(cfg)
        return {
            "model": model,
            "experiment": experiment["name"],
            "decode": _decode_label(cfg, ctc_weight),
            "seed": experiment["seed"],
            "train_manifest": data["train_manifest"],
            "eval_manifest": data.get(f"{split}_manifest", ""),
            "init_source": experiment["init_source"],
            "pretraining_data": pretraining_data,
            "pretraining_modality": pretraining_modality,
            "finetuning_input_modality": "visual_only",
            "inference_input_modality": "visual_only",
            "frontend": frontend,
            "encoder": encoder,
            "decoder": cell,
            "ctc_weight": ctc_weight,
        }
    b1_decode = f"beam{(cfg.get('generation') or {}).get('beam', 5)}"
    b1_parts = {
        "frontend": "av_hubert", "encoder": "av_hubert", "decoder": "transformer", "ctc_weight": None,
        "pretraining_modality": "audio_visual",
        "finetuning_input_modality": "visual_only",
        "inference_input_modality": "visual_only",
    }
    if "encoder_checkpoint" in cfg:
        return {
            "model": "B1",
            "experiment": cfg["fairseq_recipe"],
            "decode": b1_decode,
            "seed": cfg["seed"],
            "train_manifest": cfg["train_manifest"],
            "eval_manifest": cfg[f"{split}_manifest"],
            "init_source": cfg["encoder_checkpoint"],
            "pretraining_data": cfg["pretraining_data"],
            **b1_parts,
        }
    if "checkpoint_path" in cfg and cfg.get("split") == split:
        return {
            "model": "B1-pretrained",
            "experiment": Path(cfg["checkpoint_path"]).stem,
            "decode": b1_decode,
            "seed": None,
            "train_manifest": "",
            "eval_manifest": cfg.get("manifest_path", ""),
            "init_source": cfg["checkpoint_path"],
            "pretraining_data": cfg.get("pretraining_data", ""),
            **b1_parts,
        }
    raise ValueError(f"Unsupported run configuration for split {split!r}")


def read_run(run_dir, split):
    run_dir = Path(run_dir).resolve()
    with (run_dir / "config.yaml").open(encoding="utf-8") as file:
        row = _run_metadata(yaml.safe_load(file), split)
    for key in ("train_manifest", "eval_manifest"):
        if row[key]:
            row[key] = str((ROOT / row[key]).resolve())

    predictions = read_jsonl(run_dir / f"predictions_{split}.jsonl")
    if not predictions:
        raise ValueError(f"{run_dir}: empty {split} predictions")
    refs = {
        record["id"]: unicodedata.normalize("NFC", record["ref"]).strip()
        for record in predictions
    }
    if len(refs) != len(predictions):
        raise ValueError(f"{run_dir}: duplicate clip IDs in {split} predictions")
    # Keep runs with different reference clips out of the same seed group.
    encoded_refs = json.dumps(refs, sort_keys=True, ensure_ascii=False).encode("utf-8")
    row.update(
        run_dir=str(run_dir),
        split=split,
        train_hours=_manifest_hours(row["train_manifest"]),
        eval_set=hashlib.sha256(encoded_refs).hexdigest(),
        n_clips=len(predictions),
        infer_ms_mean=mean(_number(record["infer_ms"], f"infer_ms in {run_dir}") for record in predictions),
    )
    row.update(_read_eval_report(run_dir, split))
    resource = read_json(run_dir / "resource.json")
    for key in ("peak_vram_mb", "train_sec", "preprocess_sec", "infer_sec", "params"):
        value = resource[key]
        row[key] = None if value is None else _number(value, f"{key} in {run_dir}")
    return row


def summarize_runs(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in GROUP_FIELDS)].append(row)

    summary = []
    for key, group in groups.items():
        result = dict(zip(GROUP_FIELDS, key))
        normalizations = {row.get("normalization") for row in group}
        if len(normalizations) > 1:
            raise ValueError(
                f"Inconsistent normalization settings for {result['experiment']} on {result['split']}: "
                f"{sorted(str(item) for item in normalizations)}"
            )
        seeds = [row["seed"] for row in group]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Duplicate seeds for {result['experiment']} on {result['split']}")
        result["seeds"] = sorted(seed for seed in seeds if seed is not None)
        result["n_seeds"] = len(result["seeds"])
        result["train_hours"] = group[0]["train_hours"]
        result["n_clips"] = group[0]["n_clips"]
        for field in ("wer", "cer", "s", "d", "i", "peak_vram_mb", "train_sec", "infer_ms_mean"):
            values = [row[field] for row in group if row[field] is not None]
            result[f"{field}_avg"] = mean(values) if values else None
            if field in ("wer", "cer"):
                result[f"{field}_sd"] = stdev(values) if len(values) > 1 else None
        summary.append(result)
    return sorted(summary, key=lambda row: (row["train_manifest"], row["eval_set"], row["wer_avg"]))


def write_reports(rows, summary, out_dir, split):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"runs_{split}.csv"
    md_path = out_dir / f"summary_{split}.md"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    def fmt(value, digits=2):
        return "—" if value is None else f"{value:.{digits}f}"

    def metric(row, name):
        average = fmt(row[f"{name}_avg"], 4)
        deviation = row[f"{name}_sd"]
        return average if deviation is None else f"{average} ± {fmt(deviation, 4)}"

    columns = (
        "Model", "Experiment", "Decode", "Train manifest", "Train hours", "Init source", "Pretraining data",
        "Pretraining modality", "Fine-tuning input", "Inference input",
        "Seeds", "Eval set", "Clips", "WER", "CER", "Avg S/D/I", "Peak VRAM (MiB)", "Train (s)", "Infer (ms/clip)",
    )
    with md_path.open("w", encoding="utf-8", newline="\n") as file:
        file.write(f"# Benchmark {split}\n\n")
        file.write("WER and CER are ratios. Metrics are averaged across seeds with sample standard deviation when available.\n\n")
        if split == "val":
            file.write("Compare models on the same train manifest, eval set, decode and seeds.\n\n")
        file.write("| " + " | ".join(columns) + " |\n")
        file.write("| " + " | ".join("---" for _ in columns) + " |\n")
        for row in summary:
            cells = (
                row["model"], row["experiment"], row["decode"], Path(row["train_manifest"]).name or "—",
                fmt(row["train_hours"]), row["init_source"], row["pretraining_data"] or "—",
                *(row[field] for field in MODALITY_FIELDS),
                ", ".join(map(str, row["seeds"])) or "—", row["eval_set"][:12], row["n_clips"],
                metric(row, "wer"), metric(row, "cer"),
                "/".join(fmt(row[f"{key}_avg"], 1) for key in ("s", "d", "i")),
                fmt(row["peak_vram_mb_avg"]), fmt(row["train_sec_avg"]), fmt(row["infer_ms_mean_avg"]),
            )
            file.write("| " + " | ".join(str(cell).replace("|", r"\|").replace("\n", " ") for cell in cells) + " |\n")
    return csv_path, md_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/benchmark_5h"))
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()

    runs_dir = (ROOT / args.runs_dir).resolve()
    out_dir = (ROOT / args.out_dir).resolve() if args.out_dir else runs_dir
    if (runs_dir / "config.yaml").is_file():
        run_dirs = [runs_dir]
    else:
        run_dirs = [path for path in sorted(runs_dir.iterdir())
                    if path.is_dir() and path != out_dir and not path.name.startswith(".")]
    if not run_dirs:
        raise ValueError(f"No benchmark runs in {runs_dir}")
    rows = [read_run(path, args.split) for path in run_dirs]
    paths = write_reports(rows, summarize_runs(rows), out_dir, args.split)
    for path in paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
