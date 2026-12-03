"""Script chấm điểm thống nhất cho các run B0 và B1 (T1-6).

Đọc ``predictions_<split>.jsonl``, tính WER, CER, tổng S/D/I bằng bộ chuẩn hóa
và Levenshtein dùng chung từ ``src/eval/metrics.py``, xuất ``eval_report.json``
khớp 100% ``scripts/aggregate_benchmark.py`` và ``error_samples.jsonl`` cho phân tích lỗi.

Ví dụ gọi trực tiếp hoặc qua ``scripts/run_multiseed.py``:
    python -m scripts.evaluate --predictions runs/exp/predictions_val.jsonl --out-dir runs/exp/eval/val
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.metrics import compute_corpus_metrics
from src.utils.io import read_jsonl, write_json, write_jsonl

VALID_SPLITS = ("train", "val", "test")


def infer_split(predictions_path: Path, explicit_split: str | None) -> str | None:
    stem = predictions_path.stem
    file_split: str | None = None
    if stem.startswith("predictions_"):
        candidate = stem.removeprefix("predictions_")
        if candidate in VALID_SPLITS:
            file_split = candidate

    if explicit_split is not None and file_split is not None and explicit_split != file_split:
        raise ValueError(
            f"Split mismatch: predictions filename {predictions_path.name!r} indicates "
            f"{file_split!r}, but --split={explicit_split!r} was requested"
        )
    return explicit_split if explicit_split is not None else file_split


def resolve_out_dir(
    predictions_path: Path,
    out_dir: Path | None,
    split: str | None,
) -> Path:
    if out_dir is not None:
        return out_dir
    if split is not None and predictions_path.parent.name != split:
        return predictions_path.parent / "eval" / split
    return predictions_path.parent


def select_error_samples(
    sample_rows: Sequence[dict[str, Any]],
    max_samples: int | None,
) -> list[dict[str, Any]]:
    """Chọn danh sách mẫu đúng/sai tiêu biểu kèm WER/CER và S/D/I từng câu."""
    error_rows = [row for row in sample_rows if not row["is_exact_match"]]
    correct_rows = [row for row in sample_rows if row["is_exact_match"]]

    def _error_sort_key(row: dict[str, Any]) -> tuple[int, float, float, int, str]:
        wer_val = float("inf") if row["wer"] is None else float(row["wer"])
        cer_val = float("inf") if row["cer"] is None else float(row["cer"])
        total_edits = row["s"] + row["d"] + row["i"]
        return (
            1 if row["is_empty_hyp"] else 0,
            wer_val,
            cer_val,
            total_edits,
            row["id"],
        )

    sorted_errors = sorted(error_rows, key=_error_sort_key, reverse=True)
    sorted_correct = sorted(correct_rows, key=lambda row: row["id"])

    if max_samples is None or max_samples <= 0 or len(sample_rows) <= max_samples:
        return sorted_errors + sorted_correct

    n_correct_keep = min(len(sorted_correct), max(1, max_samples // 5)) if sorted_correct else 0
    n_error_keep = min(len(sorted_errors), max_samples - n_correct_keep)
    # Nếu số mẫu lỗi ít hơn hạn mức, lấp thêm bằng mẫu đúng nếu còn chỗ.
    if n_error_keep < max_samples - n_correct_keep:
        n_correct_keep = min(len(sorted_correct), max_samples - n_error_keep)

    return sorted_errors[:n_error_keep] + sorted_correct[:n_correct_keep]


def evaluate_predictions(
    predictions_path: str | Path,
    out_dir: str | Path | None = None,
    *,
    split: str | None = None,
    lowercase: bool = True,
    strip_punctuation: bool = True,
    max_error_samples: int | None = 100,
) -> dict[str, Any]:
    pred_path = Path(predictions_path)
    if not pred_path.is_file():
        raise FileNotFoundError(f"Predictions file not found: {pred_path}")

    resolved_split = infer_split(pred_path, split)
    target_dir = resolve_out_dir(
        pred_path,
        Path(out_dir) if out_dir is not None else None,
        resolved_split,
    )

    records = read_jsonl(pred_path)
    report, sample_rows = compute_corpus_metrics(
        records,
        lowercase=lowercase,
        strip_punctuation=strip_punctuation,
    )
    if resolved_split is not None:
        report = {"split": resolved_split, **report}
    report["predictions_path"] = str(pred_path)

    selected_samples = select_error_samples(sample_rows, max_samples=max_error_samples)
    write_json(target_dir / "eval_report.json", report)
    write_jsonl(target_dir / "error_samples.jsonl", selected_samples)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate VSR predictions JSONL and write eval_report.json + error_samples.jsonl."
    )
    parser.add_argument(
        "--predictions",
        "--predictions-path",
        "--predictions_path",
        dest="predictions",
        type=Path,
        required=True,
        help="Path to predictions_<split>.jsonl.",
    )
    parser.add_argument(
        "--out-dir",
        "--out_dir",
        dest="out_dir",
        type=Path,
        default=None,
        help="Directory where eval_report.json and error_samples.jsonl are written.",
    )
    parser.add_argument(
        "--split",
        choices=VALID_SPLITS,
        default=None,
        help="Evaluation split (inferred from predictions_<split>.jsonl when omitted).",
    )
    parser.add_argument(
        "--keep-punctuation",
        action="store_true",
        help="Keep punctuation characters during text normalization.",
    )
    parser.add_argument(
        "--preserve-case",
        action="store_true",
        help="Preserve uppercase/lowercase distinctions during evaluation.",
    )
    parser.add_argument(
        "--max-error-samples",
        type=int,
        default=100,
        help="Maximum rows written to error_samples.jsonl (<=0 writes all samples).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    report = evaluate_predictions(
        predictions_path=args.predictions,
        out_dir=args.out_dir,
        split=args.split,
        lowercase=not args.preserve_case,
        strip_punctuation=not args.keep_punctuation,
        max_error_samples=args.max_error_samples,
    )
    split_label = report.get("split", "unknown")
    print(
        f"[eval:{split_label}] n={report['n_samples']} | WER={report['wer']:.4f} "
        f"| CER={report['cer']:.4f} | S/D/I={report['s']}/{report['d']}/{report['i']}"
    )
    return report


if __name__ == "__main__":
    main()
