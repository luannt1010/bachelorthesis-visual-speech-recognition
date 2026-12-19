"""Các hàm chuẩn hóa văn bản và tính metric đánh giá VSR dùng chung (T1-6)."""

from src.eval.metrics import (
    VIETNAMESE_TONE_MARKS,
    EditCounts,
    compute_cer,
    compute_corpus_metrics,
    compute_length_ratio,
    compute_repetition_rate,
    compute_vietnamese_diacritic_metrics,
    compute_wer,
    levenshtein_alignment,
    normalize_text,
    score_sample,
    strip_all_vietnamese_diacritics,
    strip_vietnamese_tones,
)

__all__ = [
    "VIETNAMESE_TONE_MARKS",
    "EditCounts",
    "compute_cer",
    "compute_corpus_metrics",
    "compute_length_ratio",
    "compute_repetition_rate",
    "compute_vietnamese_diacritic_metrics",
    "compute_wer",
    "levenshtein_alignment",
    "normalize_text",
    "score_sample",
    "strip_all_vietnamese_diacritics",
    "strip_vietnamese_tones",
]
