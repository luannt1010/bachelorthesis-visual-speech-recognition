"""Chuẩn hóa văn bản và bộ tính WER/CER/S/D/I dùng chung cho VSR-VN (T1-6).

Thuần Python, bảo toàn 100% dấu và thanh điệu tiếng Việt (Unicode NFC), không
phụ thuộc thư viện ngoài (như ``jiwer``) để chạy đồng nhất trên mọi môi trường CI.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EditCounts:
    """Thống kê phép biến đổi Levenshtein giữa chuỗi tham chiếu và dự đoán."""

    substitutions: int
    deletions: int
    insertions: int
    hits: int
    ref_length: int
    hyp_length: int

    @property
    def edits(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def error_rate(self) -> float | None:
        if self.ref_length == 0:
            return 0.0 if self.edits == 0 else None
        return self.edits / self.ref_length


def normalize_text(
    text: str,
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> str:
    """Chuẩn hóa văn bản NFC, bảo toàn dấu tiếng Việt, gọn khoảng trắng và hạ chữ thường."""
    if not isinstance(text, str):
        raise TypeError(f"Expected str text, got {type(text).__name__}")

    normalized = unicodedata.normalize("NFC", text)
    if strip_punctuation:
        cleaned_chars: list[str] = []
        for ch in normalized:
            if ch in ("'", "’"):
                continue
            if unicodedata.category(ch).startswith("P"):
                cleaned_chars.append(" ")
            else:
                cleaned_chars.append(ch)
        normalized = "".join(cleaned_chars)

    if lowercase:
        normalized = normalized.lower()
    return " ".join(normalized.split())


def levenshtein_alignment(
    ref_tokens: Sequence[Any],
    hyp_tokens: Sequence[Any],
) -> EditCounts:
    """Tính khoảng cách chỉnh sửa tối thiểu và phân rã S/D/I giữa 2 chuỗi token."""
    m = len(ref_tokens)
    n = len(hyp_tokens)

    if m == 0:
        return EditCounts(
            substitutions=0,
            deletions=0,
            insertions=n,
            hits=0,
            ref_length=0,
            hyp_length=n,
        )
    if n == 0:
        return EditCounts(
            substitutions=0,
            deletions=m,
            insertions=0,
            hits=0,
            ref_length=m,
            hyp_length=0,
        )

    dp: list[list[int]] = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        r_i = ref_tokens[i - 1]
        prev_row = dp[i - 1]
        curr_row = dp[i]
        for j in range(1, n + 1):
            if r_i == hyp_tokens[j - 1]:
                curr_row[j] = prev_row[j - 1]
            else:
                sub_cost = prev_row[j - 1]
                del_cost = prev_row[j]
                ins_cost = curr_row[j - 1]
                curr_row[j] = min(sub_cost, del_cost, ins_cost) + 1

    # Truy vết để tách chính xác H, S, D, I sao cho S + D + I == dp[m][n].
    # Ưu tiên del/ins trước sub khi hòa chi phí để giữ nguyên các từ khớp thật (tối đa hóa H).
    i, j = m, n
    subs = dels = ins = hits = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref_tokens[i - 1] == hyp_tokens[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            hits += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dels += 1
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            ins += 1
            j -= 1
        else:
            subs += 1
            i -= 1
            j -= 1

    return EditCounts(
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        hits=hits,
        ref_length=m,
        hyp_length=n,
    )


def score_sample(
    ref: str,
    hyp: str,
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> dict[str, Any]:
    """Chấm WER, CER và S/D/I cho một cặp câu (ref, hyp)."""
    ref_norm = normalize_text(
        ref, lowercase=lowercase, strip_punctuation=strip_punctuation
    )
    hyp_norm = normalize_text(
        hyp, lowercase=lowercase, strip_punctuation=strip_punctuation
    )

    word_counts = levenshtein_alignment(ref_norm.split(), hyp_norm.split())
    char_counts = levenshtein_alignment(list(ref_norm), list(hyp_norm))

    return {
        "ref_norm": ref_norm,
        "hyp_norm": hyp_norm,
        "word": word_counts,
        "char": char_counts,
        "wer": word_counts.error_rate,
        "cer": char_counts.error_rate,
        "is_exact_match": ref_norm == hyp_norm,
        "is_empty_hyp": len(hyp_norm) == 0,
    }


def compute_corpus_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Tính WER/CER toàn tập (micro-average) và chi tiết từng mẫu từ predictions."""
    if not records:
        raise ValueError("Cannot evaluate empty predictions list")

    word_s = word_d = word_i = word_h = word_n = 0
    char_s = char_d = char_i = char_h = char_n = 0
    n_empty_hyp = 0
    n_empty_ref = 0
    seen_ids: set[str] = set()
    sample_rows: list[dict[str, Any]] = []

    for idx, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"Prediction row {idx} must be a JSON object")
        if "id" not in record or "ref" not in record or "hyp" not in record:
            raise ValueError(
                f"Prediction row {idx} must contain 'id', 'ref', and 'hyp'"
            )

        clip_id = record["id"]
        ref = record["ref"]
        hyp = record["hyp"]
        if not isinstance(clip_id, str) or not clip_id.strip():
            raise ValueError(f"Prediction row {idx}: invalid clip id {clip_id!r}")
        if clip_id in seen_ids:
            raise ValueError(f"Duplicate clip id in predictions: {clip_id!r}")
        seen_ids.add(clip_id)

        if not isinstance(ref, str) or not isinstance(hyp, str):
            raise TypeError(
                f"Clip {clip_id!r}: 'ref' and 'hyp' must be strings, "
                f"got ({type(ref).__name__}, {type(hyp).__name__})"
            )

        scored = score_sample(
            ref,
            hyp,
            lowercase=lowercase,
            strip_punctuation=strip_punctuation,
        )
        wc: EditCounts = scored["word"]
        cc: EditCounts = scored["char"]

        word_s += wc.substitutions
        word_d += wc.deletions
        word_i += wc.insertions
        word_h += wc.hits
        word_n += wc.ref_length

        char_s += cc.substitutions
        char_d += cc.deletions
        char_i += cc.insertions
        char_h += cc.hits
        char_n += cc.ref_length

        if scored["is_empty_hyp"]:
            n_empty_hyp += 1
        if len(scored["ref_norm"]) == 0:
            n_empty_ref += 1

        if scored["is_exact_match"]:
            category = "correct"
        elif scored["is_empty_hyp"]:
            category = "empty_hyp"
        else:
            category = "error"

        sample_rows.append(
            {
                "id": clip_id,
                "ref": ref,
                "hyp": hyp,
                "ref_norm": scored["ref_norm"],
                "hyp_norm": scored["hyp_norm"],
                "wer": scored["wer"],
                "cer": scored["cer"],
                "s": int(wc.substitutions),
                "d": int(wc.deletions),
                "i": int(wc.insertions),
                "n": int(wc.ref_length),
                "char_s": int(cc.substitutions),
                "char_d": int(cc.deletions),
                "char_i": int(cc.insertions),
                "char_n": int(cc.ref_length),
                "is_exact_match": bool(scored["is_exact_match"]),
                "is_empty_hyp": bool(scored["is_empty_hyp"]),
                "category": category,
            }
        )

    word_edits = word_s + word_d + word_i
    char_edits = char_s + char_d + char_i

    if word_n == 0:
        if word_edits > 0:
            raise ValueError(
                "Reference corpus has 0 words while hypotheses are non-empty; WER is undefined"
            )
        corpus_wer = 0.0
    else:
        corpus_wer = word_edits / word_n

    if char_n == 0:
        if char_edits > 0:
            raise ValueError(
                "Reference corpus has 0 characters while hypotheses are non-empty; CER is undefined"
            )
        corpus_cer = 0.0
    else:
        corpus_cer = char_edits / char_n

    summary: dict[str, Any] = {
        "wer": float(corpus_wer),
        "cer": float(corpus_cer),
        "s": int(word_s),
        "d": int(word_d),
        "i": int(word_i),
        "n": int(word_n),
        "hits": int(word_h),
        "word_errors": {
            "substitutions": int(word_s),
            "deletions": int(word_d),
            "insertions": int(word_i),
            "hits": int(word_h),
            "ref_words": int(word_n),
        },
        "char_errors": {
            "substitutions": int(char_s),
            "deletions": int(char_d),
            "insertions": int(char_i),
            "hits": int(char_h),
            "ref_chars": int(char_n),
        },
        "n_samples": len(sample_rows),
        "n_empty_hyp": int(n_empty_hyp),
        "n_empty_ref": int(n_empty_ref),
        "wer_unit": "whitespace",
        "normalization": {
            "unicode_normalization": "NFC",
            "preserve_diacritics": True,
            "lowercase": bool(lowercase),
            "strip_punctuation": bool(strip_punctuation),
        },
    }
    return summary, sample_rows


def compute_wer(
    refs: Sequence[str],
    hyps: Sequence[str],
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> dict[str, Any]:
    """Helper tính WER toàn tập từ hai danh sách ``refs`` và ``hyps``."""
    if len(refs) != len(hyps):
        raise ValueError(f"refs ({len(refs)}) and hyps ({len(hyps)}) must have equal length")
    records = [
        {"id": f"sample_{idx:05d}", "ref": ref, "hyp": hyp}
        for idx, (ref, hyp) in enumerate(zip(refs, hyps, strict=True))
    ]
    summary, _ = compute_corpus_metrics(
        records, lowercase=lowercase, strip_punctuation=strip_punctuation
    )
    return {
        "wer": summary["wer"],
        "s": summary["s"],
        "d": summary["d"],
        "i": summary["i"],
        "n": summary["n"],
    }


def compute_cer(
    refs: Sequence[str],
    hyps: Sequence[str],
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> dict[str, Any]:
    """Helper tính CER toàn tập từ hai danh sách ``refs`` và ``hyps``."""
    if len(refs) != len(hyps):
        raise ValueError(f"refs ({len(refs)}) and hyps ({len(hyps)}) must have equal length")
    records = [
        {"id": f"sample_{idx:05d}", "ref": ref, "hyp": hyp}
        for idx, (ref, hyp) in enumerate(zip(refs, hyps, strict=True))
    ]
    summary, _ = compute_corpus_metrics(
        records, lowercase=lowercase, strip_punctuation=strip_punctuation
    )
    char_errors = summary["char_errors"]
    return {
        "cer": summary["cer"],
        "s": char_errors["substitutions"],
        "d": char_errors["deletions"],
        "i": char_errors["insertions"],
        "n": char_errors["ref_chars"],
    }
