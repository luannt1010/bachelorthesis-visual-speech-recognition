"""Chuẩn hóa văn bản và bộ tính WER/CER/S/D/I dùng chung cho VSR-VN (T1-6).

Thuần Python, bảo toàn 100% dấu và thanh điệu tiếng Việt (Unicode NFC), không
phụ thuộc thư viện ngoài (như ``jiwer``) để chạy đồng nhất trên mọi môi trường CI.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

VIETNAMESE_TONE_MARKS: frozenset[str] = frozenset(
    {"\u0300", "\u0301", "\u0309", "\u0303", "\u0323"}
)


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
    collapse_whitespace: bool = True,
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
        normalized = unicodedata.normalize("NFC", normalized.lower())
    if collapse_whitespace:
        return " ".join(normalized.split())
    return normalized


def strip_vietnamese_tones(text: str) -> str:
    """Loại bỏ đúng 5 dấu thanh điệu tiếng Việt, giữ nguyên nguyên âm phụ (ă, â, ê, ô, ơ, ư) và đ."""
    if not isinstance(text, str):
        raise TypeError(f"Expected str text, got {type(text).__name__}")
    nfd = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in nfd if ch not in VIETNAMESE_TONE_MARKS)
    return unicodedata.normalize("NFC", stripped)


def strip_all_vietnamese_diacritics(text: str) -> str:
    """Loại bỏ toàn bộ dấu thanh và dấu phụ tiếng Việt (bao gồm đ/Đ -> d/D) về ASCII gốc."""
    if not isinstance(text, str):
        raise TypeError(f"Expected str text, got {type(text).__name__}")
    nfd = unicodedata.normalize("NFD", text)
    stripped = "".join(
        "d" if ch == "đ" else ("D" if ch == "Đ" else ch)
        for ch in nfd
        if unicodedata.category(ch) != "Mn"
    )
    return unicodedata.normalize("NFC", stripped)


def _extract_tone_marks(word: str) -> tuple[str, ...]:
    nfd = unicodedata.normalize("NFD", word)
    return tuple(ch for ch in nfd if ch in VIETNAMESE_TONE_MARKS)


def _build_levenshtein_dp(
    ref_tokens: Sequence[Any],
    hyp_tokens: Sequence[Any],
) -> list[list[int]]:
    m = len(ref_tokens)
    n = len(hyp_tokens)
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
                curr_row[j] = min(prev_row[j - 1], prev_row[j], curr_row[j - 1]) + 1
    return dp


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

    dp = _build_levenshtein_dp(ref_tokens, hyp_tokens)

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


def _align_matched_pairs(
    ref_tokens: Sequence[Any],
    hyp_tokens: Sequence[Any],
) -> list[tuple[int, int]]:
    """Trả về danh sách cặp chỉ số ``(ref_idx, hyp_idx)`` khớp nhau theo căn chỉnh Levenshtein."""
    m = len(ref_tokens)
    n = len(hyp_tokens)
    if m == 0 or n == 0:
        return []

    dp = _build_levenshtein_dp(ref_tokens, hyp_tokens)
    i, j = m, n
    matches: list[tuple[int, int]] = []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref_tokens[i - 1] == hyp_tokens[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            matches.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            j -= 1
        else:
            i -= 1
            j -= 1
    matches.reverse()
    return matches


def _safe_corpus_cer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    total_edits = 0
    total_chars = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        counts = levenshtein_alignment(list(ref), list(hyp))
        total_edits += counts.edits
        total_chars += counts.ref_length
    if total_chars == 0:
        return 0.0 if total_edits == 0 else 1.0
    return total_edits / total_chars


def _compute_repetition_rate_normalized(
    norm_preds: Sequence[str],
    *,
    max_ngram: int = 3,
) -> dict[str, Any]:
    if max_ngram < 1:
        raise ValueError(f"max_ngram must be >= 1, got {max_ngram}")
    if not norm_preds:
        return {
            "repetition_rate": 0.0,
            "repeated_token_ratio": 0.0,
            "n_repeated_samples": 0,
            "n_samples": 0,
        }

    n_repeated_samples = 0
    total_repeated_tokens = 0
    total_tokens = 0

    for norm in norm_preds:
        tokens = norm.split()
        t_len = len(tokens)
        total_tokens += t_len
        repeated_positions: set[int] = set()
        for n in range(1, min(max_ngram, t_len // 2) + 1):
            for i in range(t_len - 2 * n + 1):
                if tokens[i : i + n] == tokens[i + n : i + 2 * n]:
                    repeated_positions.update(range(i + n, i + 2 * n))
        if repeated_positions:
            n_repeated_samples += 1
            total_repeated_tokens += len(repeated_positions)

    return {
        "repetition_rate": float(n_repeated_samples / len(norm_preds)),
        "repeated_token_ratio": float(total_repeated_tokens / total_tokens)
        if total_tokens > 0
        else 0.0,
        "n_repeated_samples": int(n_repeated_samples),
        "n_samples": len(norm_preds),
    }


def compute_repetition_rate(
    predictions: Sequence[str],
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
    max_ngram: int = 3,
) -> dict[str, Any]:
    """Phát hiện lặp unigram/bigram/trigram liên tiếp bất thường trong dự đoán."""
    if isinstance(predictions, (str, bytes)):
        raise TypeError("predictions must be a sequence of strings, not str/bytes")
    norm_preds = [
        normalize_text(pred, lowercase=lowercase, strip_punctuation=strip_punctuation)
        for pred in predictions
    ]
    return _compute_repetition_rate_normalized(norm_preds, max_ngram=max_ngram)


def _compute_length_ratio_normalized(
    norm_refs: Sequence[str],
    norm_preds: Sequence[str],
) -> dict[str, Any]:
    total_pred_words = sum(len(pred.split()) for pred in norm_preds)
    total_ref_words = sum(len(ref.split()) for ref in norm_refs)
    total_pred_chars = sum(len(pred) for pred in norm_preds)
    total_ref_chars = sum(len(ref) for ref in norm_refs)

    return {
        "len_ratio": float(total_pred_words / total_ref_words)
        if total_ref_words > 0
        else 0.0,
        "char_len_ratio": float(total_pred_chars / total_ref_chars)
        if total_ref_chars > 0
        else 0.0,
        "total_pred_words": int(total_pred_words),
        "total_ref_words": int(total_ref_words),
        "total_pred_chars": int(total_pred_chars),
        "total_ref_chars": int(total_ref_chars),
    }


def compute_length_ratio(
    references: Sequence[str],
    predictions: Sequence[str],
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> dict[str, Any]:
    """Tính tỷ lệ độ dài dự đoán / tham chiếu theo từ (``len_ratio``) và ký tự (``char_len_ratio``)."""
    if isinstance(references, (str, bytes)) or isinstance(predictions, (str, bytes)):
        raise TypeError("references and predictions must be sequences of strings")
    if len(references) != len(predictions):
        raise ValueError(
            f"references ({len(references)}) and predictions ({len(predictions)}) must have equal length"
        )
    norm_refs = [
        normalize_text(ref, lowercase=lowercase, strip_punctuation=strip_punctuation)
        for ref in references
    ]
    norm_preds = [
        normalize_text(pred, lowercase=lowercase, strip_punctuation=strip_punctuation)
        for pred in predictions
    ]
    return _compute_length_ratio_normalized(norm_refs, norm_preds)


def _compute_diacritic_metrics_normalized(
    norm_refs: Sequence[str],
    norm_preds: Sequence[str],
    *,
    corpus_cer: float | None = None,
) -> dict[str, Any]:
    if not norm_refs:
        return {
            "base_char_cer": 0.0,
            "tone_cer_delta": 0.0,
            "no_diacritic_cer": 0.0,
            "diacritic_cer_delta": 0.0,
            "tone_error_rate": 0.0,
            "matched_base_words": 0,
            "tone_errors": 0,
        }

    cer_val = _safe_corpus_cer(norm_refs, norm_preds) if corpus_cer is None else float(corpus_cer)

    toneless_refs = [strip_vietnamese_tones(ref) for ref in norm_refs]
    toneless_preds = [strip_vietnamese_tones(pred) for pred in norm_preds]
    base_char_cer = _safe_corpus_cer(toneless_refs, toneless_preds)

    ascii_refs = [strip_all_vietnamese_diacritics(ref) for ref in norm_refs]
    ascii_preds = [strip_all_vietnamese_diacritics(pred) for pred in norm_preds]
    no_diacritic_cer = _safe_corpus_cer(ascii_refs, ascii_preds)

    matched_base_words = 0
    tone_errors = 0
    for ref_norm, hyp_norm in zip(norm_refs, norm_preds, strict=True):
        ref_words = ref_norm.split()
        hyp_words = hyp_norm.split()
        ref_bases = [strip_vietnamese_tones(w) for w in ref_words]
        hyp_bases = [strip_vietnamese_tones(w) for w in hyp_words]
        for r_idx, h_idx in _align_matched_pairs(ref_bases, hyp_bases):
            matched_base_words += 1
            if _extract_tone_marks(ref_words[r_idx]) != _extract_tone_marks(hyp_words[h_idx]):
                tone_errors += 1

    tone_error_rate = (
        float(tone_errors / matched_base_words) if matched_base_words > 0 else 0.0
    )

    return {
        "base_char_cer": float(base_char_cer),
        "tone_cer_delta": float(max(0.0, cer_val - base_char_cer)),
        "no_diacritic_cer": float(no_diacritic_cer),
        "diacritic_cer_delta": float(max(0.0, cer_val - no_diacritic_cer)),
        "tone_error_rate": float(tone_error_rate),
        "matched_base_words": int(matched_base_words),
        "tone_errors": int(tone_errors),
    }


def compute_vietnamese_diacritic_metrics(
    references: Sequence[str],
    predictions: Sequence[str],
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> dict[str, Any]:
    """Tách lỗi ký tự nền, dấu phụ nguyên âm/đ và thanh điệu tiếng Việt."""
    if isinstance(references, (str, bytes)) or isinstance(predictions, (str, bytes)):
        raise TypeError("references and predictions must be sequences of strings")
    if len(references) != len(predictions):
        raise ValueError(
            f"references ({len(references)}) and predictions ({len(predictions)}) must have equal length"
        )
    norm_refs = [
        normalize_text(ref, lowercase=lowercase, strip_punctuation=strip_punctuation)
        for ref in references
    ]
    norm_preds = [
        normalize_text(pred, lowercase=lowercase, strip_punctuation=strip_punctuation)
        for pred in predictions
    ]
    return _compute_diacritic_metrics_normalized(norm_refs, norm_preds)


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
    norm_refs: list[str] = []
    norm_preds: list[str] = []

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
        norm_refs.append(scored["ref_norm"])
        norm_preds.append(scored["hyp_norm"])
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

    rep_metrics = _compute_repetition_rate_normalized(norm_preds)
    len_metrics = _compute_length_ratio_normalized(norm_refs, norm_preds)
    diacritic_metrics = _compute_diacritic_metrics_normalized(
        norm_refs, norm_preds, corpus_cer=corpus_cer
    )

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
        "repetition_rate": rep_metrics["repetition_rate"],
        "repeated_token_ratio": rep_metrics["repeated_token_ratio"],
        "len_ratio": len_metrics["len_ratio"],
        "char_len_ratio": len_metrics["char_len_ratio"],
        "base_char_cer": diacritic_metrics["base_char_cer"],
        "tone_cer_delta": diacritic_metrics["tone_cer_delta"],
        "no_diacritic_cer": diacritic_metrics["no_diacritic_cer"],
        "diacritic_cer_delta": diacritic_metrics["diacritic_cer_delta"],
        "tone_error_rate": diacritic_metrics["tone_error_rate"],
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
