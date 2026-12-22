"""Sinh và làm sạch bộ manifest `.tsv` 8 cột chuẩn VSR-VN (`T1-2` & `P2`).

Schema bắt buộc (`docs/TASK_P1.md` mục 1.2):
  `id`, `video_path`, `roi_path`, `num_frames`, `duration_sec`, `speaker_id`, `transcript`, `split`

Assertion bắt buộc trước khi ghi (UTF-8, LF `\\n`):
  1. Mỗi tệp manifest chỉ chứa đúng 1 giá trị `split` (`train`, `val`, hoặc `test`).
  2. Tách `val.tsv` bằng `--seed` (mặc định 42), 0% giao `speaker_id` giữa `train`/`val`/`test`,
     tự loại bỏ mọi nhóm `train`/`val` trùng `speaker_id` với `test`.
  3. Sinh các tập con lồng nhau nghiêm ngặt:
     `overfit_16.tsv ⊂ train_1h.tsv ⊂ train_5h.tsv ⊂ train_10h.tsv` (hỗ trợ `--hours 1 5 10 30`),
     phân tầng theo `speaker_id` và độ dài câu.
  4. `id` duy nhất không chứa `\\t\\r\\n:`, `transcript` 1 dòng chuẩn `NFC` (+ hạ chữ thường + bỏ dấu câu
     khi chuẩn hóa), đường dẫn `video_path` và `roi_path` là POSIX tương đối tính từ gốc repo.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.inspect_data import inspect_records, load_dataset_records
from src.data.sources import (
    DEFAULT_FPS,
    MANIFEST_COLUMNS,
    VALID_SPLITS,
    RawSampleRecord,
    build_cleaned_manifest_summary,
    is_valid_clip_id,
    read_manifest_tsv,
    safe_filename_component,
    update_manifest_summary_file,
    validate_manifest_consistency,
    validate_relative_posix_path,
)
from src.eval.metrics import (
    VIETNAMESE_TONE_MARKS,
    normalize_text,
    strip_vietnamese_tones,
)

DEFAULT_MIN_DURATION_SEC = 0.6
DEFAULT_MAX_DURATION_SEC = 8.0

_VIETNAMESE_VOWELS_TONELESS = frozenset("aăâeêioôơuưy")
_VIETNAMESE_LETTERS_LOWER = frozenset(
    "abcdeghiklmnopqrstuvxy"
    "àáảãạăằắẳẵặâầấẩẫậ"
    "èéẻẽẹêềếểễệ"
    "ìíỉĩị"
    "òóỏõọôồốổỗộơờớởỡợ"
    "ùúủũụưừứửữự"
    "ỳýỷỹỵđ"
)
_FOREIGN_LATIN_LETTERS = frozenset("fjwz")
_TONE_MARKS_LIST = tuple(VIETNAMESE_TONE_MARKS)
_TONE_HOI_NGA_NANG = frozenset({"\u0309", "\u0303", "\u0323"})
_STOP_CODA_TONES = frozenset({"\u0301", "\u0323"})

_VALID_VIETNAMESE_RIMES: frozenset[str] = frozenset(
    {
        "a", "ă", "â", "e", "ê", "i", "y", "o", "ô", "ơ", "u", "ư",
        "ai", "ao", "au", "ay", "âu", "ây", "eo", "êu", "ia", "iu", "iêu", "yêu",
        "oa", "oă", "oe", "oi", "oai", "oao", "oay", "oeo", "ôi", "ơi",
        "ua", "uă", "uâ", "ue", "uê", "ui", "uo", "uô", "uơ", "uy", "uya", "uyê", "uyu",
        "uây", "uôi", "uơi", "ưa", "ưi", "ưu", "ươ", "ươi", "ươu",
        "ac", "ăc", "âc", "ec", "ic", "oc", "ôc", "uc", "ưc", "iêc", "oac", "oăc", "ooc", "ơc", "uôc", "ươc",
        "ach", "êch", "ich", "oach", "uêch", "uych", "ych",
        "am", "ăm", "âm", "em", "êm", "im", "om", "ôm", "ơm", "um", "ưm", "iêm", "yêm",
        "oam", "oăm", "oem", "uôm", "ươm",
        "an", "ăn", "ân", "en", "ên", "in", "on", "ôn", "ơn", "un", "ưn", "iên", "yên",
        "oan", "oăn", "oen", "uân", "uên", "uôn", "uyn", "uyên", "ươn",
        "ang", "ăng", "âng", "eng", "êng", "ing", "ong", "ông", "ung", "ưng", "iêng", "yêng",
        "oang", "oăng", "oong", "uâng", "uông", "ương",
        "anh", "ênh", "inh", "oanh", "uênh", "uynh", "ynh",
        "ap", "ăp", "âp", "ep", "êp", "ip", "op", "ôp", "ơp", "up", "iêp", "oap", "oăp", "uôp", "uyp", "ươp",
        "at", "ăt", "ât", "et", "êt", "it", "ot", "ôt", "ơt", "ut", "ưt", "yt", "iêt", "yêt",
        "oat", "oăt", "oet", "uât", "uêt", "uôt", "uyt", "uyêt", "ươt",
    }
)
_VI_ONSET_RE = re.compile(
    r"^(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdđghklmnpqrstvx])?(.*)$"
)
_CHAR_REPEAT_RE = re.compile(r"(.)\1\1")

# Các âm tiết phiên âm tiếng Anh thuần ngoại lai (tránh đưa âm tiết tiếng Việt thông dụng như du/tu/bi/di/si/tôn/sen/rét/nét/in/mi/á).
_STRONG_TRANSLIT_SYLLABLES: frozenset[str] = frozenset(
    {
        "sừn", "từn", "đừn", "mừn", "cừn", "dừn", "gừn", "lừn", "nừn", "vừn", "rừn", "bừn",
        "phừn", "giừn", "ừn", "mần",
        "pờ", "kờ", "xờ", "dờ",
        "gút", "bốt", "chét",
        "pít", "dít", "phít", "kít",
        "pơ", "rơ", "gơ", "phơ",
        "pi", "pu", "siu", "iu",
        "en", "on", "ét", "đát", "oăn",
        "phây", "pô", "gô",
        "pe", "ge", "pót", "sóp", "pen",
        "búc", "phôn", "sôn", "rôn",
        "bai", "mớt", "ken", "hế",
        "pa", "pê", "pát", "pết", "pốt", "pai", "pây", "pếch", "póc", "pao", "pốp", "pích", "pin",
    }
)
_SOFT_TRANSLIT_SYLLABLES: frozenset[str] = _STRONG_TRANSLIT_SYLLABLES | frozenset(
    {
        "đờ", "sờ", "phờ", "rờ", "gờ", "vờ", "hờ",
        "bờ", "cờ", "tờ", "lờ", "mờ", "sơ", "che", "mô", "sô", "nô", "lô",
        "si", "di", "bi", "ki", "ri", "ti", "ni", "mi", "li", "phi", "xi",
        "tu", "du", "bu", "ru", "nu", "mu", "lu", "vu", "phu", "diu", "niu",
        "re", "de", "be", "se", "te", "ne", "me", "le", "ve", "ke",
        "bo", "ro", "dô", "rô", "pho", "lây", "gây", "rây",
        "cót", "tóp", "lót", "bót", "bít", "rít", "tít", "mít",
        "phét", "sét", "tét", "lét", "bét", "đét", "két", "vét", "rét", "nét",
        "com", "mon", "don", "sum", "phen", "nen", "vin", "linh", "kinh", "đinh",
        "phai", "lát", "nát", "sâu", "lớp", "mát", "đích", "son",
        "men", "sen", "ten", "ven", "in", "át", "út",
        "ờ", "í", "á", "ó", "ú", "é", "gu", "gồ", "tôn", "côn", "đôn", "môn", "săm", "kem", "phin", "đai",
    }
)
_VI_CORE_WORDS: frozenset[str] = frozenset(
    {
        "là", "của", "và", "có", "trong", "được", "các", "không", "những", "cho", "một", "với",
        "này", "để", "mà", "thì", "mình", "bạn", "người", "tôi", "ta", "chúng", "anh", "em",
        "chị", "nó", "họ", "ông", "bà", "cô", "chú", "con", "cái", "như", "rất", "đã", "sẽ",
        "đang", "rồi", "khi", "ra", "vào", "lên", "xuống", "đi", "lại", "về", "ở", "tại",
        "từ", "đến", "vì", "nên", "nếu", "nhưng", "hoặc", "hay", "cũng", "vẫn", "còn", "mới",
        "làm", "nói", "biết", "thấy", "nhìn", "nghe", "nghĩ", "muốn", "cần", "phải",
        "thể", "hơn", "nhất", "rằng", "đây", "đó", "đấy", "nào", "gì", "sao", "ai", "đâu",
        "bao", "nhiều", "ít", "mọi", "tất", "cả", "mỗi", "từng", "khác", "cùng", "theo", "qua",
        "sau", "trước", "giữa", "bên", "trên", "dưới", "ngoài", "lúc", "ngày", "năm", "tháng",
        "giờ", "phút", "lần", "cách", "việc", "điều", "chuyện", "vấn", "đề", "phần", "bài",
        "câu", "chữ", "tiếng", "việt", "nam", "nhà", "nước", "xã", "hội", "cuộc", "sống",
        "thời", "gian", "thế", "giới", "học", "sinh", "viên", "công", "ty", "lớn", "nhỏ",
        "tốt", "đẹp", "đúng", "sai", "thật", "sự", "chính", "quá", "lắm", "luôn",
        "ngay", "thôi", "nhé", "nhá", "ạ", "ơi", "vậy", "chỉ", "hết", "xong", "mất",
        "bị", "đều", "tự", "riêng", "chung", "đầu", "cuối", "nay", "mai", "hôm",
        "bởi", "tuy", "dù", "chưa", "đừng", "hãy", "chắc", "hẳn", "vừa", "mấy",
        "hai", "ba", "bốn", "sáu", "bảy", "tám", "chín", "mười", "trăm", "nghìn", "triệu",
        "bằng", "nơi", "chỗ", "kia", "ấy", "nữa", "thêm", "tiên", "thứ", "cực", "kỳ", "kì",
        "hơi", "khá", "ăn", "uống", "ngủ", "chơi", "xem", "đọc", "viết", "mua", "bán", "dùng",
        "giúp", "mang", "đưa", "nhận", "lấy", "giữ", "bỏ", "mở", "đóng", "tìm", "gặp", "hỏi",
        "trả", "lời", "yêu", "thích", "ghét", "sợ", "vui", "buồn", "khó", "dễ", "nhanh", "chậm",
        "cao", "thấp", "dài", "ngắn", "rộng", "hẹp", "nặng", "nhẹ", "nóng", "lạnh", "sáng", "tối",
        "trắng", "đen", "đỏ", "xanh", "vàng", "tình", "cảm", "gia", "đình", "mẹ", "cha", "bố",
        "vợ", "chồng", "bác", "cháu", "thầy", "bộ", "phim", "quê", "nhớ", "chào", "xin",
        "vâng", "ừ", "dạ", "ờ", "à", "nhỉ", "chứ", "nha", "hả", "cơ", "kìa",
    }
)


@dataclass(frozen=True)
class ManifestRow:
    """Một dòng manifest 8 cột tương thích `VSRDataset`, `finetune_b1.py` và `aggregate_benchmark.py`."""

    id: str
    video_path: str
    roi_path: str
    num_frames: int
    duration_sec: float
    speaker_id: str
    transcript: str
    split: str


def _configure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError, AttributeError):
            return


def _hour_tier_name(hours: float) -> str:
    if float(hours).is_integer():
        return f"train_{int(hours)}h"
    return f"train_{hours:g}h"


def _is_valid_vietnamese_syllable(word: str) -> bool:
    if not word or _CHAR_REPEAT_RE.search(word):
        return False
    if any(ch in _FOREIGN_LATIN_LETTERS or ch not in _VIETNAMESE_LETTERS_LOWER for ch in word):
        return False

    toneless = strip_vietnamese_tones(word)
    if toneless.startswith("gi") and (
        len(toneless) == 2 or toneless[2] not in _VIETNAMESE_VOWELS_TONELESS
    ):
        rime = toneless[1:]
    elif toneless.startswith("qu"):
        rime = toneless[2:]
    else:
        match = _VI_ONSET_RE.match(toneless)
        if match is None:
            return False
        rime = match.group(2)

    if rime not in _VALID_VIETNAMESE_RIMES:
        return False

    if rime.endswith(("c", "ch", "p", "t")):
        tones = [
            ch for ch in unicodedata.normalize("NFD", word) if ch in _TONE_MARKS_LIST
        ]
        if not tones or any(t not in _STOP_CODA_TONES for t in tones):
            return False
    return True


def _is_orthographic_loan_syllable(word: str) -> bool:
    toneless = strip_vietnamese_tones(word)
    if toneless.endswith("ưn"):
        return True
    if toneless.startswith("p") and not toneless.startswith("ph"):
        return True
    if (
        toneless.startswith("k")
        and not toneless.startswith("kh")
        and len(toneless) > 1
        and toneless[1] not in "eêiy"
    ):
        return True
    if (
        toneless.startswith("c")
        and not toneless.startswith("ch")
        and len(toneless) > 1
        and toneless[1] in "eêiy"
    ):
        return True
    if (
        toneless.startswith("g")
        and not toneless.startswith(("gh", "gi"))
        and len(toneless) > 1
        and toneless[1] in "eêi"
    ):
        return True
    return bool(
        toneless.startswith("ng")
        and not toneless.startswith("ngh")
        and len(toneless) > 2
        and toneless[2] in "eêi"
    )


def is_clean_vietnamese_transcript(text: str) -> bool:
    """Phát hiện và loại bỏ transcript rỗng, ngoại lai/f-j-w-z, lặp rác hoặc phiên âm tiếng Anh."""
    if not isinstance(text, str):
        return False

    normalized = normalize_text(text, lowercase=True, strip_punctuation=True)
    words = normalized.split()
    if len(words) < 1:
        return False

    alpha_words: list[str] = []
    for word in words:
        if word.isdigit():
            continue
        if any(ch in _FOREIGN_LATIN_LETTERS or ch not in _VIETNAMESE_LETTERS_LOWER for ch in word):
            return False
        if not _is_valid_vietnamese_syllable(word):
            return False
        alpha_words.append(word)

    if len(alpha_words) < 1:
        return False

    n = len(alpha_words)
    # Loại bỏ lặp từ/tiếng rác (ví dụ "la la la", "di di di di di"), miễn trừ từ phổ thông trong `_VI_CORE_WORDS`.
    if n >= 3 and len(set(alpha_words)) == 1 and alpha_words[0] not in _VI_CORE_WORDS:
        return False
    consec = 1
    for i in range(1, n):
        if alpha_words[i] == alpha_words[i - 1]:
            consec += 1
            if consec >= 4 and alpha_words[i] not in _VI_CORE_WORDS:
                return False
        else:
            consec = 1

    ortho_loans = sum(1 for w in alpha_words if _is_orthographic_loan_syllable(w))
    strong_hits = sum(
        1
        for w in alpha_words
        if w in _STRONG_TRANSLIT_SYLLABLES or _is_orthographic_loan_syllable(w)
    )
    soft_hits = sum(
        1
        for w in alpha_words
        if w in _SOFT_TRANSLIT_SYLLABLES or _is_orthographic_loan_syllable(w)
    )
    core_hits = sum(1 for w in alpha_words if w in _VI_CORE_WORDS)
    hnn_hits = sum(
        1
        for w in alpha_words
        if any(ch in _TONE_HOI_NGA_NANG for ch in unicodedata.normalize("NFD", w))
    )

    strong_ratio = strong_hits / n
    soft_ratio = soft_hits / n
    core_ratio = core_hits / n

    if n >= 3:
        if strong_ratio >= 0.40 and core_ratio < 0.50:
            return False
        if (
            strong_ratio >= 0.30
            and core_ratio < 0.25
            and (ortho_loans >= 1 or strong_hits >= 2)
        ):
            return False
        if soft_ratio >= 0.65 and core_hits == 0 and hnn_hits == 0:
            return False
        if strong_hits >= 1 and soft_hits >= 2 and hnn_hits == 0 and core_hits <= 1:
            return False
    if n >= 4 and strong_hits >= 2 and core_hits == 0:
        return False
    if n >= 4 and soft_ratio >= 0.40 and core_ratio < 0.40 and hnn_hits == 0:
        return False
    if n >= 4 and soft_ratio >= 0.50 and core_ratio <= 0.40 and hnn_hits == 0:
        return False
    return not (n >= 6 and soft_ratio >= 0.55 and core_ratio < 0.25)


def _build_roi_path(
    dataset: str,
    split: str,
    speaker_id: str,
    clip_id: str,
    used_paths: set[str],
) -> str:
    safe_spk = safe_filename_component(speaker_id)
    stem_candidate = clip_id
    for prefix in (f"trainval/{speaker_id}/", f"test/{speaker_id}/", f"{speaker_id}/"):
        if stem_candidate.startswith(prefix):
            stem_candidate = stem_candidate[len(prefix) :]
            break
    safe_clip = safe_filename_component(stem_candidate)
    roi_path = f"data/processed/roi/{dataset}/{split}/{safe_spk}/{safe_clip}.npy"
    if roi_path in used_paths:
        import hashlib

        digest = hashlib.sha1(clip_id.encode("utf-8")).hexdigest()[:6]
        roi_path = f"data/processed/roi/{dataset}/{split}/{safe_spk}/{safe_clip}_{digest}.npy"
    used_paths.add(roi_path)
    return roi_path


def _records_to_manifest_rows(
    records: Sequence[RawSampleRecord],
    *,
    dataset: str,
    split: str,
) -> list[ManifestRow]:
    used_paths: set[str] = set()
    rows: list[ManifestRow] = []
    for rec in sorted(records, key=lambda r: (r.speaker_id, r.clip_id)):
        assert rec.num_frames is not None and rec.num_frames > 0
        assert rec.duration_sec is not None and rec.duration_sec > 0
        roi_path = _build_roi_path(dataset, split, rec.speaker_id, rec.clip_id, used_paths)
        rows.append(
            ManifestRow(
                id=rec.clip_id,
                video_path=rec.video_path,
                roi_path=roi_path,
                num_frames=int(rec.num_frames),
                duration_sec=round(float(rec.duration_sec), 4),
                speaker_id=rec.speaker_id,
                transcript=rec.transcript,
                split=split,
            )
        )
    return rows


def _duration_bucket(duration_sec: float, p33: float, p66: float) -> int:
    if duration_sec <= p33:
        return 0
    if duration_sec <= p66:
        return 1
    return 2


def stratified_select_by_hours(
    rows: Sequence[ManifestRow],
    target_hours: float,
    seed: int,
) -> list[ManifestRow]:
    """Chọn tập con phân tầng theo `speaker_id` và nhóm độ dài câu đạt `target_hours`."""
    if not rows:
        return []
    target_sec = max(0.0, float(target_hours) * 3600.0)
    if target_sec <= 0.0:
        return []

    durations = sorted(r.duration_sec for r in rows)
    n = len(durations)
    p33 = durations[min(n - 1, max(0, int(0.33 * (n - 1))))]
    p66 = durations[min(n - 1, max(0, int(0.66 * (n - 1))))]

    rng = random.Random(seed)
    by_speaker: dict[str, dict[int, list[ManifestRow]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        bucket = _duration_bucket(row.duration_sec, p33, p66)
        by_speaker[row.speaker_id][bucket].append(row)

    speakers = sorted(by_speaker.keys())
    rng.shuffle(speakers)
    for spk in speakers:
        for bucket in (0, 1, 2):
            by_speaker[spk][bucket].sort(key=lambda r: r.id)
            rng.shuffle(by_speaker[spk][bucket])

    selected: list[ManifestRow] = []
    acc_sec = 0.0
    round_idx = 0
    while acc_sec < target_sec:
        made_progress = False
        for spk in speakers:
            buckets = by_speaker[spk]
            picked: ManifestRow | None = None
            for offset in range(3):
                b = (round_idx + offset) % 3
                if buckets[b]:
                    picked = buckets[b].pop(0)
                    break
            if picked is not None:
                selected.append(picked)
                acc_sec += picked.duration_sec
                made_progress = True
                if acc_sec >= target_sec:
                    break
        if not made_progress:
            break
        round_idx += 1

    return sorted(selected, key=lambda r: (r.speaker_id, r.id))


def _overfit_quality_key(row: ManifestRow) -> tuple[int, int, float, float, str]:
    words = row.transcript.split()
    in_compact_range = 0 if 1.0 <= row.duration_sec <= 5.0 else 1
    has_loan = 1 if any(_is_orthographic_loan_syllable(w) or w in _SOFT_TRANSLIT_SYLLABLES for w in words) else 0
    return (
        in_compact_range,
        has_loan,
        abs(row.duration_sec - 2.5),
        row.duration_sec,
        row.id,
    )


def select_overfit_subset(
    rows: Sequence[ManifestRow],
    count: int = 16,
    seed: int = 42,
    *,
    preferred_ids: Sequence[str] = (),
) -> list[ManifestRow]:
    """Chọn `count` clip sạch ngắn-trung bình phân bổ đều theo speaker để kiểm thử overfit."""
    if not rows or count <= 0:
        return []
    if len(rows) <= count:
        return sorted(rows, key=lambda r: (r.speaker_id, r.id))

    by_id = {row.id: row for row in rows}
    selected: list[ManifestRow] = []
    used_ids: set[str] = set()
    used_speakers: set[str] = set()

    for cid in preferred_ids:
        row = by_id.get(cid)
        if row is None or row.id in used_ids:
            continue
        selected.append(row)
        used_ids.add(row.id)
        used_speakers.add(row.speaker_id)
        if len(selected) >= count:
            return sorted(selected, key=lambda r: (r.speaker_id, r.id))

    rng = random.Random(seed)
    by_speaker: dict[str, list[ManifestRow]] = defaultdict(list)
    for row in rows:
        if row.id not in used_ids:
            by_speaker[row.speaker_id].append(row)

    speakers = sorted(by_speaker.keys())
    rng.shuffle(speakers)
    for spk in speakers:
        by_speaker[spk].sort(key=_overfit_quality_key)

    fresh_speakers = [spk for spk in speakers if spk not in used_speakers]
    existing_speakers = [spk for spk in speakers if spk in used_speakers]

    def _spk_priority(spk: str) -> tuple[int, int]:
        best_row = by_speaker[spk][0]
        q = _overfit_quality_key(best_row)
        return (q[0], q[1])

    fresh_speakers.sort(key=_spk_priority)
    existing_speakers.sort(key=_spk_priority)
    speaker_order = fresh_speakers + existing_speakers

    while len(selected) < count:
        progressed = False
        for spk in speaker_order:
            if by_speaker[spk]:
                picked = by_speaker[spk].pop(0)
                selected.append(picked)
                used_ids.add(picked.id)
                progressed = True
                if len(selected) >= count:
                    break
        if not progressed:
            break
    return sorted(selected, key=lambda r: (r.speaker_id, r.id))


def split_speakers_by_hours(
    records: Sequence[RawSampleRecord],
    *,
    target_hours: float,
    max_ratio: float,
    seed: int,
    min_remaining_speakers: int = 1,
) -> tuple[list[RawSampleRecord], list[RawSampleRecord]]:
    """Tách một nhóm speaker độc lập ra khỏi pool sao cho còn tối thiểu `min_remaining_speakers`."""
    if target_hours <= 0.0 or not records:
        return list(records), []

    by_spk: dict[str, list[RawSampleRecord]] = defaultdict(list)
    for rec in records:
        by_spk[rec.speaker_id].append(rec)

    speakers = sorted(by_spk.keys())
    if len(speakers) <= min_remaining_speakers:
        raise ValueError(
            f"Cần ít nhất {min_remaining_speakers + 1} speaker để tách tập độc lập, "
            f"hiện chỉ có {len(speakers)}."
        )

    rng = random.Random(seed)
    rng.shuffle(speakers)

    total_sec = sum(float(r.duration_sec or 0.0) for r in records)
    target_sec = float(target_hours) * 3600.0
    if 0.0 < max_ratio < 1.0 and total_sec > 0.0:
        target_sec = min(target_sec, total_sec * max_ratio)

    picked_rows: list[RawSampleRecord] = []
    picked_speakers: set[str] = set()
    acc_sec = 0.0
    max_pickable = len(speakers) - min_remaining_speakers

    for spk in speakers[:max_pickable]:
        if acc_sec >= target_sec and len(picked_speakers) > 0:
            break
        spk_rows = by_spk[spk]
        picked_rows.extend(spk_rows)
        picked_speakers.add(spk)
        acc_sec += sum(float(r.duration_sec or 0.0) for r in spk_rows)

    remaining_rows = [r for r in records if r.speaker_id not in picked_speakers]
    return remaining_rows, picked_rows


def validate_manifests(
    manifests: Mapping[str, Sequence[ManifestRow]],
    *,
    dataset: str,
    hour_tiers: Sequence[float],
    strict_proper_subsets: bool = True,
) -> None:
    """Assertion toàn diện trước khi ghi đĩa các tệp `.tsv`."""
    for name, rows in manifests.items():
        if not rows:
            raise AssertionError(f"Manifest {name!r} is empty")
        expected_split = "val" if name == "val" else ("test" if name == "test" else "train")
        splits_present = {r.split for r in rows}
        if splits_present != {expected_split}:
            raise AssertionError(
                f"Manifest {name!r} must contain only split={expected_split!r}, got {splits_present}"
            )

        seen_ids: set[str] = set()
        seen_rois: set[str] = set()
        for row in rows:
            if not is_valid_clip_id(row.id):
                raise AssertionError(f"[{name}] Invalid clip id: {row.id!r}")
            if row.id in seen_ids:
                raise AssertionError(f"[{name}] Duplicate clip id: {row.id!r}")
            seen_ids.add(row.id)

            if row.split not in VALID_SPLITS:
                raise AssertionError(f"[{name}] Invalid split: {row.split!r}")

            if not row.transcript or any(ch in row.transcript for ch in "\t\r\n"):
                raise AssertionError(f"[{name}] Transcript must be non-empty single-line: {row.id!r}")
            if not unicodedata.is_normalized("NFC", row.transcript):
                raise AssertionError(f"[{name}] Transcript is not NFC normalized: {row.id!r}")

            validate_relative_posix_path(row.video_path, allow_tar_member=True)
            validate_relative_posix_path(row.roi_path, allow_tar_member=False)
            expected_prefix = f"data/processed/roi/{dataset}/{row.split}/"
            if not row.roi_path.startswith(expected_prefix) or not row.roi_path.endswith(".npy"):
                raise AssertionError(
                    f"[{name}] roi_path {row.roi_path!r} must match {expected_prefix}<speaker>/<clip>.npy"
                )
            if row.roi_path in seen_rois:
                raise AssertionError(f"[{name}] Duplicate roi_path {row.roi_path!r}")
            seen_rois.add(row.roi_path)

            if row.num_frames <= 0:
                raise AssertionError(f"[{name}] num_frames must be > 0 for {row.id!r}")
            if not math.isfinite(row.duration_sec) or row.duration_sec <= 0.0:
                raise AssertionError(f"[{name}] Invalid duration_sec for {row.id!r}")

    sorted_tiers = sorted({float(h) for h in hour_tiers})
    largest_name = _hour_tier_name(sorted_tiers[-1])
    largest_train = manifests[largest_name]
    val_rows = manifests.get("val", ())
    test_rows = manifests.get("test", ())

    spk_train = {r.speaker_id for r in largest_train}
    spk_val = {r.speaker_id for r in val_rows}
    spk_test = {r.speaker_id for r in test_rows}
    if spk_train & spk_val:
        raise AssertionError(f"Speaker leakage train vs val: {sorted(spk_train & spk_val)}")
    if spk_train & spk_test:
        raise AssertionError(f"Speaker leakage train vs test: {sorted(spk_train & spk_test)}")
    if spk_val & spk_test:
        raise AssertionError(f"Speaker leakage val vs test: {sorted(spk_val & spk_test)}")

    ids_train = {r.id for r in largest_train}
    ids_val = {r.id for r in val_rows}
    ids_test = {r.id for r in test_rows}
    if ids_train & ids_val:
        raise AssertionError("Clip ID overlap between train and val")
    if ids_train & ids_test:
        raise AssertionError("Clip ID overlap between train and test")
    if ids_val & ids_test:
        raise AssertionError("Clip ID overlap between val and test")

    chain_names = ["overfit_16"] + [_hour_tier_name(h) for h in sorted_tiers]
    for smaller_name, larger_name in itertools.pairwise(chain_names):
        smaller_by_id = {r.id: r for r in manifests[smaller_name]}
        larger_by_id = {r.id: r for r in manifests[larger_name]}
        smaller_ids = set(smaller_by_id.keys())
        larger_ids = set(larger_by_id.keys())
        if not smaller_ids.issubset(larger_ids):
            raise AssertionError(
                f"Nesting violation: {smaller_name} is not a subset of {larger_name}"
            )
        for clip_id, row_small in smaller_by_id.items():
            if larger_by_id[clip_id] != row_small:
                raise AssertionError(
                    f"Row mismatch between {smaller_name} and {larger_name} for {clip_id!r}"
                )
        if strict_proper_subsets and not (smaller_ids < larger_ids):
            raise AssertionError(
                f"Strict nesting violation: {smaller_name} ({len(smaller_ids)}) "
                f"must be a proper subset of {larger_name} ({len(larger_ids)})"
            )


def _filter_records_with_stats(
    records: Sequence[RawSampleRecord],
    *,
    min_duration_sec: float,
    max_duration_sec: float,
    filter_clean_transcript: bool,
    preserve_test: bool = False,
) -> tuple[list[RawSampleRecord], dict[str, int]]:
    kept: list[RawSampleRecord] = []
    stats: Counter[str] = Counter(
        {
            "duration_too_short": 0,
            "duration_too_long": 0,
            "garbage_transcript": 0,
        }
    )
    for rec in records:
        if preserve_test and rec.split == "test":
            kept.append(rec)
            continue
        dur = float(rec.duration_sec or 0.0)
        if dur < min_duration_sec:
            stats["duration_too_short"] += 1
            continue
        if dur > max_duration_sec:
            stats["duration_too_long"] += 1
            continue
        if filter_clean_transcript and not is_clean_vietnamese_transcript(rec.transcript):
            stats["garbage_transcript"] += 1
            continue
        kept.append(rec)
    return kept, dict(stats)


def build_manifests_from_records(
    records: Sequence[RawSampleRecord],
    *,
    dataset: str,
    raw_root: Path,
    repo_root: Path = REPO_ROOT,
    hours: Sequence[float] = (1.0, 5.0, 10.0),
    val_hours: float = 2.0,
    val_ratio: float = 0.2,
    overfit_size: int = 16,
    seed: int = 42,
    min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
    max_duration_sec: float = DEFAULT_MAX_DURATION_SEC,
    filter_clean_transcript: bool | None = None,
    preserve_test: bool = False,
    strict_proper_subsets: bool | None = None,
) -> tuple[dict[str, list[ManifestRow]], dict[str, Any]]:
    """Lọc hợp lệ, tách speaker độc lập, tạo tập con lồng nhau và kiểm tra assertions."""
    if not hours:
        raise ValueError("--hours must contain at least one positive hour budget")
    sorted_hours = sorted({float(h) for h in hours})
    if any(h <= 0 for h in sorted_hours):
        raise ValueError(f"All --hours values must be positive, got {sorted_hours}")
    if min_duration_sec < 0 or max_duration_sec < min_duration_sec:
        raise ValueError(
            f"Invalid duration bounds [{min_duration_sec}, {max_duration_sec}]"
        )

    use_clean_filter = (
        (dataset == "vicocktail")
        if filter_clean_transcript is None
        else bool(filter_clean_transcript)
    )

    valid_records, error_rows, inspect_summary = inspect_records(
        records,
        raw_root=raw_root,
        repo_root=repo_root,
        min_duration_sec=0.0,
        max_duration_sec=float("inf"),
        verify_decode=False,
    )
    filtered_records, filter_stats = _filter_records_with_stats(
        valid_records,
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
        filter_clean_transcript=use_clean_filter,
        preserve_test=preserve_test,
    )
    if not filtered_records:
        raise ValueError("No valid records found after filtering")

    test_pool = [r for r in filtered_records if r.split == "test"]
    test_speakers = {r.speaker_id for r in test_pool}

    val_pool_pre = [
        r for r in filtered_records if r.split == "val" and r.speaker_id not in test_speakers
    ]
    val_speakers_pre = {r.speaker_id for r in val_pool_pre}

    train_pool = [
        r
        for r in filtered_records
        if r.split == "train"
        and r.speaker_id not in test_speakers
        and r.speaker_id not in val_speakers_pre
    ]

    # Đối với GRID (mặc định không có thư mục test riêng): nếu có >= 3 speaker thì tách 1 speaker test.
    if not test_pool and dataset == "grid":
        train_speakers = {r.speaker_id for r in train_pool}
        if len(train_speakers) >= 3:
            train_pool, test_pool = split_speakers_by_hours(
                train_pool,
                target_hours=min(val_hours, 1.0),
                max_ratio=0.2,
                seed=seed + 100,
                min_remaining_speakers=2,
            )

    if val_pool_pre:
        val_pool = val_pool_pre
    else:
        train_pool, val_pool = split_speakers_by_hours(
            train_pool,
            target_hours=val_hours,
            max_ratio=val_ratio,
            seed=seed,
            min_remaining_speakers=1,
        )

    if not train_pool:
        raise ValueError("Train pool is empty after speaker-disjoint val/test splitting")

    all_train_rows = _records_to_manifest_rows(train_pool, dataset=dataset, split="train")
    val_rows = _records_to_manifest_rows(val_pool, dataset=dataset, split="val") if val_pool else []
    test_rows = (
        _records_to_manifest_rows(test_pool, dataset=dataset, split="test") if test_pool else []
    )

    total_train_hours = sum(r.duration_sec for r in all_train_rows) / 3600.0
    if strict_proper_subsets is None:
        strict_flag = total_train_hours >= sorted_hours[-1]
    else:
        strict_flag = bool(strict_proper_subsets)

    manifests: dict[str, list[ManifestRow]] = {}
    largest_h = sorted_hours[-1]
    current_pool = stratified_select_by_hours(all_train_rows, target_hours=largest_h, seed=seed)
    manifests[_hour_tier_name(largest_h)] = current_pool

    for idx, hour_val in enumerate(reversed(sorted_hours[:-1]), start=1):
        current_pool = stratified_select_by_hours(
            current_pool,
            target_hours=hour_val,
            seed=seed + idx,
        )
        manifests[_hour_tier_name(hour_val)] = current_pool

    smallest_train = manifests[_hour_tier_name(sorted_hours[0])]
    manifests["overfit_16"] = select_overfit_subset(
        smallest_train, count=overfit_size, seed=seed
    )
    if val_rows:
        manifests["val"] = val_rows
    if test_rows:
        manifests["test"] = test_rows

    validate_manifests(
        manifests,
        dataset=dataset,
        hour_tiers=sorted_hours,
        strict_proper_subsets=strict_flag,
    )

    splits_summary = {
        name: {
            "num_samples": len(rows),
            "num_speakers": len({r.speaker_id for r in rows}),
            "total_frames": sum(r.num_frames for r in rows),
            "duration_sec": round(sum(r.duration_sec for r in rows), 2),
            "duration_hr": round(sum(r.duration_sec for r in rows) / 3600.0, 4),
        }
        for name, rows in manifests.items()
    }
    inspect_summary_annotated = dict(inspect_summary)
    inspect_summary_annotated["scope"] = "pre_filter_raw_inspect"
    summary = {
        "dataset": dataset,
        "seed": seed,
        "hours_requested": sorted_hours,
        "strict_proper_subsets": strict_flag,
        "total_train_pool_hours": round(total_train_hours, 4),
        "min_duration_sec": float(min_duration_sec),
        "max_duration_sec": float(max_duration_sec),
        "filter_clean_transcript": use_clean_filter,
        "filter_config": {
            "min_duration_sec": float(min_duration_sec),
            "max_duration_sec": float(max_duration_sec),
            "filter_clean_transcript": bool(use_clean_filter),
            "preserve_test_tsv": bool(preserve_test),
        },
        "filter_stats": filter_stats,
        "inspect_summary": inspect_summary_annotated,
        "cleaned_summary": build_cleaned_manifest_summary(splits_summary),
        "dropped_errors": len(error_rows),
        "splits": splits_summary,
    }
    return manifests, summary


def _dict_to_manifest_row(
    raw: Mapping[str, str],
    *,
    normalize_transcript_field: bool = True,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> ManifestRow:
    transcript = raw["transcript"]
    if normalize_transcript_field:
        transcript = normalize_text(
            transcript,
            lowercase=lowercase,
            strip_punctuation=strip_punctuation,
        )
    return ManifestRow(
        id=raw["id"].strip(),
        video_path=raw["video_path"].strip(),
        roi_path=raw["roi_path"].strip(),
        num_frames=int(raw["num_frames"]),
        duration_sec=round(float(raw["duration_sec"]), 4),
        speaker_id=raw["speaker_id"].strip(),
        transcript=transcript,
        split=raw["split"].strip(),
    )


def clean_existing_manifests(
    manifest_dir: Path,
    *,
    dataset: str = "vicocktail",
    min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
    max_duration_sec: float = DEFAULT_MAX_DURATION_SEC,
    filter_clean_transcript: bool = True,
    lowercase: bool = True,
    strip_punctuation: bool = True,
    overfit_size: int = 16,
    seed: int = 42,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Lọc sạch các manifest train/val sẵn có (GIỮ NGUYÊN `test.tsv`), giữ lồng nhau nghiêm ngặt."""
    manifest_dir = Path(manifest_dir).resolve()
    tier_candidates = ["train_30h", "train_10h", "train_5h", "train_1h"]
    present_tiers = [name for name in tier_candidates if (manifest_dir / f"{name}.tsv").is_file()]
    if not present_tiers:
        raise FileNotFoundError(f"No train_*.tsv manifests found in {manifest_dir}")

    hour_tiers = [float(name.removeprefix("train_").removesuffix("h")) for name in present_tiers]

    per_file_stats: dict[str, dict[str, int]] = {}
    cleaned_manifests: dict[str, list[ManifestRow]] = {}

    def _filter_manifest_rows(name: str, path: Path) -> list[ManifestRow]:
        _, raw_rows = read_manifest_tsv(path)
        kept: list[ManifestRow] = []
        counts = {
            "before": len(raw_rows),
            "after": 0,
            "duration_too_short": 0,
            "duration_too_long": 0,
            "garbage_transcript": 0,
        }
        for raw in raw_rows:
            row = _dict_to_manifest_row(
                raw,
                normalize_transcript_field=True,
                lowercase=lowercase,
                strip_punctuation=strip_punctuation,
            )
            if row.duration_sec < min_duration_sec:
                counts["duration_too_short"] += 1
                continue
            if row.duration_sec > max_duration_sec:
                counts["duration_too_long"] += 1
                continue
            if filter_clean_transcript and not is_clean_vietnamese_transcript(row.transcript):
                counts["garbage_transcript"] += 1
                continue
            kept.append(row)
        counts["after"] = len(kept)
        per_file_stats[name] = counts
        return kept

    for name in present_tiers:
        cleaned_manifests[name] = _filter_manifest_rows(name, manifest_dir / f"{name}.tsv")

    if (manifest_dir / "val.tsv").is_file():
        cleaned_manifests["val"] = _filter_manifest_rows("val", manifest_dir / "val.tsv")

    # Làm sạch overfit_16: giữ tối đa các clip sạch còn lại trong overfit_16, rồi bổ sung từ train_1h.
    smallest_train_name = present_tiers[-1]
    smallest_train_rows = cleaned_manifests[smallest_train_name]
    overfit_path = manifest_dir / "overfit_16.tsv"
    preferred_overfit_ids: list[str] = []
    if overfit_path.is_file():
        old_overfit_clean = _filter_manifest_rows("overfit_16", overfit_path)
        preferred_overfit_ids = [r.id for r in old_overfit_clean]

    cleaned_manifests["overfit_16"] = select_overfit_subset(
        smallest_train_rows,
        count=overfit_size,
        seed=seed,
        preferred_ids=preferred_overfit_ids,
    )
    if "overfit_16" in per_file_stats:
        per_file_stats["overfit_16"]["after_refill"] = len(cleaned_manifests["overfit_16"])

    # Đọc test.tsv chỉ để kiểm chứng đối xứng speaker/consistency, tuyệt đối KHÔNG ghi đè test.tsv.
    test_path = manifest_dir / "test.tsv"
    validation_bundle = dict(cleaned_manifests)
    if test_path.is_file():
        _, raw_test_rows = read_manifest_tsv(test_path)
        validation_bundle["test"] = [
            _dict_to_manifest_row(r, normalize_transcript_field=False) for r in raw_test_rows
        ]

    validate_manifests(
        validation_bundle,
        dataset=dataset,
        hour_tiers=hour_tiers,
        strict_proper_subsets=True,
    )

    for name, rows in cleaned_manifests.items():
        write_manifest_tsv(manifest_dir / f"{name}.tsv", rows)

    all_tsvs = [manifest_dir / f"{name}.tsv" for name in cleaned_manifests]
    if test_path.is_file():
        all_tsvs.append(test_path)
    largest_tier = present_tiers[0]
    largest_train_hours = round(
        math.fsum(r.duration_sec for r in cleaned_manifests[largest_tier]) / 3600.0,
        4,
    )
    update_manifest_summary_file(
        manifest_dir,
        all_tsvs,
        create_if_missing=True,
        filter_config={
            "min_duration_sec": float(min_duration_sec),
            "max_duration_sec": float(max_duration_sec),
            "filter_clean_transcript": bool(filter_clean_transcript),
            "preserve_test_tsv": True,
        },
        total_train_pool_hours=largest_train_hours,
        inspect_scope="pre_filter_raw_inspect",
        include_cleaned_summary=True,
    )
    validate_manifest_consistency(
        all_tsvs,
        target_fps=DEFAULT_FPS,
        check_summary=True,
        repo_root=repo_root,
    )

    return {
        "manifest_dir": str(manifest_dir),
        "per_file_stats": per_file_stats,
        "overfit_16_speakers": len({r.speaker_id for r in cleaned_manifests["overfit_16"]}),
    }


def write_manifest_tsv(path: Path, rows: Sequence[ManifestRow]) -> Path:
    """Ghi tệp `.tsv` 8 cột chuẩn UTF-8, xuống dòng LF `\\n`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(MANIFEST_COLUMNS)
        for row in rows:
            writer.writerow(
                [
                    row.id,
                    row.video_path,
                    row.roi_path,
                    row.num_frames,
                    f"{row.duration_sec:.4f}",
                    row.speaker_id,
                    row.transcript,
                    row.split,
                ]
            )
    tmp_path.replace(path)
    return path


def write_manifests_bundle(
    out_dir: Path,
    manifests: Mapping[str, Sequence[ManifestRow]],
    summary: Mapping[str, Any],
    *,
    skip_files: Iterable[str] = (),
) -> dict[str, Path]:
    """Ghi toàn bộ tệp `.tsv` và `manifest_summary.json` vào `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    skip_set = set(skip_files)
    written: dict[str, Path] = {}
    for name, rows in manifests.items():
        target = out_dir / f"{name}.tsv"
        if name not in skip_set or not target.is_file():
            write_manifest_tsv(target, rows)
        written[name] = target

    summary_payload = dict(summary)
    summary_payload["files"] = {name: path.name for name, path in written.items()}
    (out_dir / "manifest_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return written


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sinh bộ manifest 8 cột chống rò rỉ speaker và tập con lồng nhau (T1-2 & P2)."
    )
    parser.add_argument(
        "--dataset",
        choices=("vicocktail", "grid", "lrs3"),
        default="vicocktail",
    )
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--hours", nargs="+", type=float, default=[1.0, 5.0, 10.0])
    parser.add_argument("--val-hours", type=float, default=2.0)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--overfit-size", type=int, default=16)
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--min-duration-sec", type=float, default=DEFAULT_MIN_DURATION_SEC)
    parser.add_argument("--max-duration-sec", type=float, default=DEFAULT_MAX_DURATION_SEC)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-noisy-test", action="store_true")
    parser.add_argument("--preserve-case", action="store_true")
    parser.add_argument("--keep-punctuation", action="store_true")
    parser.add_argument(
        "--preserve-test-tsv",
        action="store_true",
        help="Keep existing out_dir/test.tsv untouched when present.",
    )
    parser.add_argument(
        "--clean-existing",
        action="store_true",
        help="Clean existing train_*.tsv, overfit_16.tsv, val.tsv in out_dir without touching test.tsv.",
    )
    parser.add_argument(
        "--filter-clean-transcript",
        dest="filter_clean_transcript",
        action="store_true",
        default=None,
        help="Filter non-Vietnamese or English-transliteration garbage transcripts.",
    )
    parser.add_argument(
        "--no-filter-clean-transcript",
        dest="filter_clean_transcript",
        action="store_false",
        help="Disable Vietnamese transcript quality filter.",
    )
    parser.add_argument("--test-speakers", nargs="*", default=None)
    parser.add_argument(
        "--strict-subsets",
        dest="strict_subsets",
        action="store_true",
        default=None,
    )
    parser.add_argument(
        "--allow-capped-subsets",
        dest="strict_subsets",
        action="store_false",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    _configure_utf8_stdout()
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    if args.out_dir is not None:
        out_dir = args.out_dir if args.out_dir.is_absolute() else (repo_root / args.out_dir)
    elif args.dataset == "vicocktail":
        out_dir = repo_root / "data" / "manifests"
    else:
        out_dir = repo_root / "data" / "manifests" / args.dataset

    if args.clean_existing:
        use_clean = (
            (args.dataset == "vicocktail")
            if args.filter_clean_transcript is None
            else bool(args.filter_clean_transcript)
        )
        res = clean_existing_manifests(
            out_dir,
            dataset=args.dataset,
            min_duration_sec=args.min_duration_sec,
            max_duration_sec=args.max_duration_sec,
            filter_clean_transcript=use_clean,
            lowercase=not args.preserve_case,
            strip_punctuation=not args.keep_punctuation,
            overfit_size=args.overfit_size,
            seed=args.seed,
            repo_root=repo_root,
        )
        print("=" * 72)
        print(f"[CleanManifests:{args.dataset}] Đã làm sạch tại: {out_dir.as_posix()} (test.tsv giữ nguyên)")
        for fname, st in res["per_file_stats"].items():
            print(
                f"  - {fname:12s}: {st['before']:5d} -> {st['after']:5d} | "
                f"duration_too_short={st['duration_too_short']}, "
                f"duration_too_long={st['duration_too_long']}, "
                f"garbage_transcript={st['garbage_transcript']}"
            )
        print("=" * 72)
        return 0

    raw_dir = (
        args.raw_dir.resolve()
        if args.raw_dir is not None
        else (repo_root / "data" / "raw" / args.dataset).resolve()
    )

    records = load_dataset_records(
        args.dataset,
        raw_dir,
        repo_root=repo_root,
        fps=args.fps,
        include_noisy_test=bool(args.include_noisy_test),
        lowercase=not args.preserve_case,
        strip_punctuation=not args.keep_punctuation,
        test_speakers=set(args.test_speakers or ()),
    )
    manifests, summary = build_manifests_from_records(
        records,
        dataset=args.dataset,
        raw_root=raw_dir,
        repo_root=repo_root,
        hours=args.hours,
        val_hours=args.val_hours,
        val_ratio=args.val_ratio,
        overfit_size=args.overfit_size,
        seed=args.seed,
        min_duration_sec=args.min_duration_sec,
        max_duration_sec=args.max_duration_sec,
        filter_clean_transcript=args.filter_clean_transcript,
        preserve_test=bool(args.preserve_test_tsv),
        strict_proper_subsets=args.strict_subsets,
    )

    skip_files: list[str] = []
    if args.preserve_test_tsv and (out_dir / "test.tsv").is_file():
        skip_files.append("test")
        _, raw_test_rows = read_manifest_tsv(out_dir / "test.tsv")
        preserved_test_rows = [
            _dict_to_manifest_row(r, normalize_transcript_field=False) for r in raw_test_rows
        ]
        # Kiểm tra 0% rò rỉ speaker_id/clip_id với test.tsv đang giữ trên đĩa trước khi ghi mọi tệp khác.
        validation_manifests = dict(manifests)
        validation_manifests["test"] = preserved_test_rows
        validate_manifests(
            validation_manifests,
            dataset=args.dataset,
            hour_tiers=sorted({float(h) for h in args.hours}),
            strict_proper_subsets=bool(summary["strict_proper_subsets"]),
        )
        summary["splits"]["test"] = {
            "num_samples": len(preserved_test_rows),
            "num_speakers": len({r.speaker_id for r in preserved_test_rows}),
            "total_frames": sum(r.num_frames for r in preserved_test_rows),
            "duration_sec": round(sum(r.duration_sec for r in preserved_test_rows), 2),
            "duration_hr": round(sum(r.duration_sec for r in preserved_test_rows) / 3600.0, 4),
        }
        summary["cleaned_summary"] = build_cleaned_manifest_summary(summary["splits"])

    written = write_manifests_bundle(out_dir, manifests, summary, skip_files=skip_files)
    validate_manifest_consistency(
        list(written.values()),
        target_fps=args.fps,
        check_summary=True,
        repo_root=repo_root,
    )

    fstats = summary["filter_stats"]
    print("=" * 72)
    print(f"[Manifest:{args.dataset}] Đã xuất {len(written)} tệp TSV tại: {out_dir.as_posix()}")
    print(
        f"  Filter [{args.min_duration_sec:.2f}s, {args.max_duration_sec:.2f}s]: "
        f"duration_too_short={fstats['duration_too_short']}, "
        f"duration_too_long={fstats['duration_too_long']}, "
        f"garbage_transcript={fstats['garbage_transcript']}"
    )
    for name, path in written.items():
        info = summary["splits"][name]
        print(
            f"  - {path.name:16s}: {info['num_samples']:6d} mẫu | "
            f"{info['num_speakers']:4d} speakers | {info['duration_hr']:.3f}h"
        )
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
