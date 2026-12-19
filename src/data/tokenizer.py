"""Tokenizer cho bài toán VSR (T1-4 & P2).

Thiết kế theo lớp cơ sở ``BaseTokenizer`` hỗ trợ cả ``CharTokenizer`` và
``SubwordTokenizer`` (``sentencepiece`` hoặc pure-Python BPE fallback), dùng chung
bộ chuẩn hóa văn bản từ ``src.eval.metrics.normalize_text`` để tránh ``<UNK>``
do chữ hoa/dấu câu và bảo toàn 100% dấu, thanh điệu tiếng Việt (Unicode NFC).
"""

from __future__ import annotations

import argparse
import base64
import csv
import importlib
import json
import tempfile
import unicodedata
import warnings
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from src.eval.metrics import normalize_text

PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"
SPECIAL_TOKENS = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)
WORD_BOUNDARY = "\u2581"


class BaseTokenizer(ABC):
    """Giao diện chung cho các tokenizer dùng trong VSR-VN."""

    @property
    @abstractmethod
    def pad_id(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def bos_id(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def eos_id(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def unk_id(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        raise NotImplementedError

    def __len__(self) -> int:
        return self.vocab_size

    @abstractmethod
    def normalize(self, text: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        raise NotImplementedError

    @abstractmethod
    def decode(
        self,
        token_ids: Iterable[int],
        skip_special_tokens: bool = True,
    ) -> str:
        raise NotImplementedError

    @abstractmethod
    def save(self, path: str | Path) -> None:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> BaseTokenizer:
        raise NotImplementedError


def _resolve_normalization_flags(
    *,
    normalize: bool = True,
    lowercase: bool | None = None,
    strip_punctuation: bool | None = None,
    collapse_whitespace: bool | None = None,
) -> tuple[bool, bool, bool, bool]:
    norm_flag = bool(normalize)
    eff_lowercase = norm_flag if lowercase is None else bool(lowercase)
    eff_strip_punct = norm_flag if strip_punctuation is None else bool(strip_punctuation)
    eff_collapse = norm_flag if collapse_whitespace is None else bool(collapse_whitespace)
    return norm_flag, eff_lowercase, eff_strip_punct, eff_collapse


def _normalize_tokenizer_text(
    text: str,
    *,
    normalize: bool = True,
    lowercase: bool = True,
    strip_punctuation: bool = True,
    collapse_whitespace: bool = True,
) -> str:
    del normalize  # Flag chuẩn hóa tổng được phân giải qua `_resolve_normalization_flags`.
    return normalize_text(
        text,
        lowercase=lowercase,
        strip_punctuation=strip_punctuation,
        collapse_whitespace=collapse_whitespace,
    )


def _read_manifest_transcripts(
    manifest_path: str | Path,
    *,
    split: str | None = "train",
    transcript_col: str = "transcript",
    split_col: str = "split",
) -> list[str]:
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    texts: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        fieldnames = set(reader.fieldnames or ())
        if transcript_col not in fieldnames:
            raise ValueError(f"{path}: missing transcript column {transcript_col!r}")
        if split is not None and split_col not in fieldnames:
            raise ValueError(f"{path}: missing split column {split_col!r}")

        for row in reader:
            if split is not None and (row.get(split_col) or "").strip() != split:
                continue
            raw_transcript = row.get(transcript_col)
            if raw_transcript is None:
                raise ValueError(f"{path}: null transcript encountered")
            texts.append(raw_transcript.strip())

    if not texts:
        raise ValueError(f"{path}: no transcripts found for split={split!r}")
    return texts


def _validate_special_mapping(
    token_to_id: Mapping[str, int],
    specials: tuple[str, str, str, str],
) -> tuple[dict[str, int], dict[int, str]]:
    for special in specials:
        if special not in token_to_id:
            raise ValueError(f"Missing required special token {special!r} in vocabulary")

    parsed_t2i: dict[str, int] = {}
    parsed_i2t: dict[int, str] = {}
    for token, idx in token_to_id.items():
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
            raise ValueError(f"Invalid token ID {idx!r} for token {token!r}")
        if idx in parsed_i2t:
            raise ValueError(f"Duplicate token ID {idx} in vocabulary")
        parsed_t2i[str(token)] = idx
        parsed_i2t[idx] = str(token)

    expected_ids = set(range(len(parsed_t2i)))
    if set(parsed_i2t.keys()) != expected_ids:
        raise ValueError("Token IDs in vocabulary must be contiguous from 0 to V-1")

    return parsed_t2i, {idx: parsed_i2t[idx] for idx in range(len(parsed_i2t))}


class CharTokenizer(BaseTokenizer):
    """Tokenizer cấp ký tự hỗ trợ tiếng Anh và tiếng Việt có dấu chuẩn Unicode NFC."""

    PAD_TOKEN = PAD_TOKEN
    BOS_TOKEN = BOS_TOKEN
    EOS_TOKEN = EOS_TOKEN
    UNK_TOKEN = UNK_TOKEN
    SPECIAL_TOKENS = SPECIAL_TOKENS

    def __init__(
        self,
        tokens: Sequence[str] | None = None,
        *,
        normalize: bool = True,
        lowercase: bool | None = None,
        strip_punctuation: bool | None = None,
        collapse_whitespace: bool | None = None,
        pad_token: str = PAD_TOKEN,
        bos_token: str = BOS_TOKEN,
        eos_token: str = EOS_TOKEN,
        unk_token: str = UNK_TOKEN,
        token_to_id: Mapping[str, int] | None = None,
    ) -> None:
        specials = (pad_token, bos_token, eos_token, unk_token)
        if len(set(specials)) != 4:
            raise ValueError(f"Special tokens must be distinct, got {specials!r}")

        self.pad_token = pad_token
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.unk_token = unk_token
        (
            self.normalize_enabled,
            self.lowercase,
            self.strip_punctuation,
            self.collapse_whitespace,
        ) = _resolve_normalization_flags(
            normalize=normalize,
            lowercase=lowercase,
            strip_punctuation=strip_punctuation,
            collapse_whitespace=collapse_whitespace,
        )

        if token_to_id is not None:
            self.token_to_id, self.id_to_token = _validate_special_mapping(token_to_id, specials)
        else:
            ordered_tokens = list(specials)
            seen = set(ordered_tokens)
            for token in tokens or ():
                tok = unicodedata.normalize("NFC", token) if token not in specials else token
                if tok not in seen:
                    seen.add(tok)
                    ordered_tokens.append(tok)
            self.id_to_token = {idx: tok for idx, tok in enumerate(ordered_tokens)}
            self.token_to_id = {tok: idx for idx, tok in enumerate(ordered_tokens)}

        self._pad_id = self.token_to_id[self.pad_token]
        self._bos_id = self.token_to_id[self.bos_token]
        self._eos_id = self.token_to_id[self.eos_token]
        self._unk_id = self.token_to_id[self.unk_token]

    @property
    def pad_id(self) -> int:
        return self._pad_id

    @property
    def bos_id(self) -> int:
        return self._bos_id

    @property
    def eos_id(self) -> int:
        return self._eos_id

    @property
    def unk_id(self) -> int:
        return self._unk_id

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def normalize(self, text: str) -> str:
        return _normalize_tokenizer_text(
            text,
            normalize=self.normalize_enabled,
            lowercase=self.lowercase,
            strip_punctuation=self.strip_punctuation,
            collapse_whitespace=self.collapse_whitespace,
        )

    @classmethod
    def build_from_texts(
        cls,
        texts: Iterable[str],
        *,
        normalize: bool = True,
        lowercase: bool | None = None,
        strip_punctuation: bool | None = None,
        collapse_whitespace: bool | None = None,
        min_freq: int = 1,
    ) -> CharTokenizer:
        if min_freq < 1:
            raise ValueError(f"min_freq must be >= 1, got {min_freq}")

        norm_flag, eff_low, eff_punct, eff_ws = _resolve_normalization_flags(
            normalize=normalize,
            lowercase=lowercase,
            strip_punctuation=strip_punctuation,
            collapse_whitespace=collapse_whitespace,
        )

        counts: Counter[str] = Counter()
        num_texts = 0
        for text in texts:
            num_texts += 1
            normalized = _normalize_tokenizer_text(
                text,
                normalize=norm_flag,
                lowercase=eff_low,
                strip_punctuation=eff_punct,
                collapse_whitespace=eff_ws,
            )
            counts.update(normalized)

        if num_texts == 0:
            raise ValueError("Cannot build vocabulary from an empty text collection")

        chars = sorted(ch for ch, freq in counts.items() if freq >= min_freq)
        return cls(
            tokens=chars,
            normalize=norm_flag,
            lowercase=eff_low,
            strip_punctuation=eff_punct,
            collapse_whitespace=eff_ws,
        )

    @classmethod
    def build_from_manifest(
        cls,
        manifest_path: str | Path,
        *,
        split: str | None = "train",
        transcript_col: str = "transcript",
        split_col: str = "split",
        normalize: bool = True,
        lowercase: bool | None = None,
        strip_punctuation: bool | None = None,
        collapse_whitespace: bool | None = None,
        min_freq: int = 1,
    ) -> CharTokenizer:
        texts = _read_manifest_transcripts(
            manifest_path,
            split=split,
            transcript_col=transcript_col,
            split_col=split_col,
        )
        return cls.build_from_texts(
            texts,
            normalize=normalize,
            lowercase=lowercase,
            strip_punctuation=strip_punctuation,
            collapse_whitespace=collapse_whitespace,
            min_freq=min_freq,
        )

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        normalized = self.normalize(text)
        ids = [self.token_to_id.get(ch, self._unk_id) for ch in normalized]
        if add_bos:
            ids.insert(0, self._bos_id)
        if add_eos:
            ids.append(self._eos_id)
        return ids

    def decode(
        self,
        token_ids: Iterable[int],
        skip_special_tokens: bool = True,
    ) -> str:
        if isinstance(token_ids, (str, bytes)):
            raise TypeError("token_ids must be an iterable of integer IDs, not str/bytes")

        pieces: list[str] = []
        for raw_id in token_ids:
            idx = int(raw_id)
            if skip_special_tokens:
                if idx == self._eos_id:
                    break
                if idx in (self._pad_id, self._bos_id):
                    continue
            pieces.append(self.id_to_token.get(idx, self.unk_token))
        return "".join(pieces)

    def decode_batch(
        self,
        batch_ids: Iterable[Iterable[int]],
        skip_special_tokens: bool = True,
    ) -> list[str]:
        return [
            self.decode(seq, skip_special_tokens=skip_special_tokens)
            for seq in batch_ids
        ]

    def to_dict(self) -> dict[str, Any]:
        tokens = [self.id_to_token[idx] for idx in range(self.vocab_size)]
        return {
            "tokenizer_type": "char",
            "version": 2,
            "vocab_size": self.vocab_size,
            "normalize": self.normalize_enabled,
            "lowercase": self.lowercase,
            "strip_punctuation": self.strip_punctuation,
            "collapse_whitespace": self.collapse_whitespace,
            "special_tokens": {
                "pad_token": self.pad_token,
                "bos_token": self.bos_token,
                "eos_token": self.eos_token,
                "unk_token": self.unk_token,
            },
            "tokens": tokens,
            "token_to_id": dict(self.token_to_id),
        }

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="\n") as file:
            json.dump(self.to_dict(), file, ensure_ascii=False, indent=2)
            file.write("\n")

    @classmethod
    def load(cls, path: str | Path) -> CharTokenizer:
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"Vocabulary file not found: {source}")

        with source.open("r", encoding="utf-8-sig") as file:
            payload = json.load(file)

        if not isinstance(payload, dict):
            raise TypeError(f"{source}: expected JSON object for vocabulary")

        if "token_to_id" in payload or "tokens" in payload:
            tok_type = payload.get("tokenizer_type", "char")
            if tok_type != "char":
                raise ValueError(f"{source}: unsupported tokenizer_type {tok_type!r} for CharTokenizer")
            specials = payload.get("special_tokens", {})
            pad_token = specials.get("pad_token", cls.PAD_TOKEN)
            bos_token = specials.get("bos_token", cls.BOS_TOKEN)
            eos_token = specials.get("eos_token", cls.EOS_TOKEN)
            unk_token = specials.get("unk_token", cls.UNK_TOKEN)

            token_to_id = payload.get("token_to_id")
            if token_to_id is None:
                tokens = payload["tokens"]
                token_to_id = {tok: idx for idx, tok in enumerate(tokens)}

            if "normalize" in payload:
                norm_flag = bool(payload["normalize"])
                lowercase = payload.get("lowercase")
                strip_punctuation = payload.get("strip_punctuation")
                collapse_whitespace = payload.get("collapse_whitespace")
            elif "lowercase" in payload and not bool(payload["lowercase"]):
                # Tương thích ngược cho tệp v1 được lưu rõ ràng với lowercase=false.
                norm_flag = False
                lowercase = False
                strip_punctuation = False
                collapse_whitespace = bool(payload.get("collapse_whitespace", False))
            else:
                norm_flag = True
                lowercase = payload.get("lowercase", True)
                strip_punctuation = payload.get("strip_punctuation", True)
                collapse_whitespace = payload.get("collapse_whitespace", True)

            return cls(
                normalize=norm_flag,
                lowercase=lowercase,
                strip_punctuation=strip_punctuation,
                collapse_whitespace=collapse_whitespace,
                pad_token=pad_token,
                bos_token=bos_token,
                eos_token=eos_token,
                unk_token=unk_token,
                token_to_id=token_to_id,
            )

        # Hỗ trợ thêm trường hợp file JSON chỉ là mapping {token: id}.
        return cls(token_to_id=payload)

    def __repr__(self) -> str:
        return (
            f"CharTokenizer(vocab_size={self.vocab_size}, "
            f"normalize={self.normalize_enabled}, "
            f"lowercase={self.lowercase}, "
            f"collapse_whitespace={self.collapse_whitespace})"
        )


def _import_sentencepiece() -> Any | None:
    try:
        return importlib.import_module("sentencepiece")
    except ImportError:
        return None


def _resolve_subword_backend(backend: str) -> str:
    if backend not in ("auto", "sentencepiece", "bpe"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'sentencepiece', or 'bpe'")
    spm = _import_sentencepiece()
    if backend == "sentencepiece":
        if spm is None:
            raise RuntimeError(
                "Requested backend='sentencepiece', but sentencepiece is not installed."
            )
        return "sentencepiece"
    if backend == "auto" and spm is not None:
        return "sentencepiece"
    return "bpe"


def _merge_pair_in_symbols(symbols: Sequence[str], pair: tuple[str, str]) -> list[str]:
    a, b = pair
    merged_tok = a + b
    out: list[str] = []
    i = 0
    n = len(symbols)
    while i < n:
        if i + 1 < n and symbols[i] == a and symbols[i + 1] == b:
            out.append(merged_tok)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


def _train_pure_python_bpe(
    normalized_texts: Sequence[str],
    *,
    vocab_size: int,
    min_pair_freq: int,
    specials: tuple[str, str, str, str],
) -> tuple[list[str], list[tuple[str, str]]]:
    word_freqs: Counter[str] = Counter()
    base_chars: set[str] = set()
    for text in normalized_texts:
        words = text.split()
        if words:
            base_chars.add(WORD_BOUNDARY)
        for word in words:
            word_freqs[word] += 1
            base_chars.update(word)

    ordered_tokens = list(specials)
    seen_tokens = set(ordered_tokens)
    for ch in sorted(base_chars):
        if ch not in seen_tokens:
            seen_tokens.add(ch)
            ordered_tokens.append(ch)

    max_merges = max(0, vocab_size - len(ordered_tokens))
    if max_merges == 0 or not word_freqs:
        return ordered_tokens, []

    word_splits: dict[str, list[str]] = {
        word: [WORD_BOUNDARY, *word] for word in word_freqs
    }

    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_to_words: dict[tuple[str, str], set[str]] = defaultdict(set)
    for word, symbols in word_splits.items():
        freq = word_freqs[word]
        for idx in range(len(symbols) - 1):
            pair = (symbols[idx], symbols[idx + 1])
            pair_counts[pair] += freq
            pair_to_words[pair].add(word)

    merges: list[tuple[str, str]] = []
    for _ in range(max_merges):
        candidates = [
            (freq, pair)
            for pair, freq in pair_counts.items()
            if freq >= min_pair_freq
        ]
        if not candidates:
            break
        # Chọn cặp tần suất cao nhất; hòa tần suất ưu tiên thứ tự từ điển xác định.
        _, best_pair = min(candidates, key=lambda item: (-item[0], item[1]))
        merged_tok = best_pair[0] + best_pair[1]
        merges.append(best_pair)
        if merged_tok not in seen_tokens:
            seen_tokens.add(merged_tok)
            ordered_tokens.append(merged_tok)

        affected_words = list(pair_to_words.get(best_pair, ()))
        for word in affected_words:
            old_symbols = word_splits[word]
            freq = word_freqs[word]
            for idx in range(len(old_symbols) - 1):
                old_pair = (old_symbols[idx], old_symbols[idx + 1])
                pair_counts[old_pair] -= freq
                if pair_counts[old_pair] <= 0:
                    pair_counts.pop(old_pair, None)
                pair_to_words[old_pair].discard(word)

            new_symbols = _merge_pair_in_symbols(old_symbols, best_pair)
            word_splits[word] = new_symbols
            for idx in range(len(new_symbols) - 1):
                new_pair = (new_symbols[idx], new_symbols[idx + 1])
                pair_counts[new_pair] += freq
                pair_to_words[new_pair].add(word)

    return ordered_tokens, merges


class SubwordTokenizer(BaseTokenizer):
    """Subword tokenizer cho VSR-VN hỗ trợ SentencePiece hoặc pure-Python BPE fallback."""

    PAD_TOKEN = PAD_TOKEN
    BOS_TOKEN = BOS_TOKEN
    EOS_TOKEN = EOS_TOKEN
    UNK_TOKEN = UNK_TOKEN
    SPECIAL_TOKENS = SPECIAL_TOKENS

    def __init__(
        self,
        *,
        backend: str = "bpe",
        tokens: Sequence[str] | None = None,
        merges: Sequence[tuple[str, str] | Sequence[str]] | None = None,
        token_to_id: Mapping[str, int] | None = None,
        sp_model_bytes: bytes | None = None,
        model_type: str = "unigram",
        normalize: bool = True,
        lowercase: bool | None = None,
        strip_punctuation: bool | None = None,
        collapse_whitespace: bool | None = None,
        pad_token: str = PAD_TOKEN,
        bos_token: str = BOS_TOKEN,
        eos_token: str = EOS_TOKEN,
        unk_token: str = UNK_TOKEN,
    ) -> None:
        resolved_backend = _resolve_subword_backend(backend)
        specials = (pad_token, bos_token, eos_token, unk_token)
        if len(set(specials)) != 4:
            raise ValueError(f"Special tokens must be distinct, got {specials!r}")

        self.backend = resolved_backend
        self.model_type = str(model_type)
        self.pad_token = pad_token
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.unk_token = unk_token
        (
            self.normalize_enabled,
            self.lowercase,
            self.strip_punctuation,
            self.collapse_whitespace,
        ) = _resolve_normalization_flags(
            normalize=normalize,
            lowercase=lowercase,
            strip_punctuation=strip_punctuation,
            collapse_whitespace=collapse_whitespace,
        )

        self._sp_processor: Any | None = None
        self._sp_model_bytes: bytes | None = sp_model_bytes
        self.merges: list[tuple[str, str]] = []
        self._merge_ranks: dict[tuple[str, str], int] = {}
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

        if self.backend == "sentencepiece":
            spm = _import_sentencepiece()
            if spm is None:
                raise RuntimeError("sentencepiece is required for backend='sentencepiece'")
            if sp_model_bytes is None:
                raise ValueError("sp_model_bytes must be provided for backend='sentencepiece'")
            proc = spm.SentencePieceProcessor()
            proc.LoadFromSerializedProto(sp_model_bytes)
            self._sp_processor = proc
            self.id_to_token = {idx: proc.IdToPiece(idx) for idx in range(proc.GetPieceSize())}
            self.token_to_id = {tok: idx for idx, tok in self.id_to_token.items()}
            self._pad_id = int(proc.pad_id())
            self._bos_id = int(proc.bos_id())
            self._eos_id = int(proc.eos_id())
            self._unk_id = int(proc.unk_id())
            invalid_specials = [
                (name, val)
                for name, val in (
                    ("pad_id", self._pad_id),
                    ("bos_id", self._bos_id),
                    ("eos_id", self._eos_id),
                    ("unk_id", self._unk_id),
                )
                if val < 0
            ]
            if invalid_specials:
                details = ", ".join(f"{name}={val}" for name, val in invalid_specials)
                raise ValueError(
                    f"SentencePiece model must define non-negative special token IDs "
                    f"(pad_id >= 0, bos_id >= 0, eos_id >= 0, unk_id >= 0), got {details}. "
                    "Hãy train SentencePiece có `--pad_id=0 --bos_id=1 --eos_id=2 --unk_id=3` "
                    "hoặc tải qua tệp `.json` do `SubwordTokenizer.save()` tạo."
                )
        else:
            if token_to_id is not None:
                self.token_to_id, self.id_to_token = _validate_special_mapping(
                    token_to_id, specials
                )
            else:
                ordered_tokens = list(specials)
                seen = set(ordered_tokens)
                for tok in tokens or ():
                    if tok not in seen:
                        seen.add(tok)
                        ordered_tokens.append(tok)
                self.id_to_token = {idx: tok for idx, tok in enumerate(ordered_tokens)}
                self.token_to_id = {tok: idx for idx, tok in enumerate(ordered_tokens)}

            for pair in merges or ():
                if len(pair) != 2:
                    raise ValueError(f"Invalid BPE merge pair: {pair!r}")
                a, b = str(pair[0]), str(pair[1])
                self._merge_ranks[(a, b)] = len(self.merges)
                self.merges.append((a, b))

            self._pad_id = self.token_to_id[self.pad_token]
            self._bos_id = self.token_to_id[self.bos_token]
            self._eos_id = self.token_to_id[self.eos_token]
            self._unk_id = self.token_to_id[self.unk_token]

    @property
    def pad_id(self) -> int:
        return self._pad_id

    @property
    def bos_id(self) -> int:
        return self._bos_id

    @property
    def eos_id(self) -> int:
        return self._eos_id

    @property
    def unk_id(self) -> int:
        return self._unk_id

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def normalize(self, text: str) -> str:
        return _normalize_tokenizer_text(
            text,
            normalize=self.normalize_enabled,
            lowercase=self.lowercase,
            strip_punctuation=self.strip_punctuation,
            collapse_whitespace=self.collapse_whitespace,
        )

    @classmethod
    def build_from_texts(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 400,
        backend: str = "auto",
        model_type: str = "unigram",
        normalize: bool = True,
        lowercase: bool | None = None,
        strip_punctuation: bool | None = None,
        collapse_whitespace: bool | None = None,
        min_pair_freq: int = 2,
    ) -> SubwordTokenizer:
        if vocab_size <= len(SPECIAL_TOKENS):
            raise ValueError(
                f"vocab_size must be > {len(SPECIAL_TOKENS)}, got {vocab_size}"
            )
        if min_pair_freq < 1:
            raise ValueError(f"min_pair_freq must be >= 1, got {min_pair_freq}")

        resolved_backend = _resolve_subword_backend(backend)
        norm_flag, eff_low, eff_punct, eff_ws = _resolve_normalization_flags(
            normalize=normalize,
            lowercase=lowercase,
            strip_punctuation=strip_punctuation,
            collapse_whitespace=collapse_whitespace,
        )
        normalized_texts = [
            _normalize_tokenizer_text(
                text,
                normalize=norm_flag,
                lowercase=eff_low,
                strip_punctuation=eff_punct,
                collapse_whitespace=eff_ws,
            )
            for text in texts
        ]
        if not normalized_texts:
            raise ValueError("Cannot build subword vocabulary from an empty text collection")

        non_empty = [line for line in normalized_texts if line.strip()]
        if not non_empty:
            raise ValueError(
                f"Cannot build {resolved_backend} subword vocabulary from empty normalized texts"
            )

        if resolved_backend == "sentencepiece":
            spm = _import_sentencepiece()
            assert spm is not None
            with tempfile.TemporaryDirectory() as tmpdir:
                prefix = Path(tmpdir) / "spm_tokenizer"
                spm.SentencePieceTrainer.Train(
                    sentence_iterator=iter(non_empty),
                    model_prefix=str(prefix),
                    model_type=model_type,
                    vocab_size=int(vocab_size),
                    character_coverage=1.0,
                    hard_vocab_limit=False,
                    shuffle_input_sentence=False,
                    num_threads=1,
                    pad_id=0,
                    bos_id=1,
                    eos_id=2,
                    unk_id=3,
                    pad_piece=PAD_TOKEN,
                    bos_piece=BOS_TOKEN,
                    eos_piece=EOS_TOKEN,
                    unk_piece=UNK_TOKEN,
                )
                model_bytes = prefix.with_suffix(".model").read_bytes()
            return cls(
                backend="sentencepiece",
                sp_model_bytes=model_bytes,
                model_type=model_type,
                normalize=norm_flag,
                lowercase=eff_low,
                strip_punctuation=eff_punct,
                collapse_whitespace=eff_ws,
            )

        ordered_tokens, merges = _train_pure_python_bpe(
            non_empty,
            vocab_size=int(vocab_size),
            min_pair_freq=int(min_pair_freq),
            specials=SPECIAL_TOKENS,
        )
        return cls(
            backend="bpe",
            tokens=ordered_tokens,
            merges=merges,
            model_type="bpe",
            normalize=norm_flag,
            lowercase=eff_low,
            strip_punctuation=eff_punct,
            collapse_whitespace=eff_ws,
        )

    @classmethod
    def build_from_manifest(
        cls,
        manifest_path: str | Path,
        *,
        split: str | None = "train",
        transcript_col: str = "transcript",
        split_col: str = "split",
        vocab_size: int = 400,
        backend: str = "auto",
        model_type: str = "unigram",
        normalize: bool = True,
        lowercase: bool | None = None,
        strip_punctuation: bool | None = None,
        collapse_whitespace: bool | None = None,
        min_pair_freq: int = 2,
    ) -> SubwordTokenizer:
        texts = _read_manifest_transcripts(
            manifest_path,
            split=split,
            transcript_col=transcript_col,
            split_col=split_col,
        )
        return cls.build_from_texts(
            texts,
            vocab_size=vocab_size,
            backend=backend,
            model_type=model_type,
            normalize=normalize,
            lowercase=lowercase,
            strip_punctuation=strip_punctuation,
            collapse_whitespace=collapse_whitespace,
            min_pair_freq=min_pair_freq,
        )

    def _encode_word_bpe(self, word: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(word)
        if cached is not None:
            return cached

        symbols = [WORD_BOUNDARY, *word]
        if self._merge_ranks:
            while len(symbols) >= 2:
                best_pair: tuple[str, str] | None = None
                best_rank = len(self.merges) + 1
                for idx in range(len(symbols) - 1):
                    pair = (symbols[idx], symbols[idx + 1])
                    rank = self._merge_ranks.get(pair)
                    if rank is not None and rank < best_rank:
                        best_rank = rank
                        best_pair = pair
                if best_pair is None:
                    break
                symbols = _merge_pair_in_symbols(symbols, best_pair)

        result = tuple(symbols)
        if len(self._bpe_cache) < 50_000:
            self._bpe_cache[word] = result
        return result

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        normalized = self.normalize(text)
        if not normalized:
            ids: list[int] = []
        elif self.backend == "sentencepiece":
            assert self._sp_processor is not None
            ids = [int(i) for i in self._sp_processor.EncodeAsIds(normalized)]
        else:
            ids = []
            for word in normalized.split():
                for piece in self._encode_word_bpe(word):
                    ids.append(self.token_to_id.get(piece, self._unk_id))

        if add_bos:
            ids.insert(0, self._bos_id)
        if add_eos:
            ids.append(self._eos_id)
        return ids

    def decode(
        self,
        token_ids: Iterable[int],
        skip_special_tokens: bool = True,
    ) -> str:
        if isinstance(token_ids, (str, bytes)):
            raise TypeError("token_ids must be an iterable of integer IDs, not str/bytes")

        pieces: list[str] = []
        for raw_id in token_ids:
            idx = int(raw_id)
            if skip_special_tokens:
                if idx == self._eos_id:
                    break
                if idx in (self._pad_id, self._bos_id):
                    continue
            if idx == self._unk_id:
                pieces.append(self.unk_token)
            else:
                pieces.append(self.id_to_token.get(idx, self.unk_token))

        joined = "".join(pieces).replace(WORD_BOUNDARY, " ")
        if skip_special_tokens:
            return joined.lstrip(" ")
        return joined.strip()

    def decode_batch(
        self,
        batch_ids: Iterable[Iterable[int]],
        skip_special_tokens: bool = True,
    ) -> list[str]:
        return [
            self.decode(seq, skip_special_tokens=skip_special_tokens)
            for seq in batch_ids
        ]

    def to_dict(self) -> dict[str, Any]:
        tokens = [self.id_to_token[idx] for idx in range(self.vocab_size)]
        payload: dict[str, Any] = {
            "tokenizer_type": "subword",
            "version": 1,
            "backend": self.backend,
            "model_type": self.model_type,
            "vocab_size": self.vocab_size,
            "normalize": self.normalize_enabled,
            "lowercase": self.lowercase,
            "strip_punctuation": self.strip_punctuation,
            "collapse_whitespace": self.collapse_whitespace,
            "special_tokens": {
                "pad_token": self.pad_token,
                "bos_token": self.bos_token,
                "eos_token": self.eos_token,
                "unk_token": self.unk_token,
            },
            "tokens": tokens,
            "token_to_id": dict(self.token_to_id),
        }
        if self.backend == "sentencepiece" and self._sp_model_bytes is not None:
            payload["sp_model_b64"] = base64.b64encode(self._sp_model_bytes).decode("ascii")
        else:
            payload["merges"] = [[a, b] for a, b in self.merges]
        return payload

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() == ".model" and self.backend == "sentencepiece":
            assert self._sp_model_bytes is not None
            target.write_bytes(self._sp_model_bytes)
            return
        with target.open("w", encoding="utf-8", newline="\n") as file:
            json.dump(self.to_dict(), file, ensure_ascii=False, indent=2)
            file.write("\n")

    @classmethod
    def load(cls, path: str | Path) -> SubwordTokenizer:
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {source}")

        if source.suffix.lower() == ".model":
            tokenizer = cls(
                backend="sentencepiece",
                sp_model_bytes=source.read_bytes(),
            )
            warnings.warn(
                f"Loading raw SentencePiece model {source.name!r} does not store "
                "`normalize`/`lowercase`/`strip_punctuation`/`collapse_whitespace` flags "
                "(defaulting all to True). Khuyến nghị lưu và nạp qua tệp `.json` của "
                "`SubwordTokenizer.save()` để bảo toàn cấu hình chuẩn hóa.",
                UserWarning,
                stacklevel=2,
            )
            return tokenizer

        with source.open("r", encoding="utf-8-sig") as file:
            payload = json.load(file)
        if not isinstance(payload, dict):
            raise TypeError(f"{source}: expected JSON object for SubwordTokenizer")

        tok_type = payload.get("tokenizer_type")
        if tok_type != "subword":
            raise ValueError(f"{source}: unsupported tokenizer_type {tok_type!r} for SubwordTokenizer")

        backend = str(payload.get("backend", "bpe"))
        specials = payload.get("special_tokens", {})
        pad_token = specials.get("pad_token", cls.PAD_TOKEN)
        bos_token = specials.get("bos_token", cls.BOS_TOKEN)
        eos_token = specials.get("eos_token", cls.EOS_TOKEN)
        unk_token = specials.get("unk_token", cls.UNK_TOKEN)

        common_kwargs: dict[str, Any] = {
            "model_type": str(payload.get("model_type", "unigram")),
            "normalize": bool(payload.get("normalize", True)),
            "lowercase": payload.get("lowercase"),
            "strip_punctuation": payload.get("strip_punctuation"),
            "collapse_whitespace": payload.get("collapse_whitespace"),
            "pad_token": pad_token,
            "bos_token": bos_token,
            "eos_token": eos_token,
            "unk_token": unk_token,
        }
        if backend == "sentencepiece":
            b64 = payload.get("sp_model_b64")
            if not b64:
                raise ValueError(f"{source}: missing sp_model_b64 for sentencepiece backend")
            return cls(
                backend="sentencepiece",
                sp_model_bytes=base64.b64decode(b64),
                **common_kwargs,
            )

        token_to_id = payload.get("token_to_id")
        if token_to_id is None and "tokens" in payload:
            token_to_id = {tok: idx for idx, tok in enumerate(payload["tokens"])}
        return cls(
            backend="bpe",
            token_to_id=token_to_id,
            merges=payload.get("merges", ()),
            **common_kwargs,
        )

    def __repr__(self) -> str:
        return (
            f"SubwordTokenizer(backend={self.backend!r}, vocab_size={self.vocab_size}, "
            f"normalize={self.normalize_enabled})"
        )


def load_tokenizer(path: str | Path) -> BaseTokenizer:
    """Tự động nạp ``CharTokenizer`` hoặc ``SubwordTokenizer`` theo metadata tệp lưu."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {source}")

    if source.suffix.lower() == ".model":
        return SubwordTokenizer.load(source)

    with source.open("r", encoding="utf-8-sig") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise TypeError(f"{source}: expected JSON object for tokenizer")

    tok_type = payload.get("tokenizer_type", "char")
    if tok_type == "char":
        return CharTokenizer.load(source)
    if tok_type == "subword":
        return SubwordTokenizer.load(source)
    raise ValueError(f"{source}: unsupported tokenizer_type {tok_type!r}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and save a CharTokenizer or SubwordTokenizer vocab from a manifest TSV."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to train manifest TSV.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output path for vocab.json.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Split to extract vocabulary from (use 'all' to disable filtering).",
    )
    parser.add_argument(
        "--tokenizer-type",
        choices=("char", "subword"),
        default="char",
        help="Tokenizer family to build.",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=400,
        help="Target vocabulary size for SubwordTokenizer.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "sentencepiece", "bpe"),
        default="auto",
        help="Backend for SubwordTokenizer.",
    )
    parser.add_argument(
        "--model-type",
        choices=("unigram", "bpe"),
        default="unigram",
        help="SentencePiece model_type when sentencepiece backend is active.",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable unified lowercase + punctuation-stripping normalization.",
    )
    parser.add_argument(
        "--lowercase",
        action="store_true",
        default=None,
        help="Force lowercase transcripts (enabled by default when normalize is active).",
    )
    parser.add_argument(
        "--preserve-case",
        dest="lowercase",
        action="store_false",
        help="Preserve uppercase/lowercase distinctions.",
    )
    parser.add_argument(
        "--keep-punctuation",
        action="store_true",
        help="Keep punctuation characters instead of stripping them.",
    )
    parser.add_argument(
        "--collapse-whitespace",
        action="store_true",
        default=None,
        help="Collapse consecutive whitespace into single spaces.",
    )
    parser.add_argument(
        "--min-freq",
        type=int,
        default=None,
        help="Minimum character/pair frequency to include in vocabulary (default: 1 for char, 2 for subword).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> BaseTokenizer:
    args = parse_args(argv)
    split_filter = None if args.split.lower() in ("all", "") else args.split
    norm_flag = not args.no_normalize
    strip_punct = False if args.keep_punctuation else None

    if args.tokenizer_type == "subword":
        min_pair_freq = 2 if args.min_freq is None else max(1, args.min_freq)
        tokenizer: BaseTokenizer = SubwordTokenizer.build_from_manifest(
            args.manifest,
            split=split_filter,
            vocab_size=args.vocab_size,
            backend=args.backend,
            model_type=args.model_type,
            normalize=norm_flag,
            lowercase=args.lowercase,
            strip_punctuation=strip_punct,
            collapse_whitespace=args.collapse_whitespace,
            min_pair_freq=min_pair_freq,
        )
    else:
        min_freq = 1 if args.min_freq is None else max(1, args.min_freq)
        tokenizer = CharTokenizer.build_from_manifest(
            args.manifest,
            split=split_filter,
            normalize=norm_flag,
            lowercase=args.lowercase,
            strip_punctuation=strip_punct,
            collapse_whitespace=args.collapse_whitespace,
            min_freq=min_freq,
        )
    tokenizer.save(args.out)
    print(f"Saved {tokenizer} to {args.out}")
    return tokenizer


if __name__ == "__main__":
    main()
