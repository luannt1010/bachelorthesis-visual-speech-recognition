"""Tokenizer cho bài toán VSR (T1-4).

Thiết kế theo lớp cơ sở ``BaseTokenizer`` để thuận tiện mở rộng sang các loại
tokenizer khác (subword / syllable / BPE) khi benchmark và chuyển giao sang tiếng Việt.
Mặc định triển khai ``CharTokenizer`` bảo toàn 100% dấu và thanh điệu tiếng Việt
theo chuẩn Unicode NFC.
"""

from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"
SPECIAL_TOKENS = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)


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


def _normalize_unicode_text(
    text: str,
    *,
    lowercase: bool = False,
    collapse_whitespace: bool = False,
) -> str:
    if not isinstance(text, str):
        raise TypeError(f"Expected str text, got {type(text).__name__}")
    # Luôn đưa về Unicode NFC để gộp ký tự dựng sẵn và giữ nguyên toàn bộ dấu/thanh điệu.
    normalized = unicodedata.normalize("NFC", text)
    if collapse_whitespace:
        normalized = " ".join(normalized.split())
    if lowercase:
        normalized = normalized.lower()
    return normalized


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
        lowercase: bool = False,
        collapse_whitespace: bool = False,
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
        self.lowercase = bool(lowercase)
        self.collapse_whitespace = bool(collapse_whitespace)

        if token_to_id is not None:
            self._init_from_mapping(token_to_id, specials)
        else:
            ordered_tokens = list(specials)
            seen = set(ordered_tokens)
            for token in tokens or ():
                tok = _normalize_unicode_text(token) if token not in specials else token
                if tok not in seen:
                    seen.add(tok)
                    ordered_tokens.append(tok)
            self.id_to_token: dict[int, str] = {
                idx: tok for idx, tok in enumerate(ordered_tokens)
            }
            self.token_to_id: dict[str, int] = {
                tok: idx for idx, tok in enumerate(ordered_tokens)
            }

        self._pad_id = self.token_to_id[self.pad_token]
        self._bos_id = self.token_to_id[self.bos_token]
        self._eos_id = self.token_to_id[self.eos_token]
        self._unk_id = self.token_to_id[self.unk_token]

    def _init_from_mapping(
        self,
        token_to_id: Mapping[str, int],
        specials: tuple[str, str, str, str],
    ) -> None:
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

        self.token_to_id = parsed_t2i
        self.id_to_token = {idx: parsed_i2t[idx] for idx in range(len(parsed_i2t))}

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
        return _normalize_unicode_text(
            text,
            lowercase=self.lowercase,
            collapse_whitespace=self.collapse_whitespace,
        )

    @classmethod
    def build_from_texts(
        cls,
        texts: Iterable[str],
        *,
        lowercase: bool = False,
        collapse_whitespace: bool = False,
        min_freq: int = 1,
    ) -> CharTokenizer:
        if min_freq < 1:
            raise ValueError(f"min_freq must be >= 1, got {min_freq}")

        counts: Counter[str] = Counter()
        num_texts = 0
        for text in texts:
            num_texts += 1
            normalized = _normalize_unicode_text(
                text,
                lowercase=lowercase,
                collapse_whitespace=collapse_whitespace,
            )
            counts.update(normalized)

        if num_texts == 0:
            raise ValueError("Cannot build vocabulary from an empty text collection")

        chars = sorted(ch for ch, freq in counts.items() if freq >= min_freq)
        return cls(
            tokens=chars,
            lowercase=lowercase,
            collapse_whitespace=collapse_whitespace,
        )

    @classmethod
    def build_from_manifest(
        cls,
        manifest_path: str | Path,
        *,
        split: str | None = "train",
        transcript_col: str = "transcript",
        split_col: str = "split",
        lowercase: bool = False,
        collapse_whitespace: bool = False,
        min_freq: int = 1,
    ) -> CharTokenizer:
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

        return cls.build_from_texts(
            texts,
            lowercase=lowercase,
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
            "version": 1,
            "vocab_size": self.vocab_size,
            "lowercase": self.lowercase,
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
                raise ValueError(f"{source}: unsupported tokenizer_type {tok_type!r}")
            specials = payload.get("special_tokens", {})
            pad_token = specials.get("pad_token", cls.PAD_TOKEN)
            bos_token = specials.get("bos_token", cls.BOS_TOKEN)
            eos_token = specials.get("eos_token", cls.EOS_TOKEN)
            unk_token = specials.get("unk_token", cls.UNK_TOKEN)

            token_to_id = payload.get("token_to_id")
            if token_to_id is None:
                tokens = payload["tokens"]
                token_to_id = {tok: idx for idx, tok in enumerate(tokens)}

            return cls(
                lowercase=bool(payload.get("lowercase", False)),
                collapse_whitespace=bool(payload.get("collapse_whitespace", False)),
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
            f"lowercase={self.lowercase}, "
            f"collapse_whitespace={self.collapse_whitespace})"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and save a CharTokenizer vocab.json from a manifest TSV."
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
        help="Split to extract characters from (use 'all' to disable filtering).",
    )
    parser.add_argument(
        "--lowercase",
        action="store_true",
        help="Lowercase transcripts before extracting character vocabulary.",
    )
    parser.add_argument(
        "--collapse-whitespace",
        action="store_true",
        help="Collapse consecutive whitespace into single spaces.",
    )
    parser.add_argument(
        "--min-freq",
        type=int,
        default=1,
        help="Minimum character frequency to include in vocabulary.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> CharTokenizer:
    args = parse_args(argv)
    split_filter = None if args.split.lower() in ("all", "") else args.split
    tokenizer = CharTokenizer.build_from_manifest(
        args.manifest,
        split=split_filter,
        lowercase=args.lowercase,
        collapse_whitespace=args.collapse_whitespace,
        min_freq=args.min_freq,
    )
    tokenizer.save(args.out)
    print(f"Saved {tokenizer} to {args.out}")
    return tokenizer


if __name__ == "__main__":
    main()
