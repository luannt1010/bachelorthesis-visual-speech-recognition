import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.data.tokenizer import (
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
    CharTokenizer,
    SubwordTokenizer,
    load_tokenizer,
)
from src.data.tokenizer import main as tokenizer_cli_main
from src.eval.metrics import normalize_text

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestCharTokenizer(unittest.TestCase):
    def test_special_tokens_and_english_vietnamese_nfc_roundtrip(self):
        texts = [
            "Hello world",
            "Xin chào Việt Nam",
            "Ăn quả nhớ kẻ trồng cây, đồng thanh tương ứng",
        ]
        tok = CharTokenizer.build_from_texts(texts)

        self.assertEqual(tok.pad_id, 0)
        self.assertEqual(tok.bos_id, 1)
        self.assertEqual(tok.eos_id, 2)
        self.assertEqual(tok.unk_id, 3)
        self.assertEqual(tok.token_to_id[PAD_TOKEN], 0)
        self.assertEqual(tok.token_to_id[BOS_TOKEN], 1)
        self.assertEqual(tok.token_to_id[EOS_TOKEN], 2)
        self.assertEqual(tok.token_to_id[UNK_TOKEN], 3)
        self.assertEqual(len(tok), tok.vocab_size)

        for sentence in texts:
            encoded = tok.encode(sentence)
            self.assertNotIn(tok.unk_id, encoded)
            self.assertEqual(tok.decode(encoded), normalize_text(sentence))

        # Unified normalization prevents <UNK> from uppercase and punctuation (",", ".", '"').
        noisy = '  "Xin   CHA\u0300O, Vie\u0323\u0302t   Nam!"  '
        expected_norm = "xin chào việt nam"
        self.assertEqual(tok.normalize(noisy), expected_norm)
        self.assertEqual(normalize_text(noisy), expected_norm)
        self.assertNotIn(tok.unk_id, tok.encode(noisy))
        self.assertEqual(tok.decode(tok.encode(noisy)), expected_norm)
        self.assertNotEqual(tok.encode("chào"), tok.encode("cháo"))
        self.assertNotEqual(tok.encode("đồng"), tok.encode("dong"))

        # Legacy normalize=False preserves case and punctuation when explicitly requested.
        raw_tok = CharTokenizer.build_from_texts(texts, normalize=False)
        self.assertEqual(raw_tok.decode(raw_tok.encode("Xin chào")), "Xin chào")
        self.assertEqual(
            raw_tok.normalize("Xin cha\u0300o Vie\u0323\u0302t Nam"),
            "Xin chào Việt Nam",
        )

    def test_special_framing_and_unknown_tokens(self):
        tok = CharTokenizer.build_from_texts(["abc"])
        ids = tok.encode("ab", add_bos=True, add_eos=True)
        self.assertEqual(ids[0], tok.bos_id)
        self.assertEqual(ids[-1], tok.eos_id)

        # Decoding stops at EOS and strips PAD/BOS.
        padded = ids + [tok.pad_id, tok.pad_id, tok.token_to_id["c"]]
        self.assertEqual(tok.decode(padded), "ab")
        self.assertEqual(
            tok.decode(ids, skip_special_tokens=False),
            f"{BOS_TOKEN}ab{EOS_TOKEN}",
        )

        # Unknown char maps to UNK.
        oov_ids = tok.encode("az")
        self.assertEqual(oov_ids[1], tok.unk_id)
        self.assertEqual(tok.decode(oov_ids), f"a{UNK_TOKEN}")

    def test_save_and_load_vocab_json_utf8_roundtrip(self):
        tok = CharTokenizer.build_from_texts(
            ["Tiếng Việt có dấu", "English text"],
            lowercase=True,
            collapse_whitespace=True,
        )
        with TemporaryDirectory() as tmpdir:
            vocab_path = Path(tmpdir) / "vocab.json"
            tok.save(vocab_path)

            raw = json.loads(vocab_path.read_text(encoding="utf-8"))
            self.assertEqual(raw["tokenizer_type"], "char")
            self.assertIn("ệ", raw["token_to_id"])

            loaded = CharTokenizer.load(vocab_path)
            self.assertEqual(loaded.token_to_id, tok.token_to_id)
            self.assertEqual(loaded.lowercase, tok.lowercase)
            self.assertEqual(loaded.collapse_whitespace, tok.collapse_whitespace)

            sample = "  Tiếng   Việt  có dấu  "
            self.assertEqual(loaded.decode(loaded.encode(sample)), loaded.normalize(sample))
            self.assertEqual(loaded.decode(loaded.encode("tiếng việt")), "tiếng việt")

    def test_build_from_manifest_filters_train_split_and_cli_runs(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest_path = root / "manifest.tsv"
            vocab_path = root / "vocab.json"
            lines = [
                "id\tvideo_path\troi_path\tnum_frames\tduration_sec\tspeaker_id\ttranscript\tsplit",
                "tr1\tv1.mp4\tr1.npy\t10\t0.4\ts1\tXin chào\ttrain",
                "val1\tv2.mp4\tr2.npy\t10\t0.4\ts2\tZebra\tval",
            ]
            manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")

            tok = CharTokenizer.build_from_manifest(manifest_path, split="train")
            self.assertIn("à", tok.token_to_id)
            self.assertNotIn("Z", tok.token_to_id)
            self.assertNotIn("X", tok.token_to_id)
            self.assertEqual(tok.decode(tok.encode("Xin chào")), "xin chào")

            # Test CLI entrypoint both in-process and as `python -m src.data.tokenizer`.
            cli_tok = tokenizer_cli_main(
                ["--manifest", str(manifest_path), "--out", str(vocab_path)]
            )
            self.assertTrue(vocab_path.is_file())
            loaded = CharTokenizer.load(vocab_path)
            self.assertEqual(loaded.token_to_id, cli_tok.token_to_id)
            self.assertEqual(loaded.decode(loaded.encode("Xin chào")), "xin chào")

            subprocess_vocab = root / "vocab_sub.json"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.data.tokenizer",
                    "--manifest",
                    str(manifest_path),
                    "--out",
                    str(subprocess_vocab),
                ],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                CharTokenizer.load(subprocess_vocab).token_to_id,
                cli_tok.token_to_id,
            )
            self.assertIsInstance(load_tokenizer(subprocess_vocab), CharTokenizer)


class TestSubwordTokenizer(unittest.TestCase):
    def test_subword_bpe_roundtrip_compression_and_load_tokenizer(self):
        # Corpus tiếng Việt thực tế lặp lại các âm tiết/cụm âm tiết phổ biến.
        corpus = [
            "xin chào việt nam hôm nay trời nắng đẹp",
            "chúng ta sẽ cùng nhau xây dựng hệ thống nhận diện khẩu hình tiếng việt",
            "những người bạn của mình đang học tập tại thành phố hồ chí minh",
            "các bạn sinh viên thường luyện tập đọc tiếng việt chuẩn xác mỗi ngày",
            "ăn quả nhớ kẻ trồng cây đồng thanh tương ứng",
            "phương pháp huấn luyện mô hình học sâu trên dữ liệu tiếng việt sạch",
            "hệ thống có thể nhận diện chính xác dấu thanh và nguyên âm tiếng việt",
            "mình thấy công nhận một điều rằng không thể sống thiếu những công cụ này",
        ] * 8

        char_tok = CharTokenizer.build_from_texts(corpus)
        sub_tok = SubwordTokenizer.build_from_texts(
            corpus,
            vocab_size=280,
            backend="bpe",
        )

        self.assertEqual(sub_tok.backend, "bpe")
        self.assertEqual(sub_tok.pad_id, 0)
        self.assertEqual(sub_tok.bos_id, 1)
        self.assertEqual(sub_tok.eos_id, 2)
        self.assertEqual(sub_tok.unk_id, 3)
        self.assertLessEqual(sub_tok.vocab_size, 280)
        self.assertGreater(sub_tok.vocab_size, char_tok.vocab_size)

        # Kiểm tra độ dài chuỗi subword ngắn hơn CharTokenizer >= 2.5x.
        eval_sentences = [
            '  "Xin chào Việt Nam, hôm nay trời nắng đẹp."  ',
            "những người bạn của mình đang học tập tại thành phố hồ chí minh",
            "ăn quả nhớ kẻ trồng cây, đồng thanh tương ứng",
            "chúng ta sẽ cùng nhau xây dựng hệ thống nhận diện tiếng việt!",
        ]
        total_char_len = 0
        total_sub_len = 0
        for sent in eval_sentences:
            char_ids = char_tok.encode(sent)
            sub_ids = sub_tok.encode(sent)
            self.assertNotIn(sub_tok.unk_id, sub_ids)
            self.assertEqual(sub_tok.decode(sub_ids), normalize_text(sent))
            self.assertEqual(char_tok.decode(char_ids), normalize_text(sent))
            total_char_len += len(char_ids)
            total_sub_len += len(sub_ids)

        compression_ratio = total_char_len / total_sub_len
        self.assertGreaterEqual(compression_ratio, 2.5)

        # Kiểm tra thêm với dữ liệu thực từ val.tsv nếu có trên repo.
        val_manifest = REPO_ROOT / "data" / "manifests" / "val.tsv"
        train_manifest = REPO_ROOT / "data" / "manifests" / "train_5h.tsv"
        if val_manifest.is_file() and train_manifest.is_file():
            sub_real = SubwordTokenizer.build_from_manifest(
                train_manifest, split="train", vocab_size=400, backend="bpe"
            )
            char_real = CharTokenizer.build_from_manifest(train_manifest, split="train")
            import csv

            with val_manifest.open("r", encoding="utf-8", newline="") as f:
                val_texts = [r["transcript"] for r in csv.DictReader(f, delimiter="\t")][:200]
            c_tot = sum(len(char_real.encode(t)) for t in val_texts)
            s_tot = sum(len(sub_real.encode(t)) for t in val_texts)
            self.assertGreaterEqual(c_tot / s_tot, 2.5)

        # Kiểm tra framing BOS/EOS, OOV <UNK>, save/load và load_tokenizer auto-detect.
        framed = sub_tok.encode("xin chào", add_bos=True, add_eos=True)
        self.assertEqual(framed[0], sub_tok.bos_id)
        self.assertEqual(framed[-1], sub_tok.eos_id)
        self.assertEqual(sub_tok.decode(framed + [sub_tok.pad_id, sub_tok.bos_id]), "xin chào")

        oov_ids = sub_tok.encode("xin zzz")
        self.assertIn(sub_tok.unk_id, oov_ids)

        with TemporaryDirectory() as tmpdir:
            sub_path = Path(tmpdir) / "subword_vocab.json"
            char_path = Path(tmpdir) / "char_vocab.json"
            sub_tok.save(sub_path)
            char_tok.save(char_path)

            loaded_sub = load_tokenizer(sub_path)
            loaded_char = load_tokenizer(char_path)
            self.assertIsInstance(loaded_sub, SubwordTokenizer)
            self.assertIsInstance(loaded_char, CharTokenizer)
            self.assertEqual(loaded_sub.encode("Xin chào, Việt Nam!"), sub_tok.encode("xin chào việt nam"))
            self.assertEqual(loaded_sub.decode(loaded_sub.encode("ăn quả nhớ kẻ trồng cây")), "ăn quả nhớ kẻ trồng cây")

    def test_auto_backend_falls_back_when_sentencepiece_missing_and_rejects_explicit_sp(self):
        with patch.dict(sys.modules, {"sentencepiece": None}):
            tok = SubwordTokenizer.build_from_texts(
                ["xin chào việt nam", "xin chào mọi người"],
                vocab_size=64,
                backend="auto",
            )
            self.assertEqual(tok.backend, "bpe")
            with self.assertRaises(RuntimeError):
                SubwordTokenizer.build_from_texts(
                    ["xin chào việt nam"],
                    vocab_size=64,
                    backend="sentencepiece",
                )

    def test_tokenizer_shares_normalize_text_collapse_whitespace_and_rejects_empty_bpe(self):
        noisy = "  Xin   CHA\u0300O,  Vie\u0323\u0302t!  "
        char_tok = CharTokenizer.build_from_texts(["xin chào việt nam"], collapse_whitespace=False)
        sub_tok = SubwordTokenizer.build_from_texts(
            ["xin chào việt nam", "xin chào mọi người"],
            vocab_size=64,
            backend="bpe",
            collapse_whitespace=False,
        )
        expected = normalize_text(noisy, collapse_whitespace=False)
        self.assertEqual(char_tok.normalize(noisy), expected)
        self.assertEqual(sub_tok.normalize(noisy), expected)

        for empty_corpus in (["", "   ", "..."], ["!!!", "  \t  "]):
            with self.assertRaises(ValueError):
                SubwordTokenizer.build_from_texts(empty_corpus, vocab_size=64, backend="bpe")

    def test_load_raw_sentencepiece_model_checks_special_ids_and_warns(self):
        class _FakeProcessor:
            pad_value = 0
            bos_value = 1
            eos_value = 2
            unk_value = 3
            pieces = ("<PAD>", "<BOS>", "<EOS>", "<UNK>", "▁xin", "▁chào")

            def LoadFromSerializedProto(self, _data: bytes) -> None:
                return None

            def GetPieceSize(self) -> int:
                return len(self.pieces)

            def IdToPiece(self, idx: int) -> str:
                return self.pieces[idx]

            def pad_id(self) -> int:
                return self.pad_value

            def bos_id(self) -> int:
                return self.bos_value

            def eos_id(self) -> int:
                return self.eos_value

            def unk_id(self) -> int:
                return self.unk_value

        class _FakeSPModule:
            SentencePieceProcessor = _FakeProcessor

        with TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "raw.model"
            model_path.write_bytes(b"fake-spm-proto")

            with patch.dict(sys.modules, {"sentencepiece": _FakeSPModule}):
                _FakeProcessor.pad_value = -1
                with self.assertRaisesRegex(ValueError, "pad_id"):
                    SubwordTokenizer.load(model_path)

                _FakeProcessor.pad_value = 0
                _FakeProcessor.bos_value = -1
                with self.assertRaisesRegex(ValueError, "bos_id"):
                    SubwordTokenizer.load(model_path)

                _FakeProcessor.bos_value = 1
                with self.assertWarnsRegex(UserWarning, r"normalize.*lowercase|json"):
                    loaded = SubwordTokenizer.load(model_path)
                self.assertEqual(loaded.backend, "sentencepiece")
                self.assertEqual(loaded.pad_id, 0)
                self.assertTrue(loaded.normalize_enabled)
                self.assertTrue(loaded.lowercase)


if __name__ == "__main__":
    unittest.main()
