import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data.tokenizer import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, UNK_TOKEN, CharTokenizer
from src.data.tokenizer import main as tokenizer_cli_main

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
            self.assertEqual(tok.decode(encoded), sentence)

        # NFD input must normalize to NFC while preserving 100% Vietnamese tone/diacritics.
        nfd_sentence = "Xin cha\u0300o Vie\u0323\u0302t Nam"
        nfc_sentence = "Xin chào Việt Nam"
        self.assertEqual(tok.normalize(nfd_sentence), nfc_sentence)
        self.assertEqual(tok.decode(tok.encode(nfd_sentence)), nfc_sentence)
        self.assertNotEqual(tok.encode("chào"), tok.encode("cháo"))
        self.assertNotEqual(tok.encode("đồng"), tok.encode("dong"))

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
            self.assertEqual(tok.decode(tok.encode("Xin chào")), "Xin chào")

            # Test CLI entrypoint both in-process and as `python -m src.data.tokenizer`.
            cli_tok = tokenizer_cli_main(
                ["--manifest", str(manifest_path), "--out", str(vocab_path)]
            )
            self.assertTrue(vocab_path.is_file())
            loaded = CharTokenizer.load(vocab_path)
            self.assertEqual(loaded.token_to_id, cli_tok.token_to_id)
            self.assertEqual(loaded.decode(loaded.encode("Xin chào")), "Xin chào")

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


if __name__ == "__main__":
    unittest.main()
