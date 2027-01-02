import contextlib
import csv
import io
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from scripts import decode
from src.data.tokenizer import CharTokenizer
from src.models.vsr_seq2seq import build_vsr_seq2seq
from src.train.config_io import load_yaml, save_yaml
from src.train.trainer import TrainConfig
from src.utils.io import read_json, read_jsonl, write_json

FIELDS = ("id", "video_path", "roi_path", "num_frames", "duration_sec", "speaker_id", "transcript", "split")


def small_model_cfg(**decoder):
    return {
        "frontend": {"type": "conv3d_2d", "stem_channels": 4, "stage_channels": [4, 8], "out_dim": 8,
                     "temporal_kernel": 3},
        "encoder": {"type": "conformer", "d_model": 8, "num_layers": 1, "num_heads": 2,
                    "dropout_rate": 0.0, "conv_kernel_size": 3},
        "decoder": dict({"type": "rnn", "cell_type": "gru", "hidden_dim": 8, "embed_dim": 4,
                         "num_layers": 1, "decoder_dropout": 0.0}, **decoder),
    }


class TestDecodeScript(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        rows = []
        for index, (text, frames) in enumerate((("xin chào", 9), ("việt nam", 7), ("chào", 5))):
            roi = self.root / f"clip{index}.npy"
            np.save(roi, (np.arange(frames * 96 * 96) % 251).astype(np.uint8).reshape(frames, 96, 96))
            rows.append([f"clip{index}", "unused.mp4", roi.as_posix(), frames, frames / 25, "spk", text, "test"])
        self.manifest = self.root / "test.tsv"
        with self.manifest.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, delimiter="\t")
            writer.writerow(FIELDS)
            writer.writerows(rows)
        self.vocab = self.root / "vocab.json"
        self.tokenizer = CharTokenizer.build_from_texts(["xin chào", "việt nam"])
        self.tokenizer.save(self.vocab)
        stdout = patch.object(sys, "stdout", new_callable=io.StringIO)
        stdout.start()
        self.addCleanup(stdout.stop)

    def make_run(self, model_cfg, name="run", ctc_weight=None):
        run_dir = self.root / name
        run_dir.mkdir()
        cfg = {
            "experiment": {"name": "p0_tiny", "seed": 1, "init_source": "scratch"},
            "data": {"test_manifest": self.manifest.as_posix(), "vocab_path": self.vocab.as_posix(),
                     "train_manifest": self.manifest.as_posix()},
            "model": model_cfg,
            "train": {"max_decode_len": 12, "use_amp": False},
        }
        if ctc_weight is not None:
            cfg["train"]["ctc_weight"] = ctc_weight
        save_yaml(run_dir / "config.yaml", cfg)
        torch.manual_seed(0)
        model = build_vsr_seq2seq(model_cfg, vocab_size=len(self.tokenizer), pad_id=self.tokenizer.pad_id,
                                  bos_id=self.tokenizer.bos_id, eos_id=self.tokenizer.eos_id)
        torch.save({"model_state_dict": model.state_dict()}, run_dir / "best.pt")
        write_json(run_dir / "resource.json", {"peak_vram_mb": None, "train_sec": 3.0,
                                               "preprocess_sec": None, "infer_sec": 1.0, "params": 0})
        return run_dir

    def run_decode(self, run_dir, *extra):
        out_dir = self.root / f"out_{len(list(self.root.glob('out_*')))}"
        decode.main(["--run-dir", str(run_dir), "--device", "cpu", "--batch-size", "2",
                     "--out-dir", str(out_dir), *extra])
        return out_dir

    def test_beam_decode_writes_a_run_that_the_benchmark_can_read(self):
        from scripts import aggregate_benchmark

        run_dir = self.make_run(small_model_cfg())
        out_dir = self.run_decode(run_dir, "--method", "beam", "--beam-size", "3")

        rows = read_jsonl(out_dir / "predictions_test.jsonl")
        self.assertEqual([row["id"] for row in rows], ["clip0", "clip1", "clip2"])
        self.assertEqual(rows[0]["ref"], "xin chào")
        report = read_json(out_dir / "eval" / "test" / "eval_report.json")
        self.assertEqual(report["n_samples"], 3)
        cfg = load_yaml(out_dir / "config.yaml")
        self.assertEqual(cfg["decode"]["method"], "beam")
        self.assertEqual(cfg["experiment"]["name"], "p0_tiny_beam3_r1.3")
        resource = read_json(out_dir / "resource.json")
        self.assertEqual(resource["train_sec"], 3.0)
        self.assertGreater(resource["params"], 0)

        row = aggregate_benchmark.read_run(out_dir, "test")
        self.assertEqual((row["model"], row["decode"]), ("P0-G", "beam3"))

    def test_greedy_without_limit_matches_the_model_and_refuses_to_overwrite(self):
        run_dir = self.make_run(small_model_cfg())
        out_dir = self.run_decode(run_dir, "--method", "greedy", "--max-len-ratio", "none")
        self.assertIsNone(load_yaml(out_dir / "config.yaml")["decode"]["max_len_ratio"])
        with self.assertRaises(FileExistsError):
            decode.main(["--run-dir", str(run_dir), "--device", "cpu", "--out-dir", str(out_dir),
                         "--method", "greedy"])

    def test_old_checkpoint_layout_is_rebuilt_from_its_weights(self):
        legacy_cfg = small_model_cfg(attention_type="additive", concat_context=False)
        legacy_cfg["encoder"]["conv_kernel_size"] = 5
        run_dir = self.make_run(legacy_cfg, name="legacy")
        # Config cũ không ghi các khóa mới; decode phải tự nhận ra từ state dict.
        cfg = load_yaml(run_dir / "config.yaml")
        cfg["model"] = small_model_cfg()
        del cfg["model"]["encoder"]["conv_kernel_size"]
        save_yaml(run_dir / "config.yaml", cfg)

        out_dir = self.run_decode(run_dir, "--method", "beam", "--beam-size", "2")
        model_cfg = load_yaml(out_dir / "config.yaml")["model"]
        self.assertEqual(model_cfg["decoder"]["attention_type"], "additive")
        self.assertFalse(model_cfg["decoder"]["concat_context"])
        self.assertEqual(model_cfg["encoder"]["conv_kernel_size"], 5)

    def test_ctc_weight_needs_a_checkpoint_trained_with_ctc(self):
        run_dir = self.make_run(small_model_cfg())
        cfg = load_yaml(run_dir / "config.yaml")
        cfg["train"]["ctc_weight"] = 0.0  # có thể vẫn có ctc_head nhưng head chưa được học
        save_yaml(run_dir / "config.yaml", cfg)
        with self.assertRaisesRegex(ValueError, "trained with CTC"):
            self.run_decode(run_dir, "--method", "beam", "--ctc-weight", "0.3")

        ckpt = torch.load(run_dir / "best.pt", weights_only=True)
        state = {k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith("ctc_head.")}
        self.assertFalse(decode.trained_with_ctc({"train": {"ctc_weight": 0.3}}, state))
        state["ctc_head.weight"] = torch.zeros(2, 2)
        self.assertTrue(decode.trained_with_ctc({"train": {"ctc_weight": 0.3}}, state))
        # Thiếu ctc_weight = 0.0 như TrainConfig: head có trong checkpoint nhưng chưa được train.
        self.assertFalse(decode.trained_with_ctc({"train": {}}, state))
        self.assertEqual(decode.train_ctc_weight({"train": {}}), TrainConfig().ctc_weight)

    def test_ctc_pre_beam_must_be_positive(self):
        for value in ("0", "-1"):
            with (self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()),
                  self.assertRaises(SystemExit)):
                decode.parse_args(["--run-dir", "unused", "--ctc-pre-beam", value])

    def test_ctc_only_checkpoint_is_decoded_by_ctc_greedy_only(self):
        from scripts import aggregate_benchmark

        run_dir = self.make_run(dict(small_model_cfg(), use_ctc=True), ctc_weight=1.0)
        for extra in (("--method", "greedy"), ("--method", "beam"), ("--method", "beam", "--ctc-weight", "0.3")):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "CTC-only"):
                self.run_decode(run_dir, *extra)
        self.assertFalse(list(self.root.glob("out_*")))

        with patch("src.models.decoder.rnn_decoder.RNNDecoder.greedy_decode", side_effect=AssertionError):
            out_dir = self.run_decode(run_dir, "--method", "ctc_greedy")
        self.assertEqual(len(read_jsonl(out_dir / "predictions_test.jsonl")), 3)
        cfg = load_yaml(out_dir / "config.yaml")
        self.assertEqual(cfg["experiment"]["name"], "p0_tiny_ctc_greedy")
        self.assertIsNone(cfg["decode"]["max_len_ratio"])
        row = aggregate_benchmark.read_run(out_dir, "test")
        self.assertEqual((row["model"], row["decode"]), ("P0-G+CTC-only", "ctc_greedy"))

    def test_ctc_greedy_needs_a_trained_ctc_head(self):
        run_dir = self.make_run(dict(small_model_cfg(), use_ctc=True))
        with self.assertRaisesRegex(ValueError, "trained with CTC"):
            self.run_decode(run_dir, "--method", "ctc_greedy")

    def test_b1_run_dir_is_rejected_with_a_clear_message(self):
        run_dir = self.root / "b1"
        run_dir.mkdir()
        save_yaml(run_dir / "config.yaml", {"encoder_checkpoint": "ssl.pt", "seed": 1})
        with self.assertRaisesRegex(ValueError, "B1"):
            self.run_decode(run_dir)

    def test_script_runs_directly_from_another_directory(self):
        result = subprocess.run([sys.executable, str(decode.ROOT / "scripts" / "decode.py"), "--help"],
                                cwd=self.root, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))

    def test_checkpoint_with_ctc_head_supports_joint_decoding(self):
        run_dir = self.make_run(small_model_cfg(), ctc_weight=0.3)
        ckpt = torch.load(run_dir / "best.pt", weights_only=True)
        state = ckpt["model_state_dict"]
        if "ctc_head.weight" not in state:
            state["ctc_head.weight"] = torch.randn(len(self.tokenizer), 8)
            state["ctc_head.bias"] = torch.zeros(len(self.tokenizer))
            torch.save(ckpt, run_dir / "best.pt")
        out_dir = self.run_decode(run_dir, "--method", "beam", "--beam-size", "2", "--ctc-weight", "0.5")
        self.assertEqual(load_yaml(out_dir / "config.yaml")["decode"]["ctc_weight"], 0.5)
        self.assertEqual(len(read_jsonl(out_dir / "predictions_test.jsonl")), 3)


if __name__ == "__main__":
    unittest.main()
