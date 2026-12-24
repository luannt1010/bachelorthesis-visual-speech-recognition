import csv
import os
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import torch
import yaml

from scripts import finetune_b1
from src.models.b1_avhubert.infer_wrapper import load_config
from src.utils.io import read_json, read_jsonl, write_json

CONFIG_PATH = finetune_b1.ROOT / "configs" / "b1_finetune.yaml"
MANIFEST_FIELDS = ("id", "roi_path", "transcript", "num_frames", "split")


def write_manifest(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(MANIFEST_FIELDS)
        writer.writerows(rows)
    return path


def fake_video_writer(frames=3):
    """Thay write_roi_video: ghi một file giả và trả về số frame."""
    def write(roi_path, video_path):
        Path(video_path).parent.mkdir(parents=True, exist_ok=True)
        Path(video_path).write_bytes(b"avi")
        return frames
    return write


class TestFinetuneB1(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.run_dir = self.root / "run"
        self.data_dir = self.run_dir / "fairseq"
        self.roi_path = self.root / "clip.npy"
        self.roi = np.arange(3 * 96 * 96, dtype=np.uint8).reshape(3, 96, 96)
        np.save(self.roi_path, self.roi, allow_pickle=False)

    def manifest(self, split, clip_id="00001", transcript="Héllo World"):
        return write_manifest(self.root / f"{split}.tsv", [
            (clip_id, self.roi_path, transcript, len(self.roi), split),
        ])

    def training_config(self):
        cfg = load_config(CONFIG_PATH)
        self.data_dir.mkdir(parents=True)
        user_dir = self.root / "avhubert"
        recipe_dir = user_dir / "conf" / "finetune"
        recipe_dir.mkdir(parents=True)
        recipe = {
            "common": {"fp16": True},
            "distributed_training": {"distributed_world_size": 8},
            "task": {"modalities": ["audio", "video"], "max_sample_size": 500},
            "dataset": {"train_subset": "train", "valid_subset": "valid"},
            "model": {"_name": "av_hubert_seq2seq", "w2v_path": "???"},
            "optimization": {},
            "lr_scheduler": {},
            "checkpoint": {"best_checkpoint_metric": "accuracy"},
        }
        (recipe_dir / f"{cfg['fairseq_recipe']}.yaml").write_text(
            yaml.safe_dump(recipe), encoding="utf-8"
        )
        cfg.update(device="cpu", avhubert_user_dir=str(user_dir),
                   encoder_checkpoint=str(self.root / "ssl_encoder.pt"))
        return cfg

    def test_writes_all_roi_frames_at_25_fps_and_releases_writer(self):
        cv2 = Mock()
        writer = cv2.VideoWriter.return_value
        writer.isOpened.return_value = True
        video_path = self.root / "roi" / "clip.avi"

        with patch.dict(sys.modules, {"cv2": cv2}):
            frames = finetune_b1.write_roi_video(self.roi_path, video_path)

        self.assertEqual(frames, len(self.roi))
        self.assertTrue(video_path.parent.is_dir())
        cv2.VideoWriter_fourcc.assert_called_once_with(*"FFV1")
        cv2.VideoWriter.assert_called_once_with(
            str(video_path), cv2.VideoWriter_fourcc.return_value, 25.0, (96, 96), isColor=False
        )
        np.testing.assert_array_equal(
            np.stack([args[0] for args, _ in writer.write.call_args_list]), self.roi
        )
        writer.release.assert_called_once_with()

    def test_rejects_invalid_rois_before_opening_writer(self):
        cv2 = Mock()
        cases = (
            np.zeros((0, 96, 96), dtype=np.uint8),
            np.zeros((2, 88, 88), dtype=np.uint8),
            np.zeros((2, 96, 96), dtype=np.float32),
        )
        with patch.dict(sys.modules, {"cv2": cv2}):
            for roi in cases:
                with self.subTest(shape=roi.shape, dtype=roi.dtype):
                    np.save(self.roi_path, roi, allow_pickle=False)
                    with self.assertRaises(ValueError):
                        finetune_b1.write_roi_video(self.roi_path, self.root / "bad.avi")
        cv2.VideoWriter.assert_not_called()

    def test_prepare_split_keeps_clip_order_and_writes_utf8_lf_labels(self):
        manifest = write_manifest(self.root / "val.tsv", [
            ("00002", self.roi_path, "  He\u0301llo   World  ", 3, "val"),
            ("00001", self.roi_path, "Another clip", 3, "val"),
        ])
        with patch.object(finetune_b1, "write_roi_video", return_value=3) as write_video:
            tsv_path, wrd_path = finetune_b1.prepare_split(manifest, "valid", self.data_dir)

        roi_dir = self.data_dir / "roi"
        self.assertEqual(tsv_path.name, "valid.tsv")
        self.assertEqual(wrd_path.name, "valid.wrd")
        self.assertEqual(tsv_path.read_text(encoding="utf-8").splitlines(), [
            roi_dir.as_posix(),
            "00002\tvalid/000000.avi\tunused.wav\t3\t0",
            "00001\tvalid/000001.avi\tunused.wav\t3\t0",
        ])
        # NFC (e + dấu sắc rời -> é), chữ thường, gộp khoảng trắng: khớp với tokenizer.
        self.assertEqual(wrd_path.read_bytes(), "h\u00e9llo world\nanother clip\n".encode("utf-8"))
        self.assertEqual(write_video.call_args_list, [
            call(self.roi_path, roi_dir / "valid" / "000000.avi"),
            call(self.roi_path, roi_dir / "valid" / "000001.avi"),
        ])

    def test_prepare_split_rejects_wrong_split_and_frame_count(self):
        manifest = self.manifest("train")
        with patch.object(finetune_b1, "write_roi_video", return_value=2) as write_video:
            with self.assertRaisesRegex(ValueError, "expected split val"):
                finetune_b1.prepare_split(manifest, "valid", self.data_dir)
            write_video.assert_not_called()
            with self.assertRaisesRegex(ValueError, "2 ROI frames, expected 3"):
                finetune_b1.prepare_split(manifest, "train", self.data_dir)
        self.assertFalse((self.data_dir / "train.tsv").exists())
        self.assertFalse((self.data_dir / "train.wrd").exists())

    def test_tokenizer_uses_train_labels_and_writes_matching_dictionary(self):
        train_wrd = self.root / "train.wrd"
        train_wrd.write_text("He\u0301llo WORLD\nSecond   Clip\n", encoding="utf-8")
        (self.root / "valid.wrd").write_text("VALIDATION ONLY\n", encoding="utf-8")
        spm = Mock()
        processor = spm.SentencePieceProcessor.return_value
        pieces = ("<s>", "<pad>", "</s>", "<unk>", "▁h", "é")
        processor.GetPieceSize.return_value = len(pieces)
        processor.IdToPiece.side_effect = pieces.__getitem__

        def check_training(**kwargs):
            self.assertEqual(list(kwargs["sentence_iterator"]), ["h\u00e9llo world", "second clip"])
            self.assertEqual(kwargs["vocab_size"], 64)
            self.assertEqual([kwargs[name] for name in ("bos_id", "pad_id", "eos_id", "unk_id")], [0, 1, 2, 3])

        spm.SentencePieceTrainer.Train.side_effect = check_training
        with patch.dict(sys.modules, {"sentencepiece": spm}):
            tokenizer_path = finetune_b1.build_tokenizer(train_wrd, self.root, vocab_size=64)

        spm.SentencePieceTrainer.Train.assert_called_once()
        self.assertEqual(tokenizer_path, self.root / "tokenizer.model")
        processor.Load.assert_called_once_with(str(tokenizer_path))
        self.assertEqual((self.root / "dict.wrd.txt").read_text(encoding="utf-8"), "▁h 1\né 1\n")

    def test_training_passes_ssl_checkpoint_and_uses_validation_best(self):
        cfg = self.training_config()
        tokenizer_path = self.data_dir / "tokenizer.model"
        train_stats = {"elapsed_sec": 2.0, "peak_vram_mb": None}

        def train(command, *, cwd, check):
            self.assertTrue(check)
            self.assertEqual(cwd, finetune_b1.ROOT)
            self.assertEqual(command[:6], [
                sys.executable, "-X", "utf8", "-m", "scripts.finetune_b1", "--train_worker",
            ])
            config_path, stats_path, device = command[6:]
            self.assertEqual(device, "cpu")
            job = load_config(config_path)
            self.assertEqual(job["model"]["w2v_path"], cfg["encoder_checkpoint"])
            self.assertEqual(job["task"]["modalities"], ["video"])
            self.assertEqual(job["task"]["tokenizer_bpe_model"], str(tokenizer_path))
            self.assertIsNone(job["task"]["max_sample_size"])
            self.assertTrue(job["common"]["cpu"])
            self.assertFalse(job["common"]["fp16"])
            self.assertEqual(job["distributed_training"]["distributed_world_size"], 1)
            self.assertEqual(job["dataset"]["valid_subset"], "valid")
            self.assertEqual(job["checkpoint"]["best_checkpoint_metric"], "loss")
            self.assertFalse(job["checkpoint"]["maximize_best_checkpoint_metric"])
            (self.data_dir / "checkpoint_best.pt").write_bytes(b"best")
            write_json(stats_path, train_stats)

        with patch.object(finetune_b1.subprocess, "run", side_effect=train):
            best_path, stats = finetune_b1.run_training(cfg, self.data_dir, tokenizer_path, self.run_dir)

        self.assertEqual(best_path, self.run_dir / "best.pt")
        self.assertEqual(best_path.read_bytes(), b"best")
        self.assertEqual(stats, train_stats)

    def test_training_requires_a_validation_checkpoint(self):
        cfg = self.training_config()
        with patch.object(finetune_b1.subprocess, "run"), self.assertRaisesRegex(
            FileNotFoundError, "checkpoint_best.pt"
        ):
            finetune_b1.run_training(cfg, self.data_dir, self.data_dir / "tokenizer.model", self.run_dir)
        self.assertFalse((self.run_dir / "best.pt").exists())

    def test_worker_keeps_cuda_peak_across_fairseq_resets(self):
        device = torch.device("cuda:0")
        job = SimpleNamespace(common=SimpleNamespace(user_dir="avhubert", seed=42))
        omega = Mock()
        omega.merge.return_value = job
        omega.create.return_value = job
        utils = Mock()
        add_defaults = Mock()

        def train(cfg):
            self.assertIs(cfg, job)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.reset_peak_memory_stats()

        modules = {
            "fairseq": SimpleNamespace(utils=utils),
            "fairseq.dataclass.configs": SimpleNamespace(FairseqConfig=object()),
            "fairseq.dataclass.initialize": SimpleNamespace(add_defaults=add_defaults),
            "fairseq_cli.train": SimpleNamespace(main=train),
            "omegaconf": SimpleNamespace(OmegaConf=omega),
        }
        stats_path = self.root / "training_stats.json"
        peaks = [size * 1024**2 for size in (128, 64, 32)]
        with patch.dict(sys.modules, modules), \
             patch.object(finetune_b1, "seed_everything"), \
             patch.object(torch.cuda, "set_device") as set_device, \
             patch.object(torch.cuda, "synchronize"), \
             patch.object(torch.cuda, "max_memory_allocated", side_effect=peaks), \
             patch.object(torch.cuda, "reset_peak_memory_stats") as reset_peak:
            finetune_b1._train_worker(self.root / "training.yaml", stats_path, str(device))
            self.assertIs(torch.cuda.reset_peak_memory_stats, reset_peak)

        set_device.assert_called_once_with(device)
        self.assertEqual(reset_peak.call_count, 3)
        self.assertEqual(read_json(stats_path)["peak_vram_mb"], 128)

    def test_cli_exports_val_test_and_combines_resource_stats(self):
        cfg = load_config(CONFIG_PATH)
        initial_checkpoint = self.root / "ssl_encoder.pt"
        initial_checkpoint.touch()
        cfg.update(
            device="cpu", run_dir=str(self.root / "unused"), encoder_checkpoint=str(initial_checkpoint),
            avi_cache_dir=str(self.root / "avi_cache"),
            train_manifest=str(self.manifest("train")),
            val_manifest=str(self.manifest("val", "00002", "Validation reference")),
            test_manifest=str(self.manifest("test", "00003", "Test reference")),
        )
        config_path = self.root / "input.yaml"
        config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        best_path = self.run_dir / "best.pt"
        tokenizer_path = self.data_dir / "tokenizer.model"
        wrapper = Mock(device=torch.device("cuda:0"), models=[torch.nn.Linear(2, 1)])
        wrapper.predict_roi.side_effect = ["validation hypothesis", ""]
        measurements = iter(((0.5, None), (0.125, 2.0), (0.375, 7.0)))

        @contextmanager
        def profile(device):
            stats = {}
            yield stats
            stats["elapsed_sec"], stats["peak_vram_mb"] = next(measurements)

        argv = ["finetune_b1", "--config", str(config_path), "--out_dir", str(self.run_dir)]
        with patch.object(sys, "argv", argv), \
             patch.object(finetune_b1, "seed_everything") as seed, \
             patch.object(finetune_b1, "write_roi_video", side_effect=fake_video_writer()), \
             patch.object(finetune_b1, "build_tokenizer", return_value=tokenizer_path) as tokenizer, \
             patch.object(finetune_b1, "run_training", return_value=(best_path, {
                 "elapsed_sec": 5.0, "peak_vram_mb": 6.0,
             })), \
             patch.object(finetune_b1, "InferAVHuBert", return_value=wrapper) as make_wrapper, \
             patch.object(finetune_b1, "profile_phase", profile):
            finetune_b1.main()
            with self.assertRaises(FileExistsError):
                finetune_b1.main()

        seed.assert_called_once_with(cfg["seed"])
        tokenizer.assert_called_once_with(self.data_dir / "train.wrd", self.data_dir, cfg["vocab_size"])
        saved_config_path = self.run_dir / "config.yaml"
        make_wrapper.assert_called_once_with(saved_config_path)
        saved = load_config(saved_config_path)
        self.assertEqual(saved["checkpoint_path"], str(best_path))
        self.assertEqual(saved["encoder_checkpoint"], str(initial_checkpoint))
        self.assertEqual(saved["pretraining_data"], cfg["pretraining_data"])
        self.assertEqual(saved["run_dir"], str(self.run_dir))
        for args, _ in wrapper.predict_roi.call_args_list:
            np.testing.assert_array_equal(args[0], self.roi)
        self.assertEqual(read_jsonl(self.run_dir / "predictions_val.jsonl"), [
            {"id": "00002", "ref": "Validation reference", "hyp": "validation hypothesis", "infer_ms": 125.0},
        ])
        self.assertEqual(read_jsonl(self.run_dir / "predictions_test.jsonl"), [
            {"id": "00003", "ref": "Test reference", "hyp": "", "infer_ms": 375.0},
        ])
        self.assertEqual(read_json(self.run_dir / "resource.json"), {
            "peak_vram_mb": 7.0,
            "train_sec": 5.0,
            "preprocess_sec": 0.5,
            "infer_sec": 0.5,
            "params": 3,
        })


class TestFinetuneB1P2(unittest.TestCase):
    """NFC, cache .avi dùng chung giữa các seed và max_tokens (TASK_P2, TV3)."""

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.roi_path = self.root / "clip.npy"
        np.save(self.roi_path, np.zeros((3, 96, 96), dtype=np.uint8), allow_pickle=False)
        self.cache = self.root / "avi_cache"

    def test_normalize_label_composes_lowercases_and_collapses_spaces(self):
        self.assertEqual(finetune_b1.normalize_label("  XIN  CHA\u0300O\tBA\u0323N "), "xin chào bạn")
        self.assertEqual(finetune_b1.normalize_label("Ti\u00ea\u0301ng Vi\u00ea\u0323t"), "tiếng việt")

    def test_cache_video_name_mirrors_the_roi_tree(self):
        self.assertEqual(
            finetune_b1.cache_video_name("data/processed/roi/vicocktail/train/spk/clip_1.npy"),
            "vicocktail/train/spk/clip_1.avi",
        )
        self.assertEqual(finetune_b1.cache_video_name("other/clip.npy"), "other/clip.avi")
        external = finetune_b1.cache_video_name(str(self.roi_path))
        self.assertTrue(external.startswith("_external/") and external.endswith(".avi"))

    def test_two_runs_share_cached_videos_and_rewrite_only_stale_ones(self):
        manifest = write_manifest(self.root / "train.tsv", [("00001", self.roi_path, "a", 3, "train")])
        with patch.object(finetune_b1, "write_roi_video", side_effect=fake_video_writer()) as write:
            first_tsv, _ = finetune_b1.prepare_split(manifest, "train", self.root / "run1", self.cache)
            second_tsv, _ = finetune_b1.prepare_split(manifest, "train", self.root / "run2", self.cache)
            self.assertEqual(write.call_count, 1)
            self.assertEqual(first_tsv.read_text(encoding="utf-8"), second_tsv.read_text(encoding="utf-8"))
            root_line, clip_line = first_tsv.read_text(encoding="utf-8").splitlines()
            self.assertEqual(root_line, self.cache.as_posix())
            self.assertTrue((Path(root_line) / clip_line.split("\t")[1]).is_file())
            self.assertFalse(any(self.cache.rglob("*.tmp.avi")))

            # ROI được trích lại (mới hơn .avi) -> ghi lại .avi.
            video = Path(root_line) / clip_line.split("\t")[1]
            stamp = video.stat().st_mtime_ns + 10**9
            os.utime(self.roi_path, ns=(stamp, stamp))
            finetune_b1.prepare_split(manifest, "train", self.root / "run3", self.cache)
            self.assertEqual(write.call_count, 2)

            # File rỗng (ổ đĩa đầy, bị ngắt) không được coi là cache hợp lệ dù mới hơn ROI.
            video.write_bytes(b"")
            os.utime(video, ns=(stamp + 10**9, stamp + 10**9))
            finetune_b1.prepare_split(manifest, "train", self.root / "run4", self.cache)
            self.assertEqual(write.call_count, 3)

    def test_external_cache_name_does_not_depend_on_the_working_directory(self):
        before = finetune_b1.cache_video_name("../outside/clip.npy")
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        self.assertEqual(finetune_b1.cache_video_name("../outside/clip.npy"), before)

    def test_failed_write_leaves_no_cached_video(self):
        manifest = write_manifest(self.root / "train.tsv", [("00001", self.roi_path, "a", 3, "train")])

        def broken(roi_path, video_path):
            Path(video_path).write_bytes(b"partial")
            raise RuntimeError("disk full")

        with patch.object(finetune_b1, "write_roi_video", side_effect=broken), self.assertRaises(
            RuntimeError
        ):
            finetune_b1.prepare_split(manifest, "train", self.root / "run", self.cache)
        self.assertEqual([p for p in self.cache.rglob("*") if p.is_file()], [])

    def test_max_tokens_is_passed_to_fairseq_and_one_batch_limit_is_required(self):
        case = TestFinetuneB1("test_training_passes_ssl_checkpoint_and_uses_validation_best")
        case.setUp()
        self.addCleanup(case.doCleanups)
        cfg = case.training_config()
        cfg["train"] = dict(cfg["train"], batch_size=None, max_tokens=1000)
        seen = {}

        def train(command, *, cwd, check):
            seen.update(load_config(command[6])["dataset"])
            (case.data_dir / "checkpoint_best.pt").write_bytes(b"best")
            write_json(command[7], {"elapsed_sec": 1.0, "peak_vram_mb": None})

        with patch.object(finetune_b1.subprocess, "run", side_effect=train):
            finetune_b1.run_training(cfg, case.data_dir, case.data_dir / "tok.model", case.run_dir)
        self.assertEqual(seen["max_tokens"], 1000)
        self.assertIsNone(seen["batch_size"])

        cfg["train"] = dict(cfg["train"], batch_size=None, max_tokens=None)
        with self.assertRaisesRegex(ValueError, "batch_size, train.max_tokens"):
            finetune_b1.run_training(cfg, case.data_dir, case.data_dir / "tok.model", case.run_dir)


@unittest.skipUnless(os.environ.get("B1_FINETUNE_SMOKE") == "1", "Set B1_FINETUNE_SMOKE=1 for OpenCV and SentencePiece smoke")
class TestFinetuneB1DataSmoke(unittest.TestCase):
    def test_real_roi_round_trip_and_tokenizer(self):
        import cv2
        import sentencepiece as spm

        with TemporaryDirectory(prefix="finetune b1 smoke ") as folder:
            root = Path(folder)
            roi_path = root / "clip.npy"
            roi = np.arange(3 * 96 * 96, dtype=np.uint8).reshape(3, 96, 96)
            np.save(roi_path, roi, allow_pickle=False)
            manifest = write_manifest(root / "source.tsv", [("00001", roi_path, "Héllo World", len(roi), "train")])

            data_dir = root / "fairseq"
            tsv_path, wrd_path = finetune_b1.prepare_split(manifest, "train", data_dir)
            roi_dir, clip = tsv_path.read_text(encoding="utf-8").splitlines()
            video_name = clip.split("\t")[1]
            capture = cv2.VideoCapture(str(Path(roi_dir) / video_name))
            frames = []
            try:
                self.assertTrue(capture.isOpened())
                self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 25.0)
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            finally:
                capture.release()
            np.testing.assert_array_equal(np.stack(frames), roi)

            tokenizer_path = finetune_b1.build_tokenizer(wrd_path, data_dir, vocab_size=64)
            processor = spm.SentencePieceProcessor()
            self.assertTrue(processor.Load(str(tokenizer_path)))
            self.assertEqual(processor.DecodeIds(processor.EncodeAsIds("héllo world")), "héllo world")
            pieces = (data_dir / "dict.wrd.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(pieces, [f"{processor.IdToPiece(i)} 1" for i in range(4, processor.GetPieceSize())])


if __name__ == "__main__":
    unittest.main()
