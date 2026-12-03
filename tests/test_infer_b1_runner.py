import csv
import os
import subprocess
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import torch
import yaml

from scripts import infer_b1
from src.models.b1_avhubert.infer_wrapper import load_config
from src.utils.io import read_json, read_jsonl


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "b1_pretrained.yaml"
MANIFEST_FIELDS = (
    "id", "video_path", "roi_path", "num_frames", "duration_sec",
    "speaker_id", "transcript", "split",
)


def write_manifest(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def runner_args(manifest, out_dir, device, seed):
    return [
        "--manifest_path", str(manifest),
        "--out_dir", str(out_dir),
        "--cfg_path", str(CONFIG_PATH),
        "--device", device,
        "--seed", str(seed),
    ]


class TestInferB1Runner(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.manifest = root / "manifest.tsv"
        self.out_dir = root / "output"
        self.roi_paths = [root / "clip1.npy", root / "clip2.npy"]
        self.rois = [
            np.full((2, 96, 96), 32, dtype=np.uint8),
            np.full((3, 96, 96), 128, dtype=np.uint8),
        ]
        for path, roi in zip(self.roi_paths, self.rois):
            np.save(path, roi, allow_pickle=False)

        self.wrapper = Mock(
            device=torch.device("cpu"),
            config={"checkpoint_path": "mock.pt", "generation": {"beam": 5}},
            models=[torch.nn.Linear(2, 1)],
        )
        wrapper_patch = patch(
            "src.models.b1_avhubert.infer_wrapper.InferAVHuBert",
            return_value=self.wrapper,
        )
        self.make_wrapper = wrapper_patch.start()
        self.addCleanup(wrapper_patch.stop)
        seed_patch = patch.object(infer_b1, "seed_everything")
        self.set_seed = seed_patch.start()
        self.addCleanup(seed_patch.stop)

    def test_cli_reads_manifest_and_writes_all_outputs(self):
        self.wrapper.device = torch.device("cuda:0")
        self.wrapper.predict_roi.side_effect = ["hello", ""]
        write_manifest(self.manifest, [
            {"id": "00001", "roi_path": self.roi_paths[0], "transcript": "", "split": "test"},
            {"id": "00002", "roi_path": self.roi_paths[1], "transcript": "NA", "split": "test"},
        ])
        measurements = iter(((0.125, 12.0), (0.375, 7.0)))

        @contextmanager
        def profile(device):
            self.assertEqual(device, torch.device("cuda:0"))
            stats = {}
            yield stats
            stats["elapsed_sec"], stats["peak_vram_mb"] = next(measurements)

        argv = ["infer_b1"] + runner_args(self.manifest, self.out_dir, "cuda:0", 17)
        with patch.object(sys, "argv", argv), patch.object(infer_b1, "profile_phase", profile):
            infer_b1.main()

        self.make_wrapper.assert_called_once_with(str(CONFIG_PATH), "cuda:0")
        self.set_seed.assert_called_once_with(17)
        self.assertEqual(self.wrapper.predict_roi.call_count, 2)
        for call, roi in zip(self.wrapper.predict_roi.call_args_list, self.rois):
            np.testing.assert_array_equal(call.args[0], roi)

        self.assertEqual(
            {path.name for path in self.out_dir.iterdir()},
            {"predictions_test.jsonl", "resource.json", "config.yaml"},
        )
        self.assertEqual(read_jsonl(self.out_dir / "predictions_test.jsonl"), [
            {"id": "00001", "ref": "", "hyp": "hello", "infer_ms": 125.0},
            {"id": "00002", "ref": "NA", "hyp": "", "infer_ms": 375.0},
        ])
        self.assertEqual(read_json(self.out_dir / "resource.json"), {
            "infer_sec": 0.5,
            "peak_vram_mb": 12.0,
            "params": 3,
            "train_sec": 0.0,
            "preprocess_sec": None,
        })
        with (self.out_dir / "config.yaml").open(encoding="utf-8") as file:
            run_config = yaml.safe_load(file)
        self.assertEqual(run_config, {
            "checkpoint_path": "mock.pt",
            "generation": {"beam": 5},
            "seed": 17,
            "device": "cuda:0",
            "manifest_path": str(self.manifest),
            "split": "test",
        })

    def test_cpu_run_records_null_vram_and_uses_val_filename(self):
        self.wrapper.predict_roi.return_value = "hello"
        write_manifest(self.manifest, [
            {"id": "val/speaker/00001", "roi_path": self.roi_paths[0], "split": "val"},
        ])

        infer_b1.InferB1(CONFIG_PATH).predict(self.manifest, self.out_dir)

        rows = read_jsonl(self.out_dir / "predictions_val.jsonl")
        self.assertEqual([row["id"] for row in rows], ["val/speaker/00001"])
        resources = read_json(self.out_dir / "resource.json")
        self.assertIsNone(resources["peak_vram_mb"])
        self.assertAlmostEqual(resources["infer_sec"], rows[0]["infer_ms"] / 1000)

    def test_rejects_empty_mixed_or_unknown_splits_before_inference(self):
        runner = infer_b1.InferB1(CONFIG_PATH)
        for splits in ((), ("val", "test"), ("unknown",)):
            with self.subTest(splits=splits):
                write_manifest(self.manifest, [
                    {"id": split, "roi_path": self.roi_paths[0], "split": split}
                    for split in splits
                ])
                with self.assertRaisesRegex(ValueError, "one train, val, or test split"):
                    runner.predict(self.manifest, self.out_dir)
                self.assertFalse(self.out_dir.exists())
        self.wrapper.predict_roi.assert_not_called()

    def test_missing_roi_fails_without_writing_partial_results(self):
        self.wrapper.predict_roi.return_value = "hello"
        write_manifest(self.manifest, [
            {"id": "clip1", "roi_path": self.roi_paths[0], "split": "test"},
            {"id": "clip2", "roi_path": self.manifest.with_name("missing.npy"), "split": "test"},
        ])

        with self.assertRaises(FileNotFoundError):
            infer_b1.InferB1(CONFIG_PATH).predict(self.manifest, self.out_dir)

        self.wrapper.predict_roi.assert_called_once()
        self.assertFalse(self.out_dir.exists())


class TestInferB1RunnerSmoke(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("B1_TEST_ROI"), "Set B1_TEST_ROI to an ROI .npy")
    def test_real_checkpoint_cli_writes_run_outputs(self):
        roi_path = Path(os.environ["B1_TEST_ROI"]).resolve()
        device = os.environ.get("B1_TEST_DEVICE") or load_config(CONFIG_PATH)["device"]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "test.tsv"
            out_dir = root / "output"
            write_manifest(manifest, [
                {"id": "test/smoke/00001", "roi_path": roi_path, "split": "test"},
            ])
            command = [sys.executable, "-B", "-m", "scripts.infer_b1"]
            result = subprocess.run(
                command + runner_args(manifest, out_dir, device, 23),
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

            rows = read_jsonl(out_dir / "predictions_test.jsonl")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["id"], "test/smoke/00001")
            self.assertEqual(rows[0]["ref"], "")
            self.assertIsInstance(rows[0]["hyp"], str)
            resources = read_json(out_dir / "resource.json")
            self.assertGreater(resources["params"], 0)
            self.assertAlmostEqual(resources["infer_sec"], rows[0]["infer_ms"] / 1000)
            if torch.device(device).type == "cuda":
                self.assertGreater(resources["peak_vram_mb"], 0)
            else:
                self.assertIsNone(resources["peak_vram_mb"])
            with (out_dir / "config.yaml").open(encoding="utf-8") as file:
                run_config = yaml.safe_load(file)
            self.assertEqual(run_config["device"], str(torch.device(device)))
            self.assertEqual(run_config["seed"], 23)
