import json
import os
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

import numpy as np
import torch

from src.utils.io import read_json, read_jsonl, write_json, write_jsonl
from src.utils.profiler import profile_phase
from src.utils.seed import seed_everything


class TestSeed(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        self.enterContext(patch.dict(os.environ, {}))
        self.enterContext(patch.object(torch.cuda, "is_available", return_value=False))
        self.enterContext(patch.object(torch.cuda, "manual_seed_all"))

    def test_same_seed_repeats_python_numpy_and_torch_random_values(self):
        seed_everything(42, deterministic=False)
        first = random.random(), np.random.random(), torch.rand(3)

        seed_everything(42, deterministic=False)
        repeated = random.random(), np.random.random(), torch.rand(3)

        self.assertEqual(repeated[:2], first[:2])
        torch.testing.assert_close(repeated[2], first[2], rtol=0, atol=0)

        seed_everything(123, deterministic=False)
        self.assertFalse(torch.equal(torch.rand(3), first[2]))

    def test_deterministic_mode_configures_torch(self):
        cudnn = torch.backends.cudnn
        self.addCleanup(setattr, cudnn, "benchmark", cudnn.benchmark)
        self.addCleanup(setattr, cudnn, "deterministic", cudnn.deterministic)
        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        cudnn.benchmark = True
        cudnn.deterministic = False
        torch.use_deterministic_algorithms(False)

        seed_everything(42, deterministic=True)

        self.assertFalse(cudnn.benchmark)
        self.assertTrue(cudnn.deterministic)
        self.assertTrue(torch.are_deterministic_algorithms_enabled())


class TestProfiler(unittest.TestCase):
    def test_cpu_reports_elapsed_seconds_and_no_vram(self):
        with (
            patch("src.utils.profiler.time.perf_counter", side_effect=[10.0, 10.25]),
            patch.object(torch.cuda, "synchronize") as synchronize,
        ):
            with profile_phase("cpu") as stats:
                self.assertEqual(stats["elapsed_sec"], 0.0)

        self.assertEqual(stats["elapsed_sec"], 0.25)
        self.assertIsNone(stats["peak_vram_mb"])
        synchronize.assert_not_called()

    def test_cuda_waits_for_work_before_stopping_timer_and_reading_peak(self):
        device = torch.device("cuda:1")
        events = Mock()
        events.clock.side_effect = [10.0, 10.5]
        events.read_peak.return_value = 3 * 1024**2

        with (
            patch("src.utils.profiler.time.perf_counter", events.clock),
            patch.object(torch.cuda, "synchronize", events.synchronize),
            patch.object(torch.cuda, "reset_peak_memory_stats", events.reset_peak),
            patch.object(torch.cuda, "max_memory_allocated", events.read_peak),
        ):
            with profile_phase(device) as stats:
                events.work()

        self.assertEqual(stats, {"elapsed_sec": 0.5, "peak_vram_mb": 3.0})
        self.assertEqual(
            events.mock_calls,
            [
                call.synchronize(device),
                call.reset_peak(device),
                call.clock(),
                call.work(),
                call.synchronize(device),
                call.clock(),
                call.read_peak(device),
            ],
        )

    def test_profiler_updates_elapsed_time_even_if_work_raises(self):
        with patch("src.utils.profiler.time.perf_counter", side_effect=[8.0, 8.125]):
            with self.assertRaisesRegex(RuntimeError, "phase failed"):
                with profile_phase() as stats:
                    raise RuntimeError("phase failed")

        self.assertEqual(stats["elapsed_sec"], 0.125)


class TestResultIO(unittest.TestCase):
    def test_predictions_jsonl_stores_one_utf8_object_per_line(self):
        rows = [
            {"id": "clip_01", "ref": "xin chào", "hyp": "xin chào", "infer_ms": 12.4},
            {"id": "clip_02", "ref": "cảm ơn", "hyp": "", "infer_ms": 16.0},
        ]

        with TemporaryDirectory() as folder:
            path = Path(folder) / "run" / "predictions_test.jsonl"
            write_jsonl(path, iter(rows))

            text = path.read_text(encoding="utf-8")
            self.assertIn("xin chào", text)
            self.assertEqual(len(text.splitlines()), 2)
            self.assertEqual([json.loads(line) for line in text.splitlines()], rows)
            self.assertEqual(read_jsonl(path), rows)

    def test_resource_json_preserves_metrics_and_missing_values(self):
        resource = {
            "preprocess_sec": 2.25,
            "train_sec": 14.0,
            "infer_sec": 0.5,
            "peak_vram_mb": None,
            "params": 1024,
        }

        with TemporaryDirectory() as folder:
            path = Path(folder) / "run" / "resource.json"
            write_json(path, resource)

            self.assertIn('"peak_vram_mb": null', path.read_text(encoding="utf-8"))
            self.assertEqual(read_json(path), resource)

    def test_predictions_reader_raises_for_a_malformed_row(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "predictions_val.jsonl"
            path.write_text('{"id": "clip_01"}\n{bad row}\n', encoding="utf-8")

            with self.assertRaises(json.JSONDecodeError):
                read_jsonl(path)


if __name__ == "__main__":
    unittest.main()
