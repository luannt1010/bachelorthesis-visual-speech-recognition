import csv
import io
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from scripts import aggregate_benchmark, run_multiseed
from src.utils.io import read_json, write_json, write_jsonl


def write_yaml(path, data):
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


class TestBenchmark(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(prefix="t3-6 benchmark ")
        self.addCleanup(folder.cleanup)
        stdout_patch = patch.object(sys, "stdout", new_callable=io.StringIO)
        self.stdout = stdout_patch.start()
        self.addCleanup(stdout_patch.stop)
        self.root = Path(folder.name).resolve()
        self.runs_dir = self.root / "runs"
        self.manifests = {
            "train_manifest": str(self.root / "train_5h.tsv"),
            "val_manifest": str(self.root / "val.tsv"),
            "test_manifest": str(self.root / "test.tsv"),
        }
        Path(self.manifests["train_manifest"]).write_text(
            "id\tduration_sec\ntrain/01\t9000\ntrain/02\t9000\n", encoding="utf-8"
        )
        Path(self.manifests["val_manifest"]).touch()
        Path(self.manifests["test_manifest"]).touch()
        vocab = self.root / "vocab.json"
        encoder = self.root / "ssl_encoder.pt"
        vocab.touch()
        encoder.touch()

        self.configs = {model: self.root / f"{model}.yaml" for model in run_multiseed.MODELS}
        model_sections = {
            "b0_gru": {"decoder": {"cell_type": "gru"}},
            "b0_lstm": {"decoder": {"cell_type": "lstm"}},
            "p0": {"encoder": {"type": "conformer"}, "decoder": {"cell_type": "gru"}},
            "p1": {"frontend": {"type": "video_vit"}, "encoder": {"type": "conformer"},
                   "decoder": {"cell_type": "gru"}},
        }
        for model, section in model_sections.items():
            write_yaml(self.configs[model], {
                "experiment": {"name": model, "seed": 7, "init_source": "scratch"},
                "data": {"vocab_path": str(vocab), "train_manifest": "unused_train_1h.tsv"},
                "model": section,
            })
        write_yaml(self.configs["b1"], {
            "seed": 7,
            "encoder_checkpoint": str(encoder),
            "pretraining_data": "LRS3",
            "fairseq_recipe": "base_lrs3_30h",
        })
        self.jobs = run_multiseed.build_jobs(
            self.configs, [42, 43], self.runs_dir, self.manifests, "python-b0", "python-b1"
        )

    def launcher_args(self):
        args = ["run_multiseed", "--seeds", "42", "43", "--runs-dir", str(self.runs_dir)]
        for model, path in self.configs.items():
            args.extend([f"--{model.replace('_', '-')}-config", str(path)])
        for name, path in self.manifests.items():
            args.extend([f"--{name.replace('_', '-')}", path])
        return args

    def write_run(self, job, wer=0.4, peak_vram_mb=None, val_ref="world", reverse=False):
        run_dir = job["run_dir"]
        run_dir.mkdir(parents=True)
        write_yaml(run_dir / "config.yaml", job["config"])
        write_json(run_dir / "resource.json", {
            "peak_vram_mb": peak_vram_mb, "train_sec": 10, "preprocess_sec": None,
            "infer_sec": 7, "params": 123,
        })
        for split in ("val", "test"):
            records = [
                {"id": f"{split}/01", "ref": "hello", "hyp": "hello", "infer_ms": 20},
                {"id": f"{split}/02", "ref": val_ref if split == "val" else "goodbye", "hyp": "", "infer_ms": 40},
            ]
            if reverse:
                records.reverse()
            write_jsonl(run_dir / f"predictions_{split}.jsonl", records)
        write_json(run_dir / "eval" / "val" / "eval_report.json", {
            "split": "val", "wer": wer, "cer": 0.25, "S": 1, "D": 2, "I": 3,
        })
        write_json(run_dir / "eval" / "test" / "eval_report.json", {
            "split": "test", "WER": 0.8, "CER": 0.6,
            "word_errors": {"substitutions": 3, "deletions": 4, "insertions": 5},
        })
        return run_dir

    def test_build_jobs_uses_common_manifests_and_runner_specific_seeds(self):
        self.assertEqual([(job["model"], job["seed"]) for job in self.jobs], [
            ("b0_gru", 42), ("b0_gru", 43), ("b0_lstm", 42), ("b0_lstm", 43),
            ("p0", 42), ("p0", 43), ("p1", 42), ("p1", 43), ("b1", 42), ("b1", 43),
        ])
        self.assertEqual(len({job["run_dir"] for job in self.jobs}), 10)
        for job in self.jobs:
            config = job["config"]
            if job["model"] == "b1":
                self.assertEqual(job["command"][:3], ["python-b1", "-m", "scripts.finetune_b1"])
                self.assertEqual(job["command"][-2:], ["--out_dir", str(job["run_dir"])])
                self.assertEqual(config["seed"], job["seed"])
                data = config
            else:
                self.assertEqual(job["command"][:3], ["python-b0", "-m", "scripts.train_b0"])
                self.assertEqual(job["command"][-4:], ["--seed", str(job["seed"]), "--runs-dir", str(self.runs_dir)])
                self.assertEqual(config["experiment"]["seed"], job["seed"])
                data = config["data"]
            self.assertEqual({key: data[key] for key in self.manifests}, self.manifests)
        self.assertEqual(yaml.safe_load(self.configs["b1"].read_text(encoding="utf-8"))["seed"], 7)

    def test_cli_dry_run_neither_launches_training_nor_creates_run_dir(self):
        args = self.launcher_args() + ["--dry-run", "--b0-python", "python-b0", "--b1-python", "python-b1"]
        with patch.object(sys, "argv", args), patch.object(run_multiseed.subprocess, "run") as launch:
            run_multiseed.main()

        launch.assert_not_called()
        self.assertFalse(self.runs_dir.exists())
        self.assertEqual(self.stdout.getvalue().count("-m scripts.train_b0"), 4)
        self.assertEqual(self.stdout.getvalue().count("-m scripts.finetune_b1"), 2)

    def test_run_job_writes_config_and_refuses_to_overwrite_a_run(self):
        job = self.jobs[0]

        def train(command, *, cwd, check):
            self.assertEqual(command, job["command"])
            self.assertEqual(cwd, run_multiseed.ROOT)
            self.assertTrue(check)
            saved = yaml.safe_load(job["config_path"].read_text(encoding="utf-8"))
            self.assertEqual(saved, job["config"])
            self.write_run(job)

        with patch.object(run_multiseed.subprocess, "run", side_effect=train) as launch:
            run_multiseed.run_job(job)
            with self.assertRaisesRegex(FileExistsError, "Run already exists"):
                run_multiseed.run_job(job)
        launch.assert_called_once()
        self.assertFalse(job["config_path"].with_suffix(".lock").exists())
        self.assertEqual(read_json(job["run_dir"] / "resource.json")["params"], 123)

    def test_run_job_clears_lock_when_child_fails(self):
        job = self.jobs[0]
        failure = subprocess.CalledProcessError(2, job["command"])
        with (
            patch.object(run_multiseed.subprocess, "run", side_effect=failure),
            self.assertRaises(subprocess.CalledProcessError),
        ):
            run_multiseed.run_job(job)
        self.assertFalse(job["config_path"].with_suffix(".lock").exists())
        self.assertFalse(job["run_dir"].exists())

    def test_evaluator_failure_can_be_retried_and_reports_are_split(self):
        job = self.jobs[0]
        run_dir = job["run_dir"]
        for split in ("val", "test"):
            write_jsonl(run_dir / f"predictions_{split}.jsonl", [{"id": split, "ref": "hello", "hyp": "hello"}])

        failing = [sys.executable, "-c", "raise SystemExit(2)", "{predictions}", "{out_dir}"]
        with self.assertRaises(subprocess.CalledProcessError):
            run_multiseed.evaluate_job(job, "val", failing)
        self.assertEqual(list((run_dir / "eval").iterdir()), [])

        evaluator = [sys.executable, "-c", (
            "import json, sys\n"
            "from pathlib import Path\n"
            "predictions, out_dir = map(Path, sys.argv[1:])\n"
            "report = {'split': predictions.stem.split('_')[-1], 'wer': 0, 'cer': 0, 's': 0, 'd': 0, 'i': 0}\n"
            "(out_dir / 'eval_report.json').write_text(json.dumps(report), encoding='utf-8')\n"
        ), "{predictions}", "{out_dir}"]
        for split in ("val", "test"):
            run_multiseed.evaluate_job(job, split, evaluator)
            report = read_json(run_dir / "eval" / split / "eval_report.json")
            self.assertEqual(report["split"], split)
        run_multiseed.evaluate_job(job, "val", failing)
        self.assertEqual({path.name for path in (run_dir / "eval").iterdir()}, {"val", "test"})

    def test_aggregate_cli_writes_seed_rows_and_summary_for_each_split(self):
        for job in self.jobs:
            later_seed = job["seed"] == 43
            self.write_run(job, wer=0.5 if later_seed else 0.4, reverse=later_seed,
                           peak_vram_mb=128 if later_seed else None)

        for split in ("val", "test"):
            argv = ["aggregate_benchmark", "--runs-dir", str(self.runs_dir), "--split", split]
            with patch.object(sys, "argv", argv):
                aggregate_benchmark.main()

        with (self.runs_dir / "runs_val.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 10)
        self.assertEqual({row["model"] for row in rows}, {"B0-G", "B0-L", "P0-G", "P1-G", "B1"})
        self.assertEqual({row["train_hours"] for row in rows}, {"5.0"})
        self.assertEqual({float(row["infer_ms_mean"]) for row in rows}, {30.0})
        self.assertEqual({float(row["infer_sec"]) for row in rows}, {7.0})
        self.assertEqual({row["peak_vram_mb"] for row in rows}, {"", "128"})
        self.assertEqual({(row["s"], row["d"], row["i"]) for row in rows}, {("1", "2", "3")})
        self.assertEqual({row["pretraining_data"] for row in rows if row["model"] == "B1"}, {"LRS3"})
        val_md = (self.runs_dir / "summary_val.md").read_text(encoding="utf-8")
        self.assertEqual(val_md.count("0.4500 ± 0.0707"), 5)

        with (self.runs_dir / "runs_test.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual({row["split"] for row in rows}, {"test"})
        self.assertEqual({float(row["wer"]) for row in rows}, {0.8})
        self.assertEqual({(row["s"], row["d"], row["i"]) for row in rows}, {("3", "4", "5")})
        self.assertTrue((self.runs_dir / "summary_test.md").is_file())

    def test_summary_keeps_different_eval_refs_out_of_same_seed_group(self):
        first = aggregate_benchmark.read_run(self.write_run(self.jobs[0]), "val")
        second = aggregate_benchmark.read_run(self.write_run(self.jobs[1], val_ref="different"), "val")
        summary = aggregate_benchmark.summarize_runs([first, second])
        self.assertEqual(len(summary), 2)
        self.assertEqual([row["n_seeds"] for row in summary], [1, 1])
        with self.assertRaisesRegex(ValueError, "Duplicate seeds"):
            aggregate_benchmark.summarize_runs([first, first])

    def test_read_run_rejects_a_legacy_report_with_ambiguous_split(self):
        run_dir = self.write_run(self.jobs[0])
        report_path = run_dir / "eval" / "val" / "eval_report.json"
        report_path.unlink()
        legacy = run_dir / "eval_report.json"
        report = {"wer": 0.4, "cer": 0.2, "s": 1, "d": 0, "i": 0}
        write_json(legacy, report)
        with self.assertRaisesRegex(ValueError, "Ambiguous split"):
            aggregate_benchmark.read_run(run_dir, "val")
        write_json(legacy, dict(report, split="test"))
        with self.assertRaisesRegex(ValueError, "expected 'val'"):
            aggregate_benchmark.read_run(run_dir, "val")
        write_json(legacy, dict(report, split="val"))
        self.assertEqual(aggregate_benchmark.read_run(run_dir, "val")["wer"], 0.4)


class TestBenchmarkModelNames(unittest.TestCase):
    """_run_metadata phân loại theo frontend/encoder/cell/ctc/P2 (TASK_P2, TV3)."""

    def config(self, frontend="conv3d_2d", encoder="bigru", cell="gru", ctc=None, data=None, decode=None):
        cfg = {
            "experiment": {"name": "exp", "seed": 1, "init_source": "scratch"},
            "data": dict({"train_manifest": "data/manifests/train_5h.tsv",
                          "val_manifest": "data/manifests/val.tsv"}, **(data or {})),
            "model": {"frontend": {"type": frontend}, "encoder": {"type": encoder},
                      "decoder": {"cell_type": cell}},
            "train": {} if ctc is None else {"ctc_weight": ctc},
        }
        if decode is not None:
            cfg["decode"] = decode
        return cfg

    def test_model_names(self):
        cases = [
            (self.config(), "B0-G"),
            (self.config(cell="LSTM"), "B0-L"),
            (self.config(frontend="resnet18_3d_2d"), "B0-G"),
            (self.config(encoder="conformer"), "P0-G"),
            (self.config(encoder="conformer", cell="lstm"), "P0-L"),
            (self.config(frontend="video_vit", encoder="conformer"), "P1-G"),
            (self.config(ctc=0.3), "B0-G+CTC"),
            (self.config(encoder="conformer", ctc=1.0), "P0-G+CTC-only"),
            (self.config(ctc=0.0), "B0-G"),
            (self.config(data={"preprocess": "p2"}), "B0-G+P2"),
            (self.config(data={"train_manifest": "data/manifests/train_5h_p2.tsv"}), "B0-G+P2"),
            (self.config(data={"roi_dir": "data/processed/roi_p2/vicocktail"}), "B0-G+P2"),
        ]
        for cfg, expected in cases:
            with self.subTest(expected=expected, cfg=cfg["model"]):
                self.assertEqual(aggregate_benchmark._run_metadata(cfg, "val")["model"], expected)

    def test_repo_configs_get_distinct_names(self):
        expected = {
            "b0_gru": "B0-G", "b0_lstm": "B0-L", "p2_gru": "B0-G+R18+CTC", "p2_lstm": "B0-L+R18+CTC",
            "p2_gru_location": "B0-G+R18+CTC", "p0_conformer": "P0-G+R18+CTC", "p1_vit_conformer": "P1-G+CTC",
        }
        for name, model in expected.items():
            with self.subTest(config=name):
                cfg = yaml.safe_load((run_multiseed.ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))
                self.assertEqual(aggregate_benchmark._run_metadata(cfg, "val")["model"], model)

    def test_pretraining_and_modalities_are_explicit(self):
        meta = aggregate_benchmark._run_metadata
        fields = ("pretraining_data", *aggregate_benchmark.MODALITY_FIELDS)
        scratch = meta(self.config(frontend="video_vit", encoder="conformer"), "val")
        self.assertEqual([scratch[f] for f in fields], ["", "none", "visual_only", "visual_only"])

        cfg = self.config(frontend="video_vit", encoder="conformer")
        cfg["model"]["frontend"]["pretrained_name"] = "vit_tiny_patch16_224"
        row = meta(cfg, "val")
        self.assertEqual([row[f] for f in fields], ["vit_tiny_patch16_224", "image", "visual_only", "visual_only"])
        cfg["experiment"]["pretraining_data"] = "ImageNet-21k"
        self.assertEqual(meta(cfg, "val")["pretraining_data"], "ImageNet-21k")

        b1 = meta({"encoder_checkpoint": "ssl.pt", "fairseq_recipe": "r", "seed": 1, "train_manifest": "t",
                   "val_manifest": "v", "pretraining_data": "LRS3"}, "val")
        self.assertEqual([b1[f] for f in fields], ["LRS3", "audio_visual", "visual_only", "visual_only"])

    def test_decode_column(self):
        meta = aggregate_benchmark._run_metadata
        self.assertEqual(meta(self.config(), "val")["decode"], "greedy")
        self.assertEqual(meta(self.config(ctc=1.0), "val")["decode"], "ctc_greedy")
        beam = {"method": "beam", "beam_size": 5, "ctc_weight": 0.3}
        self.assertEqual(meta(self.config(decode=beam), "val")["decode"], "beam5+ctc0.3")
        self.assertEqual(meta(self.config(decode=dict(beam, ctc_weight=0)), "val")["decode"], "beam5")

    def test_unknown_combination_is_rejected(self):
        with self.assertRaises(ValueError):
            aggregate_benchmark._run_metadata(self.config(encoder="transformer"), "val")
        with self.assertRaises(ValueError):
            aggregate_benchmark._run_metadata(self.config(cell="rnn"), "val")

    def test_multiseed_rejects_a_config_under_the_wrong_model(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / "p0.yaml"
            vocab = root / "vocab.json"
            vocab.touch()
            write_yaml(config, dict(self.config(encoder="conformer"), data={"vocab_path": str(vocab)}))
            manifests = {name: str(root / f"{name}.tsv") for name in ("train_manifest", "val_manifest", "test_manifest")}
            with self.assertRaisesRegex(ValueError, "does not match b0_gru"):
                run_multiseed.build_jobs({"b0_gru": config}, [1], root / "runs", manifests, "py", "py")
            jobs = run_multiseed.build_jobs({"p0": config}, [1, 2], root / "runs", manifests, "py", "py")
            self.assertEqual([job["run_dir"].name for job in jobs], ["exp_seed1", "exp_seed2"])


if __name__ == "__main__":
    unittest.main()
