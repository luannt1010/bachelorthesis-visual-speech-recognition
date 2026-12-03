import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from scripts import aggregate_benchmark, run_multiseed
from scripts.evaluate import main as evaluate_cli_main
from src.eval.metrics import (
    compute_cer,
    compute_corpus_metrics,
    compute_wer,
    levenshtein_alignment,
    normalize_text,
)
from src.utils.io import read_json, read_jsonl, write_json, write_jsonl


class TestEvalMetricsAndScript(unittest.TestCase):
    def test_normalize_text_preserves_vietnamese_diacritics_and_nfc(self):
        nfd = "  Xin   CHA\u0300O,  Vie\u0323\u0302t   Nam!  "
        self.assertEqual(normalize_text(nfd), "xin chào việt nam")
        self.assertEqual(normalize_text(nfd, strip_punctuation=False), "xin chào, việt nam!")
        self.assertEqual(
            normalize_text("Độc Lập - Tự Do - Hạnh Phúc"),
            "độc lập tự do hạnh phúc",
        )
        self.assertEqual(normalize_text("It's fine."), "its fine")

    def test_levenshtein_and_wer_cer_exact_counts(self):
        # 1 substitution ("cat"->"dog"), 1 deletion ("the"), 1 insertion ("very") -> N=4, WER=3/4
        counts = levenshtein_alignment(
            ["the", "quick", "brown", "cat"],
            ["quick", "very", "brown", "dog"],
        )
        self.assertEqual(counts.substitutions, 1)
        self.assertEqual(counts.deletions, 1)
        self.assertEqual(counts.insertions, 1)
        self.assertEqual(counts.edits, 3)
        self.assertEqual(counts.ref_length, 4)

        wer_res = compute_wer(["the quick brown cat"], ["quick very brown dog"])
        self.assertAlmostEqual(wer_res["wer"], 0.75)
        self.assertEqual((wer_res["s"], wer_res["d"], wer_res["i"], wer_res["n"]), (1, 1, 1, 4))

        # Tiếng Việt sai dấu phải bị tính lỗi cả WER lẫn CER.
        vi_wer = compute_wer(["xin chào việt nam"], ["xin chao việt nam"])
        vi_cer = compute_cer(["xin chào việt nam"], ["xin chao việt nam"])
        self.assertAlmostEqual(vi_wer["wer"], 0.25)
        self.assertEqual(vi_wer["s"], 1)
        self.assertAlmostEqual(vi_cer["cer"], 1 / len("xin chào việt nam"))
        self.assertEqual(vi_cer["s"], 1)

        # NFD vs NFC tương đương nhau không bị tính lỗi.
        self.assertEqual(compute_wer(["Vie\u0323\u0302t Nam"], ["Việt Nam"])["wer"], 0.0)
        self.assertEqual(compute_cer(["Vie\u0323\u0302t Nam"], ["Việt Nam"])["cer"], 0.0)

    def test_empty_hyp_is_never_skipped_and_malformed_rows_fail_loudly(self):
        records = [
            {"id": "c1", "ref": "xin chào", "hyp": "xin chào"},
            {"id": "c2", "ref": "việt nam ơi", "hyp": ""},
        ]
        summary, sample_rows = compute_corpus_metrics(records)
        # c1: 2 words, 0 errors; c2: 3 words, 3 deletions -> total N=5, D=3, WER=0.6
        self.assertEqual(summary["n_samples"], 2)
        self.assertEqual(summary["n_empty_hyp"], 1)
        self.assertEqual((summary["s"], summary["d"], summary["i"], summary["n"]), (0, 3, 0, 5))
        self.assertAlmostEqual(summary["wer"], 0.6)
        self.assertEqual(sample_rows[1]["category"], "empty_hyp")
        self.assertEqual(sample_rows[1]["d"], 3)

        # Dự đoán thiếu khóa hoặc null phải raise lỗi, không bỏ qua âm thầm.
        with self.assertRaises(TypeError):
            compute_corpus_metrics([{"id": "bad", "ref": "hello", "hyp": None}])
        with self.assertRaises(ValueError):
            compute_corpus_metrics([{"id": "bad", "ref": "hello"}])
        with self.assertRaises(ValueError):
            compute_corpus_metrics([])

    def test_evaluate_cli_writes_compatible_reports_for_aggregate_benchmark(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            runs_dir = root / "runs" / "benchmark_5h"
            run_dir = runs_dir / "b0_gru_seed42"
            run_dir.mkdir(parents=True)

            train_manifest = root / "train_5h.tsv"
            train_manifest.write_text("id\tduration_sec\nt1\t18000\n", encoding="utf-8")

            (run_dir / "config.yaml").write_text(
                yaml.safe_dump(
                    {
                        "experiment": {
                            "name": "b0_gru",
                            "seed": 42,
                            "init_source": "scratch",
                        },
                        "data": {
                            "train_manifest": str(train_manifest),
                            "val_manifest": str(root / "val.tsv"),
                            "test_manifest": str(root / "test.tsv"),
                        },
                        "model": {"decoder": {"cell_type": "gru"}},
                    }
                ),
                encoding="utf-8",
            )
            write_json(
                run_dir / "resource.json",
                {
                    "peak_vram_mb": None,
                    "train_sec": 12.5,
                    "preprocess_sec": 1.2,
                    "infer_sec": 0.4,
                    "params": 1000,
                },
            )
            val_preds = run_dir / "predictions_val.jsonl"
            write_jsonl(
                val_preds,
                [
                    {"id": "val/01", "ref": "Xin chào Việt Nam", "hyp": "xin chào việt nam", "infer_ms": 20.0},
                    {"id": "val/02", "ref": "Hà Nội mùa thu", "hyp": "hà noi mùa", "infer_ms": 25.0},
                    {"id": "val/03", "ref": "hello world", "hyp": "", "infer_ms": 15.0},
                ],
            )
            eval_out = run_dir / "eval" / "val"
            report = evaluate_cli_main(
                ["--predictions", str(val_preds), "--out-dir", str(eval_out)]
            )

            self.assertTrue((eval_out / "eval_report.json").is_file())
            self.assertTrue((eval_out / "error_samples.jsonl").is_file())

            loaded_report = read_json(eval_out / "eval_report.json")
            self.assertEqual(loaded_report["split"], "val")
            # N = 4 + 4 + 2 = 10; errors: val/02 has 1 sub + 1 del = 2, val/03 has 2 del = 2 -> 4/10
            self.assertEqual((loaded_report["s"], loaded_report["d"], loaded_report["i"]), (1, 3, 0))
            self.assertAlmostEqual(loaded_report["wer"], 0.4)
            self.assertAlmostEqual(loaded_report["wer"], report["wer"])

            error_samples = read_jsonl(eval_out / "error_samples.jsonl")
            self.assertEqual(len(error_samples), 3)
            self.assertEqual({row["category"] for row in error_samples}, {"correct", "error", "empty_hyp"})

            # Xác nhận scripts/aggregate_benchmark.py đọc trực tiếp eval_report.json vừa sinh ra.
            agg_eval = aggregate_benchmark._read_eval_report(run_dir, "val")
            self.assertAlmostEqual(agg_eval["wer"], loaded_report["wer"])
            self.assertAlmostEqual(agg_eval["cer"], loaded_report["cer"])
            self.assertEqual((agg_eval["s"], agg_eval["d"], agg_eval["i"]), (1, 3, 0))

            run_row = aggregate_benchmark.read_run(run_dir, "val")
            self.assertEqual(run_row["model"], "B0-G")
            self.assertEqual(run_row["n_clips"], 3)

            # Kiểm tra tích hợp trực tiếp qua run_multiseed.evaluate_job cho split test.
            test_preds = run_dir / "predictions_test.jsonl"
            write_jsonl(
                test_preds,
                [
                    {"id": "test/01", "ref": "xin chào", "hyp": "xin chào", "infer_ms": 18.0},
                ],
            )
            run_multiseed.evaluate_job(
                {"run_dir": run_dir},
                "test",
                [
                    sys.executable,
                    "-m",
                    "scripts.evaluate",
                    "--predictions",
                    "{predictions}",
                    "--out-dir",
                    "{out_dir}",
                ],
            )
            test_agg = aggregate_benchmark.read_run(run_dir, "test")
            self.assertEqual(test_agg["wer"], 0.0)
            self.assertEqual(test_agg["cer"], 0.0)
            self.assertEqual((test_agg["s"], test_agg["d"], test_agg["i"]), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
