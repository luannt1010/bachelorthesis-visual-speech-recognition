import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from scripts import aggregate_benchmark, run_multiseed
from scripts.evaluate import evaluate_predictions
from scripts.evaluate import main as evaluate_cli_main
from src.eval.metrics import (
    compute_cer,
    compute_corpus_metrics,
    compute_length_ratio,
    compute_repetition_rate,
    compute_vietnamese_diacritic_metrics,
    compute_wer,
    levenshtein_alignment,
    normalize_text,
    strip_all_vietnamese_diacritics,
    strip_vietnamese_tones,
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

    def test_normalize_text_collapse_whitespace_flag(self):
        nfd = "  Xin   CHA\u0300O,  Vie\u0323\u0302t   Nam!  "
        self.assertEqual(
            normalize_text(nfd, collapse_whitespace=False),
            "  xin   chào   việt   nam   ",
        )
        self.assertEqual(
            normalize_text(nfd, strip_punctuation=False, collapse_whitespace=False),
            "  xin   chào,  việt   nam!  ",
        )
        self.assertEqual(
            normalize_text(
                "  Xin   CHA\u0300O  ",
                lowercase=False,
                strip_punctuation=False,
                collapse_whitespace=False,
            ),
            "  Xin   CHÀO  ",
        )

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

    def test_aggregate_rejects_mismatched_normalization_within_group(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            runs_dir = root / "runs" / "benchmark_5h"
            train_manifest = root / "train_5h.tsv"
            train_manifest.write_text("id\tduration_sec\nt1\t18000\n", encoding="utf-8")

            preds = [{"id": "val/01", "ref": "Hello World", "hyp": "hello world", "infer_ms": 12.0}]
            run_rows = []
            for seed, extra_flags in ((42, []), (43, ["--preserve-case"])):
                run_dir = runs_dir / f"b0_gru_seed{seed}"
                run_dir.mkdir(parents=True)
                (run_dir / "config.yaml").write_text(
                    yaml.safe_dump(
                        {
                            "experiment": {"name": "b0_gru", "seed": seed, "init_source": "scratch"},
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
                        "train_sec": 10.0,
                        "preprocess_sec": 0.5,
                        "infer_sec": 0.2,
                        "params": 500,
                    },
                )
                pred_path = run_dir / "predictions_val.jsonl"
                write_jsonl(pred_path, preds)
                out_dir = run_dir / "eval" / "val"
                report = evaluate_cli_main(
                    ["--predictions", str(pred_path), "--out-dir", str(out_dir), *extra_flags]
                )
                self.assertEqual(
                    set(report["normalization"].keys()),
                    {"unicode_normalization", "preserve_diacritics", "lowercase", "strip_punctuation"},
                )
                run_rows.append(aggregate_benchmark.read_run(run_dir, "val"))

            self.assertEqual(run_rows[0]["wer"], 0.0)
            self.assertEqual(run_rows[1]["wer"], 1.0)
            with self.assertRaisesRegex(ValueError, "Inconsistent normalization"):
                aggregate_benchmark.summarize_runs(run_rows)

            with (
                self.assertRaisesRegex(ValueError, "Inconsistent normalization"),
                patch.object(
                    sys,
                    "argv",
                    ["aggregate_benchmark", "--runs-dir", str(runs_dir), "--split", "val"],
                ),
            ):
                aggregate_benchmark.main()

    def test_evaluate_rejects_split_mismatch_without_overwriting_val(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            run_dir = root / "b0_gru_seed42"
            run_dir.mkdir(parents=True)
            test_preds = run_dir / "predictions_test.jsonl"
            write_jsonl(test_preds, [{"id": "test/01", "ref": "xin chào", "hyp": "xin chào"}])

            val_eval_dir = run_dir / "eval" / "val"
            sentinel_path = val_eval_dir / "eval_report.json"
            sentinel = {"split": "val", "wer": 0.123, "cer": 0.05, "s": 1, "d": 0, "i": 0}
            write_json(sentinel_path, sentinel)

            with self.assertRaisesRegex(ValueError, "Split mismatch"):
                evaluate_predictions(test_preds, out_dir=val_eval_dir, split="val")
            with self.assertRaisesRegex(ValueError, "Split mismatch"):
                evaluate_cli_main(["--predictions", str(test_preds), "--split", "val"])
            self.assertEqual(read_json(sentinel_path), sentinel)

            # Kiểm tra thêm khi eval/val chưa tồn tại thì không tự tạo thư mục rỗng.
            fresh_dir = root / "fresh_run"
            fresh_preds = fresh_dir / "predictions_test.jsonl"
            write_jsonl(fresh_preds, [{"id": "test/01", "ref": "hello", "hyp": "hello"}])
            with self.assertRaisesRegex(ValueError, "Split mismatch"):
                evaluate_cli_main(["--predictions", str(fresh_preds), "--split", "val"])
            self.assertFalse((fresh_dir / "eval" / "val").exists())

            # Tên file tùy ý không theo mẫu predictions_<split> vẫn cho phép truyền --split.
            custom_preds = fresh_dir / "custom_preds.jsonl"
            write_jsonl(custom_preds, [{"id": "val/01", "ref": "hello", "hyp": "hello"}])
            custom_report = evaluate_cli_main(
                ["--predictions", str(custom_preds), "--split", "val", "--out-dir", str(fresh_dir / "custom_eval")]
            )
            self.assertEqual(custom_report["split"], "val")

    def test_aggregate_eval_set_hash_matches_between_nfc_b0_and_nfd_b1(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            train_manifest = root / "train_5h.tsv"
            train_manifest.write_text("id\tduration_sec\nt1\t18000\n", encoding="utf-8")
            val_manifest = root / "val.tsv"
            test_manifest = root / "test.tsv"
            val_manifest.touch()
            test_manifest.touch()

            b0_dir = root / "b0_gru_seed42"
            b0_dir.mkdir()
            (b0_dir / "config.yaml").write_text(
                yaml.safe_dump(
                    {
                        "experiment": {"name": "b0_gru", "seed": 42, "init_source": "scratch"},
                        "data": {
                            "train_manifest": str(train_manifest),
                            "val_manifest": str(val_manifest),
                            "test_manifest": str(test_manifest),
                        },
                        "model": {"decoder": {"cell_type": "gru"}},
                    }
                ),
                encoding="utf-8",
            )
            write_json(
                b0_dir / "resource.json",
                {"peak_vram_mb": None, "train_sec": 10.0, "preprocess_sec": 1.0, "infer_sec": 0.2, "params": 100},
            )
            b0_preds = b0_dir / "predictions_val.jsonl"
            write_jsonl(
                b0_preds,
                [{"id": "val/01", "ref": "Xin chào Việt Nam", "hyp": "xin chào việt nam", "infer_ms": 15.0}],
            )
            evaluate_cli_main(["--predictions", str(b0_preds), "--out-dir", str(b0_dir / "eval" / "val")])

            b1_dir = root / "b1_finetune_seed42"
            b1_dir.mkdir()
            (b1_dir / "config.yaml").write_text(
                yaml.safe_dump(
                    {
                        "seed": 42,
                        "encoder_checkpoint": "checkpoints/base_lrs3_iter5.pt",
                        "pretraining_data": "LRS3",
                        "fairseq_recipe": "base_lrs3_30h",
                        "train_manifest": str(train_manifest),
                        "val_manifest": str(val_manifest),
                        "test_manifest": str(test_manifest),
                    }
                ),
                encoding="utf-8",
            )
            write_json(
                b1_dir / "resource.json",
                {"peak_vram_mb": None, "train_sec": 20.0, "preprocess_sec": 2.0, "infer_sec": 0.3, "params": 200},
            )
            b1_preds = b1_dir / "predictions_val.jsonl"
            write_jsonl(
                b1_preds,
                [
                    {
                        "id": "val/01",
                        "ref": "  Xin cha\u0300o Vie\u0323\u0302t Nam  ",
                        "hyp": "xin chào việt nam",
                        "infer_ms": 22.0,
                    }
                ],
            )
            evaluate_cli_main(["--predictions", str(b1_preds), "--out-dir", str(b1_dir / "eval" / "val")])

            b0_row = aggregate_benchmark.read_run(b0_dir, "val")
            b1_row = aggregate_benchmark.read_run(b1_dir, "val")
            self.assertEqual(b0_row["eval_set"], b1_row["eval_set"])

    def test_repetition_rate_and_length_ratio_metrics(self):
        clean_preds = [
            "xin chào việt nam hôm nay trời đẹp",
            "tôi thấy cái này và cái kia khác nhau",
        ]
        clean_rep = compute_repetition_rate(clean_preds)
        self.assertEqual(clean_rep["repetition_rate"], 0.0)
        self.assertEqual(clean_rep["repeated_token_ratio"], 0.0)

        hallucinated = [
            "xin xin xin",  # unigram repeat
            "nhà nước nhà nước",  # bigram repeat
            "tôi không biết tôi không biết",  # trigram repeat
            "câu bình thường hoàn toàn sạch",
        ]
        rep = compute_repetition_rate(hallucinated)
        self.assertAlmostEqual(rep["repetition_rate"], 0.75)
        self.assertGreater(rep["repeated_token_ratio"], 0.3)

        lr = compute_length_ratio(
            ["xin chào bạn", "hà nội"],
            ["xin chào bạn ơi ơi", "hà"],
        )
        # pred words = 5 + 1 = 6, ref words = 3 + 2 = 5 -> 6/5 = 1.2
        self.assertAlmostEqual(lr["len_ratio"], 1.2)
        self.assertGreater(lr["char_len_ratio"], 1.0)
        zero_lr = compute_length_ratio(["", ""], ["", ""])
        self.assertEqual(zero_lr["len_ratio"], 0.0)
        self.assertEqual(zero_lr["char_len_ratio"], 0.0)

    def test_vietnamese_tone_and_diacritic_stripping_and_error_decomposition(self):
        # CHỈ loại bỏ 5 dấu thanh; giữ nguyên tuyệt đối ă, â, ê, ô, ơ, ư, đ.
        sample = "ă ằ ắ ẳ ẵ ặ â ầ ấ ẩ ẫ ậ ê ề ế ể ễ ệ ô ồ ố ổ ỗ ộ ơ ờ ớ ở ỡ ợ ư ừ ứ ử ữ ự đ"
        stripped_tones = strip_vietnamese_tones(sample)
        for ch in ("ă", "â", "ê", "ô", "ơ", "ư", "đ"):
            self.assertIn(ch, stripped_tones)
        self.assertEqual(
            set(stripped_tones.split()),
            {"ă", "â", "ê", "ô", "ơ", "ư", "đ"},
        )
        # NFD decomposed input also stays NFC without losing vowel/đ marks.
        self.assertEqual(strip_vietnamese_tones("Vie\u0323\u0302t Đă\u0301k"), "Viêt Đăk")
        self.assertEqual(strip_all_vietnamese_diacritics("Việt Đắk ươ"), "Viet Dak uo")

        # Kiểm chứng tone_error_rate căn chỉnh mức từ, không đánh lộn lỗi phụ âm/vần.
        # Pair 1: "xin chào bạn" vs "xin chao bạn" -> 3 base matches ("xin","chao","ban"), 1 tone error ("chào"->"chao")
        # Pair 2: "đường phố" vs "phương phố" -> "đường" vs "phương" không khớp phần nền -> chỉ "phố" khớp (0 lỗi thanh)
        diac = compute_vietnamese_diacritic_metrics(
            ["xin chào bạn", "đường phố"],
            ["xin chao bạn", "phương phố"],
        )
        self.assertEqual(diac["matched_base_words"], 4)
        self.assertEqual(diac["tone_errors"], 1)
        self.assertAlmostEqual(diac["tone_error_rate"], 0.25)
        self.assertGreater(diac["tone_cer_delta"], 0.0)
        self.assertGreaterEqual(diac["diacritic_cer_delta"], diac["tone_cer_delta"])

        # Tích hợp đầy đủ vào compute_corpus_metrics & eval_report.json mà không mất khóa cũ.
        summary, _ = compute_corpus_metrics(
            [
                {"id": "c1", "ref": "xin chào việt nam", "hyp": "xin chao việt nam"},
                {"id": "c2", "ref": "hà nội đẹp", "hyp": "hà nội hà nội"},
            ]
        )
        for key in (
            "wer",
            "cer",
            "s",
            "d",
            "i",
            "n",
            "word_errors",
            "char_errors",
            "repetition_rate",
            "repeated_token_ratio",
            "len_ratio",
            "char_len_ratio",
            "base_char_cer",
            "tone_cer_delta",
            "no_diacritic_cer",
            "diacritic_cer_delta",
            "tone_error_rate",
        ):
            self.assertIn(key, summary)
        self.assertAlmostEqual(summary["repetition_rate"], 0.5)
        self.assertGreater(summary["tone_error_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
