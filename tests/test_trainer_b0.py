from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from scripts.train_b0 import main as train_b0_main
from src.models.vsr_seq2seq import build_vsr_seq2seq
from src.train.config_io import _fallback_dump_yaml, _fallback_load_yaml, load_yaml
from src.train.trainer import TrainConfig, VSRTrainer, build_dummy_dataloader
from src.utils.io import read_json, read_jsonl
from src.utils.seed import seed_everything


REPO_ROOT = Path(__file__).resolve().parents[1]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
VOCAB_SIZE = 12


def tiny_b0_cfg(cell_type: str = "gru") -> dict:
    return {
        "frontend": {
            "type": "conv3d_2d",
            "in_channels": 1,
            "stem_channels": 8,
            "stage_channels": [8, 16],
            "out_dim": 16,
            "temporal_kernel": 3,
            "temporal_stride": 1,
        },
        "encoder": {
            "type": "bigru",
            "hidden_size": 8,
            "num_layers": 2,
            "dropout": 0.0,
        },
        "decoder": {
            "type": "rnn",
            "cell_type": cell_type,
            "hidden_dim": 16,
            "embed_dim": 8,
            "num_layers": 2,
            "decoder_dropout": 0.0,
        },
    }


class TestConfigAndTrainerB0(unittest.TestCase):
    def test_yaml_configs_match_fallback_parser_and_keep_b0_parity(self):
        gru_path = REPO_ROOT / "configs" / "b0_gru.yaml"
        lstm_path = REPO_ROOT / "configs" / "b0_lstm.yaml"

        gru_cfg = load_yaml(gru_path)
        lstm_cfg = load_yaml(lstm_path)

        # Kiểm tra bộ parser dự phòng cho kết quả y hệt PyYAML.
        self.assertEqual(
            _fallback_load_yaml(gru_path.read_text(encoding="utf-8")), gru_cfg
        )
        self.assertEqual(
            _fallback_load_yaml(_fallback_dump_yaml(gru_cfg)), gru_cfg
        )

        # B0-G và B0-L phải giữ nguyên dữ liệu, frontend, encoder, hyperparams; chỉ khác cell_type & tên.
        self.assertEqual(gru_cfg["data"], lstm_cfg["data"])
        self.assertEqual(gru_cfg["train"], lstm_cfg["train"])
        self.assertEqual(gru_cfg["model"]["frontend"], lstm_cfg["model"]["frontend"])
        self.assertEqual(gru_cfg["model"]["encoder"], lstm_cfg["model"]["encoder"])
        self.assertEqual(gru_cfg["model"]["decoder"]["cell_type"], "gru")
        self.assertEqual(lstm_cfg["model"]["decoder"]["cell_type"], "lstm")

    def test_trainer_reduces_loss_on_dummy_batch_and_writes_all_artifacts(self):
        seed_everything(42, deterministic=False)
        model_cfg = tiny_b0_cfg("gru")
        model_cfg["use_ctc"] = True
        model = build_vsr_seq2seq(
            model_cfg,
            vocab_size=VOCAB_SIZE,
            pad_id=PAD_ID,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
        )
        train_loader = build_dummy_dataloader(
            num_samples=3,
            batch_size=1,
            min_frames=4,
            max_frames=6,
            roi_size=32,
            vocab_size=VOCAB_SIZE,
            pad_id=PAD_ID,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
            max_target_len=4,
            seed=42,
        )
        val_loader = build_dummy_dataloader(
            num_samples=2,
            batch_size=1,
            min_frames=4,
            max_frames=5,
            roi_size=32,
            vocab_size=VOCAB_SIZE,
            pad_id=PAD_ID,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
            max_target_len=4,
            seed=43,
        )

        with TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "b0_gru_seed42"
            full_cfg = {
                "experiment": {"name": "b0_gru", "seed": 42},
                "model": tiny_b0_cfg("gru"),
            }
            trainer = VSRTrainer(
                model=model,
                pad_id=PAD_ID,
                bos_id=BOS_ID,
                eos_id=EOS_ID,
                run_dir=run_dir,
                train_cfg=TrainConfig(
                    epochs=6,
                    lr=1e-2,
                    weight_decay=0.0,
                    grad_accum_steps=2,
                    grad_clip_norm=5.0,
                    use_amp=True,
                    max_decode_len=8,
                    device="cpu",
                ),
                full_config=full_cfg,
            )

            summary = trainer.fit(
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=val_loader,
                preprocess_sec=0.5,
            )

            losses = [entry["train_loss"] for entry in summary["history"]]
            self.assertLess(losses[-1], losses[0])

            # Kiểm tra đầy đủ artifact chuẩn mục 1.3.
            self.assertTrue((run_dir / "config.yaml").exists())
            self.assertTrue((run_dir / "best.pt").exists())
            self.assertTrue((run_dir / "predictions_val.jsonl").exists())
            self.assertTrue((run_dir / "predictions_test.jsonl").exists())
            self.assertTrue((run_dir / "resource.json").exists())

            ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
            self.assertIn("model_state_dict", ckpt)
            self.assertEqual(ckpt["epoch"], summary["best_epoch"])

            preds_test = read_jsonl(run_dir / "predictions_test.jsonl")
            self.assertEqual(len(preds_test), 2)
            for row in preds_test:
                self.assertEqual(set(row.keys()), {"id", "ref", "hyp", "infer_ms"})
                self.assertGreaterEqual(row["infer_ms"], 0.0)

            resource = read_json(run_dir / "resource.json")
            self.assertEqual(
                set(resource.keys()),
                {"peak_vram_mb", "train_sec", "preprocess_sec", "infer_sec", "params"},
            )
            self.assertIsNone(resource["peak_vram_mb"])
            self.assertEqual(resource["preprocess_sec"], 0.5)
            self.assertGreater(resource["train_sec"], 0.0)
            self.assertGreater(resource["infer_sec"], 0.0)
            self.assertEqual(resource["params"], model.count_parameters())

    def test_train_b0_cli_dummy_smoke_run(self):
        with TemporaryDirectory() as tmpdir:
            summary = train_b0_main(
                [
                    "--config",
                    str(REPO_ROOT / "configs" / "b0_lstm.yaml"),
                    "--dummy",
                    "--dummy-samples",
                    "2",
                    "--epochs",
                    "1",
                    "--seed",
                    "7",
                    "--device",
                    "cpu",
                    "--runs-dir",
                    tmpdir,
                ]
            )
            run_dir = Path(tmpdir) / "b0_lstm_seed7"
            self.assertTrue((run_dir / "best.pt").exists())
            self.assertTrue((run_dir / "predictions_val.jsonl").exists())
            self.assertTrue((run_dir / "predictions_test.jsonl").exists())
            self.assertTrue((run_dir / "resource.json").exists())
            self.assertEqual(summary["best_epoch"], 1)

    def test_trainer_hybrid_ctc_scheduler_val_cer_and_ctc_only(self):
        for ctc_weight in (0.3, 1.0):
            with self.subTest(ctc_weight=ctc_weight):
                seed_everything(42, deterministic=False)
                model_cfg = tiny_b0_cfg("gru")
                model_cfg["use_ctc"] = True
                model = build_vsr_seq2seq(
                    model_cfg,
                    vocab_size=VOCAB_SIZE,
                    pad_id=PAD_ID,
                    bos_id=BOS_ID,
                    eos_id=EOS_ID,
                )
                train_loader = build_dummy_dataloader(
                    num_samples=2,
                    batch_size=2,
                    min_frames=8,
                    max_frames=10,
                    roi_size=32,
                    vocab_size=VOCAB_SIZE,
                    pad_id=PAD_ID,
                    bos_id=BOS_ID,
                    eos_id=EOS_ID,
                    max_target_len=3,
                    seed=42,
                )
                val_loader = build_dummy_dataloader(
                    num_samples=2,
                    batch_size=2,
                    min_frames=8,
                    max_frames=10,
                    roi_size=32,
                    vocab_size=VOCAB_SIZE,
                    pad_id=PAD_ID,
                    bos_id=BOS_ID,
                    eos_id=EOS_ID,
                    max_target_len=3,
                    seed=43,
                )
                with TemporaryDirectory() as tmpdir:
                    trainer = VSRTrainer(
                        model=model,
                        pad_id=PAD_ID,
                        bos_id=BOS_ID,
                        eos_id=EOS_ID,
                        run_dir=Path(tmpdir) / f"ctc_{ctc_weight}",
                        train_cfg=TrainConfig(
                            epochs=3,
                            lr=1e-2,
                            ctc_weight=ctc_weight,
                            label_smoothing=0.1,
                            warmup_epochs=1,
                            scheduler_type="cosine",
                            select_best_by="val_cer",
                            device="cpu",
                        ),
                    )
                    summary = trainer.fit(train_loader=train_loader, val_loader=val_loader)
                    self.assertEqual(len(summary["history"]), 3)
                    self.assertIn("val_cer", summary["history"][0])
                    self.assertIsNotNone(summary["history"][0]["val_cer"])
                    self.assertIn("lr", summary["history"][0])

    def test_ctc_loss_mixed_empty_and_non_empty_batch_and_invalid_select_best_by(self):
        model_cfg = tiny_b0_cfg("gru")
        model_cfg["use_ctc"] = True
        model = build_vsr_seq2seq(
            model_cfg,
            vocab_size=VOCAB_SIZE,
            pad_id=PAD_ID,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
        )
        with TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                VSRTrainer(
                    model=model,
                    pad_id=PAD_ID,
                    bos_id=BOS_ID,
                    eos_id=EOS_ID,
                    run_dir=Path(tmpdir) / "bad_metric",
                    train_cfg=TrainConfig(select_best_by="unknown_metric", device="cpu"),
                )

            trainer = VSRTrainer(
                model=model,
                pad_id=PAD_ID,
                bos_id=BOS_ID,
                eos_id=EOS_ID,
                run_dir=Path(tmpdir) / "mixed_ctc",
                train_cfg=TrainConfig(ctc_weight=0.3, device="cpu"),
            )
            ctc_logits = torch.randn(2, 6, VOCAB_SIZE, requires_grad=True)
            enc_mask = torch.ones((2, 6), dtype=torch.bool)
            # Sample 0 has valid tokens; Sample 1 is empty (only EOS/PAD).
            tgt_out = torch.tensor(
                [[4, 5, EOS_ID, PAD_ID], [EOS_ID, PAD_ID, PAD_ID, PAD_ID]],
                dtype=torch.long,
            )
            loss = trainer._compute_ctc_loss(ctc_logits, enc_mask, tgt_out)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            self.assertIsNotNone(ctc_logits.grad)

    def test_select_best_by_val_cer_ignores_none_cer_epochs(self):
        model = build_vsr_seq2seq(
            tiny_b0_cfg("gru"),
            vocab_size=VOCAB_SIZE,
            pad_id=PAD_ID,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
        )
        train_loader = build_dummy_dataloader(
            num_samples=2,
            batch_size=2,
            min_frames=6,
            max_frames=8,
            roi_size=32,
            vocab_size=VOCAB_SIZE,
            pad_id=PAD_ID,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
            max_target_len=3,
            seed=1,
        )
        val_loader = train_loader
        with TemporaryDirectory() as tmpdir:
            trainer = VSRTrainer(
                model=model,
                pad_id=PAD_ID,
                bos_id=BOS_ID,
                eos_id=EOS_ID,
                run_dir=Path(tmpdir) / "cer_none",
                train_cfg=TrainConfig(
                    epochs=2,
                    lr=1e-3,
                    select_best_by="val_cer",
                    device="cpu",
                ),
            )
            results = iter([(1.5, 0.92), (0.4, None)])
            trainer.evaluate_validation = lambda loader, compute_cer_metric=True: next(results)
            summary = trainer.fit(train_loader=train_loader, val_loader=val_loader)
            self.assertEqual(summary["best_epoch"], 1)
            self.assertAlmostEqual(summary["best_metric"], 0.92, places=6)


if __name__ == "__main__":
    unittest.main()
