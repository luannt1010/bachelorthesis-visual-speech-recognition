import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.train_b0 import main as train_b0_main
from src.data.dataset import MANIFEST_COLUMNS, VSRDataset, collate_fn
from src.data.tokenizer import CharTokenizer
from src.models.vsr_seq2seq import build_vsr_seq2seq
from src.train.config_io import save_yaml
from src.train.trainer import TrainConfig, VSRTrainer
from src.utils.io import read_json, read_jsonl
from src.utils.seed import seed_everything


def _write_manifest(path: Path, rows: list[dict[str, object]], encoding: str = "utf-8-sig") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding=encoding, newline="") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _tiny_b0_cfg(cell_type: str = "gru") -> dict:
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


class TestVSRDatasetAndIntegration(unittest.TestCase):
    def _make_sample_set(self, root: Path) -> tuple[Path, Path, Path, Path]:
        roi_dir = root / "data" / "processed" / "roi" / "lrs3"
        roi_dir.mkdir(parents=True, exist_ok=True)

        specs = [
            ("tr_01", "s1", 5, "hello", "train"),
            ("tr_02", "s1", 8, "xin chào việt nam", "train"),
            ("tr_03", "s2", 6, "hi", "train"),
            ("val_01", "s3", 7, "hello", "val"),
            ("val_02", "s3", 5, "xin chào", "val"),
            ("test_01", "s4", 6, "việt nam", "test"),
        ]

        rows_by_split: dict[str, list[dict[str, object]]] = {"train": [], "val": [], "test": []}
        for idx, (clip_id, spk, t_len, text, split) in enumerate(specs):
            rel_roi = Path("data/processed/roi/lrs3") / f"{clip_id}.npy"
            abs_roi = root / rel_roi
            # Tạo ROI tuyến tính không bị wrap-around 256 để kiểm tra crop/flip đồng nhất theo thời gian.
            yy, xx = np.meshgrid(np.arange(96), np.arange(96), indexing="ij")
            frames = np.stack(
                [(yy + xx + t * 5 + idx).astype(np.uint8) for t in range(t_len)],
                axis=0,
            )
            np.save(abs_roi, frames, allow_pickle=False)
            rows_by_split[split].append(
                {
                    "id": clip_id,
                    "video_path": f"data/raw/lrs3/{clip_id}.mp4",
                    "roi_path": rel_roi.as_posix(),
                    "num_frames": t_len,
                    "duration_sec": round(t_len / 25.0, 3),
                    "speaker_id": spk,
                    "transcript": text,
                    "split": split,
                }
            )

        train_tsv = root / "data" / "manifests" / "train.tsv"
        val_tsv = root / "data" / "manifests" / "val.tsv"
        test_tsv = root / "data" / "manifests" / "test.tsv"
        _write_manifest(train_tsv, rows_by_split["train"])
        _write_manifest(val_tsv, rows_by_split["val"])
        _write_manifest(test_tsv, rows_by_split["test"])

        vocab_path = root / "data" / "manifests" / "vocab.json"
        tok = CharTokenizer.build_from_manifest(train_tsv, split="train")
        tok.save(vocab_path)
        return train_tsv, val_tsv, test_tsv, vocab_path

    def test_collate_batch_size_1_and_3_shapes_masks_and_label_shift(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            train_tsv, _, _, vocab_path = self._make_sample_set(root)
            tokenizer = CharTokenizer.load(vocab_path)

            dataset = VSRDataset(train_tsv, tokenizer=tokenizer, split="train", root_dir=root)
            self.assertEqual(len(dataset), 3)

            for bs in (1, 3):
                loader = DataLoader(dataset, batch_size=bs, shuffle=False, collate_fn=collate_fn)
                batch = next(iter(loader))

                self.assertEqual(
                    set(batch.keys()),
                    {"videos", "video_lens", "tgt_in", "tgt_out", "tgt_lens", "ids", "transcripts"},
                )
                videos = batch["videos"]
                video_lens = batch["video_lens"]
                tgt_in = batch["tgt_in"]
                tgt_out = batch["tgt_out"]
                tgt_lens = batch["tgt_lens"]

                self.assertEqual(videos.dtype, torch.float32)
                self.assertEqual(video_lens.dtype, torch.long)
                self.assertEqual(tgt_in.dtype, torch.long)
                self.assertEqual(tgt_out.dtype, torch.long)
                self.assertEqual(tgt_lens.dtype, torch.long)

                max_t = int(video_lens.max().item())
                max_l = int(tgt_lens.max().item())
                self.assertEqual(tuple(videos.shape), (bs, 1, max_t, 88, 88))
                self.assertEqual(tuple(video_lens.shape), (bs,))
                self.assertEqual(tuple(tgt_in.shape), (bs, max_l))
                self.assertEqual(tuple(tgt_out.shape), (bs, max_l))
                self.assertEqual(tuple(tgt_lens.shape), (bs,))

                for i in range(bs):
                    t_i = int(video_lens[i].item())
                    l_i = int(tgt_lens[i].item())
                    # Video padding beyond t_i is strictly 0.0.
                    if t_i < max_t:
                        self.assertTrue(torch.equal(videos[i, :, t_i:], torch.zeros_like(videos[i, :, t_i:])))

                    # Shift by exactly 1 step: tgt_in = [BOS, y_1..y_n], tgt_out = [y_1..y_n, EOS].
                    self.assertEqual(int(tgt_in[i, 0].item()), tokenizer.bos_id)
                    self.assertEqual(int(tgt_out[i, l_i - 1].item()), tokenizer.eos_id)
                    self.assertTrue(torch.equal(tgt_in[i, 1:l_i], tgt_out[i, : l_i - 1]))
                    if l_i < max_l:
                        self.assertTrue(torch.all(tgt_in[i, l_i:] == tokenizer.pad_id))
                        self.assertTrue(torch.all(tgt_out[i, l_i:] == tokenizer.pad_id))

                    expected_tokens = tokenizer.encode(batch["transcripts"][i])
                    self.assertEqual(l_i, len(expected_tokens) + 1)
                    self.assertEqual(tgt_out[i, : l_i - 1].tolist(), expected_tokens)

    def test_train_random_crop_uniform_across_frames_and_val_test_center_crop(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            train_tsv, val_tsv, test_tsv, vocab_path = self._make_sample_set(root)
            tokenizer = CharTokenizer.load(vocab_path)

            seed_everything(123, deterministic=False)
            train_ds = VSRDataset(train_tsv, tokenizer=tokenizer, split="train", root_dir=root)
            sample_a = train_ds[0]["video"]  # (1, T, 88, 88)
            # Kiểm tra đồng nhất không gian qua T khung hình (frame t - frame 0 hằng số trên mọi pixel).
            diff_across_time = sample_a[0, 1] - sample_a[0, 0]
            self.assertTrue(
                torch.allclose(diff_across_time, diff_across_time[0, 0].expand_as(diff_across_time), atol=1e-5)
            )

            # Kiểm tra val và test luôn dùng center crop 88x88 cố định.
            for split_name, manifest in (("val", val_tsv), ("test", test_tsv)):
                ds = VSRDataset(manifest, tokenizer=tokenizer, split=split_name, root_dir=root)
                item = ds[0]
                clip_id = item["id"]
                raw_roi = np.load(root / "data/processed/roi/lrs3" / f"{clip_id}.npy")
                center_cropped = raw_roi[:, 4:92, 4:92].astype(np.float32) / 255.0
                expected = torch.from_numpy((center_cropped - ds.mean) / ds.std).unsqueeze(0)
                self.assertTrue(torch.allclose(item["video"], expected, atol=1e-6))

    def test_rejects_invalid_roi_or_manifest(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            roi_path = root / "bad.npy"
            vocab = CharTokenizer.build_from_texts(["abc"])

            bad_cases = [
                np.zeros((4, 96, 96), dtype=np.float32),
                np.zeros((4, 64, 64), dtype=np.uint8),
                np.zeros((3, 96, 96), dtype=np.uint8),  # frame mismatch with num_frames=4
            ]
            for idx, arr in enumerate(bad_cases):
                np.save(roi_path, arr, allow_pickle=False)
                manifest = root / f"bad_{idx}.tsv"
                _write_manifest(
                    manifest,
                    [
                        {
                            "id": "clip_0",
                            "video_path": "v.mp4",
                            "roi_path": str(roi_path),
                            "num_frames": 4,
                            "duration_sec": 0.16,
                            "speaker_id": "s1",
                            "transcript": "abc",
                            "split": "train",
                        }
                    ],
                )
                ds = VSRDataset(manifest, tokenizer=vocab, split="train", root_dir=root)
                with self.assertRaises(ValueError):
                    _ = ds[0]

    def test_integration_with_vsr_trainer_and_train_b0_cli(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            train_tsv, val_tsv, test_tsv, vocab_path = self._make_sample_set(root)
            tokenizer = CharTokenizer.load(vocab_path)

            seed_everything(42, deterministic=False)
            train_ds = VSRDataset(
                train_tsv, tokenizer=tokenizer, split="train", hflip_prob=0.0, root_dir=root
            )
            val_ds = VSRDataset(val_tsv, tokenizer=tokenizer, split="val", root_dir=root)
            test_ds = VSRDataset(test_tsv, tokenizer=tokenizer, split="test", root_dir=root)

            train_loader = DataLoader(train_ds, batch_size=2, shuffle=False, collate_fn=collate_fn)
            val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_fn)
            test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=collate_fn)

            model = build_vsr_seq2seq(
                _tiny_b0_cfg("gru"),
                vocab_size=len(tokenizer),
                pad_id=tokenizer.pad_id,
                bos_id=tokenizer.bos_id,
                eos_id=tokenizer.eos_id,
            )
            run_dir = root / "runs" / "b0_real_test"
            trainer = VSRTrainer(
                model=model,
                pad_id=tokenizer.pad_id,
                bos_id=tokenizer.bos_id,
                eos_id=tokenizer.eos_id,
                run_dir=run_dir,
                train_cfg=TrainConfig(
                    epochs=3,
                    lr=1e-2,
                    weight_decay=0.0,
                    grad_accum_steps=1,
                    use_amp=False,
                    max_decode_len=24,
                    device="cpu",
                ),
                full_config={"experiment": {"name": "b0_gru", "seed": 42}},
                decode_fn=tokenizer.decode,
            )
            summary = trainer.fit(train_loader, val_loader=val_loader, test_loader=test_loader)
            self.assertGreaterEqual(summary["best_epoch"], 1)
            self.assertTrue((run_dir / "best.pt").is_file())
            self.assertTrue((run_dir / "predictions_val.jsonl").is_file())
            self.assertTrue((run_dir / "predictions_test.jsonl").is_file())

            preds_val = read_jsonl(run_dir / "predictions_val.jsonl")
            self.assertEqual([row["id"] for row in preds_val], ["val_01", "val_02"])
            self.assertEqual([row["ref"] for row in preds_val], ["hello", "xin chào"])
            resource = read_json(run_dir / "resource.json")
            self.assertEqual(resource["params"], model.count_parameters())

            # Kiểm tra thêm luồng chạy thật scripts/train_b0.py với file config YAML trỏ về dataset này.
            # Dùng đường dẫn tuyệt đối cho roi_path để train_b0 không phụ thuộc root_dir mặc định.
            abs_train = root / "abs_train.tsv"
            abs_val = root / "abs_val.tsv"
            abs_test = root / "abs_test.tsv"
            for src_tsv, dst_tsv in ((train_tsv, abs_train), (val_tsv, abs_val), (test_tsv, abs_test)):
                with src_tsv.open(encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.DictReader(f, delimiter="\t"))
                for r in rows:
                    r["roi_path"] = str(root / r["roi_path"])
                _write_manifest(dst_tsv, rows)

            cfg_path = root / "b0_tiny.yaml"
            save_yaml(
                cfg_path,
                {
                    "experiment": {
                        "name": "b0_gru_real",
                        "seed": 7,
                        "deterministic": False,
                        "init_source": "scratch",
                        "runs_dir": str(root / "cli_runs"),
                    },
                    "data": {
                        "train_manifest": str(abs_train),
                        "val_manifest": str(abs_val),
                        "test_manifest": str(abs_test),
                        "vocab_path": str(vocab_path),
                        "num_workers": 0,
                    },
                    "model": _tiny_b0_cfg("gru"),
                    "train": {
                        "batch_size": 2,
                        "grad_accum_steps": 1,
                        "epochs": 1,
                        "lr": 0.001,
                        "use_amp": False,
                        "max_decode_len": 16,
                        "device": "cpu",
                    },
                },
            )
            cli_summary = train_b0_main(["--config", str(cfg_path)])
            self.assertEqual(cli_summary["best_epoch"], 1)
            self.assertTrue((root / "cli_runs" / "b0_gru_real_seed7" / "predictions_test.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
