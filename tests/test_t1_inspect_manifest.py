import csv
import io
import json
import sys
import tarfile
import unicodedata
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import yaml

from scripts import (
    aggregate_benchmark,
    build_manifest,
    finetune_b1,
    inspect_data,
    prepare_option_a_data,
)
from src.data.dataset import MANIFEST_COLUMNS, VSRDataset, collate_fn
from src.data.sources import validate_manifest_consistency
from src.data.tokenizer import CharTokenizer


def _write_vicocktail_tar(tar_path: Path, samples: list[dict[str, object]]) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w") as tf:
        for idx, item in enumerate(samples):
            key = f"{idx:010d}"
            members: list[tuple[str, bytes]] = []
            if "sample_id" in item and item["sample_id"] is not None:
                members.append((f"{key}.sample_id", str(item["sample_id"]).encode("utf-8")))
            if "length" in item and item["length"] is not None:
                members.append((f"{key}.length", str(item["length"]).encode("utf-8")))
            if "label" in item and item["label"] is not None:
                raw_label = item["label"]
                payload = (
                    raw_label if isinstance(raw_label, bytes) else str(raw_label).encode("utf-8")
                )
                members.append((f"{key}.label", payload))
            if "video" in item and item["video"] is not None:
                raw_vid = item["video"]
                payload = raw_vid if isinstance(raw_vid, bytes) else str(raw_vid).encode("utf-8")
                members.append((f"{key}.video", payload))

            for name, payload in members:
                info = tarfile.TarInfo(name=name)
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))


class TestT1InspectAndManifest(unittest.TestCase):
    def test_prepare_option_a_skips_noisy_test_and_lazy_imports_hf(self):
        entries = [
            {"path": "README.md", "size_bytes": 1024, "split": prepare_option_a_data.classify_repo_path("README.md"), "ext": ".md"},
            {"path": "data/avvn-test-000000.tar", "size_bytes": 700_000_000, "split": prepare_option_a_data.classify_repo_path("data/avvn-test-000000.tar"), "ext": ".tar"},
            {"path": "data/avvn-test_snr_0_interferer_1.tar", "size_bytes": 600_000_000, "split": prepare_option_a_data.classify_repo_path("data/avvn-test_snr_0_interferer_1.tar"), "ext": ".tar"},
            {"path": "data/avvn-test_snr_-5_interferer_2.tar", "size_bytes": 600_000_000, "split": prepare_option_a_data.classify_repo_path("data/avvn-test_snr_-5_interferer_2.tar"), "ext": ".tar"},
            {"path": "data/avvn-train-000000.tar", "size_bytes": 1_000_000_000, "split": prepare_option_a_data.classify_repo_path("data/avvn-train-000000.tar"), "ext": ".tar"},
            {"path": "data/avvn-train-000001.tar", "size_bytes": 1_000_000_000, "split": prepare_option_a_data.classify_repo_path("data/avvn-train-000001.tar"), "ext": ".tar"},
            {"path": "data/avvn-train-000002.tar", "size_bytes": 1_000_000_000, "split": prepare_option_a_data.classify_repo_path("data/avvn-train-000002.tar"), "ext": ".tar"},
        ]
        plan = prepare_option_a_data.select_vicocktail_files(
            entries,
            target_train_hours=2.0,
            total_train_hours_estimate=9.0,
            max_train_shards=2,
        )
        self.assertEqual([f["path"] for f in plan["test_files"]], ["data/avvn-test-000000.tar"])
        self.assertEqual(len(plan["skipped_noisy_test_files"]), 2)
        self.assertEqual(len(plan["selected_train_files"]), 2)

        with patch.dict(sys.modules, {"huggingface_hub": None}):
            with self.assertRaises(RuntimeError) as ctx:
                prepare_option_a_data.main(["inspect-vicocktail"])
            self.assertIn("huggingface-hub", str(ctx.exception))

    def test_inspect_vicocktail_detects_all_error_types_and_writes_error_csv(self):
        with TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            repo_root = tmp / "repo"
            repo_root.mkdir()
            # Đặt dữ liệu thô ở thư mục ngoài repo_root để kiểm tra đường dẫn POSIX tương đối.
            raw_root = tmp / "external_drive" / "vicocktail"

            _write_vicocktail_tar(
                raw_root / "data" / "avvn-test-000000.tar",
                [
                    {
                        "sample_id": "testSpkA_00001_000000_1_-1.00",
                        "length": "50",
                        "label": "xin chào việt nam",
                        "video": b"mp4bytes",
                    }
                ],
            )
            # Shard nhiễu phải được bỏ qua mặc định.
            _write_vicocktail_tar(
                raw_root / "data" / "avvn-test_snr_0_interferer_1.tar",
                [
                    {
                        "sample_id": "noisySpk_00001_000000_1_-1.00",
                        "length": "50",
                        "label": "nhiễu",
                        "video": b"mp4bytes",
                    }
                ],
            )
            _write_vicocktail_tar(
                raw_root / "data" / "avvn-train-000000.tar",
                [
                    # Hợp lệ
                    {
                        "sample_id": "trnSpk1_00001_000000_1_-1.00",
                        "length": "75",
                        "label": "tôi yêu tiếng việt",
                        "video": b"mp4bytes",
                    },
                    # Thiếu nhãn
                    {
                        "sample_id": "trnSpk1_00002_000000_1_-1.00",
                        "length": "50",
                        "label": "   ",
                        "video": b"mp4bytes",
                    },
                    # num_frames <= 0
                    {
                        "sample_id": "trnSpk1_00003_000000_1_-1.00",
                        "length": "0",
                        "label": "không hợp lệ",
                        "video": b"mp4bytes",
                    },
                    # Vượt ngưỡng thời lượng
                    {
                        "sample_id": "trnSpk1_00004_000000_1_-1.00",
                        "length": "900",
                        "label": "quá dài",
                        "video": b"mp4bytes",
                    },
                    # Trùng clip_id
                    {
                        "sample_id": "trnSpk1_00001_000000_1_-1.00",
                        "length": "75",
                        "label": "trùng lặp",
                        "video": b"mp4bytes",
                    },
                    # Rò rỉ speaker với test
                    {
                        "sample_id": "testSpkA_00009_000000_1_-1.00",
                        "length": "50",
                        "label": "rò rỉ",
                        "video": b"mp4bytes",
                    },
                    # Video rỗng
                    {
                        "sample_id": "trnSpk2_00001_000000_1_-1.00",
                        "length": "50",
                        "label": "rỗng video",
                        "video": b"",
                    },
                ],
            )

            out_csv = repo_root / "data" / "manifests" / "error_list.csv"
            rc = inspect_data.main(
                [
                    "--dataset",
                    "vicocktail",
                    "--raw-dir",
                    str(raw_root),
                    "--repo-root",
                    str(repo_root),
                    "--out-csv",
                    str(out_csv),
                    "--max-duration-sec",
                    "25.0",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_csv.is_file())

            with out_csv.open("r", encoding="utf-8", newline="") as handle:
                err_rows = list(csv.DictReader(handle))

            self.assertEqual(
                list(err_rows[0].keys()),
                ["dataset", "split", "id", "video_path", "speaker_id", "error_type", "detail"],
            )
            error_types = {row["error_type"] for row in err_rows}
            self.assertEqual(
                error_types,
                {
                    "empty_transcript",
                    "invalid_num_frames",
                    "duration_out_of_bounds",
                    "duplicate_clip_id",
                    "speaker_leakage",
                    "empty_video",
                },
            )
            # Không rò đường dẫn ổ đĩa tuyệt đối trong error_list.csv và không chứa noisy shard.
            for row in err_rows:
                self.assertNotIn("\\", row["video_path"])
                self.assertNotIn("external_drive", row["video_path"])
                self.assertTrue(row["video_path"].startswith("data/raw/vicocktail/"))
                self.assertNotIn("test_snr", row["video_path"])

    def test_inspect_grid_and_lrs3_skips_pretrain(self):
        with TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            repo_root = tmp / "repo"
            repo_root.mkdir()

            # GRID structure
            grid_root = tmp / "raw_grid"
            (grid_root / "s1" / "video" / "s1").mkdir(parents=True)
            (grid_root / "s1" / "align" / "align").mkdir(parents=True)
            (grid_root / "s1" / "video" / "s1" / "bbaf2n.mpg").write_bytes(b"fake_mpg")
            (grid_root / "s1" / "align" / "align" / "bbaf2n.align").write_text(
                "0 23750 sil\n23750 40000 bin\n40000 74500 blue\n",
                encoding="utf-8",
            )
            # Missing align
            (grid_root / "s1" / "video" / "s1" / "bbaf3s.mpg").write_bytes(b"fake_mpg")

            grid_csv = repo_root / "grid_err.csv"
            inspect_data.main(
                [
                    "--dataset",
                    "grid",
                    "--raw-dir",
                    str(grid_root),
                    "--repo-root",
                    str(repo_root),
                    "--out-csv",
                    str(grid_csv),
                ]
            )
            with grid_csv.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["error_type"], "missing_transcript")
            self.assertEqual(rows[0]["id"], "s1/bbaf3s")

            # LRS3 structure (pretrain must be ignored)
            lrs3_root = tmp / "raw_lrs3"
            for sub, spk, clip in (
                ("pretrain", "p01", "99999"),
                ("trainval", "tv01", "50001"),
                ("test", "ts01", "00001"),
            ):
                d = lrs3_root / sub / spk
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{clip}.mp4").write_bytes(b"fake_mp4")
                if sub == "pretrain":
                    # Lỗi rỗng trong pretrain phải bị bỏ qua hoàn toàn.
                    (d / f"{clip}.txt").write_text("Text:\n", encoding="utf-8")
                else:
                    (d / f"{clip}.txt").write_text(
                        "Text: HELLO WORLD\nConf: 4\nFRAME X Y W H\n0 1 2 3 4\n1 1 2 3 4\n",
                        encoding="utf-8",
                    )

            lrs3_report = repo_root / "lrs3_summary.json"
            lrs3_csv = repo_root / "lrs3_err.csv"
            inspect_data.main(
                [
                    "--dataset",
                    "lrs3",
                    "--raw-dir",
                    str(lrs3_root),
                    "--repo-root",
                    str(repo_root),
                    "--out-csv",
                    str(lrs3_csv),
                    "--report-json",
                    str(lrs3_report),
                ]
            )
            summary = json.loads(lrs3_report.read_text(encoding="utf-8"))
            self.assertEqual(summary["total_scanned"], 2)
            self.assertEqual(summary["valid_clips"], 2)
            self.assertEqual(summary["error_clips"], 0)

    def test_build_manifest_strict_nesting_nfc_disjoint_and_downstream_compatible(self):
        with TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            repo_root = tmp / "repo"
            repo_root.mkdir()
            raw_root = tmp / "other_drive" / "vicocktail"

            # Tạo > 11 giờ train trên 8 speaker + 1 speaker trùng test + 2 speaker test.
            # Mỗi mẫu 140..190 frames @ 25 FPS = 5.6s..7.6s (nằm trong [0.6s, 8.0s]).
            nfd_sentences = [
                "Xin Cha\u0300o\nVie\u0323\u0302t   Nam!",
                "Đo\u0323\u0302c La\u0323\u0302p Tư\u0323 Do,",
                "Nghe\u0323̂ An que\u0302 choa.",
                "Ho\u0302m nay tro\u031b\u0300i nă\u0301ng đe\u0323p",
            ]
            train_samples: list[dict[str, object]] = []
            for idx in range(6500):
                spk = f"spk{idx % 8:02d}"
                if idx % 200 == 0:
                    # Tiêm mẫu trùng speaker với test để kiểm tra lọc rò rỉ.
                    spk = "testSpk0"
                # Đa dạng độ dài câu trong ngưỡng sạch 0.6s..8.0s (140..185 frames = 5.6s..7.4s).
                n_frames = 140 + (idx % 4) * 15
                train_samples.append(
                    {
                        "sample_id": f"{spk}_{idx:05d}_000000_1_-1.00",
                        "length": str(n_frames),
                        "label": nfd_sentences[idx % len(nfd_sentences)],
                        "video": b"mp4",
                    }
                )
            test_samples = [
                {
                    "sample_id": f"testSpk{i}_0000{i}_000000_1_-1.00",
                    "length": "100",
                    "label": "Câu kiểm\tthử chuẩn xác!",
                    "video": b"mp4",
                }
                for i in range(4)
            ]

            _write_vicocktail_tar(raw_root / "data" / "avvn-train-000000.tar", train_samples)
            _write_vicocktail_tar(raw_root / "data" / "avvn-test-000000.tar", test_samples)

            manifests_dir = repo_root / "data" / "manifests"
            rc = build_manifest.main(
                [
                    "--dataset",
                    "vicocktail",
                    "--raw-dir",
                    str(raw_root),
                    "--out-dir",
                    str(manifests_dir),
                    "--repo-root",
                    str(repo_root),
                    "--hours",
                    "1",
                    "5",
                    "10",
                    "--val-hours",
                    "1.0",
                    "--seed",
                    "42",
                ]
            )
            self.assertEqual(rc, 0)

            expected_files = [
                "overfit_16.tsv",
                "train_1h.tsv",
                "train_5h.tsv",
                "train_10h.tsv",
                "val.tsv",
                "test.tsv",
            ]
            for fname in expected_files:
                self.assertTrue((manifests_dir / fname).is_file(), f"Missing {fname}")

            def _read_rows(name: str) -> list[dict[str, str]]:
                with (manifests_dir / name).open("r", encoding="utf-8", newline="") as f:
                    reader = csv.DictReader(f, delimiter="\t")
                    self.assertEqual(tuple(reader.fieldnames or ()), MANIFEST_COLUMNS)
                    return list(reader)

            rows_overfit = _read_rows("overfit_16.tsv")
            rows_1h = _read_rows("train_1h.tsv")
            rows_5h = _read_rows("train_5h.tsv")
            rows_10h = _read_rows("train_10h.tsv")
            rows_val = _read_rows("val.tsv")
            rows_test = _read_rows("test.tsv")

            self.assertEqual(len(rows_overfit), 16)
            ids_overfit = {r["id"] for r in rows_overfit}
            ids_1h = {r["id"] for r in rows_1h}
            ids_5h = {r["id"] for r in rows_5h}
            ids_10h = {r["id"] for r in rows_10h}
            self.assertTrue(ids_overfit < ids_1h < ids_5h < ids_10h)

            # 0% rò rỉ speaker_id & đã loại testSpk0 khỏi train/val.
            spk_10h = {r["speaker_id"] for r in rows_10h}
            spk_val = {r["speaker_id"] for r in rows_val}
            spk_test = {r["speaker_id"] for r in rows_test}
            self.assertNotIn("testSpk0", spk_10h | spk_val)
            self.assertEqual(spk_10h & spk_val, set())
            self.assertEqual(spk_10h & spk_test, set())
            self.assertEqual(spk_val & spk_test, set())

            # Kiểm tra chuẩn NFC, 1 dòng, giữ dấu tiếng Việt & đường dẫn POSIX tương đối.
            for split_name, rows in (
                ("train", rows_overfit),
                ("val", rows_val),
                ("test", rows_test),
            ):
                self.assertEqual({r["split"] for r in rows}, {split_name})
                for r in rows:
                    self.assertTrue(unicodedata.is_normalized("NFC", r["transcript"]))
                    self.assertNotIn("\n", r["transcript"])
                    self.assertNotIn("\t", r["transcript"])
                    self.assertNotIn("\\", r["video_path"])
                    self.assertNotIn("\\", r["roi_path"])
                    self.assertNotIn("other_drive", r["video_path"])
                    self.assertTrue(r["video_path"].startswith("data/raw/vicocktail/"))
                    self.assertTrue(
                        r["roi_path"].startswith(f"data/processed/roi/vicocktail/{split_name}/")
                    )

            # Kiểm tra đọc trực tiếp qua VSRDataset (PR #8), finetune_b1._read_manifest, aggregate_benchmark._manifest_hours.
            for r in rows_overfit + rows_val + rows_test:
                roi_abs = repo_root / r["roi_path"]
                roi_abs.parent.mkdir(parents=True, exist_ok=True)
                t_len = int(r["num_frames"])
                np.save(roi_abs, np.zeros((t_len, 96, 96), dtype=np.uint8), allow_pickle=False)

            tok = CharTokenizer.build_from_manifest(manifests_dir / "overfit_16.tsv", split="train")
            ds = VSRDataset(
                manifests_dir / "overfit_16.tsv",
                tokenizer=tok,
                split="train",
                root_dir=repo_root,
            )
            batch = collate_fn([ds[0], ds[1]])
            self.assertEqual(batch["videos"].shape[0], 2)
            self.assertEqual(batch["videos"].shape[3:], (88, 88))

            self.assertEqual(
                len(finetune_b1._read_manifest(manifests_dir / "overfit_16.tsv", split="train", require_frames=True)),
                16,
            )
            self.assertEqual(
                len(finetune_b1._read_manifest(manifests_dir / "val.tsv", split="val", require_frames=True)),
                len(rows_val),
            )
            self.assertEqual(
                len(finetune_b1._read_manifest(manifests_dir / "test.tsv", split="test", require_frames=True)),
                len(rows_test),
            )
            hours_1h = aggregate_benchmark._manifest_hours(manifests_dir / "train_1h.tsv")
            self.assertGreaterEqual(hours_1h, 1.0)

    def test_inspect_verify_decode_and_build_grid_manifests(self):
        with TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            repo_root = tmp / "repo"
            repo_root.mkdir()
            raw_root = tmp / "grid_raw"

            for spk in ("s1", "s2", "s3"):
                vdir = raw_root / spk / "video" / spk
                adir = raw_root / spk / "align" / "align"
                vdir.mkdir(parents=True)
                adir.mkdir(parents=True)
                for idx in range(40):
                    stem = f"clip{idx:02d}"
                    (vdir / f"{stem}.mpg").write_bytes(b"fake_mpg")
                    (adir / f"{stem}.align").write_text(
                        "0 10000 sil\n10000 50000 bin\n50000 75000 blue\n",
                        encoding="utf-8",
                    )

            # Kiểm tra --verify-decode khi thiếu cv2 báo lỗi rõ ràng.
            with patch.dict(sys.modules, {"cv2": None}):
                with self.assertRaises(RuntimeError) as ctx:
                    inspect_data.main(
                        [
                            "--dataset",
                            "grid",
                            "--raw-dir",
                            str(raw_root),
                            "--repo-root",
                            str(repo_root),
                            "--out-csv",
                            str(repo_root / "err_missing_cv2.csv"),
                            "--verify-decode",
                        ]
                    )
                self.assertIn("opencv-python", str(ctx.exception))

            # Kiểm tra --verify-decode với cv2 giả lập báo hỏng video.
            class _BrokenCapture:
                def isOpened(self) -> bool:
                    return False

                def release(self) -> None:
                    pass

            class _BrokenCV2:
                CAP_PROP_FPS = 5

                def VideoCapture(self, _path: str) -> _BrokenCapture:
                    return _BrokenCapture()

            err_csv = repo_root / "err_decode.csv"
            with patch.dict(sys.modules, {"cv2": _BrokenCV2()}):
                inspect_data.main(
                    [
                        "--dataset",
                        "grid",
                        "--raw-dir",
                        str(raw_root),
                        "--repo-root",
                        str(repo_root),
                        "--out-csv",
                        str(err_csv),
                        "--verify-decode",
                    ]
                )
            with err_csv.open("r", encoding="utf-8", newline="") as f:
                err_rows = list(csv.DictReader(f))
            self.assertEqual(len(err_rows), 120)
            self.assertEqual({r["error_type"] for r in err_rows}, {"corrupt_video"})

            # Kiểm tra build_manifest --dataset grid mặc định xuất vào data/manifests/grid/.
            rc = build_manifest.main(
                [
                    "--dataset",
                    "grid",
                    "--raw-dir",
                    str(raw_root),
                    "--repo-root",
                    str(repo_root),
                    "--hours",
                    "0.015",
                    "0.03",
                    "--val-hours",
                    "0.03",
                    "--seed",
                    "42",
                ]
            )
            self.assertEqual(rc, 0)
            grid_out = repo_root / "data" / "manifests" / "grid"
            self.assertTrue((grid_out / "overfit_16.tsv").is_file())
            self.assertTrue((grid_out / "val.tsv").is_file())
            self.assertTrue((grid_out / "test.tsv").is_file())

    def test_committed_repo_manifests_are_globally_consistent(self):
        repo_root = Path(__file__).resolve().parents[1]
        manifests_dir = repo_root / "data" / "manifests"
        manifest_names = [
            "overfit_16.tsv",
            "train_1h.tsv",
            "train_5h.tsv",
            "train_10h.tsv",
            "train_30h.tsv",
            "val.tsv",
            "test.tsv",
        ]
        manifest_paths = [manifests_dir / name for name in manifest_names]
        for path in manifest_paths:
            self.assertTrue(path.is_file(), f"Missing committed manifest: {path}")

        report = validate_manifest_consistency(
            manifest_paths,
            target_fps=25.0,
            check_npy_shapes=False,
            check_summary=True,
            repo_root=repo_root,
        )
        self.assertEqual(report["num_manifests"], len(manifest_paths))
        self.assertEqual(report["status"], "ok")

        def _load_by_id(path: Path) -> dict[str, dict[str, str]]:
            with path.open("r", encoding="utf-8", newline="") as f:
                return {row["id"]: row for row in csv.DictReader(f, delimiter="\t")}

        by_name = {p.name: _load_by_id(p) for p in manifest_paths}
        for smaller, larger in (
            ("overfit_16.tsv", "train_1h.tsv"),
            ("train_1h.tsv", "train_5h.tsv"),
            ("train_5h.tsv", "train_10h.tsv"),
            ("train_10h.tsv", "train_30h.tsv"),
        ):
            self.assertTrue(set(by_name[smaller]) < set(by_name[larger]))
            for cid, row_small in by_name[smaller].items():
                self.assertEqual(by_name[larger][cid], row_small)

        spk_train = {r["speaker_id"] for r in by_name["train_30h.tsv"].values()}
        spk_val = {r["speaker_id"] for r in by_name["val.tsv"].values()}
        spk_test = {r["speaker_id"] for r in by_name["test.tsv"].values()}
        self.assertEqual(spk_train & spk_val, set())
        self.assertEqual(spk_train & spk_test, set())
        self.assertEqual(spk_val & spk_test, set())

        # Kiểm tra vocab.json không chứa chữ hoa/dấu câu và bao phủ 100% train/val (gồm 'ỵ').
        vocab_path = manifests_dir / "vocab.json"
        self.assertTrue(vocab_path.is_file())
        tok = CharTokenizer.load(vocab_path)
        self.assertIn("ỵ", tok.token_to_id)
        for token_str in tok.token_to_id:
            if token_str in tok.SPECIAL_TOKENS:
                continue
            self.assertEqual(token_str, token_str.lower())
            self.assertFalse(unicodedata.category(token_str).startswith("P"))

        for split_name in (
            "overfit_16.tsv",
            "train_1h.tsv",
            "train_5h.tsv",
            "train_10h.tsv",
            "train_30h.tsv",
            "val.tsv",
        ):
            for row in by_name[split_name].values():
                dur = float(row["duration_sec"])
                self.assertGreaterEqual(dur, 0.6)
                self.assertLessEqual(dur, 8.0)
                self.assertTrue(build_manifest.is_clean_vietnamese_transcript(row["transcript"]))
                self.assertNotIn(tok.unk_id, tok.encode(row["transcript"]))

        self.assertEqual(len(by_name["overfit_16.tsv"]), 16)
        self.assertEqual(len({r["speaker_id"] for r in by_name["overfit_16.tsv"].values()}), 16)

        # Kiểm tra test.tsv vẫn giữ nguyên dấu câu gốc nhưng CharTokenizer.encode() không sinh <UNK> từ '"' hay ','.
        for row in by_name["test.tsv"].values():
            norm_no_foreign = "".join(
                ch for ch in tok.normalize(row["transcript"]) if ch not in ("f", "j", "w", "z")
            )
            self.assertNotIn(tok.unk_id, tok.encode(norm_no_foreign))

    def test_vietnamese_clean_filter_and_duration_bounds_and_preserve_test(self):
        self.assertTrue(build_manifest.is_clean_vietnamese_transcript("Xin chào, Việt Nam!"))
        self.assertTrue(build_manifest.is_clean_vietnamese_transcript("Hôm nay ngày 20 tháng 11"))
        self.assertTrue(build_manifest.is_clean_vietnamese_transcript("chào"))

        for valid_phrase in (
            "du lịch",
            "tôn trọng",
            "hoa sen",
            "trời rét",
            "nét mặt",
            "bi quan",
            "di sản",
            "tu luyện",
            "tu hành",
            "in ấn",
            "si mê",
            "á",
            "mi",
            "sâu hoắm",
            "không không không",
            "đúng đúng đúng",
            "vâng vâng vâng",
            "ừ ừ ừ",
        ):
            self.assertTrue(
                build_manifest.is_clean_vietnamese_transcript(valid_phrase),
                msg=valid_phrase,
            )

        for bad in (
            "",
            "   ",
            "..., !!!",
            "hello world",
            "phát âm chữ f j w z",
            "xin chàoooo",
            "tếchờátơít",
            "gút ta đờ sơ sét su kem phin",
            "quét an ki in sao",
            "vai son bia đi vét mần re da bốt từn cao vai son",
            "la la la",
            "di di di di di",
        ):
            self.assertFalse(build_manifest.is_clean_vietnamese_transcript(bad), msg=bad)

        with TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            repo_root = tmp / "repo"
            raw_root = tmp / "raw" / "vicocktail"
            out_dir = repo_root / "data" / "manifests"

            # Tạo tập test.tsv có sẵn với dấu câu để xác nhận --preserve-test-tsv không sửa test.tsv.
            out_dir.mkdir(parents=True)
            test_tsv = out_dir / "test.tsv"
            original_test = (
                "id\tvideo_path\troi_path\tnum_frames\tduration_sec\tspeaker_id\ttranscript\tsplit\n"
                'testSpk_00001_000000_1_-1.00\tdata/raw/vicocktail/data/avvn-test-000000.tar::0000000000.video\tdata/processed/roi/vicocktail/test/testSpk/testSpk_00001_000000_1_-1.00.npy\t50\t2.0000\ttestSpk\txin chào, "việt nam"\ttest\n'
            )
            test_tsv.write_text(original_test, encoding="utf-8")

            train_samples = [
                # quá ngắn (< 0.6s)
                {"sample_id": "s1_00001_000000_1_-1.00", "length": "10", "label": "xin chào", "video": b"v"},
                # quá dài (> 8.0s)
                {"sample_id": "s1_00002_000000_1_-1.00", "length": "250", "label": "xin chào việt nam", "video": b"v"},
                # garbage transcript (phiên âm tiếng Anh)
                {"sample_id": "s1_00003_000000_1_-1.00", "length": "60", "label": "gút ta đờ sơ sét su kem phin", "video": b"v"},
                # sạch
                *[
                    {
                        "sample_id": f"s{(i % 3) + 1}_{100 + i:05d}_000000_1_-1.00",
                        "length": "75",
                        "label": "xin chào, việt nam!" if i % 2 == 0 else "tôi yêu tiếng việt.",
                        "video": b"v",
                    }
                    for i in range(40)
                ],
            ]
            _write_vicocktail_tar(raw_root / "data" / "avvn-train-000000.tar", train_samples)
            _write_vicocktail_tar(
                raw_root / "data" / "avvn-test-000000.tar",
                [
                    {
                        "sample_id": "testSpk_00001_000000_1_-1.00",
                        "length": "50",
                        "label": 'xin chào, "việt nam"',
                        "video": b"v",
                    }
                ],
            )

            rc = build_manifest.main(
                [
                    "--dataset", "vicocktail",
                    "--raw-dir", str(raw_root),
                    "--out-dir", str(out_dir),
                    "--repo-root", str(repo_root),
                    "--hours", "0.005", "0.01",
                    "--val-hours", "0.005",
                    "--overfit-size", "4",
                    "--preserve-test-tsv",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(test_tsv.read_text(encoding="utf-8"), original_test)
            summary = json.loads((out_dir / "manifest_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["filter_stats"]["duration_too_short"], 1)
            self.assertEqual(summary["filter_stats"]["duration_too_long"], 1)
            self.assertEqual(summary["filter_stats"]["garbage_transcript"], 1)

    def test_data_configs_and_protocol_paths_are_consistent(self):
        repo_root = Path(__file__).resolve().parents[1]
        for cfg_path in sorted((repo_root / "configs" / "data").glob("*.yaml")):
            raw_text = cfg_path.read_text(encoding="utf-8")
            self.assertNotIn("file:///", raw_text)
            self.assertNotIn("experiments/manifests", raw_text)
            cfg = yaml.safe_load(raw_text)
            prep = cfg["preprocessing"]
            self.assertIs(prep["grayscale"], True)
            self.assertIs(prep["strip_audio"], True)
            self.assertEqual(prep["input_modality"], "visual_only")
            paths = cfg["paths"]
            self.assertTrue(paths["manifest_dir"].startswith("data/manifests"))
            self.assertTrue(paths["roi_cache_dir"].startswith("data/processed/roi/"))
            for key, val in paths.items():
                if key.endswith("_manifest"):
                    self.assertTrue(val.startswith(paths["manifest_dir"]))
            if "vocab_path" in paths:
                self.assertEqual(paths["vocab_path"], "data/manifests/vocab.json")

        protocol_text = (repo_root / "experiments" / "data_protocol.md").read_text(encoding="utf-8")
        self.assertNotIn("file:///", protocol_text)
        self.assertNotIn("experiments/manifests/", protocol_text)
        self.assertNotIn("audit_voxmm_feasibility.py", protocol_text)

    def test_committed_manifest_summary_and_vicocktail_yaml_filter_metadata(self):
        repo_root = Path(__file__).resolve().parents[1]
        summary_path = repo_root / "data" / "manifests" / "manifest_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        self.assertEqual(
            summary["filter_config"],
            {
                "min_duration_sec": 0.6,
                "max_duration_sec": 8.0,
                "filter_clean_transcript": True,
                "preserve_test_tsv": True,
            },
        )
        self.assertAlmostEqual(
            summary["total_train_pool_hours"],
            summary["splits"]["train_30h"]["duration_hr"],
            places=4,
        )
        self.assertEqual(summary["inspect_summary"]["scope"], "pre_filter_raw_inspect")

        cleaned = summary["cleaned_summary"]
        self.assertEqual(cleaned["scope"], "post_filter_manifests")
        self.assertEqual(cleaned["splits_included"], ["train_30h", "val", "test"])
        self.assertEqual(
            cleaned["num_samples"],
            summary["splits"]["train_30h"]["num_samples"]
            + summary["splits"]["val"]["num_samples"]
            + summary["splits"]["test"]["num_samples"],
        )
        self.assertEqual(
            cleaned["num_speakers"],
            summary["splits"]["train_30h"]["num_speakers"]
            + summary["splits"]["val"]["num_speakers"]
            + summary["splits"]["test"]["num_speakers"],
        )
        self.assertAlmostEqual(
            cleaned["duration_hr"],
            round(
                (
                    summary["splits"]["train_30h"]["duration_sec"]
                    + summary["splits"]["val"]["duration_sec"]
                    + summary["splits"]["test"]["duration_sec"]
                )
                / 3600.0,
                4,
            ),
            places=4,
        )

        for cfg_name in ("vicocktail_10h.yaml", "vicocktail_30h.yaml"):
            cfg = yaml.safe_load(
                (repo_root / "configs" / "data" / cfg_name).read_text(encoding="utf-8")
            )
            prep = cfg["preprocessing"]
            self.assertEqual(prep["min_duration_sec"], 0.6)
            self.assertEqual(prep["max_duration_sec"], 8.0)

    def test_clean_existing_syncs_filter_config_pool_hours_and_cleaned_summary(self):
        with TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            repo_root = tmp / "repo"
            manifests_dir = repo_root / "data" / "manifests"
            manifests_dir.mkdir(parents=True)

            def _make_row(
                clip_id: str,
                spk: str,
                num_frames: int,
                transcript: str,
                split: str,
            ) -> dict[str, str]:
                return {
                    "id": clip_id,
                    "video_path": f"data/raw/vicocktail/data/avvn-{split}-000000.tar::{clip_id}.video",
                    "roi_path": f"data/processed/roi/vicocktail/{split}/{spk}/{clip_id}.npy",
                    "num_frames": str(num_frames),
                    "duration_sec": f"{num_frames / 25.0:.4f}",
                    "speaker_id": spk,
                    "transcript": transcript,
                    "split": split,
                }

            clean_train = [
                _make_row(f"tr{i:02d}", f"spk{i % 16:02d}", 50, "xin chào việt nam", "train")
                for i in range(32)
            ]
            dirty_train = [
                _make_row("tr_short", "spk16", 10, "xin chào", "train"),
                _make_row("tr_garbage", "spk17", 50, "gút ta đờ sơ sét su kem phin", "train"),
            ]
            clean_val = [
                _make_row("val00", "valspk0", 50, "tôi yêu tiếng việt", "val"),
                _make_row("val_short", "valspk1", 10, "ngắn", "val"),
            ]
            original_test_rows = [
                _make_row("ts00", "tsspk0", 50, 'xin chào, "việt nam"', "test"),
            ]

            def _write(path: Path, rows: list[dict[str, str]]) -> None:
                with path.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=MANIFEST_COLUMNS,
                        delimiter="\t",
                        lineterminator="\n",
                    )
                    writer.writeheader()
                    writer.writerows(rows)

            _write(manifests_dir / "train_30h.tsv", clean_train + dirty_train)
            _write(manifests_dir / "train_1h.tsv", clean_train[:20] + dirty_train)
            _write(manifests_dir / "overfit_16.tsv", clean_train[:16])
            _write(manifests_dir / "val.tsv", clean_val)
            test_path = manifests_dir / "test.tsv"
            _write(test_path, original_test_rows)
            original_test_text = test_path.read_text(encoding="utf-8")

            summary_path = manifests_dir / "manifest_summary.json"
            summary_path.write_text(
                json.dumps(
                    {
                        "dataset": "vicocktail",
                        "total_train_pool_hours": 99.9999,
                        "inspect_summary": {"total_scanned": 37, "valid_clips": 37},
                        "splits": {},
                    }
                ),
                encoding="utf-8",
            )

            rc = build_manifest.main(
                [
                    "--clean-existing",
                    "--dataset",
                    "vicocktail",
                    "--out-dir",
                    str(manifests_dir),
                    "--repo-root",
                    str(repo_root),
                    "--min-duration-sec",
                    "0.8",
                    "--max-duration-sec",
                    "7.5",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(test_path.read_text(encoding="utf-8"), original_test_text)

            updated = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(
                updated["filter_config"],
                {
                    "min_duration_sec": 0.8,
                    "max_duration_sec": 7.5,
                    "filter_clean_transcript": True,
                    "preserve_test_tsv": True,
                },
            )
            self.assertEqual(
                updated["total_train_pool_hours"],
                updated["splits"]["train_30h"]["duration_hr"],
            )
            self.assertEqual(updated["inspect_summary"]["scope"], "pre_filter_raw_inspect")
            self.assertEqual(updated["cleaned_summary"]["splits_included"], ["train_30h", "val", "test"])
            self.assertEqual(updated["cleaned_summary"]["num_samples"], 32 + 1 + 1)

    def test_preserve_test_tsv_fails_fast_on_speaker_leakage_with_disk_test(self):
        with TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            repo_root = tmp / "repo"
            raw_root = tmp / "raw" / "vicocktail"
            out_dir = repo_root / "data" / "manifests"
            out_dir.mkdir(parents=True)

            # test.tsv trên đĩa có speaker_id='s1' trùng với train mới sinh (trong khi shard raw test dùng 'testSpk').
            test_tsv = out_dir / "test.tsv"
            original_test = (
                "id\tvideo_path\troi_path\tnum_frames\tduration_sec\tspeaker_id\ttranscript\tsplit\n"
                's1_99999_000000_1_-1.00\tdata/raw/vicocktail/data/avvn-test-000000.tar::0000000000.video\tdata/processed/roi/vicocktail/test/s1/s1_99999_000000_1_-1.00.npy\t50\t2.0000\ts1\txin chào việt nam\ttest\n'
            )
            test_tsv.write_text(original_test, encoding="utf-8")
            sentinel_train = out_dir / "train_0.005h.tsv"
            sentinel_train.write_text("sentinel\n", encoding="utf-8")

            train_samples = [
                {
                    "sample_id": f"s{(i % 3) + 1}_{100 + i:05d}_000000_1_-1.00",
                    "length": "75",
                    "label": "xin chào việt nam",
                    "video": b"v",
                }
                for i in range(40)
            ]
            _write_vicocktail_tar(raw_root / "data" / "avvn-train-000000.tar", train_samples)
            _write_vicocktail_tar(
                raw_root / "data" / "avvn-test-000000.tar",
                [
                    {
                        "sample_id": "testSpk_00001_000000_1_-1.00",
                        "length": "50",
                        "label": "xin chào việt nam",
                        "video": b"v",
                    }
                ],
            )

            with self.assertRaisesRegex(AssertionError, "Speaker leakage"):
                build_manifest.main(
                    [
                        "--dataset",
                        "vicocktail",
                        "--raw-dir",
                        str(raw_root),
                        "--out-dir",
                        str(out_dir),
                        "--repo-root",
                        str(repo_root),
                        "--hours",
                        "0.005",
                        "0.01",
                        "--val-hours",
                        "0.005",
                        "--overfit-size",
                        "4",
                        "--preserve-test-tsv",
                    ]
                )
            self.assertEqual(test_tsv.read_text(encoding="utf-8"), original_test)
            self.assertEqual(sentinel_train.read_text(encoding="utf-8"), "sentinel\n")


if __name__ == "__main__":
    unittest.main()
