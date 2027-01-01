import csv
import io
import json
import sys
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts import extract_roi, finetune_b1
from src.data.dataset import MANIFEST_COLUMNS, VSRDataset, collate_fn
from src.data.sources import validate_manifest_consistency
from src.data.tokenizer import CharTokenizer
from src.preprocess.mouth_roi import (
    MouthDetection,
    _landmarks_to_mouth_detection,
    build_visual_qa_contact_sheet,
    extract_mouth_roi_from_frames,
    interpolate_detections,
)


def _make_fake_cv2(frames_bgr_by_tag: list[np.ndarray], fps: float = 25.0):
    """Tạo đối tượng cv2 giả lập thuần NumPy phục vụ unit test CI không có opencv-python."""

    class _FakeCapture:
        def __init__(self, frames: np.ndarray) -> None:
            self._frames = frames
            self._idx = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            if prop_id == 5:  # CAP_PROP_FPS
                return fps
            if prop_id == 7:  # CAP_PROP_FRAME_COUNT
                return float(len(self._frames))
            return 0.0

        def read(self):
            if self._idx >= len(self._frames):
                return False, None
            frame = self._frames[self._idx]
            self._idx += 1
            return True, frame

        def release(self) -> None:
            pass

    class _FakeCV2:
        CAP_PROP_FPS = 5
        CAP_PROP_FRAME_COUNT = 7
        INTER_AREA = 3
        INTER_LINEAR = 1
        BORDER_REPLICATE = 1
        FONT_HERSHEY_SIMPLEX = 0
        LINE_AA = 16

        def __init__(self) -> None:
            self._call = 0

        def VideoCapture(self, _path: str) -> _FakeCapture:
            frames = frames_bgr_by_tag[min(self._call, len(frames_bgr_by_tag) - 1)]
            self._call += 1
            return _FakeCapture(frames)

        def resize(self, img: np.ndarray, dsize: tuple[int, int], interpolation: int = 1):
            w, h = dsize
            yy = np.linspace(0, max(0, img.shape[0] - 1), h).astype(int)
            xx = np.linspace(0, max(0, img.shape[1] - 1), w).astype(int)
            return img[np.ix_(yy, xx)]

        def getRotationMatrix2D(self, center, angle, scale):
            return np.eye(2, 3, dtype=np.float32)

        def warpAffine(self, img, _m, dsize, flags=1, borderMode=1):
            return img

        def putText(self, *args, **kwargs):
            return None

        def imwrite(self, *args, **kwargs):
            return False

    return _FakeCV2()


class TestT1PreprocessAndExtractROI(unittest.TestCase):
    def test_modality_lock_rejects_audio(self):
        frames = np.zeros((4, 96, 96), dtype=np.uint8)
        with self.assertRaises(ValueError):
            extract_mouth_roi_from_frames(frames, precropped_lip_roi=True, strip_audio=False)
        with self.assertRaises(ValueError):
            extract_mouth_roi_from_frames(
                frames, precropped_lip_roi=True, input_modality="audio_visual"
            )

    def test_precropped_rgb_to_gray_resize_and_fps_resampling_pure_numpy(self):
        # Chạy hoàn toàn không có cv2/mediapipe như GitHub Actions CI.
        with patch.dict(sys.modules, {"cv2": None, "mediapipe": None}):
            # 10 frames @ 50 FPS, 112x112 RGB màu đỏ thuần -> R=200 => luminance ~ 60
            rgb = np.zeros((10, 112, 112, 3), dtype=np.uint8)
            rgb[..., 0] = 200
            roi, stats = extract_mouth_roi_from_frames(
                rgb,
                source_fps=50.0,
                target_fps=25.0,
                roi_size=(96, 96),
                precropped_lip_roi=True,
                color_order="rgb",
            )
            self.assertEqual(roi.shape, (5, 96, 96))
            self.assertEqual(roi.dtype, np.uint8)
            self.assertTrue(np.all(np.abs(roi.astype(np.int32) - 60) <= 1))
            self.assertEqual(stats["missing_face_ratio"], 0.0)
            self.assertTrue(stats["strip_audio"])
            self.assertEqual(stats["input_modality"], "visual_only")

            # Đúng 96x96 @ 25 FPS: bảo toàn 1:1 từng pixel.
            exact_gray = np.arange(4 * 96 * 96, dtype=np.uint8).reshape(4, 96, 96)
            roi_exact, stats_exact = extract_mouth_roi_from_frames(
                exact_gray,
                source_fps=25.0,
                target_fps=25.0,
                precropped_lip_roi=True,
            )
            np.testing.assert_array_equal(roi_exact, exact_gray)
            self.assertEqual(stats_exact["num_frames"], 4)

    def test_full_frame_interpolation_smoothing_and_heuristic_fallback(self):
        # Kiểm tra nội suy tuyến tính khi mất mặt ở frame [2, 3].
        dets = [
            MouthDetection(cx=100.0, cy=140.0, side=60.0, roll_deg=0.0),
            MouthDetection(cx=100.0, cy=140.0, side=60.0, roll_deg=0.0),
            None,
            None,
            MouthDetection(cx=130.0, cy=140.0, side=60.0, roll_deg=0.0),
        ]
        interp, missing_ratio = interpolate_detections(dets, frame_shape=(240, 320))
        self.assertAlmostEqual(missing_ratio, 0.4)
        self.assertAlmostEqual(interp[2].cx, 110.0)
        self.assertAlmostEqual(interp[3].cx, 120.0)

        with patch.dict(sys.modules, {"cv2": None, "mediapipe": None}):
            # Tạo chuỗi RGB giả lập khuôn mặt màu da trên nền xanh biển + vùng miệng sáng.
            frames = np.zeros((8, 240, 320, 3), dtype=np.uint8)
            frames[..., 2] = 180  # nền xanh dương
            frames[:, 50:190, 100:220] = [210, 165, 130]  # mặt màu da (RGB)
            for t in range(8):
                # Vẽ miệng sẫm màu hơn chuyển động nhẹ.
                frames[t, 148:168, 140:180] = [160, 70 + t * 5, 70]

            call_log: list[int] = []

            def _mock_detector(_frame: np.ndarray, idx: int) -> MouthDetection | None:
                call_log.append(idx)
                if idx in (2, 3):
                    return None
                return MouthDetection(cx=160.0, cy=158.0, side=64.0, roll_deg=2.0)

            roi, stats = extract_mouth_roi_from_frames(
                frames,
                source_fps=25.0,
                target_fps=25.0,
                precropped_lip_roi=False,
                face_detector_fn=_mock_detector,
            )
            self.assertEqual(len(call_log), 8)
            self.assertEqual(roi.shape, (8, 96, 96))
            self.assertEqual(roi.dtype, np.uint8)
            self.assertAlmostEqual(stats["missing_face_ratio"], 2 / 8)

            # Kiểm tra heuristic detector (không cần custom fn, không cần cv2/mediapipe).
            roi_heur, stats_heur = extract_mouth_roi_from_frames(
                frames,
                source_fps=25.0,
                target_fps=25.0,
                precropped_lip_roi=False,
                detector="heuristic",
            )
            self.assertEqual(roi_heur.shape, (8, 96, 96))
            self.assertEqual(roi_heur.dtype, np.uint8)
            self.assertEqual(stats_heur["detector"], "heuristic")
            self.assertEqual(stats_heur["missing_face_ratio"], 0.0)

            # Frame đen đồng nhất -> báo missing_face_ratio == 1.0 mà không crash.
            blank = np.zeros((3, 120, 120, 3), dtype=np.uint8)
            roi_blank, stats_blank = extract_mouth_roi_from_frames(
                blank, precropped_lip_roi=False, detector="heuristic"
            )
            self.assertEqual(roi_blank.shape, (3, 96, 96))
            self.assertEqual(stats_blank["missing_face_ratio"], 1.0)

    def test_extract_roi_tar_skip_update_manifest_profiler_qa_and_dataset_load(self):
        with TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            repo_root = tmp / "repo"
            raw_root = tmp / "external_raw"
            tar_path = raw_root / "vicocktail" / "data" / "avvn-train-000000.tar"
            tar_path.parent.mkdir(parents=True)

            clips = [
                ("spk1_00001_000000_1_-1.00", "xin chào"),
                ("spk1_00002_000000_1_-1.00", "việt nam"),
                ("spk2_00001_000000_1_-1.00", "tiếng việt"),
                ("spk2_00002_000000_1_-1.00", "cô ấy"),
            ]
            with tarfile.open(tar_path, "w") as tf:
                for idx, (cid, text) in enumerate(clips):
                    key = f"{idx:010d}"
                    for ext, payload in (
                        ("sample_id", cid.encode("utf-8")),
                        ("length", b"10"),
                        ("label", text.encode("utf-8")),
                        ("video", f"fake_video_bytes_{idx}".encode()),
                    ):
                        info = tarfile.TarInfo(name=f"{key}.{ext}")
                        info.size = len(payload)
                        tf.addfile(info, io.BytesIO(payload))

            manifest_path = repo_root / "data" / "manifests" / "train_1h.tsv"
            manifest_path.parent.mkdir(parents=True)
            rows = []
            for idx, (cid, text) in enumerate(clips):
                spk = cid.split("_")[0]
                rows.append(
                    {
                        "id": cid,
                        "video_path": f"data/raw/vicocktail/data/avvn-train-000000.tar::{idx:010d}.video",
                        "roi_path": f"data/processed/roi/vicocktail/train/{spk}/{cid}.npy",
                        "num_frames": "10",  # Cố tình lệch so với 12 frame giải mã thực tế.
                        "duration_sec": "0.4000",
                        "speaker_id": spk,
                        "transcript": text,
                        "split": "train",
                    }
                )
            with manifest_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)

            # Giả lập video thực tế có 12 frames (96x96 BGR) khác giá trị 10 ban đầu trong manifest.
            fake_frames = [
                np.full((12, 96, 96, 3), 40 + idx * 30, dtype=np.uint8)
                for idx in range(len(clips))
            ]
            fake_cv2 = _make_fake_cv2(fake_frames, fps=25.0)
            qa_dir = repo_root / "data" / "processed" / "roi" / "qa"
            stats_path = repo_root / "data" / "processed" / "roi" / "preprocess_stats.json"

            with patch.dict(sys.modules, {"cv2": fake_cv2}):
                summary = extract_roi.run_extraction(
                    [manifest_path],
                    repo_root=repo_root,
                    raw_root=raw_root,
                    skip_existing=True,
                    update_manifest_frames=True,
                    stats_out=stats_path,
                    qa_out=qa_dir,
                    qa_samples=4,
                    seed=42,
                )

            self.assertEqual(summary["num_clips_extracted"], 4)
            self.assertEqual(summary["num_clips_failed"], 0)
            self.assertEqual(summary["total_frames"], 48)
            self.assertGreaterEqual(summary["preprocess_sec"], 0.0)
            self.assertTrue(summary["strip_audio"])
            self.assertEqual(summary["input_modality"], "visual_only")
            self.assertEqual(summary["mode"], "auto")
            self.assertIs(summary["precropped_lip_roi"], True)

            stats_disk = json.loads(stats_path.read_text(encoding="utf-8"))
            self.assertEqual(stats_disk["num_clips_extracted"], 4)
            self.assertEqual(stats_disk["mode"], "auto")
            self.assertIs(stats_disk["precropped_lip_roi"], True)

            # Kiểm tra --skip-existing bỏ qua 4 clip đã trích ở lượt chạy thứ 2:
            # không đo detector mới nên missing_face_ratio phải là None (không gán cứng 0.0).
            qa_skip_dir = repo_root / "data" / "processed" / "roi" / "qa_skip"
            with patch.dict(sys.modules, {"cv2": None}):
                summary_skip = extract_roi.run_extraction(
                    [manifest_path],
                    repo_root=repo_root,
                    raw_root=raw_root,
                    skip_existing=True,
                    update_manifest_frames=True,
                    stats_out=stats_path,
                    qa_out=qa_skip_dir,
                    qa_samples=4,
                )
            self.assertEqual(summary_skip["num_clips_extracted"], 0)
            self.assertEqual(summary_skip["num_clips_skipped"], 4)
            self.assertIsNone(summary_skip["mean_missing_face_ratio"])
            self.assertIsNone(summary_skip["max_missing_face_ratio"])
            self.assertEqual(summary_skip["mode"], "auto")
            self.assertIs(summary_skip["precropped_lip_roi"], True)

            qa_skip_data = json.loads((qa_skip_dir / "qa_summary.json").read_text(encoding="utf-8"))
            self.assertIsNone(qa_skip_data["mean_missing_face_ratio"])
            self.assertIsNone(qa_skip_data["max_missing_face_ratio"])
            self.assertTrue(all(s["missing_face_ratio"] is None for s in qa_skip_data["samples"]))

            # Kiểm tra --qa-only cũng trả missing_face_ratio = None.
            qa_only_dir = repo_root / "data" / "processed" / "roi" / "qa_only"
            with patch.dict(sys.modules, {"cv2": None}):
                summary_qa_only = extract_roi.run_extraction(
                    [manifest_path],
                    repo_root=repo_root,
                    qa_only=True,
                    stats_out=stats_path,
                    qa_out=qa_only_dir,
                    qa_samples=2,
                )
            self.assertIsNone(summary_qa_only["mean_missing_face_ratio"])
            self.assertIsNone(summary_qa_only["max_missing_face_ratio"])

            # Kiểm tra Visual QA contact sheet PNG hợp lệ (chữ ký PNG) & qa_summary.json.
            sheet_file = qa_dir / "qa_contact_sheet.png"
            qa_summary_file = qa_dir / "qa_summary.json"
            self.assertTrue(sheet_file.is_file())
            self.assertTrue(sheet_file.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            qa_data = json.loads(qa_summary_file.read_text(encoding="utf-8"))
            self.assertEqual(qa_data["num_sampled"], 4)
            self.assertEqual(qa_data["frames_per_clip"], 4)
            self.assertEqual(qa_data["min_frames"], 12)
            self.assertEqual(qa_data["max_frames"], 12)

            # Kiểm tra build_visual_qa_contact_sheet thuần NumPy không cần cv2.
            with patch.dict(sys.modules, {"cv2": None}):
                pure_sheet, _, _ = build_visual_qa_contact_sheet(
                    [
                        {
                            "id": r["id"],
                            "roi_path": r["roi_path"],
                            "roi_abs_path": repo_root / r["roi_path"],
                            "missing_face_ratio": 0.0,
                        }
                        for r in rows
                    ],
                    tmp / "pure_qa",
                    num_samples=2,
                )
                self.assertTrue(pure_sheet.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

            # Kiểm tra manifest đã đồng bộ num_frames=12 và đọc thẳng vào VSRDataset + finetune_b1.
            tok = CharTokenizer.build_from_manifest(manifest_path, split="train")
            ds = VSRDataset(manifest_path, tokenizer=tok, split="train", root_dir=repo_root)
            batch = collate_fn([ds[i] for i in range(len(ds))])
            self.assertEqual(tuple(batch["videos"].shape), (4, 1, 12, 88, 88))
            self.assertEqual(batch["video_lens"].tolist(), [12, 12, 12, 12])
            b1_rows = finetune_b1._read_manifest(manifest_path, split="train", require_frames=True)
            self.assertTrue(all(r["num_frames"] == "12" for r in b1_rows))

    def test_cross_manifest_sync_and_validate_manifest_consistency(self):
        with TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            repo_root = tmp / "repo"
            m_dir = repo_root / "data" / "manifests"
            m_dir.mkdir(parents=True)

            base_rows = [
                {
                    "id": f"spk1_{i:05d}_000000_1_-1.00",
                    "video_path": f"data/raw/vicocktail/data/avvn-train-000000.tar::{i:010d}.video",
                    "roi_path": f"data/processed/roi/vicocktail/train/spk1/spk1_{i:05d}_000000_1_-1.00.npy",
                    "num_frames": "10",
                    "duration_sec": "0.4000",
                    "speaker_id": "spk1",
                    "transcript": f"mẫu thử {i}",
                    "split": "train",
                }
                for i in range(6)
            ]

            def _write_tsv(path: Path, subset: list[dict[str, str]]) -> None:
                with path.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(
                        f, fieldnames=MANIFEST_COLUMNS, delimiter="\t", lineterminator="\n"
                    )
                    writer.writeheader()
                    writer.writerows(subset)

            p_5h = m_dir / "train_5h.tsv"
            p_10h = m_dir / "train_10h.tsv"
            p_30h = m_dir / "train_30h.tsv"
            _write_tsv(p_5h, base_rows[:2])
            _write_tsv(p_10h, base_rows[:4])
            _write_tsv(p_30h, base_rows[:6])

            # Ghi summary cũ (chưa đồng bộ) để kiểm tra tự động cập nhật lại.
            summary_path = m_dir / "manifest_summary.json"
            summary_path.write_text(
                json.dumps(
                    {
                        "dataset": "vicocktail",
                        "splits": {
                            "train_5h": {"num_samples": 2, "num_speakers": 1, "duration_sec": 0.8, "duration_hr": 0.0002},
                            "train_10h": {"num_samples": 4, "num_speakers": 1, "duration_sec": 1.6, "duration_hr": 0.0004},
                            "train_30h": {"num_samples": 6, "num_speakers": 1, "duration_sec": 2.4, "duration_hr": 0.0007},
                        },
                    }
                ),
                encoding="utf-8",
            )

            # Tạo file .npy thật cho 2 clip của train_5h với số frame thực tế là 15 (khác 10 trong manifest).
            for row in base_rows[:2]:
                roi_abs = repo_root / row["roi_path"]
                roi_abs.parent.mkdir(parents=True, exist_ok=True)
                np.save(roi_abs, np.zeros((15, 96, 96), dtype=np.uint8), allow_pickle=False)

            # Chạy extract_roi chỉ truyền train_5h.tsv + --skip-existing + --update-manifest-frames:
            # phải tự động đồng bộ luôn cả train_10h.tsv, train_30h.tsv và manifest_summary.json.
            with patch.dict(sys.modules, {"cv2": None}):
                res = extract_roi.run_extraction(
                    [p_5h],
                    repo_root=repo_root,
                    skip_existing=True,
                    update_manifest_frames=True,
                    stats_out=tmp / "stats.json",
                )

            self.assertEqual(len(res["updated_manifests"]), 3)
            self.assertEqual(len(res["updated_summaries"]), 1)
            self.assertIsNone(res["mean_missing_face_ratio"])
            self.assertEqual(res["mode"], "auto")
            self.assertIs(res["precropped_lip_roi"], True)

            for path, expected_len in ((p_5h, 2), (p_10h, 4), (p_30h, 6)):
                with path.open("r", encoding="utf-8", newline="") as f:
                    loaded = list(csv.DictReader(f, delimiter="\t"))
                self.assertEqual(len(loaded), expected_len)
                for idx in range(2):
                    self.assertEqual(loaded[idx]["num_frames"], "15")
                    self.assertEqual(loaded[idx]["duration_sec"], "0.6000")

            # Tổng mới của train_5h = 2 * 0.6 = 1.2s; train_10h = 2*0.6 + 2*0.4 = 2.0s; train_30h = 2*0.6 + 4*0.4 = 2.8s.
            new_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(new_summary["splits"]["train_5h"]["duration_sec"], 1.2)
            self.assertEqual(new_summary["splits"]["train_5h"]["total_frames"], 30)
            self.assertEqual(new_summary["splits"]["train_10h"]["duration_sec"], 2.0)
            self.assertEqual(new_summary["splits"]["train_10h"]["total_frames"], 50)
            self.assertEqual(new_summary["splits"]["train_30h"]["duration_sec"], 2.8)
            self.assertEqual(new_summary["splits"]["train_30h"]["total_frames"], 70)

            # Kiểm tra validate_manifest_consistency phát hiện ngay nếu cố tình làm lệch 1 tệp.
            bad_rows = [dict(r) for r in base_rows[:4]]
            bad_rows[0]["num_frames"] = "14"
            bad_rows[0]["duration_sec"] = "0.5600"
            _write_tsv(p_10h, bad_rows)
            with self.assertRaises(ValueError) as ctx:
                validate_manifest_consistency([p_5h, p_10h, p_30h])
            self.assertIn(base_rows[0]["roi_path"], str(ctx.exception))

    def test_mar_calculation_and_roi_quality_stats(self):
        class _Pt:
            def __init__(self, x: float, y: float) -> None:
                self.x = x
                self.y = y

        landmarks = [_Pt(0.5, 0.5) for _ in range(468)]
        # Eyes for roll=0
        landmarks[33] = _Pt(0.35, 0.35)
        landmarks[133] = _Pt(0.42, 0.35)
        landmarks[362] = _Pt(0.58, 0.35)
        landmarks[263] = _Pt(0.65, 0.35)
        # Lip corners: width = 0.2 * 100 = 20px
        landmarks[61] = _Pt(0.40, 0.65)
        landmarks[291] = _Pt(0.60, 0.65)
        # Inner lip vertical gaps: 0.05 * 100 = 5px -> MAR = 5/20 = 0.25
        for upper, lower in ((13, 14), (82, 87), (312, 317)):
            landmarks[upper] = _Pt(0.50, 0.625)
            landmarks[lower] = _Pt(0.50, 0.675)

        det = _landmarks_to_mouth_detection(landmarks, w=100, h=100)
        self.assertIsNotNone(det.mar)
        self.assertAlmostEqual(det.mar, 0.25, places=4)

        with patch.dict(sys.modules, {"cv2": None, "mediapipe": None}):
            frames = np.full((6, 120, 120, 3), 100, dtype=np.uint8)
            for t in range(6):
                frames[t, 40:80, 40:80] = 60 + t * 20

            def _det_with_mar(_frame: np.ndarray, idx: int) -> MouthDetection | None:
                if idx == 0:
                    return None
                return MouthDetection(cx=60.0, cy=60.0, side=48.0, mar=0.05 + idx * 0.04)

            _, stats = extract_mouth_roi_from_frames(
                frames,
                precropped_lip_roi=False,
                face_detector_fn=_det_with_mar,
            )
            self.assertTrue(stats["edge_missing_face"])
            self.assertAlmostEqual(stats["max_box_jump_ratio"], 0.0, places=5)
            self.assertIn("max_roi_frame_diff", stats)
            self.assertIn("median_roi_frame_diff", stats)
            self.assertIn("roi_diff_spike_ratio", stats)
            self.assertIn("min_frame_std", stats)
            self.assertIsNotNone(stats["mar_std"])
            self.assertGreater(stats["mar_std"], 0.04)
            self.assertGreater(stats["mar_p95_p05"], 0.10)
            self.assertAlmostEqual(stats["mar_max"], 0.25, places=4)


if __name__ == "__main__":
    unittest.main()
