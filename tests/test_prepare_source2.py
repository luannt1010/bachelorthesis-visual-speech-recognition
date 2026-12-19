from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.prepare_source2 import (
    _load_completed_speakers_from_manifest,
    _read_existing_roi_frames,
    is_clean_vietnamese_transcript,
    is_single_continuous_face_sequence,
    parse_args,
    read_sources_csv,
)


class TestPrepareSource2(unittest.TestCase):
    def test_is_clean_vietnamese_transcript(self):
        self.assertTrue(is_clean_vietnamese_transcript("xin chào mọi người"))
        self.assertTrue(is_clean_vietnamese_transcript("hôm nay trời rất đẹp"))
        self.assertFalse(is_clean_vietnamese_transcript("hello"))
        self.assertFalse(is_clean_vietnamese_transcript("một"))
        self.assertFalse(is_clean_vietnamese_transcript("năm 2026 rồi"))
        self.assertFalse(is_clean_vietnamese_transcript("wifi bị lỗi"))
        self.assertFalse(is_clean_vietnamese_transcript(""))

    def test_read_sources_csv_skips_comments_and_normalizes_speaker(self):
        with TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sources.csv"
            csv_path.write_text(
                "url_or_path,speaker_id,note\n"
                "# comment line,spk00,ignore\n"
                "https://youtu.be/abc,s2_tv2_spk01,VTV\n",
                encoding="utf-8",
            )
            rows = read_sources_csv(csv_path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["speaker_id"], "s2_tv2_spk01")
            self.assertEqual(rows[0]["url_or_path"], "https://youtu.be/abc")

    def test_parse_args_defaults(self):
        args = parse_args([])
        self.assertEqual(args.min_height, 720)
        self.assertEqual(args.min_duration, 0.6)
        self.assertEqual(args.max_duration, 8.0)
        self.assertEqual(args.max_missing_face_ratio, 0.05)
        self.assertFalse(args.allow_multi_face)
        self.assertEqual(args.beam_size, 2)
        self.assertEqual(args.workers, 4)
        self.assertEqual(args.target_hours, 4.2)
        self.assertFalse(args.no_resume)
        self.assertIsNone(args.cookies_from_browser)
        self.assertIsNone(args.cookies)

    def test_read_existing_roi_frames(self):
        with TemporaryDirectory() as tmpdir:
            valid_path = Path(tmpdir) / "valid.npy"
            np.save(valid_path, np.zeros((10, 96, 96), dtype=np.uint8), allow_pickle=False)
            self.assertEqual(_read_existing_roi_frames(valid_path), 10)

            bad_shape = Path(tmpdir) / "bad.npy"
            np.save(bad_shape, np.zeros((10, 48, 48), dtype=np.uint8), allow_pickle=False)
            self.assertIsNone(_read_existing_roi_frames(bad_shape))
            self.assertIsNone(_read_existing_roi_frames(Path(tmpdir) / "missing.npy"))

    def test_load_completed_speakers_from_manifest(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            roi_ok = root / "ok.npy"
            roi_ok.write_bytes(b"fake")
            manifest = root / "source2.tsv"
            manifest.write_text(
                "id\tvideo_path\troi_path\tnum_frames\tduration_sec\tspeaker_id\ttranscript\tsplit\n"
                "c1\tv1.mp4\tok.npy\t50\t2.0\ts2_tv2_pod01\txin chào\ttrain\n"
                "c2\tv2.mp4\tmissing.npy\t50\t2.0\ts2_tv2_pod02\txin chào\ttrain\n",
                encoding="utf-8",
            )
            grouped = _load_completed_speakers_from_manifest(manifest, root_dir=root)
            self.assertEqual(list(grouped.keys()), ["s2_tv2_pod01"])
            self.assertEqual(len(grouped["s2_tv2_pod01"]), 1)
            self.assertEqual(grouped["s2_tv2_pod01"][0]["duration_sec"], 2.0)

    def test_is_single_continuous_face_sequence(self):
        ok, reason = is_single_continuous_face_sequence(
            [[(100, 100, 120, 120)], [(105, 102, 120, 120)]], 1280, 720
        )
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")

        # Wide shot with 2 faces -> reject
        ok2, reason2 = is_single_continuous_face_sequence(
            [[(100, 100, 120, 120)], [(100, 100, 120, 120), (800, 100, 120, 120)]],
            1280,
            720,
        )
        self.assertFalse(ok2)
        self.assertEqual(reason2, "multi_face_frame")

        # Camera cut / jump between host and guest -> reject
        ok3, reason3 = is_single_continuous_face_sequence(
            [[(100, 100, 120, 120)], [(900, 100, 120, 120)]], 1280, 720
        )
        self.assertFalse(ok3)
        self.assertEqual(reason3, "camera_cut_or_face_jump")


if __name__ == "__main__":
    unittest.main()
