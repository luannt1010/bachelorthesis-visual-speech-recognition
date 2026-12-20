import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import patch

import numpy as np

from scripts.prepare_source2 import (
    REPO_ROOT,
    _YTDLP_INTERMEDIATE_RE,
    _download_or_resolve_video,
    _format_manifest_path,
    _load_completed_speakers_from_manifest,
    _process_single_segment,
    _read_existing_roi_frames,
    _video_identity,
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

    def test_read_sources_csv_deduplicates_url_and_speaker(self):
        with TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sources.csv"
            csv_path.write_text(
                "url_or_path,speaker_id,note\n"
                "https://youtu.be/abc,s2_tv2_spk01,first\n"
                "https://youtu.be/abc,s2_tv2_spk01,dup\n"
                "https://youtu.be/abc,s2_tv2_spk02,other_speaker\n",
                encoding="utf-8",
            )
            rows = read_sources_csv(csv_path)
            self.assertEqual(len(rows), 2)
            self.assertEqual([r["speaker_id"] for r in rows], ["s2_tv2_spk01", "s2_tv2_spk02"])

    def test_video_identity_distinguishes_same_basename_local_files(self):
        with TemporaryDirectory() as tmpdir:
            dir_a = Path(tmpdir) / "a"
            dir_b = Path(tmpdir) / "b"
            dir_a.mkdir()
            dir_b.mkdir()
            vid_a = dir_a / "lecture.mp4"
            vid_b = dir_b / "lecture.mp4"
            self.assertNotEqual(
                _video_identity(vid_a, str(vid_a)),
                _video_identity(vid_b, str(vid_b)),
            )
            url = "https://youtu.be/xyz"
            self.assertEqual(_video_identity(vid_a, url), url)

    def test_process_single_segment_resume_checks_sidecar_meta(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            clip_path = root / "clip.mp4"
            roi_path = root / "clip.npy"
            meta_path = roi_path.with_suffix(".json")
            clip_path.write_bytes(b"clip")
            np.save(roi_path, np.zeros((10, 96, 96), dtype=np.uint8), allow_pickle=False)
            seg = {"start": 1.0, "end": 2.0, "transcript": "xin chào"}
            meta_path.write_text(
                json.dumps(
                    {
                        "start": 1.0,
                        "end": 2.0,
                        "transcript": "xin chào",
                        "allow_multi_face": False,
                        "max_face_jump": 0.25,
                        "max_missing_face_ratio": 0.05,
                    }
                ),
                encoding="utf-8",
            )

            # Matching sidecar meta -> reuses without calling cut/extract
            with patch("scripts.prepare_source2._cut_clip") as mock_cut:
                row, reason = _process_single_segment(
                    video_path=root / "src.mp4",
                    speaker_id="spk1",
                    clip_id="c1",
                    seg=seg,
                    clip_path=clip_path,
                    roi_path=roi_path,
                    allow_multi_face=False,
                    max_face_jump=0.25,
                    max_missing_face_ratio=0.05,
                    resume=True,
                )
                mock_cut.assert_not_called()
                self.assertIsNotNone(row)
                self.assertIsNone(reason)

            # Changed transcript -> must re-cut & re-extract
            seg_changed = {"start": 1.0, "end": 2.0, "transcript": "tạm biệt"}
            with (
                patch("scripts.prepare_source2._cut_clip") as mock_cut,
                patch("scripts.prepare_source2._check_clip_single_frontal_face", return_value=(True, "ok")),
                patch(
                    "scripts.prepare_source2.extract_mouth_roi_from_video",
                    return_value=(np.zeros((12, 96, 96), dtype=np.uint8), {"missing_face_ratio": 0.0}),
                ),
            ):
                row2, reason2 = _process_single_segment(
                    video_path=root / "src.mp4",
                    speaker_id="spk1",
                    clip_id="c1",
                    seg=seg_changed,
                    clip_path=clip_path,
                    roi_path=roi_path,
                    allow_multi_face=False,
                    max_face_jump=0.25,
                    max_missing_face_ratio=0.05,
                    resume=True,
                )
                mock_cut.assert_called_once()
                self.assertIsNotNone(row2)
                self.assertIsNone(reason2)
                self.assertEqual(row2["num_frames"], 12)
                saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                self.assertEqual(saved_meta["transcript"], "tạm biệt")

    def test_format_manifest_path_inside_and_outside_repo(self):
        inside = REPO_ROOT / "data" / "processed" / "roi" / "sample.npy"
        self.assertEqual(_format_manifest_path(inside), "data/processed/roi/sample.npy")
        with TemporaryDirectory() as tmpdir:
            outside = Path(tmpdir) / "sample.npy"
            formatted = _format_manifest_path(outside)
            self.assertEqual(formatted, outside.resolve().as_posix())

    def test_ytdlp_intermediate_regex(self):
        self.assertIsNotNone(_YTDLP_INTERMEDIATE_RE.search("spk_abc123.f137.mp4"))
        self.assertIsNotNone(_YTDLP_INTERMEDIATE_RE.search("spk_abc123.f251.webm"))
        self.assertIsNone(_YTDLP_INTERMEDIATE_RE.search("spk_abc123.mp4"))

    def test_download_uses_progressive_format_without_ffmpeg(self):
        captured_opts = []

        class FakeYDL:
            def __init__(self, opts):
                captured_opts.append(opts)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def download(self, urls):
                out_tmpl = captured_opts[-1]["outtmpl"]
                out_path = Path(out_tmpl.replace("%(ext)s", "mp4"))
                out_path.write_bytes(b"video")

        fake_yt_dlp = types.SimpleNamespace(YoutubeDL=FakeYDL)
        with (
            TemporaryDirectory() as tmpdir,
            patch.dict(sys.modules, {"yt_dlp": fake_yt_dlp}),
            patch("scripts.prepare_source2.shutil.which", return_value=None),
        ):
            res = _download_or_resolve_video(
                "https://www.youtube.com/watch?v=test123",
                "spk01",
                Path(tmpdir),
                min_height=720,
            )
            self.assertTrue(res.is_file())
            self.assertNotIn("bv*+ba", captured_opts[0]["format"])
            self.assertNotIn("merge_output_format", captured_opts[0])


if __name__ == "__main__":
    unittest.main()
