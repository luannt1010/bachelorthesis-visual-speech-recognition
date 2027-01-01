import hashlib
import json
import sys
import types
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.prepare_source2 import (
    REPO_ROOT,
    _PIPELINE_VERSION,
    _YTDLP_INTERMEDIATE_RE,
    _check_clip_single_frontal_face,
    _download_or_resolve_video,
    _format_manifest_path,
    _process_single_segment,
    _read_existing_roi_frames,
    _transcribe_segments_cached,
    _validate_mediapipe_available,
    _video_identity,
    _write_progress_outputs,
    has_scene_cut,
    is_clean_vietnamese_transcript,
    is_single_continuous_face_sequence,
    is_whisper_hallucination,
    parse_args,
    read_sources_csv,
    split_whisper_words_to_segments,
)


class TestPrepareSource2(unittest.TestCase):
    def test_is_clean_vietnamese_transcript(self):
        self.assertTrue(is_clean_vietnamese_transcript("xin chào mọi người"))
        self.assertTrue(is_clean_vietnamese_transcript("hôm nay trời rất đẹp"))
        self.assertFalse(is_clean_vietnamese_transcript("hello"))
        self.assertFalse(is_clean_vietnamese_transcript("một"))
        self.assertFalse(is_clean_vietnamese_transcript("năm 2026 rồi"))
        self.assertFalse(is_clean_vietnamese_transcript("wifi bị lỗi"))
        self.assertFalse(is_clean_vietnamese_transcript("xin chào, mọi người"))
        self.assertFalse(is_clean_vietnamese_transcript("hôm nay."))
        self.assertFalse(is_clean_vietnamese_transcript("bạn khỏe không?"))
        self.assertFalse(is_clean_vietnamese_transcript("a & b"))
        self.assertFalse(is_clean_vietnamese_transcript("nhạc nền ♪"))
        self.assertFalse(is_clean_vietnamese_transcript("xin chào 你好"))
        self.assertFalse(is_clean_vietnamese_transcript(""))
        # Strict Vietnamese phonotactic / loanword / repetition filtering
        self.assertFalse(is_clean_vietnamese_transcript("có thể là một hacker khác"))
        self.assertFalse(is_clean_vietnamese_transcript("nó là starter code"))
        self.assertFalse(is_clean_vietnamese_transcript("ok ok"))
        self.assertFalse(is_clean_vietnamese_transcript("cổ cổ cổ"))
        self.assertFalse(is_clean_vietnamese_transcript("xem clip này nha"))
        self.assertFalse(is_clean_vietnamese_transcript("mặc áo vest đẹp"))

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
        self.assertEqual(args.beam_size, 5)
        self.assertEqual(args.batch_size, 8)
        self.assertEqual(args.min_avg_logprob, -0.4)
        self.assertAlmostEqual(args.max_no_speech_prob_confident, 0.85)
        self.assertAlmostEqual(args.confident_logprob, -0.25)
        self.assertAlmostEqual(args.max_internal_pause, 0.25)
        self.assertAlmostEqual(args.target_chunk_sec, 3.0)
        self.assertEqual(args.workers, 4)
        self.assertEqual(args.target_hours, 4.2)
        self.assertEqual(args.detector, "mediapipe")
        self.assertEqual(args.export_audio_qa, 0)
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
                        "pipeline_version": _PIPELINE_VERSION,
                        "start": 1.0,
                        "end": 2.0,
                        "transcript": "xin chào",
                        "allow_multi_face": False,
                        "max_face_jump": 0.25,
                        "max_missing_face_ratio": 0.05,
                        "detector": "mediapipe",
                        "max_mouth_box_jump": 0.22,
                        "max_roi_diff": 22.0,
                        "max_roi_diff_ratio": 3.5,
                        "hard_roi_diff": 32.0,
                        "min_frame_std": 12.0,
                        "min_mar_std": 0.022,
                        "min_mar_range": 0.06,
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
                    detector="mediapipe",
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
                    detector="mediapipe",
                    resume=True,
                )
                mock_cut.assert_called_once()
                self.assertIsNotNone(row2)
                self.assertIsNone(reason2)
                self.assertEqual(row2["num_frames"], 12)
                saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                self.assertEqual(saved_meta["transcript"], "tạm biệt")
                self.assertEqual(saved_meta["detector"], "mediapipe")

    def test_process_single_segment_unlinks_stale_roi_and_sidecar_on_reject(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            clip_path = root / "clip.mp4"
            roi_path = root / "clip.npy"
            meta_path = roi_path.with_suffix(".json")
            clip_path.write_bytes(b"clip")
            roi_path.write_bytes(b"old-roi")
            meta_path.write_text("{}", encoding="utf-8")

            with (
                patch("scripts.prepare_source2._cut_clip"),
                patch(
                    "scripts.prepare_source2._check_clip_single_frontal_face",
                    return_value=(False, "multi_face_frame"),
                ),
            ):
                row, reason = _process_single_segment(
                    video_path=root / "src.mp4",
                    speaker_id="spk1",
                    clip_id="c1",
                    seg={"start": 1.0, "end": 2.0, "transcript": "xin chào"},
                    clip_path=clip_path,
                    roi_path=roi_path,
                    allow_multi_face=False,
                    max_face_jump=0.25,
                    max_missing_face_ratio=0.05,
                    detector="mediapipe",
                    resume=True,
                )
                self.assertIsNone(row)
                self.assertEqual(reason, "multi_face_frame")
                self.assertFalse(clip_path.exists())
                self.assertFalse(roi_path.exists())
                self.assertFalse(meta_path.exists())

    def test_read_sources_csv_deduplicates_canonical_local_paths(self):
        with TemporaryDirectory() as tmpdir:
            vid = Path(tmpdir) / "lec.mp4"
            vid.write_bytes(b"video")
            csv_path = Path(tmpdir) / "sources.csv"
            p_fwd = vid.resolve().as_posix()
            p_back = str(vid.resolve())
            csv_path.write_text(
                "url_or_path,speaker_id,note\n"
                f"{p_fwd},s2_tv2_spk01,fwd\n"
                f"{p_back},s2_tv2_spk01,back\n",
                encoding="utf-8",
            )
            rows = read_sources_csv(csv_path)
            self.assertEqual(len(rows), 1)

    def test_download_replaces_low_res_cache_and_reuses_valid_mkv(self):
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
                out_path.write_bytes(b"new-hd-video")

        fake_yt_dlp = types.SimpleNamespace(YoutubeDL=FakeYDL)
        url = "https://www.youtube.com/watch?v=lowres123"
        url_hash = hashlib.sha1(url.encode()).hexdigest()[:10]
        with TemporaryDirectory() as tmpdir:
            raw_dir = Path(tmpdir)
            low_mp4 = raw_dir / f"spk01_{url_hash}.mp4"
            low_mp4.write_bytes(b"old-360p")

            with (
                patch.dict(sys.modules, {"yt_dlp": fake_yt_dlp}),
                patch("scripts.prepare_source2.shutil.which", return_value="ffmpeg"),
                patch("scripts.prepare_source2._check_video_height", return_value=360),
            ):
                res = _download_or_resolve_video(url, "spk01", raw_dir, min_height=720)
                self.assertEqual(res, low_mp4)
                self.assertEqual(res.read_bytes(), b"new-hd-video")
                self.assertNotIn("/bv*+ba/b", captured_opts[0]["format"])

            low_mp4.unlink()
            valid_mkv = raw_dir / f"spk01_{url_hash}.mkv"
            valid_mkv.write_bytes(b"hd-mkv")
            captured_opts.clear()
            with (
                patch.dict(sys.modules, {"yt_dlp": fake_yt_dlp}),
                patch("scripts.prepare_source2._check_video_height", return_value=720),
            ):
                res2 = _download_or_resolve_video(url, "spk01", raw_dir, min_height=720)
                self.assertEqual(res2, valid_mkv)
                self.assertEqual(len(captured_opts), 0)

    def test_check_clip_single_frontal_face_raises_when_cascade_empty(self):
        class EmptyClassifier:
            def __init__(self, _path):
                pass

            def empty(self):
                return True

        fake_cv2 = types.SimpleNamespace(
            data=types.SimpleNamespace(haarcascades="C:/missing"),
            CascadeClassifier=EmptyClassifier,
        )
        with (
            patch.dict(sys.modules, {"cv2": fake_cv2}),
            self.assertRaises(RuntimeError),
        ):
            _check_clip_single_frontal_face(Path("dummy.mp4"))

    def test_write_progress_outputs_preserves_existing_manifest_when_empty(self):
        with TemporaryDirectory() as tmpdir:
            manifest = Path(tmpdir) / "source2.tsv"
            original = "id\tvideo_path\troi_path\tnum_frames\tduration_sec\tspeaker_id\ttranscript\tsplit\nc1\tv.mp4\tr.npy\t25\t1.0\tspk1\txin chào\ttrain\n"
            manifest.write_text(original, encoding="utf-8")
            _write_progress_outputs(manifest, [], defaultdict(float), Counter())
            self.assertEqual(manifest.read_text(encoding="utf-8"), original)

    def test_validate_mediapipe_available(self):
        with patch.dict(sys.modules, {"mediapipe": None}), self.assertRaises(RuntimeError):
            _validate_mediapipe_available()

        bare_mp = types.SimpleNamespace()
        with patch.dict(sys.modules, {"mediapipe": bare_mp}), self.assertRaises(RuntimeError):
            _validate_mediapipe_available()

        tasks_mp = types.SimpleNamespace(tasks=object())
        with patch.dict(sys.modules, {"mediapipe": tasks_mp}):
            _validate_mediapipe_available()

        solutions_mp = types.SimpleNamespace(solutions=types.SimpleNamespace(face_mesh=object()))
        with patch.dict(sys.modules, {"mediapipe": solutions_mp}):
            _validate_mediapipe_available()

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

    def test_split_whisper_words_to_segments_pause_long_and_non_overlapping(self):
        words_with_pause = [
            {"start": 0.12, "end": 0.45, "word": "Xin"},
            {"start": 0.46, "end": 0.88, "word": "chào,"},
            {"start": 1.55, "end": 1.92, "word": "hôm"},
            {"start": 1.95, "end": 2.31, "word": "nay."},
        ]
        segs = split_whisper_words_to_segments(
            words_with_pause,
            min_duration=0.6,
            max_duration=4.0,
            max_internal_pause=0.45,
            pad_sec=0.04,
            video_duration=10.0,
        )
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0]["text"], "xin chào")
        self.assertAlmostEqual(segs[0]["start"], 0.08, places=3)
        self.assertAlmostEqual(segs[0]["end"], 0.92, places=3)
        self.assertEqual(segs[1]["text"], "hôm nay")
        self.assertAlmostEqual(segs[1]["start"], 1.51, places=3)
        self.assertAlmostEqual(segs[1]["end"], 2.35, places=3)

        # Long continuous speech split into balanced chunks <= target_chunk_sec and no overlap
        long_words = []
        t = 0.0
        for i in range(20):
            txt = "từ," if i == 9 else "từ"
            long_words.append({"start": t, "end": t + 0.42, "word": txt})
            t += 0.45
        long_segs = split_whisper_words_to_segments(
            long_words,
            min_duration=0.6,
            max_duration=8.0,
            max_internal_pause=0.25,
            target_chunk_sec=3.0,
            pad_sec=0.05,
        )
        self.assertGreaterEqual(len(long_segs), 3)
        for seg in long_segs:
            self.assertLessEqual(seg["duration"], 3.1)
        for prev, curr in zip(long_segs, long_segs[1:]):
            self.assertLessEqual(prev["end"], curr["start"] + 1e-9)

        # Punctuation split once accumulated duration >= punct_min_duration (0.9s)
        punct_words = [
            {"start": 0.0, "end": 0.35, "word": "xin"},
            {"start": 0.36, "end": 0.70, "word": "chào"},
            {"start": 0.71, "end": 1.05, "word": "bạn,"},
            {"start": 1.10, "end": 1.45, "word": "hôm"},
            {"start": 1.46, "end": 1.80, "word": "nay"},
            {"start": 1.81, "end": 2.15, "word": "đẹp."},
        ]
        punct_segs = split_whisper_words_to_segments(
            punct_words,
            min_duration=0.6,
            max_duration=8.0,
            max_internal_pause=0.25,
            target_chunk_sec=3.0,
            punct_min_duration=0.9,
            pad_sec=0.04,
        )
        self.assertEqual(len(punct_segs), 2)
        self.assertEqual(punct_segs[0]["text"], "xin chào bạn")
        self.assertEqual(punct_segs[1]["text"], "hôm nay đẹp")

        # drop_non_vi_words splits around English tokens so clean Vietnamese spans survive
        mixed_words = [
            {"start": 0.0, "end": 0.30, "word": "nó"},
            {"start": 0.31, "end": 0.60, "word": "là"},
            {"start": 0.61, "end": 0.90, "word": "một"},
            {"start": 0.91, "end": 1.20, "word": "cái"},
            {"start": 1.21, "end": 1.60, "word": "starter"},
            {"start": 1.61, "end": 1.95, "word": "code"},
            {"start": 1.96, "end": 2.25, "word": "trong"},
            {"start": 2.26, "end": 2.55, "word": "ngôn"},
            {"start": 2.56, "end": 2.85, "word": "ngữ"},
            {"start": 2.86, "end": 3.15, "word": "máy"},
            {"start": 3.16, "end": 3.45, "word": "tính"},
        ]
        mixed_segs = split_whisper_words_to_segments(
            mixed_words,
            min_duration=0.6,
            max_duration=8.0,
            target_chunk_sec=3.0,
            drop_non_vi_words=True,
            pad_sec=0.04,
        )
        self.assertEqual(len(mixed_segs), 2)
        self.assertEqual(mixed_segs[0]["text"], "nó là một cái")
        self.assertEqual(mixed_segs[1]["text"], "trong ngôn ngữ máy tính")

    def test_has_scene_cut(self):
        self.assertFalse(has_scene_cut([]))
        self.assertFalse(has_scene_cut([1.2, 1.5, 2.0, 1.8, 2.4]))
        self.assertTrue(has_scene_cut([1.0, 1.2, 1.1, 20.5, 1.3]))
        self.assertTrue(has_scene_cut([12.0, 13.0, 30.0, 11.5]))

    def test_process_single_segment_v2_rejections_and_stale_v1_meta(self):
        dummy_roi = np.zeros((20, 96, 96), dtype=np.uint8)
        cases = [
            ("edge_missing_face", {"missing_face_ratio": 0.02, "edge_missing_face": True}),
            ("flat_or_blank_frame", {"missing_face_ratio": 0.0, "min_frame_std": 5.0}),
            ("roi_jump_or_slip", {"missing_face_ratio": 0.0, "max_box_jump_ratio": 0.45}),
            (
                "roi_jump_or_slip",
                {
                    "missing_face_ratio": 0.0,
                    "max_roi_frame_diff": 25.0,
                    "roi_diff_spike_ratio": 4.2,
                },
            ),
            (
                "closed_or_static_mouth",
                {"missing_face_ratio": 0.0, "mar_std": 0.008, "mar_p95_p05": 0.02},
            ),
        ]
        for expected_reason, mock_meta in cases:
            with TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                clip_path = root / "clip.mp4"
                roi_path = root / "clip.npy"
                meta_path = roi_path.with_suffix(".json")
                with (
                    patch("scripts.prepare_source2._cut_clip"),
                    patch(
                        "scripts.prepare_source2._check_clip_single_frontal_face",
                        return_value=(True, "ok"),
                    ),
                    patch(
                        "scripts.prepare_source2.extract_mouth_roi_from_video",
                        return_value=(dummy_roi, mock_meta),
                    ),
                ):
                    row, reason = _process_single_segment(
                        video_path=root / "src.mp4",
                        speaker_id="spk1",
                        clip_id="c1",
                        seg={"start": 1.0, "end": 2.0, "transcript": "xin chào"},
                        clip_path=clip_path,
                        roi_path=roi_path,
                        allow_multi_face=False,
                        max_face_jump=0.25,
                        max_missing_face_ratio=0.05,
                        detector="mediapipe",
                        resume=True,
                    )
                    self.assertIsNone(row)
                    self.assertEqual(reason, expected_reason)
                    self.assertFalse(clip_path.exists())
                    self.assertFalse(roi_path.exists())
                    self.assertFalse(meta_path.exists())

        # Stale v1 sidecar meta without pipeline_version must not be reused
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            clip_path = root / "clip.mp4"
            roi_path = root / "clip.npy"
            meta_path = roi_path.with_suffix(".json")
            clip_path.write_bytes(b"old-clip")
            np.save(roi_path, np.zeros((10, 96, 96), dtype=np.uint8), allow_pickle=False)
            meta_path.write_text(
                json.dumps(
                    {
                        "start": 1.0,
                        "end": 2.0,
                        "transcript": "xin chào",
                        "allow_multi_face": False,
                        "max_face_jump": 0.25,
                        "max_missing_face_ratio": 0.05,
                        "detector": "mediapipe",
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch("scripts.prepare_source2._cut_clip") as mock_cut,
                patch(
                    "scripts.prepare_source2._check_clip_single_frontal_face",
                    return_value=(True, "ok"),
                ),
                patch(
                    "scripts.prepare_source2.extract_mouth_roi_from_video",
                    return_value=(np.zeros((16, 96, 96), dtype=np.uint8), {"missing_face_ratio": 0.0}),
                ),
            ):
                row, reason = _process_single_segment(
                    video_path=root / "src.mp4",
                    speaker_id="spk1",
                    clip_id="c1",
                    seg={"start": 1.0, "end": 2.0, "transcript": "xin chào"},
                    clip_path=clip_path,
                    roi_path=roi_path,
                    allow_multi_face=False,
                    max_face_jump=0.25,
                    max_missing_face_ratio=0.05,
                    detector="mediapipe",
                    resume=True,
                )
                mock_cut.assert_called_once()
                self.assertIsNotNone(row)
                self.assertIsNone(reason)
                self.assertEqual(row["num_frames"], 16)
                saved = json.loads(meta_path.read_text(encoding="utf-8"))
                self.assertEqual(saved["pipeline_version"], _PIPELINE_VERSION)

    def test_is_whisper_hallucination(self):
        self.assertTrue(
            is_whisper_hallucination("Hãy subscribe cho kênh Ghiền Mì Gõ Để không bỏ lỡ những video hấp dẫn")
        )
        self.assertTrue(is_whisper_hallucination("mì gõ để không bỏ"))
        self.assertTrue(is_whisper_hallucination("hãy đăng kí cho kênh"))
        self.assertTrue(is_whisper_hallucination("Các bạn hãy đăng ký cho kênh lalaschool"))
        self.assertFalse(is_whisper_hallucination("hôm nay trời rất đẹp"))
        self.assertFalse(is_whisper_hallucination("chúng ta nói về công nghệ"))

    def test_transcribe_segments_cached_hallucination_and_confident_nsp_recovery(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cache_path = root / "spk_abc123_segments.json"
            raw_cache_path = root / "spk_abc123_raw_words.json"
            raw_meta = {
                "video": "https://youtu.be/test",
                "whisper_model": "large-v3",
                "beam_size": 5,
                "batch_size": 8,
                "temperature": 0.0,
                "word_timestamps": True,
                "condition_on_previous_text": False,
            }
            raw_segments = [
                # 1. Hallucination segment -> rejected BEFORE word splitting
                {
                    "start": 0.0,
                    "end": 3.0,
                    "text": "Hãy subscribe cho kênh Ghiền Mì Gõ Để không bỏ lỡ những video hấp dẫn",
                    "avg_logprob": -0.08,
                    "no_speech_prob": 0.1,
                    "words": [
                        {"start": 0.0, "end": 0.4, "word": "Hãy"},
                        {"start": 0.4, "end": 0.8, "word": "subscribe"},
                        {"start": 0.8, "end": 1.2, "word": "cho"},
                        {"start": 1.2, "end": 1.6, "word": "kênh"},
                        {"start": 1.6, "end": 2.0, "word": "Ghiền"},
                        {"start": 2.0, "end": 2.4, "word": "Mì"},
                        {"start": 2.4, "end": 2.8, "word": "Gõ"},
                    ],
                },
                # 2. High-confidence archival speech (nsp=0.65, lp=-0.10) -> KEPT
                {
                    "start": 5.0,
                    "end": 6.6,
                    "text": "xin chào mọi người hôm nay",
                    "avg_logprob": -0.10,
                    "no_speech_prob": 0.65,
                    "words": [
                        {"start": 5.0, "end": 5.3, "word": "xin"},
                        {"start": 5.3, "end": 5.6, "word": "chào"},
                        {"start": 5.6, "end": 5.9, "word": "mọi"},
                        {"start": 5.9, "end": 6.2, "word": "người"},
                        {"start": 6.2, "end": 6.6, "word": "hôm"},
                        {"start": 6.6, "end": 6.9, "word": "nay"},
                    ],
                },
                # 3. Moderate nsp=0.65 with lower confidence (lp=-0.35) -> REJECTED
                {
                    "start": 10.0,
                    "end": 11.8,
                    "text": "chúng ta sẽ đi đâu đó",
                    "avg_logprob": -0.35,
                    "no_speech_prob": 0.65,
                    "words": [
                        {"start": 10.0, "end": 10.3, "word": "chúng"},
                        {"start": 10.3, "end": 10.6, "word": "ta"},
                        {"start": 10.6, "end": 10.9, "word": "sẽ"},
                        {"start": 10.9, "end": 11.2, "word": "đi"},
                        {"start": 11.2, "end": 11.5, "word": "đâu"},
                        {"start": 11.5, "end": 11.8, "word": "đó"},
                    ],
                },
                # 4. Very high nsp=0.90 even with lp=-0.10 -> REJECTED
                {
                    "start": 15.0,
                    "end": 16.8,
                    "text": "hôm nay trời rất đẹp nhé",
                    "avg_logprob": -0.10,
                    "no_speech_prob": 0.90,
                    "words": [
                        {"start": 15.0, "end": 15.3, "word": "hôm"},
                        {"start": 15.3, "end": 15.6, "word": "nay"},
                        {"start": 15.6, "end": 15.9, "word": "trời"},
                        {"start": 15.9, "end": 16.2, "word": "rất"},
                        {"start": 16.2, "end": 16.5, "word": "đẹp"},
                        {"start": 16.5, "end": 16.8, "word": "nhé"},
                    ],
                },
            ]
            raw_cache_path.write_text(
                json.dumps({"meta": raw_meta, "video_duration": 30.0, "segments": raw_segments}),
                encoding="utf-8",
            )
            accepted, rejected = _transcribe_segments_cached(
                root / "dummy.mp4",
                cache_path,
                whisper_model=None,
                whisper_model_name="large-v3",
                beam_size=5,
                batch_size=8,
                min_duration=0.6,
                max_duration=8.0,
                min_avg_logprob=-0.4,
                max_no_speech_prob=0.4,
                max_no_speech_prob_confident=0.85,
                confident_logprob=-0.25,
                filter_hallucinations=True,
                filter_non_vi=True,
                video_identity="https://youtu.be/test",
            )
            self.assertEqual(len(accepted), 1)
            self.assertEqual(accepted[0]["transcript"], "xin chào mọi người hôm nay")
            self.assertEqual(rejected["hallucination"], 1)
            self.assertEqual(rejected["low_confidence"], 2)


if __name__ == "__main__":
    unittest.main()
