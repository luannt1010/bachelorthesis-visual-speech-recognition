import csv
import io
import json
import sys
import tarfile
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import prepare_grid
from src.data.sources import validate_manifest_consistency


def _align_text(words):
    lines = ["0 23750 sil"]
    start = 23750
    for word in words:
        lines.append(f"{start} {start + 5000} {word}")
        start += 5000
    lines.append(f"{start} 75000 sil")
    return "\n".join(lines) + "\n"


class TestPrepareGrid(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.downloads = self.root / "raw" / "_downloads"
        self.downloads.mkdir(parents=True)
        stdout = patch.object(sys, "stdout", new_callable=io.StringIO)
        stdout.start()
        self.addCleanup(stdout.stop)

    def make_archives(self, speaker, clips):
        with zipfile.ZipFile(self.downloads / f"{speaker}.mpg_vcd.zip", "w") as archive:
            for clip in clips:
                archive.writestr(f"{speaker}/{clip}.mpg", b"fake mpeg " + clip.encode())
            archive.writestr(f"{speaker}/readme.txt", b"ignored")
            archive.writestr("../escape.mpg", b"must stay inside the speaker folder")
        with tarfile.open(self.downloads / f"{speaker}.tar", "w") as archive:
            for clip in clips:
                data = _align_text(["bin", "blue", "at", clip[-2]]).encode()
                info = tarfile.TarInfo(f"align/{clip}.align")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))

    def test_urls_point_to_the_official_grid_site(self):
        urls = prepare_grid.speaker_urls("s3")
        self.assertEqual(urls["video"], "https://spandh.dcs.shef.ac.uk/gridcorpus/s3/video/s3.mpg_vcd.zip")
        self.assertEqual(urls["align"], "https://spandh.dcs.shef.ac.uk/gridcorpus/s3/align/s3.tar")

    def test_unpack_keeps_only_video_and_align_files_inside_the_speaker_folder(self):
        self.make_archives("s1", ["bbaf2n", "bbaf3s"])
        raw = self.root / "raw"
        counts = prepare_grid.unpack_speaker("s1", self.downloads, raw)
        self.assertEqual(counts, {"mpg": 3, "align": 2})
        self.assertEqual(sorted(p.name for p in (raw / "s1").glob("*.mpg")),
                         ["bbaf2n.mpg", "bbaf3s.mpg", "escape.mpg"])
        self.assertEqual(sorted(p.name for p in (raw / "s1" / "align").glob("*.align")),
                         ["bbaf2n.align", "bbaf3s.align"])
        self.assertFalse((self.root / "escape.mpg").exists())
        self.assertFalse(any(raw.rglob("*.txt")))

    def test_seen_speaker_split_puts_every_speaker_in_every_split(self):
        clips = [f"c{i:03d}" for i in range(40)]
        for speaker in ("s1", "s2"):
            self.make_archives(speaker, clips)
            prepare_grid.unpack_speaker(speaker, self.downloads, self.root / "raw")
        out_dir = self.root / "manifests"
        with patch.object(prepare_grid, "ROOT", self.root):
            summary = prepare_grid.build_manifests(
                self.root / "raw", out_dir, ["s1", "s2"], (0.9, 0.05, 0.05), seed=1, overfit_size=4
            )

        for split in ("train", "val", "test"):
            self.assertEqual(summary["splits"][split]["num_speakers"], 2)
        self.assertEqual(summary["splits"]["train"]["num_samples"], 72)
        self.assertEqual(summary["splits"]["test"]["num_samples"], 4)
        self.assertEqual(summary["splits"]["overfit_16"]["num_samples"], 4)
        self.assertEqual(summary["splits"]["train"]["total_frames"], 72 * 75)
        self.assertEqual(summary["files"]["val"], "val.tsv")
        self.assertEqual(summary["speakers"], ["s1", "s2"])
        # Schema chung của repo: validate_manifest_consistency đọc được summary.
        validate_manifest_consistency(
            [out_dir / f"{name}.tsv" for name in ("train", "val", "test", "overfit_16")],
            check_summary=True, repo_root=self.root,
        )
        vocab = json.loads((out_dir / "vocab.json").read_text(encoding="utf-8"))
        self.assertTrue(vocab["lowercase"])

        ids = {}
        for split in ("train", "val", "test"):
            with (out_dir / f"{split}.tsv").open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file, delimiter="\t"))
            self.assertTrue(all(row["split"] == split for row in rows))
            self.assertTrue(all(row["roi_path"].startswith(f"data/processed/roi/grid/{split}/") for row in rows))
            self.assertTrue(all(row["num_frames"] == "75" for row in rows))
            ids[split] = {row["id"] for row in rows}
        self.assertFalse(ids["train"] & ids["test"] or ids["train"] & ids["val"] or ids["val"] & ids["test"])
        self.assertEqual(rows[0]["transcript"].split()[:3], ["bin", "blue", "at"])
        self.assertTrue((out_dir / "vocab.json").is_file())

        # Cùng seed -> cùng cách chia.
        with patch.object(prepare_grid, "ROOT", self.root):
            prepare_grid.build_manifests(self.root / "raw", self.root / "again", ["s1", "s2"],
                                         (0.9, 0.05, 0.05), seed=1, overfit_size=4)
        self.assertEqual((out_dir / "test.tsv").read_text(encoding="utf-8"),
                         (self.root / "again" / "test.tsv").read_text(encoding="utf-8"))

    def test_roi_step_requires_an_explicit_flag(self):
        with patch.object(sys, "stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            prepare_grid.parse_args(["--steps", "roi"])
        self.assertTrue(prepare_grid.parse_args(["--steps", "roi", "--extract-roi"]).extract_roi)

    def test_roi_step_passes_raw_dir_to_extract_roi(self):
        calls = []
        with patch("scripts.extract_roi.main", side_effect=lambda argv: calls.append(argv) or 0):
            prepare_grid.main(["--steps", "roi", "--extract-roi", "--raw-dir", str(self.root / "raw")])
        argv = calls[0]
        self.assertEqual(Path(argv[argv.index("--raw-root") + 1]), self.root / "raw")


if __name__ == "__main__":
    unittest.main()
