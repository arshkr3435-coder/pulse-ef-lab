import csv
import tempfile
import unittest
from pathlib import Path

from echoef.core import CLIP_SPAN, clip_starts, mae, mean_baseline, read_filelist, select_split


class FileListTests(unittest.TestCase):
    def write_filelist(self, directory, rows):
        path = Path(directory) / "FileList.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["FileName", "EF", "Split"])
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_official_splits_and_percentage_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_filelist(directory, [
                {"FileName": "a", "EF": "69.4", "Split": "TRAIN"},
                {"FileName": "b.avi", "EF": "50", "Split": "VAL"},
                {"FileName": "c", "EF": "32", "Split": "TEST"},
            ])
            rows = read_filelist(path)
            self.assertEqual([r.filename for r in rows], ["a.avi", "b.avi", "c.avi"])
            self.assertEqual([r.ef for r in select_split(rows, "TRAIN")], [69.4])
            self.assertEqual(mean_baseline(select_split(rows, "TRAIN")), 69.4)

    def test_duplicate_across_splits_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_filelist(directory, [
                {"FileName": "a", "EF": "60", "Split": "TRAIN"},
                {"FileName": "a.avi", "EF": "60", "Split": "TEST"},
            ])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_filelist(path)

    def test_train_loader_does_not_parse_test_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_filelist(directory, [
                {"FileName": "a", "EF": "60", "Split": "TRAIN"},
                {"FileName": "b", "EF": "unknown", "Split": "TEST"},
            ])
            self.assertEqual([row.filename for row in read_filelist(path, skip_test=True)], ["a.avi"])
            with self.assertRaisesRegex(ValueError, "Invalid EF"):
                read_filelist(path)

    def test_bad_labels_and_paths_are_rejected(self):
        cases = [
            {"FileName": "../a", "EF": "60", "Split": "TRAIN"},
            {"FileName": "a", "EF": "0.5", "Split": "HOLDOUT"},
            {"FileName": "a", "EF": "nan", "Split": "TRAIN"},
            {"FileName": "a", "EF": "101", "Split": "TRAIN"},
            {"FileName": "a", "EF": "0.5", "Split": "TRAIN"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            for case in cases:
                with self.subTest(case=case):
                    with self.assertRaises(ValueError):
                        read_filelist(self.write_filelist(directory, [case]))


class ClipTests(unittest.TestCase):
    def test_starts_cover_video_and_short_video(self):
        self.assertEqual(CLIP_SPAN, 63)
        self.assertEqual(clip_starts(100, 5), [0, 9, 18, 28, 37])
        self.assertEqual(clip_starts(20, 5), [0] * 5)
        self.assertEqual(clip_starts(100, 1), [18])

    def test_clip_stride_and_zero_padding(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is not installed")
        from echoef.core import normalize, sample_clip

        video = np.broadcast_to(np.arange(5, dtype=np.float32).reshape(1, 5, 1, 1), (3, 5, 2, 2))
        clip = sample_clip(video, 0)
        self.assertEqual(clip.shape, (3, 32, 2, 2))
        self.assertEqual(clip[0, :4, 0, 0].tolist(), [0, 2, 4, 0])
        self.assertEqual(float(clip.sum()), 72.0)
        normalized_clip = sample_clip(normalize(video, [1, 1, 1], [2, 2, 2]), 0)
        self.assertEqual(float(normalized_clip[0, 3, 0, 0]), 0.0)

    def test_mae_in_percentage_points(self):
        self.assertEqual(mae([60, 40], [50, 50]), 10)


if __name__ == "__main__":
    unittest.main()
