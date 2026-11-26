import contextlib
import io
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.prepare_tracknet_batch import find_centers, main


class BatchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.frames = self.root / "frames"
        self.centers = self.root / "centers"
        self.output = self.root / "output"
        self.frames.mkdir()
        self.centers.mkdir()

    def add_rally(self, name, count, legacy=False):
        folder = self.frames / name
        folder.mkdir(exist_ok=True)
        records = []
        for i in range(count):
            image = f"{i:06d}.png"
            cv2.imwrite(str(folder / image), np.zeros((16, 24, 3), np.uint8))
            records.append(dict(frame_id=i, image=image, width=24, height=16,
                                status="visible", center_x=12, center_y=8, has_center=True))
        label_name = name.rsplit("_", 1)[-1] if legacy else name
        path = self.centers / f"ball_centers_{label_name}.json"
        path.write_text(json.dumps({"frames": records}), encoding="utf-8")
        return path

    def run_batch(self, *extra):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = main(["--frames-root", str(self.frames), "--centers-root", str(self.centers),
                         "--output-root", str(self.output), "--target-width", "24",
                         "--target-height", "16", "--preview-count", "0", *extra])
        return code, json.loads((self.output / "batch_summary.json").read_text(encoding="utf-8"))

    def test_rebuild_new_frames_and_new_rally_without_duplicates(self):
        self.add_rally("ytb_001_r001", 3, legacy=True)
        code, report = self.run_batch()
        self.assertEqual(code, 0)
        self.assertEqual(report["successful"][0]["valid_sequences"], 1)
        self.add_rally("ytb_001_r001", 5, legacy=True)
        self.add_rally("ytb_001_r002", 4)
        code, report = self.run_batch()
        self.assertEqual(code, 0)
        self.assertEqual([r["valid_sequences"] for r in report["successful"]], [3, 2])
        code, repeated = self.run_batch()
        self.assertEqual(repeated, report)
        self.assertEqual(code, 0)

    def test_missing_labels_does_not_stop_other_rallies(self):
        self.add_rally("ytb_001_r001", 3).unlink()
        self.add_rally("ytb_001_r002", 4)
        code, report = self.run_batch()
        self.assertEqual(code, 1)
        self.assertEqual([r["rally"] for r in report["failed"]], ["ytb_001_r001"])
        self.assertEqual([r["rally"] for r in report["successful"]], ["ytb_001_r002"])

    def test_ambiguous_short_name_and_full_name_precedence(self):
        self.add_rally("ytb_001_r001", 3, legacy=True)
        (self.frames / "ytb_002_r001").mkdir()
        counts = Counter({"r001": 2})
        with self.assertRaises(ValueError):
            find_centers(self.frames / "ytb_001_r001", self.centers, counts)
        full = self.add_rally("ytb_001_r001", 3)
        self.assertEqual(find_centers(self.frames / "ytb_001_r001", self.centers, counts), full)

    def test_select_changed_rally_only(self):
        self.add_rally("ytb_001_r001", 3)
        self.add_rally("ytb_001_r002", 4)
        code, report = self.run_batch("--rallies", "ytb_001_r002")
        self.assertEqual(code, 0)
        self.assertEqual(len(report["successful"]), 1)
        self.assertFalse((self.output / "ytb_001_r001").exists())


if __name__ == "__main__":
    unittest.main()
