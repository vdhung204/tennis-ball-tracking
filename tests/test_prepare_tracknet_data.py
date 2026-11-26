import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from model.tracknet_dataset import TrackNetDataset
from model.tracknetv2 import TrackNetV2
from src.prepare_tracknet_data import (
    build_valid_sequences, load_frames_metadata, main, parse_args, validate_metadata,
)


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.frames = []
        for i in range(8):
            name = f"{i:06d}.png"
            cv2.imwrite(str(self.root / name), np.full((16, 24, 3), (10, 20, 30), np.uint8))
            self.frames.append(dict(
                frame_id=i, image=name, width=24, height=16,
                status="visible", center_x=12.0, center_y=8.0, has_center=True,
            ))

    def run_cli(self, frames, *extra):
        centers = self.root / "centers.json"
        centers.write_text(json.dumps(frames), encoding="utf-8")
        args = ["prepare", "--frames", str(self.root), "--centers", str(centers),
                "--output", str(self.root / "prepared"), "--target-width", "24",
                "--target-height", "16", "--preview-count", "0", *extra]
        with patch("sys.argv", args), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            return main()

    def test_unsorted_frames_gaps_and_uncertain(self):
        frames = [dict(frame) for frame in self.frames]
        frames[3].update(status="uncertain", center_x=None, center_y=None, has_center=False)
        frames.reverse()
        self.assertEqual([[f["frame_id"] for f in seq] for seq in build_valid_sequences(frames)],
                         [[0, 1, 2], [4, 5, 6], [5, 6, 7]])
        self.assertEqual(build_valid_sequences([frames[-1], frames[-2], frames[-4]]), [])

    def test_malformed_metadata_returns_errors(self):
        cases = [None, [], {"width": "bad"}, {"height": float("nan")},
                 {"status": []}, {"center_x": "bad"}, {"center_y": float("inf")},
                 {"frame_id": True}, {"has_center": "yes"}, {"image": None},
                 {"image": "../outside.png"}, {"width": 25},
                 {"status": "fully_occluded"}]
        for values in cases:
            with self.subTest(values=values):
                frame = dict(self.frames[0], **values) if isinstance(values, dict) else values
                errors, _, _ = validate_metadata([frame], self.root)
                self.assertTrue(errors)

    def test_duplicate_missing_and_corrupt_images(self):
        for frames in ([self.frames[0], self.frames[0]],
                       [dict(self.frames[0], image="missing.png")],
                       [self.frames[0], dict(self.frames[1], image=self.frames[0]["image"])]):
            self.assertTrue(validate_metadata(frames, self.root)[0])
        (self.root / self.frames[0]["image"]).write_bytes(b"not an image")
        self.assertTrue(validate_metadata([self.frames[0]], self.root)[0])

    def test_empty_or_no_sequences_fails_without_output(self):
        for frames in ([], self.frames[:2]):
            self.assertEqual(self.run_cli(frames), 1)
            self.assertFalse((self.root / "prepared").exists())

    def test_coordinate_system(self):
        path = self.root / "normalized.json"
        path.write_text(json.dumps({"coordinate_system": "normalized", "frames": self.frames}))
        with self.assertRaises(ValueError):
            load_frames_metadata(path)

    def test_invalid_cli_parameters(self):
        base = ["--frames", "x", "--centers", "x", "--output", "x"]
        for option, value in [("--radius", "nan"), ("--radius", "0"),
                              ("--target-width", "511"), ("--target-height", "0"),
                              ("--preview-count", "-1")]:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(base + [option, value])

    def test_end_to_end_manifest_radius_preview_and_model(self):
        self.frames[1].update(status="fully_occluded", center_x=None, center_y=None, has_center=False)
        self.frames[2].update(status="out_of_frame", center_x=None, center_y=None, has_center=False)
        self.assertEqual(self.run_cli(list(reversed(self.frames)), "--radius", "1",
                                      "--preview-count", "1"), 0)
        manifest = self.root / "prepared" / "manifest.json"
        dataset = TrackNetDataset.from_manifest(manifest)
        self.assertEqual(len(dataset), 6)
        x, y = dataset[0]
        self.assertEqual(tuple(x.shape), (9, 16, 24))
        self.assertEqual(tuple(y.shape), (3, 16, 24))
        self.assertEqual(x.dtype, torch.float32)
        self.assertTrue(torch.allclose(x[:3, 0, 0], torch.tensor([30, 20, 10]) / 255))
        self.assertEqual(y[0].sum().item(), 5)  # Radius 1, not the default 2.5.
        self.assertEqual(y[1:].sum().item(), 0)
        self.assertEqual(len(list((manifest.parent / "preview").glob("*.jpg"))), 1)
        with torch.inference_mode():
            prediction = TrackNetV2().eval()(x.unsqueeze(0))
        self.assertEqual(prediction.shape, y.unsqueeze(0).shape)
        self.assertTrue(torch.isfinite(prediction).all())

    def test_reuse_canonical_centers_as_input(self):
        self.assertEqual(self.run_cli(self.frames), 0)
        output = self.root / "prepared"
        args = ["prepare", "--frames", str(self.root), "--centers", str(output / "ball_centers.json"),
                "--output", str(output), "--preview-count", "0"]
        with patch("sys.argv", args), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(), 0)
        self.assertEqual(len(TrackNetDataset.from_manifest(output / "manifest.json")), 6)


if __name__ == "__main__":
    unittest.main()
