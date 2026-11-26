import torch
from torch.utils.data import Dataset
from pathlib import Path
import cv2
import json
import math

try:
    from src.prepare_tracknet_heatmap import build_heatmap_for_frame, is_valid_sequence
except ModuleNotFoundError as exc:
    if exc.name not in {"src", "src.prepare_tracknet_heatmap"}:
        raise
    # Support existing notebooks that copy both modules into one directory.
    from prepare_tracknet_heatmap import build_heatmap_for_frame, is_valid_sequence
import numpy as np

class TrackNetDataset(Dataset):
    def __init__(
        self,
        sequences,
        image_dir,
        target_width=512,
        target_height=288,
        radius=2.5,
    ):
        self.sequences = sequences
        self.image_dir = Path(image_dir)

        self.target_width = target_width
        self.target_height = target_height
        if any(type(size) is not int or size <= 0 or size % 8
               for size in (target_width, target_height)):
            raise ValueError("TrackNetV2 width/height must be positive multiples of 8.")
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("Heatmap radius must be finite and > 0.")
        self.radius = radius

    @classmethod
    def from_manifest(cls, manifest_path, image_dir=None):
        """Load prepared metadata; optionally override the image folder after moving data."""
        manifest_path = Path(manifest_path).resolve()
        with manifest_path.open(encoding="utf-8") as f:
            manifest = json.load(f)
        with (manifest_path.parent / manifest["ball_centers"]).open(encoding="utf-8") as f:
            frames = json.load(f)["frames"]
        with (manifest_path.parent / manifest["valid_sequences"]).open(encoding="utf-8") as f:
            sequence_data = json.load(f)
        if sequence_data["sequence_length"] != 3:
            raise ValueError("TrackNetDataset requires 3-frame sequences.")
        by_id = {frame["frame_id"]: frame for frame in frames}
        sequences = [
            [by_id[frame_id] for frame_id in record["frame_ids"]]
            for record in sequence_data["sequences"]
        ]
        if not sequences or any(not is_valid_sequence(seq) for seq in sequences):
            raise ValueError("Prepared dataset has no sequences or contains invalid sequences.")
        frames_dir = Path(image_dir) if image_dir is not None else Path(manifest["frames_dir"])
        if image_dir is None and not frames_dir.is_absolute():
            frames_dir = manifest_path.parent / frames_dir
        return cls(
            sequences, frames_dir,
            target_width=manifest["target_width"],
            target_height=manifest["target_height"],
            radius=manifest["heatmap_radius"],
        )

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = self.sequences[idx]

        images = []
        heatmaps = []

        for frame in sequence:
            image_path = self.image_dir / frame["image"]

            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(
                    f"Không đọc được ảnh: {image_path}"
                )

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(
                image,
                (self.target_width, self.target_height)
            )

            images.append(image)

            heatmap = build_heatmap_for_frame(
                frame,
                target_width=self.target_width,
                target_height=self.target_height,
                radius=self.radius,
            )

            if heatmap is None:
                raise ValueError(
                    f"Sequence chứa frame skip: {frame['frame_id']}"
                )

            heatmaps.append(heatmap)

        # 3 ảnh RGB -> (H, W, 9)
        input_hwc = np.concatenate(images, axis=2)

        # 3 heatmap -> (H, W, 3)
        label_hwc = np.stack(heatmaps, axis=2)

        # HWC -> CHW
        input_chw = np.transpose(input_hwc, (2, 0, 1))
        label_chw = np.transpose(label_hwc, (2, 0, 1))

        # ép kiểu + chuẩn hoá
        input_chw = input_chw.astype(np.float32) / 255.0
        label_chw = label_chw.astype(np.float32)

        # numpy -> torch
        input_tensor = torch.from_numpy(input_chw)
        label_tensor = torch.from_numpy(label_chw)

        return input_tensor, label_tensor
