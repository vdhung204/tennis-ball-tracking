from pathlib import Path
from collections import Counter, deque
import math, re, json
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
TARGET_WIDTH, TARGET_HEIGHT, BATCH_SIZE = 512, 288, 4
HEATMAP_RADIUS = 2.5
POSITIVE = {"visible", "blurred_visible"}
EMPTY = {"fully_occluded", "out_of_frame"}
KNOWN_TAGS = {"blurred_visible", "fully_occluded", "out_of_frame", "uncertain"}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TrackNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, depth):
        super().__init__()

        layers = []
        for i in range(depth):
            layers.extend([
                nn.Conv2d(
                    in_channels if i == 0 else out_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1,
                    bias=True,
                ),
                nn.ReLU(inplace=True),
                nn.BatchNorm2d(out_channels),
            ])

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

class TrackNetV2(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder1 = TrackNetBlock(9, 64, depth=2)
        self.encoder2 = TrackNetBlock(64, 128, depth=2)
        self.encoder3 = TrackNetBlock(128, 256, depth=3)

        self.pool = nn.MaxPool2d(2)
        self.bottleneck = TrackNetBlock(256, 512, depth=3)

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        self.decoder1 = TrackNetBlock(512 + 256, 256, depth=3)
        self.decoder2 = TrackNetBlock(256 + 128, 128, depth=2)
        self.decoder3 = TrackNetBlock(128 + 64, 64, depth=2)

        self.head = nn.Conv2d(64, 3, kernel_size=1)

    def forward(self, x):
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))

        x = self.bottleneck(self.pool(e3))

        x = self.decoder1(
            torch.cat([self.upsample(x), e3], dim=1)
        )
        x = self.decoder2(
            torch.cat([self.upsample(x), e2], dim=1)
        )
        x = self.decoder3(
            torch.cat([self.upsample(x), e1], dim=1)
        )

        return self.head(x)  # Logits; chuyển sang xác suất khi suy luận.

class TrackNetV2Loss(nn.Module):
    def forward(self, logits, targets):
        z = logits.float()
        y = targets.float()

        probabilities = torch.sigmoid(z)

        bce = F.binary_cross_entropy_with_logits(
            z, y, reduction="none"
        )

        weights = (
            y * (1 - probabilities).square()
            + (1 - y) * probabilities.square()
        )

        return (weights * bce).mean()

class TennisSequenceDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences
        self.yy, self.xx = np.ogrid[
            :TARGET_HEIGHT, :TARGET_WIDTH
        ]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        sequence = self.sequences[index]
        images, heatmaps = [], []

        for record in sequence:
            path = record["image_path"]
            image = cv2.imread(str(path))

            if image is None:
                raise FileNotFoundError(f"Không đọc được: {path}")

            if image.shape[:2] != (
                record["height"], record["width"]
            ):
                raise ValueError(f"Kích thước ảnh khác XML: {path}")

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(
                image,
                (TARGET_WIDTH, TARGET_HEIGHT),
                interpolation=cv2.INTER_LINEAR,
            )

            image = np.ascontiguousarray(
                image.transpose(2, 0, 1)
            )
            images.append(
                torch.from_numpy(image).float() / 255.0
            )

            heatmap = np.zeros(
                (TARGET_HEIGHT, TARGET_WIDTH),
                dtype=np.float32,
            )

            if record["status"] in POSITIVE:
                cx, cy = record["center"]

                # Giữ tọa độ tâm dạng số thực sau resize.
                cx *= TARGET_WIDTH / record["width"]
                cy *= TARGET_HEIGHT / record["height"]

                mask = (
                    (self.xx - cx) ** 2
                    + (self.yy - cy) ** 2
                ) <= HEATMAP_RADIUS ** 2

                heatmap[mask] = 1.0

            elif record["status"] not in EMPTY:
                raise ValueError(
                    f"Trạng thái không được dùng: {record['status']}"
                )

            heatmaps.append(torch.from_numpy(heatmap))

        return (
            torch.cat(images, dim=0),
            torch.stack(heatmaps, dim=0),
        )

def read_rally_metadata(xml_path, frame_dir):
    records = []

    for node in ET.parse(xml_path).getroot().findall("image"):
        name = Path(node.attrib["name"].replace("\\", "/")).name
        path = frame_dir / name

        tags = [tag.attrib["label"] for tag in node.findall("tag")]
        boxes = node.findall("box")

        if len(tags) > 1 or any(t not in KNOWN_TAGS for t in tags):
            raise ValueError(f"{path}: tag không hợp lệ {tags}")

        if len(boxes) > 1 or any(b.get("label") != "ball" for b in boxes):
            raise ValueError(f"{path}: box không hợp lệ")

        status = tags[0] if tags else (
            "visible" if boxes else "unreviewed"
        )

        if status == "unreviewed" or (status in EMPTY and boxes):
            raise ValueError(f"{path}: nhãn thiếu hoặc mâu thuẫn")

        width = int(node.attrib["width"])
        height = int(node.attrib["height"])

        if width <= 0 or height <= 0:
            raise ValueError(f"{path}: kích thước không hợp lệ")

        center = None

        if status in POSITIVE:
            if len(boxes) != 1:
                raise ValueError(f"{path}: thiếu box bóng")

            box = boxes[0]
            left, top, right, bottom = [
                float(box.attrib[k])
                for k in ("xtl", "ytl", "xbr", "ybr")
            ]

            valid = (
                all(math.isfinite(v) for v in (left, top, right, bottom))
                and 0 <= left < right <= width
                and 0 <= top < bottom <= height
                and float(box.get("rotation", "0")) == 0
            )
            if not valid:
                raise ValueError(f"{path}: tọa độ box không hợp lệ")

            center = ((left + right) / 2, (top + bottom) / 2)

        match = re.search(r"(\d+)$", Path(name).stem)

        if match is None or not path.is_file():
            raise ValueError(f"{path}: tên frame không hợp lệ hoặc thiếu ảnh")

        records.append({
            "frame_id": int(match.group(1)),
            "image_path": path,
            "width": width,
            "height": height,
            "status": status,
            "center": center,
        })

    records.sort(key=lambda r: r["frame_id"])

    if not records or len({r["frame_id"] for r in records}) != len(records):
        raise ValueError(f"{xml_path}: metadata rỗng hoặc trùng frame")

    return records

def collect_split_sequences(data_root, split):
    sequences = []
    counts = Counter()
    seen_rallies = set()

    xml_paths = sorted(
        (data_root / split).glob("*/annotations/*/*.xml")
    )
    if not xml_paths:
        raise ValueError(f"Không tìm thấy XML của {split}")

    for xml_path in xml_paths:
        rally = xml_path.parent.name
        video_dir = xml_path.parents[2]
        key = (video_dir.name, rally)

        if key in seen_rallies:
            raise ValueError(f"{key}: nhiều XML trong cùng rally")
        seen_rallies.add(key)

        records = read_rally_metadata(
            xml_path,
            video_dir / "frames" / rally,
        )
        counts.update(r["status"] for r in records)

        for i in range(len(records) - 2):
            seq = records[i:i + 3]
            ids = [r["frame_id"] for r in seq]

            consecutive = ids == [ids[0], ids[0] + 1, ids[0] + 2]
            usable = all(r["status"] != "uncertain" for r in seq)

            if consecutive and usable:
                sequences.append(seq)

    print(
        f"{split}: {len(seen_rallies)} rally | "
        f"{sum(counts.values())} frame | "
        f"{len(sequences)} sequence"
    )
    print(dict(sorted(counts.items())))

    return sequences

def load_rgb_tensor(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(
        image,
        (TARGET_WIDTH, TARGET_HEIGHT),
        interpolation=cv2.INTER_LINEAR,
    )

    image = np.ascontiguousarray(image.transpose(2, 0, 1))
    return torch.from_numpy(image).float() / 255.0

@torch.inference_mode()
def predict_tracknet_rally(frames_dir):
    frame_paths = sorted(
        [
            p for p in frames_dir.iterdir()
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ],
        key=lambda p: int(p.stem),
    )

    window = deque(maxlen=3)
    pending = []
    rows = []
    previous_id = None

    def flush_batch():
        if not pending:
            return

        batch = torch.stack(
            [item[1] for item in pending]
        ).to(device)

        with torch.autocast(
            device_type="cuda", dtype=torch.float16
        ):
            output = model(batch)

        # Kênh 2 tương ứng với frame cuối cửa sổ.
        maps = output[:, 2].float().flatten(1)
        peak_logits, indices = maps.max(dim=1)

        if not torch.isfinite(peak_logits).all().item():
            raise RuntimeError("Dự đoán chứa giá trị không hữu hạn.")

        scores = torch.sigmoid(peak_logits).cpu().tolist()
        indices = indices.cpu().tolist()
        peak_logits = peak_logits.cpu().tolist()

        for (path, _), index, logit, score in zip(
            pending, indices, peak_logits, scores
        ):
            peak_y, peak_x = divmod(index, TARGET_WIDTH)

            rows.append({
                "frame_id": int(path.stem),
                "image_name": path.name,
                "peak_x": peak_x,
                "peak_y": peak_y,
                "peak_logit": logit,
                "peak_score": score,
            })

        pending.clear()

    for path in frame_paths:
        frame_id = int(path.stem)

        if previous_id is not None and frame_id != previous_id + 1:
            window.clear()
        previous_id = frame_id

        # Giữ cách resize khi suy luận giống phần đánh giá CNN.
        window.append(load_rgb_tensor(path))

        if len(window) == 3:
            pending.append((
                path,
                torch.cat(list(window), dim=0),
            ))

        if len(pending) == BATCH_SIZE:
            flush_batch()

    flush_batch()
    return pd.DataFrame(rows)

def track_points(raw, high_threshold, low_threshold=0.25, max_gap=3):
    keys = ["video", "rally", "frame_id"]
    assert not raw.duplicated(keys).any()
    assert 0 <= low_threshold <= high_threshold <= 1

    # Trạng thái: [x, y, vx, vy], một bước thời gian = một frame.
    F = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], dtype=float)

    H = np.eye(4)[:2]
    R = np.eye(2) * 2.0**2

    Q = 4.0**2 * np.array([
        [.25, 0, .5, 0],
        [0, .25, 0, .5],
        [.5, 0, 1, 0],
        [0, .5, 0, 1],
    ])

    output = []

    for (video, rally), group in raw.groupby(
        ["video", "rally"], sort=False
    ):
        state = None
        covariance = None
        previous_id = None
        missed = 0

        for row in group.sort_values("frame_id").itertuples(index=False):
            frame_id = int(row.frame_id)

            if previous_id is not None and frame_id != previous_id + 1:
                state, missed = None, 0
            previous_id = frame_id

            position = np.array([row.peak_x, row.peak_y], dtype=float)
            score = float(row.peak_score)

            point = [np.nan, np.nan]
            kind = "missing"

            if state is None:
                # Khởi tạo bằng một phát hiện có điểm đủ cao.
                if score >= high_threshold:
                    state = np.r_[position, 0.0, 0.0]
                    covariance = np.diag([4.0, 4.0, 100.0, 100.0])
                    missed = 0
                    point, kind = position, "measured"

            else:
                # Dự đoán vị trí và độ bất định.
                state = F @ state
                covariance = F @ covariance @ F.T + Q

                innovation = position - H @ state
                S = H @ covariance @ H.T + R

                distance_squared = (
                    innovation @ np.linalg.solve(S, innovation)
                )

                # Điểm thấp được dùng khi phù hợp với chuyển động.
                if score >= low_threshold and distance_squared <= 9.0:
                    gain = np.linalg.solve(S, H @ covariance).T
                    state = state + gain @ innovation

                    A = np.eye(4) - gain @ H
                    covariance = (
                        A @ covariance @ A.T + gain @ R @ gain.T
                    )

                    missed = 0
                    # Xuất tọa độ điểm đo; Kalman dùng để chọn điểm.
                    point, kind = position, "measured"

                else:
                    missed += 1

                    if (
                        missed <= max_gap
                        and 0 <= state[0] < 512
                        and 0 <= state[1] < 288
                    ):
                        point, kind = state[:2], "predicted"
                    else:
                        # Mất dấu quá lâu hoặc ra ngoài ảnh.
                        state = None

            output.append({
                "video": video,
                "rally": rally,
                "frame_id": frame_id,
                "track_x": float(point[0]),
                "track_y": float(point[1]),
                "point_type": kind,
            })

    return pd.DataFrame(output)

def point_metrics(table, x_column, y_column, detected):
    valid = table["status"].ne("uncertain").to_numpy()
    positive = table["status"].isin([
        "visible", "blurred_visible"
    ]).to_numpy()

    detected = np.asarray(detected, dtype=bool)

    error = np.hypot(
        table[x_column].to_numpy() - table["target_x"].to_numpy(),
        table[y_column].to_numpy() - table["target_y"].to_numpy(),
    )

    good = positive & (error <= 5.0)
    matched = valid & detected & good

    tp = int(matched.sum())
    fp = int((valid & detected & ~good).sum())
    fn = int((valid & positive & ~matched).sum())

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else 0.0
        ),
    }

def calibrate_validation(scored, epoch, output_dir):
    valid = scored[scored["status"] != "uncertain"]

    scores = valid["peak_score"].to_numpy(dtype=float)
    positive = valid["status"].isin(POSITIVE).to_numpy()
    good = positive & (valid["error_px"].to_numpy() <= 5.0)

    def metrics(threshold):
        detected = scores >= threshold
        matched = detected & good

        tp = int(matched.sum())
        fp = int((detected & ~good).sum())
        fn = int((positive & ~matched).sum())

        return {
            "threshold": float(threshold),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": (
                2 * tp / (2 * tp + fp + fn)
                if 2 * tp + fp + fn else 0.0
            ),
        }

    unique = np.unique(scores)
    midpoints = (unique[:-1] + unique[1:]) / 2

    thresholds = np.unique(np.concatenate([
        [0.0, 0.5, 1.0, np.nextafter(unique[-1], np.inf)],
        midpoints,
    ]))[::-1]

    search = pd.DataFrame([metrics(t) for t in thresholds])
    baseline = metrics(0.5)
    best = search.loc[search["f1"].idxmax()].to_dict()

    if baseline["f1"] >= best["f1"] - 1e-12:
        best = baseline

    selection = {
        "checkpoint_epoch": epoch,
        "selection_split": "val",
        "match_radius_px": 5.0,
        "threshold": float(best["threshold"]),
        "val_precision": float(best["precision"]),
        "val_recall": float(best["recall"]),
        "val_f1": float(best["f1"]),
    }

    search.to_csv(output_dir / "threshold_search.csv", index=False)

    for filename, data in [
        ("metrics_threshold_05.json", baseline),
        ("selected_threshold.json", selection),
    ]:
        (output_dir / filename).write_text(
            json.dumps(data, indent=2), encoding="utf-8"
        )

    print(f"\nEPOCH {epoch}")
    print(f"F1 ngưỡng 0.5: {baseline['f1']:.2%}")
    print(f"Ngưỡng chọn: {selection['threshold']:.6f}")
    print(f"Precision: {selection['val_precision']:.2%}")
    print(f"Recall:    {selection['val_recall']:.2%}")
    print(f"F1:        {selection['val_f1']:.2%}")
