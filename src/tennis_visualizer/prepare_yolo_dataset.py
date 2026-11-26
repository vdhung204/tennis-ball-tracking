"""Convert the existing CVAT train/val/test split to a one-class YOLO dataset.

Visible/blurred boxes become class 0; occluded/out-of-frame images are negatives.
Uncertain images are omitted from YOLO datasets, but retained in the audit CSV.
Images are symlinked to avoid duplicating the original dataset.
"""
from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import json
import math
import os
import re
import xml.etree.ElementTree as ET

POSITIVE = {"visible", "blurred_visible"}
NEGATIVE = {"fully_occluded", "out_of_frame"}
TAGS = {"blurred_visible", "fully_occluded", "out_of_frame", "uncertain"}


def read_records(source_root):
    source_root = Path(source_root).resolve()
    seen = set()
    checksum = hashlib.sha256()
    for split in ("train", "val", "test"):
        xml_paths = sorted((source_root / split).glob("*/annotations/*/*.xml"))
        if not xml_paths:
            raise ValueError(f"No annotation XML found for {split}")
        seen_rallies = set()
        for xml_path in xml_paths:
            video_dir = xml_path.parents[2]
            video, rally = video_dir.name, xml_path.parent.name
            if (video, rally) in seen_rallies:
                raise ValueError(f"Multiple annotation XMLs: {split}/{video}/{rally}")
            seen_rallies.add((video, rally))
            checksum.update(xml_path.relative_to(source_root).as_posix().encode())
            checksum.update(xml_path.read_bytes())
            records = []
            for node in ET.parse(xml_path).getroot().findall("image"):
                name = Path(node.attrib["name"].replace("\\", "/")).name
                match = re.search(r"(\d+)$", Path(name).stem)
                if match is None or Path(name).suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                    raise ValueError(f"Invalid frame filename: {name}")
                frame_id = int(match.group(1))
                key = (video, rally, frame_id)
                if key in seen:
                    raise ValueError(f"Repeated frame or train/val/test leakage: {key}")
                seen.add(key)
                image_path = video_dir / "frames" / rally / name
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
                width, height = int(node.attrib["width"]), int(node.attrib["height"])
                if width <= 0 or height <= 0:
                    raise ValueError(f"Invalid dimensions: {image_path}")
                tags = [tag.attrib["label"] for tag in node.findall("tag")]
                boxes = node.findall("box")
                if len(tags) > 1 or any(t not in TAGS for t in tags):
                    raise ValueError(f"Invalid tags: {image_path}: {tags}")
                if len(boxes) > 1 or any(b.get("label") != "ball" for b in boxes):
                    raise ValueError(f"Invalid boxes: {image_path}")
                status = tags[0] if tags else ("visible" if boxes else "unreviewed")
                if status == "unreviewed" or (status in NEGATIVE and boxes):
                    raise ValueError(f"Missing or conflicting label: {image_path}")
                normalized = None
                center_x = center_y = None
                if status in POSITIVE:
                    if len(boxes) != 1:
                        raise ValueError(f"Positive frame without a box: {image_path}")
                    box = boxes[0]
                    left, top, right, bottom = [float(box.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr")]
                    if not (all(math.isfinite(v) for v in (left, top, right, bottom))
                            and 0 <= left < right <= width and 0 <= top < bottom <= height
                            and float(box.get("rotation", "0")) == 0):
                        raise ValueError(f"Invalid box geometry: {image_path}")
                    center_x, center_y = (left + right) / 2, (top + bottom) / 2
                    normalized = (center_x / width, center_y / height,
                                  (right - left) / width, (bottom - top) / height)
                unique_stem = f"{video}__{rally}__{Path(name).stem}"
                records.append(dict(split=split, video=video, rally=rally, frame_id=frame_id,
                    image_path=image_path, image_name=name, width=width, height=height,
                    status=status, center_x=center_x, center_y=center_y, normalized=normalized,
                    image_relative=f"images/{split}/{unique_stem}{Path(name).suffix.lower()}",
                    label_relative=f"labels/{split}/{unique_stem}.txt"))
            records.sort(key=lambda r: r["frame_id"])
            if not records:
                raise ValueError(f"Empty annotation: {xml_path}")
            for i, record in enumerate(records):
                record["comparison_eligible"] = (
                    i >= 2
                    and [r["frame_id"] for r in records[i-2:i+1]]
                        == [record["frame_id"]-2, record["frame_id"]-1, record["frame_id"]]
                    and record["status"] != "uncertain"
                )
                yield record
    return checksum.hexdigest()


def prepare(source_root, destination, dry_run=False):
    source_root, destination = Path(source_root).resolve(), Path(destination).resolve()
    if destination == source_root:
        raise ValueError("Dataset output must be separate from source data")
    destination.mkdir(parents=True, exist_ok=True)
    statistics = {s: Counter() for s in ("train", "val", "test")}
    fields = ["split", "video", "rally", "frame_id", "image_source", "image_relative",
              "label_relative", "width", "height", "status", "center_x", "center_y",
              "comparison_eligible", "used_for_yolo"]
    iterator = read_records(source_root)
    with (destination / "frame_manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        while True:
            try:
                record = next(iterator)
            except StopIteration as done:
                annotation_hash = done.value
                break
            used = record["status"] != "uncertain"
            counts = statistics[record["split"]]
            counts["total_frames"] += 1
            counts[record["status"]] += 1
            counts["comparison_frames"] += int(record["comparison_eligible"])
            if used:
                counts["yolo_images"] += 1
                counts["positive_images" if record["status"] in POSITIVE else "negative_images"] += 1
                if not dry_run:
                    image_destination = destination / record["image_relative"]
                    label_destination = destination / record["label_relative"]
                    image_destination.parent.mkdir(parents=True, exist_ok=True)
                    label_destination.parent.mkdir(parents=True, exist_ok=True)
                    if os.path.lexists(image_destination):
                        if not os.path.samefile(image_destination, record["image_path"]):
                            raise FileExistsError(image_destination)
                    else:
                        image_destination.symlink_to(record["image_path"].resolve())
                    content = ("0 " + " ".join(f"{v:.8f}" for v in record["normalized"]) + "\n"
                               if record["normalized"] is not None else "")
                    if label_destination.exists() and label_destination.read_text() != content:
                        raise FileExistsError(f"Existing labels differ: {label_destination}")
                    label_destination.write_text(content, encoding="utf-8")
            writer.writerow({**{k: record[k] for k in fields if k in record},
                "image_source": record["image_path"].relative_to(source_root).as_posix(),
                "used_for_yolo": used})
    report = dict(schema_version=1, dry_run=dry_run, annotation_sha256=annotation_hash,
                  source_root=str(source_root), classes={0: "tennis_ball"},
                  splits={s: dict(c) for s, c in statistics.items()},
                  label_policy="visible/blurred boxes; empty labels for fully_occluded/out_of_frame; uncertain omitted",
                  comparison_policy="same causal-window eligible non-uncertain target frames as CNN/TrackNet")
    (destination / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not dry_run:
        (destination / "data.yaml").write_text(
            f"path: {json.dumps(destination.as_posix())}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: tennis_ball\n",
            encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.destination, args.dry_run), indent=2))
