#!/usr/bin/env python3
"""
Prepare TrackNetV2 metadata for one rally.

This script does NOT train a model and does NOT duplicate the frame folder.
It validates an existing ball-centers JSON, builds valid 3-frame sequences,
writes dataset statistics, and creates heatmap previews.

Expected project usage:
    python src/prepare_tracknet_data.py \
        --frames <frame_folder> \
        --centers <ball_centers.json> \
        --output <output_folder> \
        --name <rally_name>

The script reuses:
    src/prepare_tracknet_heatmap.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

if __package__:
    from .prepare_tracknet_heatmap import (
        build_heatmap_for_frame,
        get_frame_action,
        is_valid_sequence,
    )
else:
    from prepare_tracknet_heatmap import (
        build_heatmap_for_frame,
        get_frame_action,
        is_valid_sequence,
    )


VALID_STATUSES = {
    "visible",
    "blurred_visible",
    "fully_occluded",
    "out_of_frame",
    "uncertain",
}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate and prepare one rally for TrackNetV2."
    )
    parser.add_argument(
        "--frames",
        type=Path,
        required=True,
        help="Thư mục chứa các frame PNG/JPG.",
    )
    parser.add_argument(
        "--centers",
        type=Path,
        required=True,
        help="File ball_centers JSON đã export từ annotation.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Thư mục output cho TrackNet metadata/preview.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Tên rally. Mặc định dùng tên thư mục output.",
    )
    parser.add_argument(
        "--target-width",
        type=int,
        default=512,
        help="Width input TrackNetV2. Default: 512.",
    )
    parser.add_argument(
        "--target-height",
        type=int,
        default=288,
        help="Height input TrackNetV2. Default: 288.",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=2.5,
        help="Radius heatmap. Default: 2.5.",
    )
    parser.add_argument(
        "--preview-count",
        type=int,
        default=12,
        help="Số preview positive frame. 0 để tắt. Default: 12.",
    )
    parser.add_argument(
        "--skip-image-dimension-check",
        action="store_true",
        help="Không đọc ảnh để đối chiếu width/height metadata.",
    )
    args = parser.parse_args(argv)
    if any(size <= 0 or size % 8 for size in (args.target_width, args.target_height)):
        parser.error("target width/height phải là số dương chia hết cho 8 (TrackNetV2).")
    if not math.isfinite(args.radius) or args.radius <= 0:
        parser.error("radius phải là số hữu hạn > 0.")
    if args.preview_count < 0:
        parser.error("preview-count phải >= 0.")
    return args


def load_frames_metadata(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy centers JSON: {path}")

    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)

    if isinstance(data, dict):
        if data.get("coordinate_system", "original_image_pixels") != "original_image_pixels":
            raise ValueError("Tọa độ tâm phải dùng pixel trên ảnh gốc.")
        if data.get("origin", "top_left") != "top_left":
            raise ValueError("Gốc tọa độ phải là top_left.")
        frames = data.get("frames")
    elif isinstance(data, list):
        frames = data
    else:
        frames = None

    if not isinstance(frames, list):
        raise ValueError(
            "JSON không đúng format. Cần list frame hoặc object có key 'frames'."
        )

    return frames


def is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def validate_metadata(
    frames: list[dict[str, Any]],
    frames_dir: Path,
    check_image_dimensions: bool = True,
) -> tuple[list[str], list[str], dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []

    status_counts = Counter()
    action_counts = Counter()
    seen_ids: set[int] = set()
    seen_images: set[Path] = set()
    frames_dir = frames_dir.resolve()
    if not frames:
        errors.append("Metadata không có frame nào.")

    missing_images = 0
    invalid_centers = 0
    dimension_mismatches = 0

    for idx, frame in enumerate(frames):
        prefix = f"frame[{idx}]"
        if not isinstance(frame, dict):
            errors.append(f"{prefix}: mỗi frame phải là một object")
            continue

        required = [
            "frame_id",
            "image",
            "width",
            "height",
            "status",
            "center_x",
            "center_y",
            "has_center",
        ]
        missing_keys = [k for k in required if k not in frame]
        if missing_keys:
            errors.append(
                f"{prefix}: thiếu key {missing_keys}"
            )
            continue

        frame_id = frame["frame_id"]
        image_name = frame["image"]
        width = frame["width"]
        height = frame["height"]
        status = frame["status"]
        center_x = frame["center_x"]
        center_y = frame["center_y"]
        has_center = frame["has_center"]

        if type(frame_id) is not int or frame_id < 0:
            errors.append(f"{prefix}: frame_id phải là int >= 0")
        elif frame_id in seen_ids:
            errors.append(f"{prefix}: duplicate frame_id={frame_id}")
        else:
            seen_ids.add(frame_id)

        if not isinstance(status, str) or status not in VALID_STATUSES:
            errors.append(
                f"{prefix}: status không hợp lệ: {status!r}"
            )
            continue

        status_counts[status] += 1

        try:
            action = get_frame_action(status)
            action_counts[action] += 1
        except ValueError as exc:
            errors.append(f"{prefix}: {exc}")
            continue

        valid_width = type(width) is int and width > 0
        valid_height = type(height) is int and height > 0
        if not valid_width:
            errors.append(f"{prefix}: width không hợp lệ: {width}")
        if not valid_height:
            errors.append(f"{prefix}: height không hợp lệ: {height}")
        if type(has_center) is not bool:
            errors.append(f"{prefix}: has_center phải là boolean")

        # Positive frame phải có center.
        if action == "positive":
            if (
                has_center is not True
                or not is_finite_number(center_x)
                or not is_finite_number(center_y)
            ):
                errors.append(
                    f"{prefix}: status={status} nhưng center thiếu hoặc không hợp lệ"
                )
                invalid_centers += 1
            else:
                if valid_width and not (0 <= center_x < width):
                    errors.append(
                        f"{prefix}: center_x={center_x} ngoài [0,{width})"
                    )
                    invalid_centers += 1
                if valid_height and not (0 <= center_y < height):
                    errors.append(
                        f"{prefix}: center_y={center_y} ngoài [0,{height})"
                    )
                    invalid_centers += 1

        # Empty frame bình thường không cần center.
        if action != "positive" and (
            has_center is not False or center_x is not None or center_y is not None
        ):
            errors.append(
                f"{prefix}: status={status} yêu cầu has_center=False và center=null"
            )

        if not isinstance(image_name, str) or not image_name.strip():
            errors.append(f"{prefix}: image phải là tên file không rỗng")
            continue
        image_path = (frames_dir / image_name).resolve()
        if Path(image_name).is_absolute() or not image_path.is_relative_to(frames_dir):
            errors.append(f"{prefix}: image phải nằm trong frames_dir: {image_name}")
            continue
        if image_path in seen_images:
            errors.append(f"{prefix}: trùng ảnh {image_name}")
        seen_images.add(image_path)
        if not image_path.is_file():
            errors.append(
                f"{prefix}: thiếu ảnh {image_path}"
            )
            missing_images += 1
            continue

        if check_image_dimensions:
            image = cv2.imread(str(image_path))
            if image is None:
                errors.append(
                    f"{prefix}: OpenCV không đọc được ảnh {image_path}"
                )
                missing_images += 1
            else:
                actual_h, actual_w = image.shape[:2]
                if actual_w != width or actual_h != height:
                    errors.append(
                        f"{prefix}: metadata={width}x{height}, "
                        f"ảnh thật={actual_w}x{actual_h}"
                    )
                    dimension_mismatches += 1

    sorted_ids = sorted(seen_ids)
    non_consecutive_gaps = 0
    for a, b in zip(sorted_ids, sorted_ids[1:]):
        if b != a + 1:
            non_consecutive_gaps += 1
            warnings.append(
                f"frame_id không liên tục: {a} -> {b}"
            )

    stats = {
        "total_frames": len(frames),
        "status_counts": dict(status_counts),
        "action_counts": dict(action_counts),
        "missing_images": missing_images,
        "invalid_centers": invalid_centers,
        "dimension_mismatches": dimension_mismatches,
        "frame_id_gaps": non_consecutive_gaps,
    }

    return errors, warnings, stats


def build_valid_sequences(
    frames: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    sequences = []
    frames = sorted(frames, key=lambda frame: frame["frame_id"])

    for i in range(len(frames) - 2):
        sequence = frames[i:i + 3]
        if is_valid_sequence(sequence):
            sequences.append(sequence)

    return sequences


def serialise_sequences(
    sequences: list[list[dict[str, Any]]],
    target_width: int,
    target_height: int,
) -> dict[str, Any]:
    records = []

    for seq_idx, sequence in enumerate(sequences):
        records.append(
            {
                "sequence_id": seq_idx,
                "frame_ids": [
                    frame["frame_id"] for frame in sequence
                ],
                "images": [
                    frame["image"] for frame in sequence
                ],
                "statuses": [
                    frame["status"] for frame in sequence
                ],
            }
        )

    return {
        "sequence_length": 3,
        "target_width": target_width,
        "target_height": target_height,
        "count": len(records),
        "sequences": records,
    }


def choose_preview_frames(
    frames: list[dict[str, Any]],
    preview_count: int,
) -> list[dict[str, Any]]:
    positives = []

    for frame in frames:
        try:
            if get_frame_action(frame["status"]) == "positive":
                positives.append(frame)
        except (KeyError, ValueError):
            continue

    if preview_count <= 0 or not positives:
        return []

    if len(positives) <= preview_count:
        return positives

    # Chọn đều trên timeline thay vì random.
    indices = np.linspace(
        0,
        len(positives) - 1,
        num=preview_count,
        dtype=int,
    )
    return [positives[i] for i in indices]


def save_preview(
    frame: dict[str, Any],
    frames_dir: Path,
    preview_dir: Path,
    target_width: int,
    target_height: int,
    radius: float,
) -> None:
    image_path = frames_dir / frame["image"]
    image = cv2.imread(str(image_path))

    if image is None:
        raise OSError(f"Không đọc được ảnh preview: {image_path}")

    resized = cv2.resize(
        image,
        (target_width, target_height),
    )

    heatmap = build_heatmap_for_frame(
        frame,
        target_width=target_width,
        target_height=target_height,
        radius=radius,
    )

    if heatmap is None:
        return

    heatmap_uint8 = np.clip(
        heatmap * 255.0,
        0,
        255,
    ).astype(np.uint8)

    heatmap_color = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET,
    )

    overlay = cv2.addWeighted(
        resized,
        0.75,
        heatmap_color,
        0.25,
        0.0,
    )

    original_width = float(frame["width"])
    original_height = float(frame["height"])

    scaled_x = int(
        round(float(frame["center_x"]) * target_width / original_width)
    )
    scaled_y = int(
        round(float(frame["center_y"]) * target_height / original_height)
    )

    cv2.circle(
        overlay,
        (scaled_x, scaled_y),
        5,
        (255, 255, 255),
        1,
    )

    cv2.putText(
        overlay,
        (
            f"id={frame['frame_id']} "
            f"status={frame['status']}"
        ),
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    output_path = (
        preview_dir
        / f"{int(frame['frame_id']):06d}_heatmap.jpg"
    )
    if not cv2.imwrite(str(output_path), overlay):
        raise OSError(f"Không ghi được preview: {output_path}")


def main(argv=None) -> int:
    args = parse_args(argv)

    frames_dir = args.frames.resolve()
    centers_path = args.centers.resolve()
    output_dir = args.output.resolve()
    rally_name = args.name or output_dir.name

    if not frames_dir.is_dir():
        print(
            f"[ERROR] Không tìm thấy frame dir: {frames_dir}",
            file=sys.stderr,
        )
        return 1

    preview_dir = output_dir / "preview"

    print("=" * 70)
    print("TrackNetV2 Data Preparation")
    print("=" * 70)
    print("rally:", rally_name)
    print("frames:", frames_dir)
    print("centers:", centers_path)
    print("output:", output_dir)
    print(
        "target:",
        f"{args.target_width}x{args.target_height}",
    )
    print()

    try:
        frames = load_frames_metadata(centers_path)
    except (OSError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    errors, warnings, stats = validate_metadata(
        frames=frames,
        frames_dir=frames_dir,
        check_image_dimensions=(
            not args.skip_image_dimension_check
        ),
    )

    print("[VALIDATION]")
    print("errors:", len(errors))
    print("warnings:", len(warnings))

    if warnings:
        print("\nWarnings:")
        for item in warnings[:20]:
            print(" -", item)
        if len(warnings) > 20:
            print(
                f" ... và {len(warnings) - 20} warning khác"
            )

    if errors:
        print("\nErrors:")
        for item in errors[:30]:
            print(" -", item)
        if len(errors) > 30:
            print(
                f" ... và {len(errors) - 30} error khác"
            )

        print(
            "\n[FAILED] Dataset chưa hợp lệ. "
            "Sửa lỗi trước khi tạo TrackNet dataset."
        )
        return 1

    frames = sorted(frames, key=lambda frame: frame["frame_id"])
    valid_sequences = build_valid_sequences(frames)
    if not valid_sequences:
        print("[FAILED] Không có chuỗi 3 frame liên tiếp hợp lệ.", file=sys.stderr)
        return 1
    output_dir.mkdir(parents=True, exist_ok=True)

    stats.update(
        {
            "rally_name": rally_name,
            "valid_sequences": len(valid_sequences),
            "target_width": args.target_width,
            "target_height": args.target_height,
            "heatmap_radius": args.radius,
        }
    )

    # Keep source metadata, but canonicalize order and list/object input formats.
    with centers_path.open("r", encoding="utf-8-sig") as f:
        source = json.load(f)
    canonical = dict(source) if isinstance(source, dict) else {}
    canonical.update({
        "rally": rally_name,
        "coordinate_system": "original_image_pixels",
        "origin": "top_left",
        "frames": frames,
    })
    (output_dir / "ball_centers.json").write_text(
        json.dumps(canonical, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with (output_dir / "valid_sequences.json").open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            serialise_sequences(
                valid_sequences,
                target_width=args.target_width,
                target_height=args.target_height,
            ),
            f,
            ensure_ascii=False,
            indent=2,
        )

    with (output_dir / "dataset_stats.json").open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            stats,
            f,
            ensure_ascii=False,
            indent=2,
        )

    manifest = {
        "rally_name": rally_name,
        "frames_dir": str(frames_dir),
        "ball_centers": "ball_centers.json",
        "valid_sequences": "valid_sequences.json",
        "dataset_stats": "dataset_stats.json",
        "preview_dir": "preview" if args.preview_count else None,
        "sequence_length": 3,
        "heatmap_type": "binary_disk",
        "target_width": args.target_width,
        "target_height": args.target_height,
        "heatmap_radius": args.radius,
    }

    preview_frames = choose_preview_frames(
        frames,
        args.preview_count,
    )
    if preview_frames:
        preview_dir.mkdir(parents=True, exist_ok=True)

    for frame in preview_frames:
        save_preview(
            frame=frame,
            frames_dir=frames_dir,
            preview_dir=preview_dir,
            target_width=args.target_width,
            target_height=args.target_height,
            radius=args.radius,
        )

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n[STATS]")
    print("total frames:", stats["total_frames"])
    print("status counts:", stats["status_counts"])
    print("action counts:", stats["action_counts"])
    print("valid 3-frame sequences:", len(valid_sequences))
    print("preview images:", len(preview_frames))

    print("\n[OUTPUT]")
    print(output_dir / "ball_centers.json")
    print(output_dir / "valid_sequences.json")
    print(output_dir / "dataset_stats.json")
    print(output_dir / "manifest.json")
    print(preview_dir)

    print("\n[SUCCESS] TrackNet data preparation completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
