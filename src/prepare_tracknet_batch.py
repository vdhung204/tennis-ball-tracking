#!/usr/bin/env python3
"""Prepare each rally independently; rebuild metadata when frames/labels change."""

import argparse
import json
from collections import Counter
from pathlib import Path

if __package__:
    from .prepare_tracknet_data import main as prepare_rally, parse_args as parse_rally_args
else:
    from prepare_tracknet_data import main as prepare_rally, parse_args as parse_rally_args


def find_centers(rally_dir, centers_root, suffix_counts):
    # Full names avoid collisions between e.g. ytb_001_r001 and ytb_002_r001.
    full_name = centers_root / f"ball_centers_{rally_dir.name}.json"
    if full_name.is_file():
        return full_name
    suffix = rally_dir.name.rsplit("_", 1)[-1]
    legacy_name = centers_root / f"ball_centers_{suffix}.json"
    if legacy_name.is_file():
        if suffix_counts[suffix] != 1:
            raise ValueError(f"Tên {legacy_name.name} bị trùng giữa nhiều rally; cần {full_name.name}.")
        return legacy_name
    raise FileNotFoundError(f"Thiếu nhãn: {full_name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-root", type=Path, default=Path("data/001/frames"))
    parser.add_argument("--centers-root", type=Path, default=Path("outputs/ball_centers"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/tracknet"))
    parser.add_argument("--rallies", nargs="+", help="Only process these rally folder names.")
    parser.add_argument("--target-width", type=int, default=512)
    parser.add_argument("--target-height", type=int, default=288)
    parser.add_argument("--radius", type=float, default=2.5)
    parser.add_argument("--preview-count", type=int, default=12)
    parser.add_argument("--skip-image-dimension-check", action="store_true")
    args = parser.parse_args(argv)

    if not args.frames_root.is_dir() or not args.centers_root.is_dir():
        parser.error("frames-root và centers-root phải là các thư mục có sẵn.")
    all_rallies = sorted(path for path in args.frames_root.iterdir() if path.is_dir())
    suffix_counts = Counter(path.name.rsplit("_", 1)[-1] for path in all_rallies)
    if args.rallies:
        unknown = set(args.rallies) - {path.name for path in all_rallies}
        if unknown:
            parser.error(f"Không tìm thấy rally: {', '.join(sorted(unknown))}")
        rallies = [path for path in all_rallies if path.name in args.rallies]
    else:
        rallies = all_rallies
    if not rallies:
        parser.error("Không có thư mục rally để xử lý.")

    common = ["--target-width", str(args.target_width), "--target-height", str(args.target_height),
              "--radius", str(args.radius), "--preview-count", str(args.preview_count)]
    if args.skip_image_dimension_check:
        common.append("--skip-image-dimension-check")
    # Validate shared options before processing any rally.
    parse_rally_args(["--frames", ".", "--centers", ".", "--output", ".", *common])

    summary = {"successful": [], "failed": []}
    for rally_dir in rallies:
        try:
            centers = find_centers(rally_dir, args.centers_root, suffix_counts)
            output = args.output_root / rally_dir.name
            result = prepare_rally([
                "--frames", str(rally_dir), "--centers", str(centers),
                "--output", str(output), "--name", rally_dir.name, *common,
            ])
            if result != 0:
                raise ValueError("Dữ liệu không hợp lệ; xem chi tiết lỗi phía trên.")
            stats = json.loads((output / "dataset_stats.json").read_text(encoding="utf-8"))
            summary["successful"].append({
                "rally": rally_dir.name,
                "manifest": str((output / "manifest.json").resolve()),
                "total_frames": stats["total_frames"],
                "valid_sequences": stats["valid_sequences"],
            })
        except (OSError, ValueError) as exc:
            print(f"[FAILED] {rally_dir.name}: {exc}")
            summary["failed"].append({"rally": rally_dir.name, "error": str(exc)})

    args.output_root.mkdir(parents=True, exist_ok=True)
    report = args.output_root / "batch_summary.json"
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[BATCH] Thành công: {len(summary['successful'])}; lỗi: {len(summary['failed'])}")
    print(f"Báo cáo lần chạy này: {report}")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
