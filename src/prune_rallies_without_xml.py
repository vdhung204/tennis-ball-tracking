"""Remove frame rallies that have no XML annotation in their annotation folder."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Delete the listed frame folders. Without this flag, only preview.",
    )
    args = parser.parse_args(argv)

    data_root = DATA_DIR.resolve()
    targets: list[tuple[Path, Path, int]] = []
    for video_dir in sorted(DATA_DIR.glob("video_*")):
        frames_root = video_dir / "frames"
        if not frames_root.is_dir():
            continue
        for rally_dir in sorted(path for path in frames_root.iterdir() if path.is_dir()):
            annotation_dir = video_dir / "annotations" / rally_dir.name
            xml_files = list(annotation_dir.rglob("*.xml")) if annotation_dir.is_dir() else []
            if xml_files:
                continue

            resolved = rally_dir.resolve()
            if not resolved.is_relative_to(data_root):
                parser.error(f"Refusing to remove a path outside data/: {resolved}")
            frame_count = sum(
                1
                for path in rally_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            targets.append((rally_dir, annotation_dir, frame_count))

    if not targets:
        print("No rallies without XML annotations found.")
        return 0

    for frame_dir, _, frame_count in targets:
        print(
            f"{frame_dir.relative_to(PROJECT_DIR)}: "
            f"{frame_count} frames, no XML annotation"
        )

    total_frames = sum(frame_count for _, _, frame_count in targets)
    if not args.apply:
        print(
            f"Dry run: {len(targets)} rallies and {total_frames} frames. "
            "Add --apply to delete them."
        )
        return 0

    for frame_dir, annotation_dir, _ in targets:
        shutil.rmtree(frame_dir)
        if annotation_dir.is_dir() and not list(annotation_dir.rglob("*.xml")):
            shutil.rmtree(annotation_dir)

    print(f"Deleted {len(targets)} rallies and {total_frames} frames.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
