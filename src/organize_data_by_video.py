"""Group rally frames, annotations, and CVAT ZIPs by source video ID."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
RALLY_NAME = re.compile(r"^ytb_(?P<video_id>\d+)_r\d+$")


def video_id_for(name: str) -> str | None:
    match = RALLY_NAME.match(name)
    return match.group("video_id") if match else None


def plan_moves() -> list[tuple[Path, Path]]:
    moves: list[tuple[Path, Path]] = []
    for category in ("frames", "annotations"):
        source_root = DATA_DIR / category
        if not source_root.is_dir():
            continue
        for source in sorted(source_root.iterdir()):
            if not source.is_dir():
                continue
            video_id = video_id_for(source.name)
            if video_id:
                moves.append(
                    (source, DATA_DIR / video_id / category / source.name)
                )

    zip_root = DATA_DIR / "zip"
    if zip_root.is_dir():
        for source in sorted(zip_root.glob("*.zip")):
            rally_name = source.stem.split("_annotations_v", 1)[0]
            video_id = video_id_for(rally_name)
            if video_id:
                moves.append((source, DATA_DIR / video_id / "zip" / source.name))
    return moves


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Perform the moves. Without this flag, only show the plan.",
    )
    args = parser.parse_args(argv)

    moves = plan_moves()
    conflicts = [(source, target) for source, target in moves if target.exists()]
    if conflicts:
        for source, target in conflicts:
            print(f"CONFLICT: {source} -> {target} (target already exists)")
        print("No files were moved. Resolve the destination conflicts and rerun.")
        return 1

    if not moves:
        print("No rally frames, annotations, or ZIP files found to organize.")
        return 0

    for source, target in moves:
        print(f"{source.relative_to(PROJECT_DIR)} -> {target.relative_to(PROJECT_DIR)}")

    if not args.apply:
        print(f"\nDry run: {len(moves)} items. Add --apply to move them.")
        return 0

    for source, target in moves:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))

    print(f"\nMoved {len(moves)} items into video-ID folders.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
