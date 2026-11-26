"""Extract the newest CVAT annotation export for each rally."""

from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path, PurePosixPath


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
ARCHIVE_NAME = re.compile(
    r"^ytb_(?P<video_id>[0-9]+)_r(?P<rally_id>[0-9]+)"
    r"(?:_annotations_v(?P<version>[0-9]+(?:\.[0-9]+)*))?\.zip$"
)


def version_key(version: str | None) -> tuple[int, ...]:
    return tuple(map(int, version.split("."))) if version else (0,)


def main() -> int:
    zip_dirs = [path for path in DATA_DIR.glob("*/zip") if path.is_dir()]
    legacy_zip_dir = DATA_DIR / "zip"
    if legacy_zip_dir.is_dir():
        zip_dirs.append(legacy_zip_dir)
    if not zip_dirs:
        print(f"No ZIP folders found under {DATA_DIR}", file=sys.stderr)
        return 1

    # Keep the highest CVAT version when several exports exist for one rally.
    archives: dict[str, tuple[tuple[int, ...], Path]] = {}
    for zip_dir in sorted(set(zip_dirs)):
        for archive in sorted(zip_dir.glob("*.zip")):
            match = ARCHIVE_NAME.fullmatch(archive.name)
            if not match:
                print(f"Unsupported ZIP name, skipped: {archive.name}")
                continue

            rally = f"ytb_{match.group('video_id')}_r{match.group('rally_id')}"
            version = version_key(match.group("version"))
            current = archives.get(rally)
            if current is None or version > current[0]:
                archives[rally] = (version, archive)

    if not archives:
        print("No supported CVAT ZIP archives found.", file=sys.stderr)
        return 1

    # Validate every archive and existing destination before writing anything.
    plan: list[tuple[Path, Path, bytes]] = []
    for rally, (_, archive) in sorted(archives.items()):
        try:
            with zipfile.ZipFile(archive) as zipped:
                members = [
                    name
                    for name in zipped.namelist()
                    if PurePosixPath(name).name == "annotations.xml"
                ]
                if len(members) != 1:
                    raise ValueError(
                        f"expected one annotations.xml, found {len(members)}"
                    )
                xml_bytes = zipped.read(members[0])
        except (OSError, zipfile.BadZipFile, ValueError, KeyError) as error:
            print(f"Cannot read {archive.name}: {error}", file=sys.stderr)
            return 1

        video_id = rally.split("_", 2)[1]
        destination = DATA_DIR / video_id / "annotations" / rally / "annotations.xml"
        if destination.exists():
            if destination.read_bytes() != xml_bytes:
                print(
                    f"Conflict: {destination} already exists and differs from "
                    f"{archive.name}; no files were extracted.",
                    file=sys.stderr,
                )
                return 1
            continue
        plan.append((archive, destination, xml_bytes))

    for archive, destination, xml_bytes in plan:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(xml_bytes)
        print(f"Extracted {archive.name} -> {destination.relative_to(PROJECT_DIR)}")

    print(
        f"Done: extracted {len(plan)} rally annotations; "
        f"{len(archives) - len(plan)} already existed and matched."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
