"""Verify imported artifacts and the curated checkpoint set without a GPU."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    archive = json.loads((ROOT / "log/artifact_import_manifest.json").read_text(encoding="utf-8"))
    for entry in archive["imported_files"]:
        path = ROOT / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["bytes"] or sha(path) != entry["sha256"]:
            raise ValueError(f"Imported artifact changed or missing: {path}")
    manifest = json.loads((ROOT / "checkpoints/manifest.json").read_text(encoding="utf-8"))
    counts = {}
    for model, cases in manifest["models"].items():
        if len(cases) != 3 or len({c["sha256"] for c in cases}) != 3:
            raise ValueError(f"Expected 3 distinct checkpoints for {model}")
        scores = [c["validation_f1"] for c in cases]
        if scores != sorted(scores, reverse=True):
            raise ValueError(f"Incorrect validation ordering for {model}")
        paths = {ROOT / c["path"] for c in cases}
        if paths != set(next(iter(paths)).parent.glob("*.pt")):
            raise ValueError(f"Unexpected checkpoint files for {model}")
        for case in cases:
            path = ROOT / case["path"]
            if path.stat().st_size != case["bytes"] or sha(path) != case["sha256"]:
                raise ValueError(f"Checkpoint changed or LFS pointer not downloaded: {path}")
            selection = json.loads((ROOT / case["tracker_selection"]).read_text(encoding="utf-8"))
            if selection["cache_metadata"]["sha256"] != case["sha256"] or selection["selection_split"] != "val":
                raise ValueError(f"Mismatched validation configuration: {case['tag']}")
        counts[model] = len(cases)
    result = dict(archive_entries_verified=len(archive["imported_files"]),
                  checkpoints_verified=counts, selection_split="val",
                  missing_checkpoint_tags=[c["tag"] for c in manifest["missing_checkpoints"]])
    target = ROOT / "log/verification/import_integrity.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
