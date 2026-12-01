"""Verify the published migration against its parent commit and research freezes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/source-migration.json"
MODEL = "data/all-MiniLM-L6-v2/model.safetensors"
FREEZES = ("configs/strategy-freeze.json", "configs/benchmark-freeze.json")


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _check_file(path, expected):
    if _sha256(path.read_bytes()) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def _current(record):
    return record.get("migrated_sha256", record["original_sha256"])


def verify_freeze(path, *, include_model=True):
    """Check the untouched protocol, then its mapped source and external inputs."""
    migration = json.loads(MANIFEST.read_bytes())
    path = Path(path).resolve()
    name = path.relative_to(ROOT).as_posix()
    if name not in FREEZES:
        raise ValueError(f"Unknown freeze: {name}")
    files = migration["files"]
    record, = (row for row in files.values() if row["path"] == name)
    _check_file(path, record["original_sha256"])
    for original, expected in json.loads(path.read_bytes())["sha256"].items():
        if original == MODEL:
            if include_model:
                _check_file(ROOT / MODEL, expected)
            continue
        row = files[original]
        if row["original_sha256"] != expected:
            raise ValueError(f"Historical digest differs from freeze: {original}")
        _check_file(ROOT / row["path"], _current(row))
    for added, digest in migration["added_source_sha256"].items():
        _check_file(ROOT / added, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-model", action="store_true", help="also verify downloaded MiniLM weights")
    parser.add_argument("--check-history", action="store_true", help="read original blobs from local Git history")
    args = parser.parse_args()
    migration = json.loads(MANIFEST.read_bytes())
    for original, row in migration["files"].items():
        _check_file(ROOT / row["path"], _current(row))
        if args.check_history:
            blob = subprocess.check_output(["git", "-C", str(ROOT), "cat-file", "blob",
                                            f"{migration['source_commit']}:{original}"])
            if _sha256(blob) != row["original_sha256"]:
                raise ValueError(f"Historical Git blob differs: {original}")
    for name in FREEZES:
        verify_freeze(ROOT / name, include_model=args.include_model)
    print(f"Verified {len(migration['files'])} mapped files and both research freezes.")
    if args.check_history:
        print(f"Verified original Git blobs at {migration['source_commit']}.")
    if args.include_model:
        print("Verified the external MiniLM weights.")


if __name__ == "__main__":
    main()
