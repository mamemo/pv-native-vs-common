"""Freeze raw input files into data/raw/<source>/<version>/.

    uv run python scripts/data/freeze_raw.py --source irbt --version v1 --note "..." FILE [FILE ...]
    uv run python scripts/data/freeze_raw.py --verify

Files are copied, made read-only, and their SHA-256 checksums are recorded in
configs/raw_manifest.yaml (tracked in git, unlike data/raw/). A frozen version is never
overwritten: when a source is updated (e.g. the final IRBT file), freeze it as a new
version; the manifest's `active` field says which version the pipeline reads.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import shutil
import stat
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
MANIFEST = REPO_ROOT / "configs" / "raw_manifest.yaml"
READ_ONLY = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict:
    if MANIFEST.exists():
        return yaml.safe_load(MANIFEST.read_text()) or {"sources": {}}
    return {"sources": {}}


def save_manifest(manifest: dict) -> None:
    header = "# Written by scripts/data/freeze_raw.py. Do not edit checksums by hand.\n"
    MANIFEST.write_text(header + yaml.safe_dump(manifest, sort_keys=False))


def freeze(source: str, version: str, files: list[Path], note: str, activate: bool) -> None:
    manifest = load_manifest()
    entry = manifest["sources"].setdefault(source, {"active": None, "versions": {}})
    target = RAW_DIR / source / version
    if version in entry["versions"] or target.exists():
        sys.exit(f"{source}/{version} is already frozen; use a new version tag.")

    target.mkdir(parents=True)
    checksums = {}
    for src in files:
        if not src.is_file():
            sys.exit(f"not a file: {src}")
        dst = target / src.name
        shutil.copy2(src, dst)
        if sha256(src) != (digest := sha256(dst)):
            sys.exit(f"copy of {src} does not match its source")
        dst.chmod(READ_ONLY)
        checksums[src.name] = digest
        print(f"froze {source}/{version}/{src.name}  sha256={digest[:12]}…")
    target.chmod(READ_ONLY | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    entry["versions"][version] = {
        "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "note": note,
        "sha256": checksums,
    }
    if activate or entry["active"] is None:
        entry["active"] = version
    save_manifest(manifest)


def verify() -> bool:
    ok = True
    for source, entry in load_manifest()["sources"].items():
        for version, info in entry["versions"].items():
            for name, digest in info["sha256"].items():
                path = RAW_DIR / source / version / name
                status = "missing" if not path.exists() else ("ok" if sha256(path) == digest else "CHANGED")
                ok &= status == "ok"
                print(f"{status:8s} {source}/{version}/{name}")
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="*", type=Path)
    p.add_argument("--source")
    p.add_argument("--version")
    p.add_argument("--note", default="")
    p.add_argument("--no-activate", action="store_true", help="freeze without making it the active version")
    p.add_argument("--verify", action="store_true", help="check every frozen file against its checksum")
    args = p.parse_args()

    if args.verify:
        sys.exit(0 if verify() else 1)
    if not (args.source and args.version and args.files):
        p.error("--source, --version and at least one file are required")
    freeze(args.source, args.version, args.files, args.note, activate=not args.no_activate)


if __name__ == "__main__":
    main()
