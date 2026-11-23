#!/usr/bin/env python3
"""Restore a complete original source snapshot into a new empty directory."""
import argparse
import os
import shutil
import tarfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--backup", type=Path, required=True)
parser.add_argument("--destination", type=Path, required=True)
args = parser.parse_args()
if args.destination.exists():
    parser.error("Destination must not exist; restoration never overwrites a project")
with tarfile.open(args.backup / "original_project.tar.gz") as archive:
    members = archive.getmembers()
    for entry in members:
        path = Path(entry.name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unsafe archive path: {entry.name}")
        if not entry.isfile():
            raise ValueError(f"Source snapshot must contain regular files: {entry.name}")
    args.destination.mkdir(parents=True, mode=0o700)
    # Python 3.11.0 does not expose tarfile's later extraction filter API.
    # Copy validated regular files explicitly, preserving executable modes.
    for entry in members:
        target = args.destination / entry.name
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.extractfile(entry) as source, target.open("wb") as output:
            shutil.copyfileobj(source, output)
        os.chmod(target, entry.mode & 0o777)
print(args.destination.resolve())
