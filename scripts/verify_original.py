#!/usr/bin/env python3
"""Verify the protected original project against its pre-refactor snapshot."""
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--backup", type=Path, required=True)
parser.add_argument("--source", type=Path, required=True)
args = parser.parse_args()
manifest = json.loads((args.backup / "source_manifest.json").read_text())
changed = [
    name
    for name, digest in manifest.items()
    if not (args.source / name).is_file()
    or hashlib.sha256((args.source / name).read_bytes()).hexdigest() != digest
]
print(json.dumps(dict(verified_files=len(manifest), changed=changed), indent=2))
raise SystemExit(bool(changed))
