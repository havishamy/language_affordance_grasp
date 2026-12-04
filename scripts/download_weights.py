#!/usr/bin/env python3
"""Download the upstream weights used by the bundled inference code."""

import argparse
from hashlib import file_digest
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
SAM2_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2_t.pt"
QWEN_ID = "Qwen/Qwen3-VL-8B-Instruct"
QWEN_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
MOGE_ID = "Ruicheng/moge-vitl"
MOGE_REVISION = "979e84da9415762c30e6c0cf8dc0962896c793df"
SAM3D_ID = "facebook/sam-3d-objects"


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def expected_files():
    for line in (ROOT / "environments/weights.sha256").read_text().splitlines():
        digest, relative_path = line.split(maxsplit=1)
        yield WEIGHTS / relative_path, digest


def transfer(source, target, digest):
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as writable:
        temporary = Path(writable.name)
        try:
            shutil.copyfileobj(source, writable)
            writable.close()
            if checksum(temporary) != digest:
                raise ValueError(f"Unexpected SHA-256 for {target.name}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def download(missing):
    from huggingface_hub import hf_hub_download, snapshot_download

    qwen_files = [path.name for path in missing if path.parent.name == "qwen3-vl-8b"]
    if qwen_files:
        snapshot_download(
            QWEN_ID,
            revision=QWEN_REVISION,
            allow_patterns=qwen_files,
            local_dir=WEIGHTS / "qwen3-vl-8b",
        )
    for path, digest in missing.items():
        if path.name == "sam2_t.pt":
            with urlopen(SAM2_URL, timeout=120) as reply:
                transfer(reply, path, digest)
        elif path.parent.name == "moge":
            hf_hub_download(
                MOGE_ID, path.name, revision=MOGE_REVISION, local_dir=path.parent
            )
        elif path.parent.name == "sam3d":
            download_path = Path(
                hf_hub_download(
                    SAM3D_ID, f"checkpoints/{path.name}", local_dir=path.parent
                )
            )
            if checksum(download_path) != digest:
                raise ValueError(f"Unexpected SHA-256 for {download_path}")
            download_path.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="check local files and hashes without downloading",
    )
    args = parser.parse_args()
    expected = dict(expected_files())
    missing = {
        path: digest
        for path, digest in expected.items()
        if not path.is_file() or not path.stat().st_size
    }
    if missing and not args.verify_only:
        download(missing)
    invalid = []
    for path, digest in expected.items():
        if not path.is_file():
            invalid.append(f"missing {path}")
        elif checksum(path) != digest:
            invalid.append(f"SHA-256 mismatch for {path}")
    if invalid:
        raise SystemExit("\n".join(invalid))
    print(f"Verified {len(expected)} weight and model configuration files in {WEIGHTS}")


if __name__ == "__main__":
    main()
