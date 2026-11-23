from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from datetime import datetime, timezone
from fastapi import HTTPException, UploadFile


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def tail_text(path: Path, line_count: int) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-line_count:])


async def save_upload(upload: UploadFile, destination: Path, max_bytes: int) -> int:
    written = 0
    with destination.open("wb") as output:
        while True:
            block = await upload.read(1024 * 1024)
            if not block:
                break
            written += len(block)
            if written > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Upload {upload.filename!r} exceeds {max_bytes} bytes",
                )
            output.write(block)
    await upload.close()
    if written == 0:
        raise HTTPException(
            status_code=400, detail=f"Upload {upload.filename!r} is empty"
        )
    return written
