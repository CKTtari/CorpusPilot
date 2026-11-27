"""Small, bounded downloads with explicit destinations and retained partial files."""
from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4

import httpx

from searchdata.storage import preserve_existing


def fetch_artifact(url: str, target: Path, expected_bytes: int | None = None,
                   max_bytes: int = 200_000_000) -> dict:
    target = target.resolve()
    if target.drive.upper() == "C:":
        raise ValueError("Downloads must not be written to C:")
    if expected_bytes is not None and not 0 < expected_bytes <= max_bytes:
        raise ValueError("Artifact exceeds the configured download budget")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and expected_bytes is not None and target.stat().st_size == expected_bytes:
        return {"path": str(target), "bytes": expected_bytes, "cached": True, "url": url}
    if shutil.disk_usage(target.parent).free < max_bytes + 10 * 1024**3:
        raise ValueError("Download would violate the 10 GiB free-space reserve")
    partial = target.parent / "no-use" / f"{target.name}.{uuid4().hex}.part"
    partial.parent.mkdir(exist_ok=True)
    total = 0
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response:
        response.raise_for_status()
        with partial.open("xb") as stream:
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"Download exceeded {max_bytes} bytes; partial retained")
                stream.write(chunk)
    if expected_bytes is not None and total != expected_bytes:
        raise ValueError(f"Incomplete download: expected {expected_bytes}, got {total}")
    preserve_existing(target)
    partial.rename(target)
    return {"path": str(target), "bytes": total, "cached": False, "url": url}
