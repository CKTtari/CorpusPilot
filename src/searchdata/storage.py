from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def preserve_existing(path: Path) -> Path | None:
    """Move an obsolete artifact aside; never remove it."""
    if not path.exists():
        return None
    archive = path.parent / "no-use"
    archive.mkdir(parents=True, exist_ok=True)
    destination = archive / f"{path.name}.{uuid4().hex}"
    path.rename(destination)
    return destination


def _publish(temporary: str, path: Path) -> None:
    if path.exists():
        archive = path.parent / "no-use"
        archive.mkdir(parents=True, exist_ok=True)
        # Retain the previous contents while publishing the new file atomically.
        shutil.copy2(path, archive / f"{path.name}.{uuid4().hex}")
    os.replace(temporary, path)


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        _publish(temporary, path)
    finally:
        if os.path.exists(temporary):
            preserve_existing(Path(temporary))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    count = 0
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
        _publish(temporary, path)
    finally:
        if os.path.exists(temporary):
            preserve_existing(Path(temporary))
    return count
