"""Filesystem policy for ACP file requests from OMP."""

from __future__ import annotations

import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agent.file_safety import (
    get_nt_namespace_error,
    get_read_block_error,
    get_write_denied_error,
    is_write_approval_required,
)
from agent.redact import redact_sensitive_text


def _ensure_path_within_cwd(path_text: str, cwd: str, *, verb: str) -> Path:
    if nt_error := get_nt_namespace_error(path_text, verb=verb):
        raise PermissionError(nt_error)
    if not Path(path_text).is_absolute():
        raise PermissionError("ACP file-system paths must be absolute.")
    resolved, root = Path(path_text).resolve(), Path(cwd).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise PermissionError(f"Path '{resolved}' is outside the session cwd '{root}'.") from exc
    return resolved


def _regular_file_opener(path: str, flags: int) -> int:
    """Open without waiting on a FIFO peer, then reject anything but a regular file."""
    descriptor = os.open(path, flags | getattr(os, "O_NONBLOCK", 0), 0o666)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise PermissionError(f"Path '{path}' is not a regular file.")
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _fs_read_text_file(params: Mapping[str, Any], cwd: str) -> dict[str, str]:
    path = _ensure_path_within_cwd(str(params.get("path") or ""), cwd, verb="Read")
    if block_error := get_read_block_error(str(path)):
        raise PermissionError(block_error)
    line, limit = params.get("line"), params.get("limit")
    start = line - 1 if isinstance(line, int) and line > 1 else 0
    count = limit if isinstance(limit, int) and limit > 0 else None
    try:
        with open(path, encoding="utf-8-sig", opener=_regular_file_opener) as stream:
            if start or count is not None:
                # Keep splitlines semantics (including Unicode separators) without
                # reading the rest of the file for a bounded request.
                lines = (part for physical in stream for part in physical.splitlines(keepends=True))
                selected = []
                for index, part in enumerate(lines):
                    if index < start:
                        continue
                    selected.append(part)
                    if count is not None and len(selected) >= count:
                        break
                content = "".join(selected)
            else:
                content = stream.read()
    except FileNotFoundError:
        content = ""
    if content:
        content = redact_sensitive_text(content, force=True)
    return {"content": content}


def _fs_write_text_file(params: Mapping[str, Any], cwd: str) -> None:
    path = _ensure_path_within_cwd(str(params.get("path") or ""), cwd, verb="Write")
    if denied := get_write_denied_error(str(path)):
        raise PermissionError(denied)
    if is_write_approval_required(str(path)):
        raise PermissionError(
            f"Write denied: '{path}' requires interactive approval and cannot be written through the ACP file bridge."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", opener=_regular_file_opener) as stream:
        stream.write(str(params.get("content") or ""))
