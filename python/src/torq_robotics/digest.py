"""Canonical SHA-256 content-addressed digesting for Torq artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def is_valid_digest(digest: str) -> bool:
    """Return True iff *digest* strictly matches ``sha256:<64 lowercase hex>``."""
    return isinstance(digest, str) and bool(DIGEST_RE.match(digest))


def canonical_json(value: Any) -> str:
    """Deterministic JSON matching TypeScript ``@torq/schema`` ``canonicalJson``."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_file(path: Path | str) -> str:
    """Stream-hash a file using Python 3.11+ C-speed ``hashlib.file_digest``."""
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def digest_descriptor(descriptor: dict[str, Any]) -> str:
    """Compute ``sha256:<hex>`` for an artifact descriptor dict."""
    return f"sha256:{hashlib.sha256(canonical_json(descriptor).encode('utf-8')).hexdigest()}"


def iter_safe_files(directory: Path) -> Iterator[tuple[str, Path]]:
    """Yield ``(posix_relpath, file_path)`` deterministically while blocking symlink escapes & cycles."""
    root = directory.resolve()
    root_st = root.stat()
    visited: set[tuple[int, int]] = {(root_st.st_dev, root_st.st_ino)}

    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        cur = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            sub = cur / dname
            resolved = sub.resolve()
            if not resolved.is_relative_to(root):
                raise ValueError(f"Symlink escapes root: {sub}")
            try:
                st = resolved.stat()
            except OSError:
                continue
            key = (st.st_dev, st.st_ino)
            if key in visited:
                continue
            visited.add(key)
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            fpath = cur / fname
            if fpath.is_symlink():
                resolved = fpath.resolve()
                if not resolved.is_relative_to(root):
                    raise ValueError(f"Symlink escapes root: {fpath}")
                if not resolved.is_file():
                    continue
            elif not fpath.is_file():
                continue
            yield fpath.relative_to(root).as_posix(), fpath


def digest_path(path: Path | str) -> tuple[str, int, dict[str, Any]]:
    """Compute ``(digest, size_bytes, manifest)`` for a local file or directory."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Artifact path does not exist: {p}")

    if p.is_file():
        entries: list[list[Any]] = [[p.name, p.stat().st_size, sha256_file(p)]]
    elif p.is_dir():
        entries = [[rel, fp.stat().st_size, sha256_file(fp)] for rel, fp in iter_safe_files(p)]
        entries.sort(key=lambda item: item[0])
    else:
        raise ValueError(f"Unsupported artifact path type: {p}")

    total_size = sum(int(item[1]) for item in entries)
    manifest = {"files": entries}
    digest = f"sha256:{hashlib.sha256(canonical_json(manifest).encode('utf-8')).hexdigest()}"
    return digest, total_size, manifest
