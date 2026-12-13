"""Hardened local content-addressed store (CAS) for Torq artifacts."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from torq_robotics.digest import is_valid_digest, iter_safe_files


class LocalCas:
    """Sharded local CAS storing artifacts at ``<root>/sha256/<aa>/<bb>/<hex>/...``."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).resolve()

    def _path_for(self, digest: str) -> Path:
        if not is_valid_digest(digest):
            raise ValueError(f"Invalid SHA-256 digest: {digest!r}")
        hex_part = digest.split(":", 1)[1]
        target = self.root / "sha256" / hex_part[:2] / hex_part[2:4] / hex_part
        if not target.resolve().is_relative_to(self.root):
            raise ValueError(f"Digest path escapes CAS root: {digest!r}")
        return target

    def exists(self, digest: str) -> bool:
        target = self._path_for(digest)
        return target.exists() and target.resolve().is_relative_to(self.root)

    def get(self, digest: str) -> Path:
        target = self._path_for(digest)
        if not target.exists():
            raise FileNotFoundError(f"Artifact not found in CAS: {digest}")
        if not target.resolve().is_relative_to(self.root):
            raise ValueError(f"CAS entry escapes root: {digest!r}")
        return target

    def put(self, digest: str, src: Path | str) -> Path:
        """Atomically copy *src* into the CAS if absent (deduplicating safely)."""
        target = self._path_for(digest)
        if target.exists():
            return target
        src_path = Path(src)
        if not src_path.exists():
            raise FileNotFoundError(f"Source path does not exist: {src_path}")

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix=".tmp-", dir=target.parent))
        try:
            if src_path.is_file():
                shutil.copy2(src_path, tmp_dir / src_path.name)
            elif src_path.is_dir():
                for rel, fp in iter_safe_files(src_path):
                    dest = tmp_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(fp, dest)
            else:
                raise ValueError(f"Unsupported source path type: {src_path}")
            try:
                os.replace(tmp_dir, target)
            except OSError:
                if target.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    return target
                raise
            return target
        except BaseException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
