"""Portable resolution of optional local MLX executables."""
from __future__ import annotations

import os
import shutil
from pathlib import Path


def resolve_executable(env_name: str, command: str, *, label: str) -> str:
    """Resolve an explicit environment override, then PATH, fail clearly."""
    override = os.environ.get(env_name)
    candidate = override or shutil.which(command)
    if not candidate:
        raise ValueError(
            f"{label} not found; set {env_name} to an executable or install {command} on PATH"
        )
    path = validate_executable(candidate, label=label)
    return str(path)


def validate_executable(candidate: str | os.PathLike[str], *, label: str) -> Path:
    """Validate a caller-supplied executable without invoking shell parsing."""
    path = Path(candidate).expanduser()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"{label} is not an executable file: {path}")
    return path
