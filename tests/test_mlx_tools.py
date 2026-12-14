import os
import stat
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from mlx_tools import resolve_executable


def make_executable(path: Path) -> None:
    path.write_text("#!/bin/sh\n")
    path.chmod(stat.S_IRWXU)


def test_resolver_prefers_environment_override(tmp_path, monkeypatch):
    explicit = tmp_path / "explicit"
    make_executable(explicit)
    monkeypatch.setenv("TEST_TOOL", str(explicit))
    assert resolve_executable("TEST_TOOL", "does-not-exist", label="tool") == str(explicit)


def test_resolver_falls_back_to_path(tmp_path, monkeypatch):
    tool = tmp_path / "tool-on-path"
    make_executable(tool)
    monkeypatch.delenv("TEST_TOOL", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert resolve_executable("TEST_TOOL", "tool-on-path", label="tool") == str(tool)


def test_resolver_rejects_missing_override(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_TOOL", str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="not an executable file"):
        resolve_executable("TEST_TOOL", "ignored", label="tool")
