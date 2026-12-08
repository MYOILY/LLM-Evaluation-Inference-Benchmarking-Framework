"""Locate project data independent of the install layout."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Return the repository root when it is the working directory or an ancestor."""
    override = os.environ.get("LLMEVAL_ROOT")
    if override:
        return Path(override).resolve()
    cwd = Path.cwd()
    if (cwd / "pyproject.toml").exists():
        return cwd
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return cwd


def data_dir() -> Path:
    override = os.environ.get("LLMEVAL_DATA")
    if override:
        return Path(override).resolve()
    return project_root() / "data"


def runs_dir() -> Path:
    return data_dir() / "runs"
