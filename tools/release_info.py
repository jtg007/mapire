"""Backwards-compatible CLI and re-export wrapper for ``core.release_info``."""

from __future__ import annotations

from core.release_info import (
    ReleaseInfo,
    load_release_info,
    repository_root,
    source_commit,
    version_text,
)

__all__ = [
    "ReleaseInfo",
    "load_release_info",
    "repository_root",
    "source_commit",
    "version_text",
]


if __name__ == "__main__":
    print(version_text())
