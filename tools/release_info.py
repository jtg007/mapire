"""Authoritative release identity and source-commit lookup for V2."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from typing import Any


@dataclass(frozen=True)
class ReleaseInfo:
    """Validated release metadata loaded from ``config/release.json``."""

    product_name: str
    release_identifier: str
    release_status: str
    python_compatibility: str
    runtime_requirements: str
    known_limitations: str

    @property
    def display_name(self) -> str:
        return f"{self.product_name} {self.release_identifier}"


def repository_root() -> Path:
    """Return the repository root for this source checkout."""

    return Path(__file__).resolve().parents[1]


def _required_string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"release metadata field {key!r} must be a non-empty string")
    return value


def load_release_info(root: Path | None = None) -> ReleaseInfo:
    """Load and validate the one authoritative release declaration."""

    release_root = repository_root() if root is None else Path(root)
    path = release_root / "config" / "release.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read release metadata: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("release metadata must be a JSON object")
    return ReleaseInfo(
        product_name=_required_string(payload, "product_name"),
        release_identifier=_required_string(payload, "release_identifier"),
        release_status=_required_string(payload, "release_status"),
        python_compatibility=_required_string(payload, "python_compatibility"),
        runtime_requirements=_required_string(payload, "runtime_requirements"),
        known_limitations=_required_string(payload, "known_limitations"),
    )


def _manifest_commit(root: Path) -> str | None:
    path = root / "release" / "manifest.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    commit = payload.get("source_commit") if isinstance(payload, dict) else None
    return commit if isinstance(commit, str) and commit.strip() else None


def source_commit(root: Path | None = None) -> str:
    """Return the short Git commit, or an archive manifest value, if present."""

    release_root = repository_root() if root is None else Path(root)
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=release_root,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        result = None
    if result is not None and result.returncode == 0:
        commit = result.stdout.strip()
        if commit:
            return commit
    return _manifest_commit(release_root) or "unknown"


def version_text(root: Path | None = None) -> str:
    """Render the stable, non-GUI version command output."""

    info = load_release_info(root)
    return "\n".join(
        (
            info.product_name,
            f"Release: {info.release_identifier}",
            f"Status: {info.release_status}",
            f"Source commit: {source_commit(root)}",
        )
    )


__all__ = [
    "ReleaseInfo",
    "load_release_info",
    "repository_root",
    "source_commit",
    "version_text",
]
