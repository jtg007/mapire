"""Headless deployment of a compiled BSP (and optional NAV) into an isolated Empires server.

The original read-only dedicated server at ``Path.home() / "empires-dedicated-server"``
is never a valid target (AGENTS.md section 7). Every expected failure is returned as a
structured ``DeployResult`` with diagnostic codes; nothing is partially deployed on error.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile

from ..map_config import normalize_map_config_text

ORIGINAL_SERVER_MARKER = "empires-dedicated-server"
MAP_NAME_PATTERN = re.compile(r"^[a-z0-9_]+$")


def original_server_root() -> Path:
    """Return the forbidden read-only original server root for the current user."""

    return Path.home() / ORIGINAL_SERVER_MARKER


def assert_not_original_server(path: Path) -> None:
    """Raise ``ValueError`` when ``path`` is the original server root or lies inside it."""

    candidate = Path(path).expanduser().resolve()
    original = original_server_root().expanduser().resolve()
    if candidate == original or original in candidate.parents:
        raise ValueError(f"refusing to use the original read-only server: {candidate}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class DeployRequest:
    """Explicit inputs for deploying one compiled map into an isolated server root."""

    bsp_path: Path
    server_root: Path
    map_name: str
    nav_path: Path | None = None
    map_config_text: str = ""
    local_output_root: Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.map_name, str) or not MAP_NAME_PATTERN.match(self.map_name):
            raise ValueError("map_name must match ^[a-z0-9_]+$")
        object.__setattr__(self, "bsp_path", Path(self.bsp_path))
        object.__setattr__(self, "server_root", Path(self.server_root))
        if self.nav_path is not None:
            object.__setattr__(self, "nav_path", Path(self.nav_path))
        normalized_cfg = normalize_map_config_text(self.map_config_text, ensure_trailing_newline=True)
        object.__setattr__(self, "map_config_text", normalized_cfg)
        if self.local_output_root is not None:
            object.__setattr__(self, "local_output_root", Path(self.local_output_root))


@dataclass(frozen=True)
class DeployResult:
    """Structured outcome of one deploy attempt; ``diagnostics`` holds stable codes."""

    success: bool
    map_name: str
    deployed_bsp_path: Path | None
    bsp_sha256: str | None
    deployed_nav_path: Path | None
    diagnostics: tuple[str, ...] = ()
    map_cfg_path: Path | None = None
    local_map_cfg_path: Path | None = None

    @property
    def deployed_cfg_path(self) -> Path | None:
        """Alias for ``map_cfg_path`` matching ``deployed_bsp_path`` / ``deployed_nav_path``."""

        return self.map_cfg_path

    def to_dict(self) -> dict[str, object]:
        return {
            "success": self.success,
            "map_name": self.map_name,
            "deployed_bsp_path": None if self.deployed_bsp_path is None else str(self.deployed_bsp_path),
            "bsp_sha256": self.bsp_sha256,
            "deployed_nav_path": None if self.deployed_nav_path is None else str(self.deployed_nav_path),
            "map_cfg_path": None if self.map_cfg_path is None else str(self.map_cfg_path),
            "local_map_cfg_path": None if self.local_map_cfg_path is None else str(self.local_map_cfg_path),
            "diagnostics": list(self.diagnostics),
        }


def _failure(request: DeployRequest, *codes: str) -> DeployResult:
    return DeployResult(
        success=False,
        map_name=request.map_name,
        deployed_bsp_path=None,
        bsp_sha256=None,
        deployed_nav_path=None,
        diagnostics=codes,
        map_cfg_path=None,
        local_map_cfg_path=None,
    )


def _stage_bytes(payload: bytes, target: Path, expected_sha: str) -> Path:
    """Write ``payload`` to a temp file beside ``target`` and verify size and sha256."""

    target.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False
    )
    temp = Path(handle.name)
    try:
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if temp.stat().st_size != len(payload) or _sha256(temp) != expected_sha:
            raise OSError("staged config does not match source")
    except BaseException:
        from ..compiler.fs_utils import safe_unlink

        safe_unlink(temp, ignore_errors=True)
        raise
    return temp


def _stage_copy(source: Path, target: Path, expected_sha: str) -> Path:
    """Copy ``source`` to a temp file beside ``target`` and verify size and sha256."""

    handle = tempfile.NamedTemporaryFile(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False
    )
    temp = Path(handle.name)
    try:
        with handle, source.open("rb") as reader:
            shutil.copyfileobj(reader, handle, length=1024 * 1024)
            handle.flush()
            os.fsync(handle.fileno())
        if temp.stat().st_size != source.stat().st_size or _sha256(temp) != expected_sha:
            raise OSError("staged copy does not match source")
    except BaseException:
        from ..compiler.fs_utils import safe_unlink

        safe_unlink(temp, ignore_errors=True)
        raise
    return temp


def _same_root(a: Path, b: Path) -> bool:
    try:
        return a.expanduser().resolve() == b.expanduser().resolve()
    except OSError:
        return a == b


def deploy_map(request: DeployRequest) -> DeployResult:
    """Deploy the BSP (plus optional NAV and ``cfg/maps/<mapname>.cfg``) into ``<server_root>/empires``.

    Identical content already present is a successful no-op. Differing content at the
    target is a conflict and nothing is written. All files are staged and verified
    before any target is moved into place.
    """

    if not request.bsp_path.is_file() or request.bsp_path.stat().st_size == 0:
        return _failure(request, "bsp_missing")
    if request.nav_path is not None and (not request.nav_path.is_file() or request.nav_path.stat().st_size == 0):
        return _failure(request, "nav_missing")

    game_root = request.server_root / "empires"
    maps_dir = game_root / "maps"
    if not request.server_root.is_dir() or not maps_dir.is_dir():
        return _failure(request, "server_maps_dir_missing")
    try:
        assert_not_original_server(request.server_root)
        if request.local_output_root is not None:
            assert_not_original_server(request.local_output_root)
    except ValueError:
        return _failure(request, "original_server_forbidden")

    pending_files: list[tuple[Path, Path, str]] = []
    pending_bytes: list[tuple[bytes, Path, str]] = []
    bsp_sha = _sha256(request.bsp_path)
    targets = [(request.bsp_path, maps_dir / f"{request.map_name}.bsp", bsp_sha)]
    if request.nav_path is not None:
        targets.append((request.nav_path, maps_dir / f"{request.map_name}.nav", _sha256(request.nav_path)))

    for source, target, expected_sha in targets:
        if target.is_symlink() or (target.exists() and not target.is_file()):
            return _failure(request, "target_exists_different")
        if target.exists():
            if _sha256(target) != expected_sha:
                return _failure(request, "target_exists_different")
            continue
        pending_files.append((source, target, expected_sha))

    cfg_target: Path | None = None
    local_cfg_target: Path | None = None
    if request.map_config_text:
        cfg_bytes = request.map_config_text.encode("utf-8")
        cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
        cfg_target = game_root / "cfg" / "maps" / f"{request.map_name}.cfg"
        if cfg_target.is_symlink() or (cfg_target.exists() and not cfg_target.is_file()):
            return _failure(request, "target_exists_different")
        if cfg_target.exists():
            if _sha256(cfg_target) != cfg_sha:
                return _failure(request, "target_exists_different")
        else:
            pending_bytes.append((cfg_bytes, cfg_target, cfg_sha))

        if request.local_output_root is not None and not _same_root(request.local_output_root, game_root):
            local_cfg_target = request.local_output_root / "cfg" / "maps" / f"{request.map_name}.cfg"
            if local_cfg_target.is_symlink() or (local_cfg_target.exists() and not local_cfg_target.is_file()):
                return _failure(request, "target_exists_different")
            if not local_cfg_target.exists() or _sha256(local_cfg_target) != cfg_sha:
                pending_bytes.append((cfg_bytes, local_cfg_target, cfg_sha))

    from ..compiler.fs_utils import atomic_replace, safe_unlink

    staged: list[tuple[Path, Path]] = []
    try:
        for source, target, expected_sha in pending_files:
            staged.append((_stage_copy(source, target, expected_sha), target))
        for payload, target, expected_sha in pending_bytes:
            staged.append((_stage_bytes(payload, target, expected_sha), target))
    except OSError:
        for temp, _target in staged:
            safe_unlink(temp, ignore_errors=True)
        return _failure(request, "copy_failed")

    try:
        for temp, target in staged:
            atomic_replace(temp, target)
    except OSError:
        for temp, _target in staged:
            safe_unlink(temp, ignore_errors=True)
        return _failure(request, "copy_failed")

    nav_target = maps_dir / f"{request.map_name}.nav" if request.nav_path is not None else None
    return DeployResult(
        success=True,
        map_name=request.map_name,
        deployed_bsp_path=maps_dir / f"{request.map_name}.bsp",
        bsp_sha256=bsp_sha,
        deployed_nav_path=nav_target,
        diagnostics=(),
        map_cfg_path=cfg_target,
        local_map_cfg_path=local_cfg_target,
    )
