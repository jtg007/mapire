#!/usr/bin/env python3
"""Safe, bounded Empires runtime smoke for the PHA-D8 starter candidate.

The module deliberately lives outside ``core/`` and ``ui/``.  It reuses the
existing terrain, starter-export, smoke-enclosure, and VBSP service APIs, then
adds only local runtime discovery, deployment, process supervision, evidence
parsing, and reporting.  A real Empires installation is optional; the public
CLI returns a structured ``NOT TESTED`` result when no safe runtime is found.
"""

from __future__ import annotations

import atexit
import argparse
from dataclasses import dataclass, replace
from enum import IntEnum
import hashlib
import ipaddress
import json
import os
from pathlib import Path
try:
    import pty
except ImportError:  # pragma: no cover - official control is POSIX-only
    pty = None  # type: ignore[assignment]
import re
import select
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from typing import Iterable, Mapping, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import (  # noqa: E402
    Base,
    Faction,
    GridSampling,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteType,
    TerrainSettings,
    TerrainStyle,
    TerrainResult,
    generate_terrain,
)
from source import (  # noqa: E402
    EmpiresStarterProfile,
    SourceExportSettings,
    VBSPCompileRequest,
    VBSPCompileService,
    build_vmf_document,
    build_empires_starter_document,
    resolve_vbsp_launcher,
)
from source.deployment.map_deploy import assert_not_original_server, original_server_root  # noqa: E402
from source.vmf.writer import VMFWriter  # noqa: E402
from source.export import write_vmf_file  # noqa: E402
from tools.runtime_isolation import (  # noqa: E402
    SafetyProof, owned_listeners, parse_safety_reply, process_group_members,
    safety_corrections, safety_query, verify_isolation,
)
from tools.spawn_observer import SpawnProbe  # noqa: E402


class RuntimeLevel(IntEnum):
    """The highest runtime fact established by the smoke."""

    NOT_TESTED = 0
    PROCESS_STARTED = 1
    MAP_LOADED = 2
    ENTITIES_INITIALIZED = 3
    ROUND_INITIALIZED = 4
    SPAWN_VERIFIED = 5


LEVEL_LABELS = {
    RuntimeLevel.NOT_TESTED: "RUNTIME NOT TESTED",
    RuntimeLevel.PROCESS_STARTED: "PROCESS STARTED",
    RuntimeLevel.MAP_LOADED: "MAP LOAD VERIFIED",
    RuntimeLevel.ENTITIES_INITIALIZED: "ENTITY INITIALIZATION VERIFIED",
    RuntimeLevel.ROUND_INITIALIZED: "ROUND INITIALIZATION VERIFIED",
    RuntimeLevel.SPAWN_VERIFIED: "SPAWN BEHAVIOR VERIFIED",
}

REQUIRED_ENTITY_COUNTS: tuple[tuple[str, int], ...] = (
    ("worldspawn", 1),
    ("emp_info_params", 1),
    ("emp_info_map_overview", 1),
    ("light_environment", 1),
    ("emp_imp_commander", 1),
    ("emp_nf_commander", 1),
    ("emp_building_imp_barracks", 1),
    ("emp_building_nf_barracks", 1),
    ("emp_building_imp_refinery", 1),
    ("emp_building_nf_refinery", 1),
    ("emp_resource_point", 2),
    ("emp_resource_point_prop", 2),
    ("emp_info_player_imp", 4),
    ("emp_info_player_nf", 4),
)
# ``light_environment`` is compiled into lighting data and is not a runtime
# edict.  It remains in REQUIRED_ENTITY_COUNTS for BSP validation, but must
# not make a server-edict initialization check fail.
RUNTIME_ENTITY_COUNTS: tuple[tuple[str, int], ...] = tuple(
    (classname, count) for classname, count in REQUIRED_ENTITY_COUNTS if classname != "light_environment"
)

# D-095: the starter exports every layout resource, so these classes only have a
# lower bound; points and props must match each other.  Everything else is exact.
VARIABLE_RESOURCE_COUNTS: dict[str, int] = {"emp_resource_point": 2, "emp_resource_point_prop": 2}


def expected_runtime_counts(inspection: "BSPInspection") -> tuple[tuple[str, int], ...]:
    """Runtime expectation for one map: constants, with resource counts taken from its BSP."""

    counts = dict(inspection.entity_counts)
    return tuple(
        (classname, counts.get(classname, count) if classname in VARIABLE_RESOURCE_COUNTS else count)
        for classname, count in RUNTIME_ENTITY_COUNTS
    )


SAFE_CONSOLE_DISCOVERY_COMMANDS: tuple[str, ...] = ("cvarlist",)
UNSUPPORTED_ENTITY_COMMANDS: tuple[str, ...] = ("ent_fire", "ent_text")
ENTITY_DUMP_COMMAND = "ent_dump"
ENTITY_INVENTORY_COMMAND = "find_ent"
ENTITY_EDICT_DUMP_COMMAND = "sv_dump_edicts"
ENTITY_INVENTORY_QUERIES: tuple[str, ...] = tuple(classname for classname, _count in REQUIRED_ENTITY_COUNTS)
ENTITY_DUMP_TARGETNAMES: tuple[str, ...] = (
    "tg_be_commander",
    "tg_be_barracks",
    "tg_be_refinery",
    "tg_be_resource_01",
    "tg_nf_commander",
    "tg_nf_barracks",
    "tg_nf_refinery",
    "tg_nf_resource_01",
)
_CVAR_PREFIXES: tuple[str, ...] = (
    "ai_", "bot_", "cl_", "debug_", "developer", "emp_", "fps_", "host_",
    "mat_", "mp_", "net_", "r_", "sv_", "tv_", "voice_", "weapon_",
)

_SAFE_NAME = re.compile(r"^[a-z0-9_]+$")
_MAP_LOAD = re.compile(r'\b(?:Loading map|Started map)\s+["\']([^"\']+)["\']', re.IGNORECASE)
_ENTITY_MESSAGE = re.compile(
    r"(?:entity\s+(?:initialized|created|spawned)|dispatchspawn|mapentity_parseallentities|all required entities initialized)",
    re.IGNORECASE,
)
_ROUND_MESSAGE = re.compile(
    r"(?:round\s+(?:initialized|started|active)|teamplay_round_start|full_round|empires game rules initialized)",
    re.IGNORECASE,
)
_ROUND_RESET_MESSAGE = re.compile(
    r"(?:round\s+(?:reset|restart(?:ed|ing)?)|resetting\s+(?:the\s+)?round|reloading\s+map|map\s+change)",
    re.IGNORECASE,
)
_SPAWN_MESSAGE = re.compile(
    r"(?:spawn_(?:be|nf)\b|spawn(?:ed|ing)?\s+(?:player|client).*(?:be|imp|brenodi|nf|northern)|spawn behavior verified)",
    re.IGNORECASE,
)
_FATAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("runtime_library_failure", re.compile(r"(?:failed to load|unable to load)(?![^\n]*(?:libtinfo|libncurses|readline))[^\n]*(?:\.so|library|server binary)", re.IGNORECASE)),
    ("map_not_found", re.compile(r"(?:\bmap\s+[\"']?[a-z0-9_./-]+[\"']?\s+(?:not found|couldn't be found)|couldn't find map|failed to find map|not found.*\.bsp)", re.IGNORECASE)),
    ("bsp_rejected", re.compile(r"(?:invalid bsp|bad bsp|couldn't crc server map|bsp.*(?:rejected|invalid))", re.IGNORECASE)),
    ("missing_mandatory_entity", re.compile(r"(?:missing mandatory|no emp_info_params|emp_info_params.*missing)", re.IGNORECASE)),
    ("invalid_keyvalue", re.compile(r"(?:invalid keyvalue|bad keyvalue|unknown keyvalue|keyvalue.*(?:invalid|missing))", re.IGNORECASE)),
    ("entity_creation_failure", re.compile(r"(?:failed to create entity|cannot spawn entity|failed spawn entity|entity.*failed to spawn)", re.IGNORECASE)),
    ("round_initialization_failure", re.compile(r"(?:round initialization failed|failed to initialize round|round.*failed)", re.IGNORECASE)),
    ("server_crash", re.compile(r"(?:segmentation fault|signal\s+(?:11|sigsegv)|\bcrashed\b|fatal error|host_error)", re.IGNORECASE)),
)
_WARNING = re.compile(r"\bwarning\b|\bwarn(?:ing)?\s*:", re.IGNORECASE)
_CONSOLE_LISTING = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s+:\s+(?:cmd|-?\d)", re.IGNORECASE)
_PTY_STABLE_SECONDS = 20.0


@dataclass(frozen=True)
class RuntimeDiagnostic:
    code: str
    message: str
    severity: str = "error"


@dataclass(frozen=True)
class ConsoleCapabilities:
    """Names observed in the live server's own cmdlist/cvarlist output."""

    commands: tuple[str, ...] = ()
    cvars: tuple[str, ...] = ()
    evidence_lines: tuple[str, ...] = ()


@dataclass(frozen=True)
class RuntimeEntityEvidence:
    """Runtime entity evidence, deliberately distinct from BSP inventory."""

    verification: str = "ENTITY INITIALIZATION NOT DIRECTLY OBSERVABLE"
    expected_counts: tuple[tuple[str, int], ...] = RUNTIME_ENTITY_COUNTS
    observed_counts: tuple[tuple[str, int], ...] = ()
    missing_entities: tuple[str, ...] = tuple(classname for classname, _count in RUNTIME_ENTITY_COUNTS)
    direct_evidence: tuple[str, ...] = ()
    source: str = "none"
    refinery_links: tuple[tuple[str, str], ...] = ()
    resource_link_result: str = "RESOURCE LINKS NOT DIRECTLY OBSERVABLE"
    inventory_command: str | None = None


@dataclass(frozen=True)
class RoundRuntimeEvidence:
    """Conservative round/game-rule observations from captured runtime text."""

    result: str = "ROUND INITIALIZATION NOT VERIFIED"
    rules_initialized: bool = False
    faction_evidence: tuple[str, ...] = ()
    round_markers: tuple[str, ...] = ()
    reset_events: tuple[str, ...] = ()
    stable_seconds: float = 0.0


@dataclass(frozen=True)
class RuntimeResolution:
    """Resolved runtime and compiler inputs; no files are changed by discovery."""

    available: bool
    server_path: Path | None = None
    game_path: Path | None = None
    maps_path: Path | None = None
    compiler_path: Path | None = None
    server_launcher: tuple[str, ...] = ()
    compiler_launcher: tuple[str, ...] = ()
    server_mode: str = "unavailable"
    compiler_mode: str = "unavailable"
    client_path: Path | None = None
    diagnostic: RuntimeDiagnostic | None = None
    evidence: tuple[str, ...] = ()
    package_root: Path | None = None
    vendor_launcher: tuple[str, ...] = ()
    steamclient_path: Path | None = None
    official_package: bool = False


@dataclass(frozen=True)
class RuntimePlan:
    map_name: str
    timeout_seconds: float
    port: int
    server_path: Path
    game_path: Path
    maps_path: Path
    compiler_path: Path | None
    server_launcher: tuple[str, ...]
    compiler_launcher: tuple[str, ...]
    command: tuple[str, ...]
    expected_log_paths: tuple[Path, ...]
    deploy_paths: tuple[Path, ...]
    remove_paths: tuple[Path, ...]
    safety: Mapping[str, object]
    steamclient_path: Path | None = None
    pty_control: bool = False
    official_package: bool = False

    def portable(self, run_root: Path) -> dict[str, object]:
        return {
            "map_name": self.map_name,
            "timeout_seconds": self.timeout_seconds,
            "port": self.port,
            "selected_runtime": self.server_path.name,
            "launcher_mode": "vendor-srcds-run" if self.pty_control else "native" if not self.server_launcher else "launcher",
            "vendor_launcher": "srcds_run" if self.pty_control else None,
            "steamclient_staged": bool(self.steamclient_path),
            "pty_console_control": self.pty_control,
            "compiler": self.compiler_path.name if self.compiler_path else None,
            "compiler_launcher_mode": "native" if not self.compiler_launcher else "launcher",
            "game_directory": "<configured local game directory>",
            "process_arguments": _portable_command(self.command, self),
            "expected_log_paths": [_portable_artifact_path(path, run_root) for path in self.expected_log_paths],
            "files_to_deploy": [f"maps/{self.map_name}.bsp"],
            "files_to_remove": [f"maps/{self.map_name}.bsp"],
            "safety": dict(self.safety),
        }


@dataclass(frozen=True)
class BSPInspection:
    valid: bool
    entity_counts: tuple[tuple[str, int], ...] = ()
    entities: tuple[tuple[tuple[str, str], ...], ...] = ()
    diagnostic: RuntimeDiagnostic | None = None


@dataclass(frozen=True)
class RuntimeLogResult:
    """Immutable parser output retained independently of Qt and live process state."""

    map_name: str
    observed_stages: tuple[str, ...]
    stage_timestamps: tuple[tuple[str, float], ...]
    fatal_errors: tuple[RuntimeDiagnostic, ...]
    warnings: tuple[str, ...]
    entity_messages: tuple[str, ...]
    round_messages: tuple[str, ...]
    shutdown_result: str = "not attempted"
    raw_log_evidence_paths: tuple[Path, ...] = ()
    console_status: "ConsoleStatus | None" = None
    status_verified: bool = False
    stable_seconds: float = 0.0
    entity_evidence: RuntimeEntityEvidence | None = None
    round_evidence: RoundRuntimeEvidence | None = None

    @property
    def highest_level(self) -> RuntimeLevel:
        for level in reversed(tuple(RuntimeLevel)):
            if LEVEL_LABELS[level] in self.observed_stages:
                return level
        return RuntimeLevel.NOT_TESTED


@dataclass(frozen=True)
class ProcessOutcome:
    return_code: int | None
    timed_out: bool
    graceful_shutdown: bool
    forced_termination: bool
    remaining_processes: tuple[int, ...]
    stdout_path: Path
    stderr_path: Path
    lines: tuple[str, ...]
    console_status: "ConsoleStatus | None" = None
    status_diagnostics: tuple[RuntimeDiagnostic, ...] = ()
    commands_sent: tuple[str, ...] = ()
    stable_seconds: float = 0.0
    console_capabilities: ConsoleCapabilities = ConsoleCapabilities()
    safety_history: tuple[dict, ...] = ()
    observer: dict | None = None
    resource_observation: dict | None = None


@dataclass(frozen=True)
class ConsoleStatus:
    server_name: str
    protocol: int
    address: str
    map_name: str
    app_id: int


@dataclass(frozen=True)
class OfficialControlResult:
    success: bool
    classification: str
    runtime_log: RuntimeLogResult
    process: ProcessOutcome
    diagnostics: tuple[RuntimeDiagnostic, ...] = ()
    entity_evidence: RuntimeEntityEvidence | None = None
    round_evidence: RoundRuntimeEvidence | None = None


@dataclass(frozen=True)
class CleanupResult:
    success: bool
    removed_paths: tuple[Path, ...] = ()
    remaining_paths: tuple[Path, ...] = ()
    kept_paths: tuple[Path, ...] = ()
    diagnostics: tuple[RuntimeDiagnostic, ...] = ()


@dataclass(frozen=True)
class RuntimeSmokeResult:
    success: bool
    exit_code: int
    level: RuntimeLevel
    classification: str
    staged_classifications: tuple[str, ...]
    map_name: str
    run_root: Path
    resolution: RuntimeResolution
    plan: RuntimePlan | None = None
    compile_result: object | None = None
    bsp_inspection: BSPInspection | None = None
    runtime_log: RuntimeLogResult | None = None
    process: ProcessOutcome | None = None
    cleanup: CleanupResult | None = None
    diagnostics: tuple[RuntimeDiagnostic, ...] = ()
    warnings: tuple[str, ...] = ()
    entity_inventory: tuple[tuple[str, int], ...] = ()
    report_json: Path | None = None
    report_markdown: Path | None = None
    local_diagnostics: Path | None = None
    deployed_bsp_path: Path | None = None
    deployed_bsp_digest: str | None = None
    game_configuration_unchanged: bool | None = None
    artifact_digests: tuple[tuple[str, str], ...] = ()
    official_control: OfficialControlResult | None = None
    entity_evidence: RuntimeEntityEvidence | None = None
    round_evidence: RoundRuntimeEvidence | None = None
    warning_comparison: tuple[tuple[str, tuple[str, ...]], ...] = ()
    runtime_comparison: tuple[tuple[str, object], ...] = ()


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _portable_artifact_path(path: Path, run_root: Path) -> str:
    try:
        return path.resolve().relative_to(run_root.resolve()).as_posix()
    except ValueError:
        return "<external artifact>"


def _portable_command(command: Sequence[str], plan: RuntimePlan) -> list[str]:
    result: list[str] = []
    redact_next = False
    for item in command:
        value = os.fspath(item)
        if redact_next:
            result.append("<temporary password>")
            redact_next = False
            continue
        if value == "+sv_password":
            result.append(value)
            redact_next = True
            continue
        if value == os.fspath(plan.server_path):
            result.append(plan.server_path.name)
        elif plan.compiler_path is not None and value == os.fspath(plan.compiler_path):
            result.append(plan.compiler_path.name)
        elif value == os.fspath(plan.game_path):
            result.append("<game-directory>")
        elif os.path.isabs(value):
            result.append(Path(value).name)
        else:
            result.append(value)
    return result


def _file_kind(path: Path) -> str:
    try:
        header = path.read_bytes()[:4]
    except OSError:
        return "missing"
    if header.startswith(b"MZ"):
        return "windows"
    if header.startswith(b"\x7fELF") or header.startswith(b"\xcf\xfa\xed\xfe") or header.startswith(b"\xfe\xed\xfa\xcf"):
        return "native"
    if header.startswith(b"#!"):
        return "native-script"
    return "unknown"


def _is_elf32(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            return stream.read(5) == b"\x7fELF\x01"
    except OSError:
        return False


def _executable(path: Path | None) -> bool:
    return bool(path and path.is_file() and os.access(path, os.X_OK))


def _launcher_available(executable: str) -> bool:
    if not executable:
        return False
    if os.path.isabs(executable) or os.sep in executable or (os.altsep and os.altsep in executable):
        return _executable(Path(executable))
    return shutil.which(executable) is not None


def _steam_library_roots() -> tuple[Path, ...]:
    """Return bounded, local Steam roots without traversing arbitrary disks."""

    home = Path.home()
    roots = [
        Path(value).expanduser()
        for key in ("TERRAIN_STEAM_ROOT", "STEAM_ROOT")
        if (value := os.environ.get(key))
    ]
    roots.extend(
        (
            home / ".steam/steam",
            home / ".local/share/Steam",
            home / "SteamLibrary",
        )
    )
    library_files = tuple(root / "steamapps/libraryfolders.vdf" for root in roots)
    for library_file in library_files:
        try:
            text = library_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for match in re.finditer(r'"path"\s+"([^"]+)"', text, re.IGNORECASE):
            roots.append(Path(match.group(1).replace("\\\\", "/")))
    return tuple(dict.fromkeys(root.expanduser() for root in roots))


def _is_original_server_path(path: Path) -> bool:
    try:
        assert_not_original_server(path)
    except ValueError:
        return True
    return False


def _original_server_diagnostic() -> RuntimeDiagnostic:
    return RuntimeDiagnostic(
        "original_server_forbidden",
        "the original read-only server is never used implicitly; pass an explicit isolated --server and --game",
    )


def _official_package_roots() -> tuple[Path, ...]:
    values: list[Path] = []
    for key in ("TERRAIN_EMPIRES_SERVER_ROOT", "TERRAIN_EMPIRES_ROOT"):
        if os.environ.get(key):
            value = Path(os.environ[key]).expanduser()
            values.append(value if value.name.casefold() != "empires" else value.parent)
    for root in _steam_library_roots():
        values.extend(
            (
                root / "steamapps/common/Empires Dedicated Server",
                root / "steamapps/common/empires dedicated server",
            )
        )
    return tuple(dict.fromkeys(value for value in values if value.is_dir() and not _is_original_server_path(value)))


def _official_game_paths() -> tuple[Path, ...]:
    return tuple(root / "empires" for root in _official_package_roots())


def _official_app_id(game: Path) -> str | None:
    for candidate in (game / "steam.inf", game / "steam_appid.txt"):
        try:
            text = candidate.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        match = re.search(r"(?:ServerAppId|AppId|SteamAppId)\s*[=: ]\s*(460040)\b", text, re.IGNORECASE)
        if match:
            return match.group(1)
    return None


@dataclass(frozen=True)
class _ServerSelection:
    server_path: Path
    vendor_launcher: tuple[str, ...] = ()
    steamclient_path: Path | None = None
    package_root: Path | None = None
    official_package: bool = False
    evidence: tuple[str, ...] = ()


def _inspect_official_server(server_path: Path, game_path: Path) -> tuple[_ServerSelection | None, RuntimeDiagnostic | None]:
    """Validate the AppID 460040 package without changing it."""

    candidate = server_path
    if candidate.name.casefold() == "srcds_run":
        candidate = candidate.parent / "srcds_linux"
    package_root = candidate.parent
    required = {
        "srcds_linux": candidate,
        "srcds_run": package_root / "srcds_run",
        "server_srv.so": package_root / "empires/bin/server_srv.so",
        "steam.inf": package_root / "empires/steam.inf",
        "steamclient.so": package_root / "steamclient.so",
    }
    missing = tuple(name for name, path in required.items() if not path.is_file())
    if missing:
        return None, RuntimeDiagnostic(
            "official_server_package_invalid",
            "AppID 460040 package markers are missing: " + ", ".join(missing),
        )
    if _file_kind(candidate) != "native" or not _is_elf32(candidate) or not _is_elf32(required["server_srv.so"]) or not _executable(required["srcds_run"]):
        return None, RuntimeDiagnostic("official_server_package_invalid", "AppID 460040 requires executable native srcds_linux and srcds_run")
    app_id = _official_app_id(game_path)
    package_game = package_root / "empires"
    if game_path.expanduser().resolve() != package_game.resolve():
        return None, RuntimeDiagnostic("official_game_mismatch", "official AppID 460040 runtime and game directory must come from the same package")
    if app_id != "460040":
        return None, RuntimeDiagnostic("official_app_id_missing", "official Empires server game directory does not identify ServerAppId 460040")
    if _file_kind(required["steamclient.so"]) != "native" or not _is_elf32(required["steamclient.so"]):
        return None, RuntimeDiagnostic("steamclient_invalid", "package-provided steamclient.so must be a native ELF32 library")
    return _ServerSelection(
        server_path=candidate,
        vendor_launcher=(os.fspath(required["srcds_run"]),),
        steamclient_path=required["steamclient.so"],
        package_root=package_root,
        official_package=True,
        evidence=(
            "official AppID 460040 package verified",
            "srcds_linux verified",
            "srcds_run vendor wrapper verified",
            "empires/bin/server_srv.so verified",
            "empires/steam.inf ServerAppId=460040 verified",
            "package steamclient.so verified",
        ),
    ), None


def _candidate_game_paths() -> tuple[Path, ...]:
    values: list[Path] = []
    for key in ("TERRAIN_EMPIRES_GAME", "TERRAIN_GAME"):
        if os.environ.get(key):
            values.append(Path(os.environ[key]))
    if os.environ.get("TERRAIN_EMPIRES_ROOT"):
        values.append(Path(os.environ["TERRAIN_EMPIRES_ROOT"]) / "empires")
    home = Path.home()
    values.extend(_official_game_paths())
    values.extend(
        (
            home / ".steam/steam/steamapps/common/Empires/empires",
            home / ".local/share/Steam/steamapps/common/Empires/empires",
            home / "SteamLibrary/steamapps/common/Empires/empires",
        )
    )
    media_root = Path("/run/media") / (os.environ.get("USER") or home.name)
    if media_root.is_dir():
        try:
            values.extend(media_root.glob("*/SteamLibrary/steamapps/common/Empires/empires"))
        except OSError:
            pass
    return tuple(dict.fromkeys(value.expanduser() for value in values))


def _resolve_game(explicit: Path | None) -> tuple[Path | None, RuntimeDiagnostic | None]:
    if explicit is not None:
        path = explicit.expanduser()
        if _is_original_server_path(path):
            return None, _original_server_diagnostic()
        if not path.is_dir():
            return None, RuntimeDiagnostic("game_directory_invalid", "configured game directory is missing")
        if not (path / "gameinfo.txt").is_file():
            return None, RuntimeDiagnostic("game_directory_invalid", "configured game directory lacks gameinfo.txt")
        maps = path / "maps"
        if not maps.is_dir():
            return None, RuntimeDiagnostic("maps_directory_invalid", "configured game directory lacks a maps directory")
        if maps.is_symlink():
            return None, RuntimeDiagnostic("unsafe_maps_directory", "refusing a symlink maps directory")
        return path, None
    for candidate in _candidate_game_paths():
        if candidate.is_dir() and (candidate / "gameinfo.txt").is_file() and (candidate / "maps").is_dir() and not (candidate / "maps").is_symlink():
            return candidate, None
    return None, RuntimeDiagnostic("game_directory_missing", "no Empires game directory with gameinfo.txt and maps/ was discovered")


def _resolve_compiler(game: Path, explicit: Path | None) -> tuple[Path | None, RuntimeDiagnostic | None]:
    if explicit is not None:
        path = explicit.expanduser()
        return (path, None) if path.is_file() else (None, RuntimeDiagnostic("compiler_missing", "configured VBSP executable is missing"))
    candidates = [
        Path(value) for key in ("TERRAIN_VBSP",) if (value := os.environ.get(key))
    ]
    candidates.extend((game.parent / "bin/vbsp.exe", game.parent / "bin/vbsp", game / "bin/vbsp.exe"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate, None
    return None, RuntimeDiagnostic("compiler_missing", "no VBSP executable was discovered")


def _resolve_server(game: Path, explicit: Path | None) -> tuple[_ServerSelection | None, RuntimeDiagnostic | None]:
    if explicit is not None:
        path = explicit.expanduser()
        if _is_original_server_path(path):
            return None, _original_server_diagnostic()
        if not path.is_file() or not os.access(path, os.X_OK):
            return None, RuntimeDiagnostic("runtime_executable_missing", "configured runtime executable is missing or not executable")
        if path.name.casefold() == "hl2.exe":
            return None, RuntimeDiagnostic("full_client_not_default", "full graphical client is never selected as the default smoke runtime")
        if path.name.casefold() in {"srcds_linux", "srcds_run"}:
            selection, error = _inspect_official_server(path, game)
            if error is not None:
                return None, error
            return selection, None
        return _ServerSelection(server_path=path, evidence=("explicit runtime path",)), None
    values: list[Path] = []
    for key in ("TERRAIN_EMPIRES_SERVER", "TERRAIN_RUNTIME_SERVER", "TERRAIN_RUNTIME"):
        if os.environ.get(key):
            values.append(Path(os.environ[key]))
    values.extend(root / "srcds_linux" for root in _official_package_roots())
    values.extend(
        (
            game / "srcds_linux",
            game.parent / "srcds_linux",
            game.parent.parent / "Source SDK Base 2013 Dedicated Server/srcds_linux",
        )
    )
    package_error: RuntimeDiagnostic | None = None
    for candidate in values:
        if _is_original_server_path(candidate):
            package_error = package_error or _original_server_diagnostic()
            continue
        if _executable(candidate):
            if candidate.name.casefold() == "srcds_linux":
                selection, error = _inspect_official_server(candidate, game)
                if selection is not None:
                    return selection, None
                package_error = error
                continue
            return _ServerSelection(server_path=candidate, evidence=("dedicated server preferred", "native dedicated server discovered")), None
    if package_error is None and original_server_root().is_dir():
        package_error = _original_server_diagnostic()
    return None, package_error or RuntimeDiagnostic("runtime_executable_missing", "no local dedicated server executable was discovered")


def discover_runtime(
    *,
    server: Path | None = None,
    game: Path | None = None,
    compiler: Path | None = None,
    launcher: Sequence[str] | None = None,
    host_platform: str | None = None,
) -> RuntimeResolution:
    """Discover runtime inputs read-only, honoring explicit paths first."""

    game_path, game_error = _resolve_game(game)
    if game_error is not None or game_path is None:
        return RuntimeResolution(available=False, diagnostic=game_error)
    compiler_path, compiler_error = _resolve_compiler(game_path, compiler)
    if compiler_error is not None or compiler_path is None:
        return RuntimeResolution(available=False, game_path=game_path, maps_path=game_path / "maps", diagnostic=compiler_error)
    selection, server_error = _resolve_server(game_path, server)
    if server_error is not None or selection is None:
        client = game_path.parent / "hl2.exe"
        return RuntimeResolution(
            available=False,
            game_path=game_path,
            maps_path=game_path / "maps",
            compiler_path=compiler_path,
            client_path=client if client.is_file() else None,
            diagnostic=server_error,
            evidence=(("full client discovered but not selected",) if client.is_file() else ()),
        )
    server_path = selection.server_path
    evidence = selection.evidence
    platform_name = host_platform or sys.platform
    if _file_kind(server_path) == "windows":
        if launcher and not _launcher_available(launcher[0]):
            return RuntimeResolution(
                available=False,
                server_path=server_path,
                game_path=game_path,
                maps_path=game_path / "maps",
                compiler_path=compiler_path,
                diagnostic=RuntimeDiagnostic("launcher_missing", f"configured runtime launcher was not found: {launcher[0]}"),
            )
        wine = launcher[0] if launcher else shutil.which("wine") or shutil.which("wine64")
        if not wine:
            return RuntimeResolution(
                available=False,
                game_path=game_path,
                maps_path=game_path / "maps",
                compiler_path=compiler_path,
                diagnostic=RuntimeDiagnostic("launcher_missing", "Windows runtime requires a verified Wine launcher"),
            )
        server_launcher = tuple(launcher or (wine,))
        server_mode = "wine"
    else:
        if launcher and not _launcher_available(launcher[0]):
            return RuntimeResolution(
                available=False,
                server_path=server_path,
                game_path=game_path,
                maps_path=game_path / "maps",
                compiler_path=compiler_path,
                diagnostic=RuntimeDiagnostic("launcher_missing", f"configured runtime launcher was not found: {launcher[0]}"),
            )
        server_launcher = tuple(launcher or ())
        server_mode = "official-native" if selection.official_package else "native" if not server_launcher else "explicit"
    compiler_resolution = resolve_vbsp_launcher(
        compiler_path,
        host_platform="Windows" if platform_name.casefold().startswith("win") else "Linux",
        configured_launcher=None,
    )
    if launcher and _file_kind(compiler_path) == "windows":
        compiler_resolution = resolve_vbsp_launcher(
            compiler_path,
            host_platform="Windows" if platform_name.casefold().startswith("win") else "Linux",
            configured_launcher=tuple(launcher),
        )
    if compiler_resolution.diagnostic_code:
        return RuntimeResolution(
            available=False,
            server_path=server_path,
            game_path=game_path,
            maps_path=game_path / "maps",
            compiler_path=compiler_path,
            server_launcher=server_launcher,
            server_mode=server_mode,
            diagnostic=RuntimeDiagnostic(compiler_resolution.diagnostic_code, compiler_resolution.diagnostic_message or "compiler launcher unavailable"),
            evidence=evidence,
            package_root=selection.package_root,
            vendor_launcher=selection.vendor_launcher,
            steamclient_path=selection.steamclient_path,
            official_package=selection.official_package,
        )
    return RuntimeResolution(
        available=True,
        server_path=server_path,
        game_path=game_path,
        maps_path=game_path / "maps",
        compiler_path=compiler_path,
        server_launcher=server_launcher,
        compiler_launcher=tuple(compiler_resolution.launcher),
        server_mode=server_mode,
        compiler_mode=compiler_resolution.mode.value,
        client_path=(game_path.parent / "hl2.exe") if (game_path.parent / "hl2.exe").is_file() else None,
        evidence=evidence + ("gameinfo.txt verified", "maps directory verified", "dedicated server selected before full client"),
        package_root=selection.package_root,
        vendor_launcher=selection.vendor_launcher,
        steamclient_path=selection.steamclient_path,
        official_package=selection.official_package,
    )


def generate_map_name(*, short_commit: str = "unknown", run_id: str | None = None) -> str:
    """Return a lowercase Source-safe, deterministic name for explicit IDs."""

    short = re.sub(r"[^a-z0-9]", "", short_commit.casefold())[:12] or "unknown"
    if run_id is None:
        suffix = uuid.uuid4().hex[:8]
    else:
        if not _SAFE_NAME.fullmatch(run_id) or ".." in run_id or "/" in run_id or "\\" in run_id:
            raise ValueError("run_id must contain lowercase safe characters only")
        suffix = run_id
    name = f"tg_runtime_smoke_{short}_{suffix}"
    if not _SAFE_NAME.fullmatch(name) or len(name) > 63:
        raise ValueError("generated map name is not Source-safe")
    return name


def _choose_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _git_short_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
            shell=False,
        )
    except OSError:
        return "unknown"
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _validate_external_root(path: Path, *, game_path: Path | None = None) -> None:
    resolved = path.expanduser().resolve()
    if resolved == PROJECT_ROOT.resolve() or PROJECT_ROOT.resolve() in resolved.parents:
        raise ValueError("output directory must be outside the repository")
    if game_path is not None:
        game_root = game_path.resolve()
        if resolved == game_root or game_root in resolved.parents:
            raise ValueError("output directory must be outside the Empires installation")


def _make_run_root(output: Path | None, game_path: Path | None) -> Path:
    if output is None:
        return Path(tempfile.mkdtemp(prefix="terrain-generator-v2-runtime-"))
    root = output.expanduser()
    _validate_external_root(root, game_path=game_path)
    if root.exists() and not root.is_dir():
        raise ValueError("output path exists but is not a directory")
    root.mkdir(parents=True, exist_ok=True)
    run_root = root / f"tg-runtime-{uuid.uuid4().hex[:8]}"
    run_root.mkdir()
    return run_root


def build_runtime_command(
    resolution: RuntimeResolution,
    *,
    map_name: str,
    port: int,
    password: str,
) -> tuple[str, ...]:
    if not resolution.server_path or not resolution.game_path:
        raise ValueError("runtime resolution is incomplete")
    # Every item is an argument, never a shell command.  The flags are backed
    # by local srcds/engine evidence: game/map, LAN, password, no master,
    # insecure VAC-free operation, loopback binding, dynamic port, and quit.
    if resolution.vendor_launcher:
        executable_prefix = (*resolution.vendor_launcher, "-norestart", "-nohltv")
    else:
        executable_prefix = (*resolution.server_launcher, os.fspath(resolution.server_path))
    return (
        *executable_prefix,
        "-game",
        os.fspath(resolution.game_path),
        "-console",
        "-insecure",
        "-nomaster",
        "-ip",
        "127.0.0.1",
        "-port",
        str(port),
        "+sv_lan",
        "1",
        "+sv_password",
        password,
        "+sv_cheats",
        "0",
        "+tv_enable",
        "0",
        "+log",
        "on",
        "+map",
        map_name,
    )


def build_runtime_plan(
    resolution: RuntimeResolution,
    *,
    map_name: str,
    run_root: Path,
    timeout_seconds: float = 120.0,
    port: int | None = None,
    allow_existing_map: bool = False,
) -> RuntimePlan:
    if (not resolution.available or not resolution.server_path or not resolution.game_path or not resolution.maps_path
        or (not allow_existing_map and not resolution.compiler_path)):
        raise ValueError("runtime resolution is unavailable")
    if timeout_seconds <= 0.0 or not np.isfinite(timeout_seconds):
        raise ValueError("timeout must be finite and greater than zero")
    if not _SAFE_NAME.fullmatch(map_name) or ".." in map_name:
        raise ValueError("map name is unsafe")
    selected_port = _choose_port() if port is None else int(port)
    if not 1024 <= selected_port <= 65535:
        raise ValueError("port must be in the user-port range")
    bsp_target = resolution.maps_path / f"{map_name}.bsp"
    if not allow_existing_map and any(path.exists() or path.is_symlink() for path in resolution.maps_path.glob(f"{map_name}.*")):
        raise FileExistsError(f"deployment collision for map name {map_name}")
    if not allow_existing_map and (bsp_target.exists() or bsp_target.is_symlink()):
        raise FileExistsError("deployment target already exists")
    if not allow_existing_map and not os.access(resolution.maps_path, os.W_OK):
        raise PermissionError("maps directory is not writable")
    password = f"tg_{uuid.uuid4().hex}"
    command = build_runtime_command(resolution, map_name=map_name, port=selected_port, password=password)
    return RuntimePlan(
        map_name=map_name,
        timeout_seconds=float(timeout_seconds),
        port=selected_port,
        server_path=resolution.server_path,
        game_path=resolution.game_path,
        maps_path=resolution.maps_path,
        compiler_path=resolution.compiler_path,
        server_launcher=resolution.server_launcher,
        compiler_launcher=resolution.compiler_launcher,
        command=command,
        expected_log_paths=(resolution.game_path / "logs", run_root / "stdout.log", run_root / "stderr.log"),
        deploy_paths=() if allow_existing_map else (bsp_target,),
        remove_paths=() if allow_existing_map else (bsp_target,),
        safety={
            "dedicated_server_only": True,
            "full_client_default": False,
            "loopback": True,
            "sv_lan": True,
            "no_master": True,
            "insecure_vac": True,
            "dynamic_loopback_port": True,
            "workshop_download": False,
            "shell": False,
            "finite_timeout": True,
            "vendor_launcher": bool(resolution.vendor_launcher),
            "isolated_home": bool(resolution.steamclient_path),
            "pty_console_control": resolution.official_package,
        },
        steamclient_path=resolution.steamclient_path,
        pty_control=resolution.official_package,
        official_package=resolution.official_package,
    )


def _fixture_state() -> ProjectState:
    width, height = 8192.0, 4096.0
    return ProjectState(
        map_name="pha_d3_runtime_fixture",
        map_width_hu=width,
        map_height_hu=height,
        seed=303,
        be_base=Base(Faction.BE, -2500.0, 0.0),
        nf_base=Base(Faction.NF, 2500.0, 0.0),
        resources=(Resource("d3-resource-west", -1500.0, -600.0), Resource("d3-resource-east", 1500.0, 600.0)),
        routes=(Route("d3-main-route", RouteType.MAIN, (Point2D(-2500.0, 0.0), Point2D(0.0, 0.0), Point2D(2500.0, 0.0)), 512.0),),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
    )


def _build_fixture(
    run_root: Path,
    *,
    project_state: ProjectState | None = None,
    # Keep the historical runtime fixture's explicit spawn entities stable.
    # The product starter default is Barracks-only; runtime spawn-control
    # experiments opt into this legacy four-point profile deliberately.
    starter_profile: EmpiresStarterProfile = EmpiresStarterProfile(spawn_count_per_faction=4),
) -> tuple[ProjectState, TerrainResult, Path, Path, Path, tuple[tuple[str, int], ...], tuple[tuple[str, str], ...], object]:
    if project_state is None:
        state = _fixture_state()
        terrain = generate_terrain(state, sampling=GridSampling(65, 33))
        committed_state = replace(state, terrain_result=terrain)
    else:
        committed_state = project_state
        terrain = committed_state.terrain_result
        if not isinstance(terrain, TerrainResult):
            raise ValueError("deployment gate requires ProjectState.terrain_result")
        state = committed_state
    starter = build_empires_starter_document(committed_state, terrain, starter_profile)
    document = starter.require_document()
    terrain_path = run_root / "terrain_source.vmf"
    candidate_path = run_root / "starter_candidate.vmf"
    wrapper_path = run_root / "starter_compile_wrapper.vmf"
    terrain_document = build_vmf_document(
        committed_state,
        terrain,
        SourceExportSettings(
            power=2,
            tiles_x=4,
            tiles_y=2,
            base_brush_depth_hu=1.0,
            material="dev/dev_measuregeneric01",
        ),
    )
    write_vmf_file(terrain_document, terrain_path)
    write_vmf_file(document, candidate_path)
    write_vmf_file(document, wrapper_path)
    artifact_digests = tuple((path.name, _digest(path)) for path in (terrain_path, candidate_path, wrapper_path))
    inventory = tuple(sorted((("worldspawn", 1), *starter.entity_inventory)))
    return committed_state, terrain, terrain_path, candidate_path, wrapper_path, inventory, artifact_digests, starter


def _read_entity_lump(path: Path) -> BSPInspection:
    try:
        with path.open("rb") as stream:
            header = stream.read(8)
            if len(header) < 8 or header[:4] != b"VBSP":
                return BSPInspection(False, diagnostic=RuntimeDiagnostic("invalid_bsp", "BSP header is missing or invalid"))
            _version = struct.unpack("<i", header[4:8])[0]
            lumps = stream.read(64 * 16)
            if len(lumps) != 64 * 16:
                return BSPInspection(False, diagnostic=RuntimeDiagnostic("invalid_bsp", "BSP lump table is truncated"))
            offset, length, _lump_version, _fourcc = struct.unpack_from("<iiii", lumps, 0)
            file_size = path.stat().st_size
            if offset < 0 or length < 0 or offset + length > file_size:
                return BSPInspection(False, diagnostic=RuntimeDiagnostic("invalid_bsp", "BSP entity lump lies outside the file"))
            stream.seek(offset)
            text = stream.read(length).decode("utf-8", errors="replace")
    except (OSError, struct.error) as error:
        return BSPInspection(False, diagnostic=RuntimeDiagnostic("invalid_bsp", f"could not inspect BSP entity lump: {error}"))
    entities: list[tuple[tuple[str, str], ...]] = []
    for block in re.findall(r"\{(.*?)\}", text, re.DOTALL):
        pairs = tuple((key, value) for key, value in re.findall(r'"([^"\\]+)"\s+"((?:\\.|[^"\\])*)"', block))
        if pairs:
            entities.append(pairs)
    counts: dict[str, int] = {}
    for entity in entities:
        classname = dict(entity).get("classname")
        if classname:
            counts[classname] = counts.get(classname, 0) + 1
    return BSPInspection(True, tuple(sorted(counts.items())), tuple(entities))


def inspect_bsp_entities(path: Path) -> BSPInspection:
    """Public safe standard-library BSP entity-lump inspection."""

    return _read_entity_lump(path)


def _count_map(inventory: Iterable[tuple[str, int]]) -> dict[str, int]:
    return dict(inventory)


def _validate_inventory(inspection: BSPInspection) -> tuple[RuntimeDiagnostic, ...]:
    if not inspection.valid:
        return (inspection.diagnostic or RuntimeDiagnostic("invalid_bsp", "BSP inspection failed"),)
    counts = _count_map(inspection.entity_counts)
    errors: list[RuntimeDiagnostic] = []
    for classname, expected in REQUIRED_ENTITY_COUNTS:
        found = counts.get(classname, 0)
        if classname in VARIABLE_RESOURCE_COUNTS:
            if found < VARIABLE_RESOURCE_COUNTS[classname]:
                errors.append(RuntimeDiagnostic("missing_mandatory_entity", f"{classname}: expected at least {VARIABLE_RESOURCE_COUNTS[classname]}, found {found}"))
            continue
        if found != expected:
            errors.append(RuntimeDiagnostic("missing_mandatory_entity", f"{classname}: expected {expected}, found {counts.get(classname, 0)}"))
    if counts.get("emp_resource_point", 0) != counts.get("emp_resource_point_prop", 0):
        errors.append(RuntimeDiagnostic("missing_mandatory_entity", f"emp_resource_point ({counts.get('emp_resource_point', 0)}) and emp_resource_point_prop ({counts.get('emp_resource_point_prop', 0)}) differ"))
    targetnames = {dict(entity).get("targetname") for entity in inspection.entities}
    for entity in inspection.entities:
        props = dict(entity)
        if props.get("classname", "").endswith("_refinery") and props.get("target") not in targetnames:
            errors.append(RuntimeDiagnostic("invalid_keyvalue", f"refinery target {props.get('target', '')!r} does not resolve"))
    return tuple(errors)


def _console_line(line: str) -> str:
    """Normalize Source console decoration without interpreting its content."""

    return re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line).strip().lstrip("] ").strip()


def _is_console_listing_line(line: str) -> bool:
    return bool(_CONSOLE_LISTING.match(line))


def parse_console_capabilities(text: str) -> ConsoleCapabilities:
    """Parse only names advertised by the server's ``cmdlist``/``cvarlist``.

    Source builds differ in their headings and indentation.  The parser keeps
    the section selected by the echoed discovery command and accepts the
    first console-name token on each list line.  It never treats binary
    strings, documentation, or a guessed command as runtime support.
    """

    commands: set[str] = set()
    cvars: set[str] = set()
    evidence: list[str] = []
    section: str | None = None
    for raw_line in text.splitlines():
        line = _console_line(raw_line)
        lower = line.casefold()
        if re.match(r"(?:cmdlist|commands?)\b", lower) or re.search(r"\bcommands?\s*:\s*$", lower):
            section = "commands"
            continue
        if re.match(r"cvarlist\b", lower) or re.search(r"\bconvars?\s*:\s*$", lower):
            section = "cvars"
            continue
        if not section or not line or line.startswith("-"):
            continue
        token_match = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\b", line)
        if not token_match:
            continue
        token = token_match.group(1)
        if token.casefold() in {"version", "usage", "commands", "convars", "name", "flags"}:
            continue
        if section == "commands":
            commands.add(token)
            if token in {ENTITY_DUMP_COMMAND, ENTITY_INVENTORY_COMMAND, ENTITY_EDICT_DUMP_COMMAND, *UNSUPPORTED_ENTITY_COMMANDS}:
                evidence.append(line)
        else:
            # This Empires build exposes both concommands and convars from
            # ``cvarlist``.  A second field of ``cmd`` is authoritative for
            # command support and is how this package advertises ``ent_dump``.
            if re.search(r"\s:\s*cmd\s*:", line, re.IGNORECASE):
                commands.add(token)
                if token in {ENTITY_DUMP_COMMAND, ENTITY_INVENTORY_COMMAND, ENTITY_EDICT_DUMP_COMMAND, *UNSUPPORTED_ENTITY_COMMANDS}:
                    evidence.append(line)
                continue
            if not token.casefold().startswith(_CVAR_PREFIXES) and token.casefold() not in {"fps_max", "hostname"}:
                continue
            cvars.add(token)
            if token.startswith(("emp_", "mp_", "sv_", "tv_")):
                evidence.append(line)
    return ConsoleCapabilities(tuple(sorted(commands)), tuple(sorted(cvars)), tuple(dict.fromkeys(evidence)))


def parse_runtime_entity_evidence(
    text: str,
    *,
    expected_counts: Sequence[tuple[str, int]] = RUNTIME_ENTITY_COUNTS,
) -> RuntimeEntityEvidence:
    """Parse direct runtime entity evidence without using BSP inventory as proof."""

    expected = tuple(expected_counts)
    expected_map = dict(expected)
    observed: dict[str, int] = {}
    direct_lines: list[str] = []
    refinery_links: list[tuple[str, str]] = []
    dump_target: str | None = None
    dump_class: str | None = None
    dump_target_value: str | None = None
    inventory_query: str | None = None
    inventory_command_seen = False
    edict_dump_active = False
    saw_edict_dump = False
    saw_dump = False

    def record_class(line: str, *, multiplier: int = 1) -> None:
        nonlocal direct_lines
        count_match = re.match(r"^\s*(\d+)\s+", line)
        if multiplier == 1 and count_match:
            multiplier = int(count_match.group(1))
        found = False
        for classname in expected_map:
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(classname)}(?![A-Za-z0-9_])", line):
                observed[classname] = observed.get(classname, 0) + multiplier
                found = True
        if found:
            direct_lines.append(line)

    def finish_dump() -> None:
        nonlocal dump_target, dump_class, dump_target_value, inventory_query, edict_dump_active
        if dump_target and dump_class and dump_class.endswith("_refinery") and dump_target_value:
            refinery_links.append((dump_target, dump_target_value))
        dump_target = None
        dump_class = None
        dump_target_value = None
        inventory_query = None
        edict_dump_active = False

    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r")
        normalized = _console_line(line)
        dump_match = re.match(rf"{re.escape(ENTITY_DUMP_COMMAND)}\s+([A-Za-z0-9_]+)\b", normalized, re.IGNORECASE)
        if dump_match:
            finish_dump()
            saw_dump = True
            dump_target = dump_match.group(1)
            continue
        inventory_match = re.match(rf"{re.escape(ENTITY_INVENTORY_COMMAND)}\s+([A-Za-z0-9_]+)\b", normalized, re.IGNORECASE)
        if inventory_match:
            finish_dump()
            inventory_command_seen = True
            inventory_query = inventory_match.group(1).casefold()
            continue
        if re.match(rf"{re.escape(ENTITY_EDICT_DUMP_COMMAND)}\s*$", normalized, re.IGNORECASE):
            finish_dump()
            inventory_command_seen = True
            edict_dump_active = True
            saw_edict_dump = True
            continue
        if _is_console_listing_line(line):
            continue
        if _ENTITY_MESSAGE.search(line):
            direct_lines.append(line)
            if re.search(r"all required entities initialized", line, re.IGNORECASE):
                observed.update(expected_map)
            else:
                record_class(line)
        if dump_target:
            class_match = re.search(
                r"(?:classname|class)\s*[:=]\s*[\"']?([A-Za-z_][A-Za-z0-9_]*)",
                line,
                re.IGNORECASE,
            )
            if class_match:
                dump_class = class_match.group(1).casefold()
                record_class(line)
            elif dump_class is None:
                class_match = re.search(r"\(([A-Za-z_][A-Za-z0-9_]*)\)", line)
                if class_match and class_match.group(1).casefold() in expected_map:
                    dump_class = class_match.group(1).casefold()
                    record_class(line)
            target_match = re.search(r"\btarget\s*[:=]\s*[\"']?([A-Za-z0-9_]+)", line, re.IGNORECASE)
            if target_match:
                dump_target_value = target_match.group(1)
        if inventory_query:
            found_match = re.search(r"\bFound\s+(\d+)\s+entities?\b", line, re.IGNORECASE)
            if found_match and inventory_query in expected_map:
                observed[inventory_query] = int(found_match.group(1))
                direct_lines.append(line)
            elif inventory_query in expected_map and re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(inventory_query)}(?![A-Za-z0-9_])",
                line,
                re.IGNORECASE,
            ) and not re.match(rf"{re.escape(ENTITY_INVENTORY_COMMAND)}\b", normalized, re.IGNORECASE):
                record_class(line)
        if edict_dump_active:
            record_class(line)
    finish_dump()

    # The explicit aggregate marker is accepted as direct evidence because it
    # is a server-side initialization statement, not a compile-time count.
    missing = tuple(classname for classname, count in expected if observed.get(classname, 0) < count)
    verified = not missing and bool(direct_lines)
    if verified:
        verification = "ENTITY INITIALIZATION VERIFIED"
    else:
        verification = "ENTITY INITIALIZATION NOT DIRECTLY OBSERVABLE"
    source = "sv_dump_edicts" if saw_edict_dump and direct_lines else "find_ent" if inventory_command_seen and direct_lines else "ent_dump" if saw_dump else "explicit-log-marker" if direct_lines else "none"
    expected_links = {
        "tg_be_refinery": "tg_be_resource_01",
        "tg_nf_refinery": "tg_nf_resource_01",
    }
    links = tuple(sorted(dict.fromkeys(refinery_links)))
    if set(links) >= set(expected_links.items()):
        link_result = "RESOURCE LINKS VERIFIED AT RUNTIME"
    elif links:
        link_result = "RESOURCE LINK PARTIALLY OBSERVED"
    else:
        link_result = "RESOURCE LINKS NOT DIRECTLY OBSERVABLE"
    return RuntimeEntityEvidence(
        verification=verification,
        expected_counts=expected,
        observed_counts=tuple(sorted(observed.items())),
        missing_entities=missing,
        direct_evidence=tuple(dict.fromkeys(direct_lines)),
        source=source,
        refinery_links=links,
        resource_link_result=link_result,
        inventory_command=ENTITY_EDICT_DUMP_COMMAND if saw_edict_dump else ENTITY_INVENTORY_COMMAND if inventory_command_seen else None,
    )


def parse_round_evidence(text: str, *, stable_seconds: float = 0.0) -> RoundRuntimeEvidence:
    """Parse conservative game-rule/round evidence and reset indicators."""

    runtime_lines = tuple(
        line for line in text.splitlines()
        if not re.match(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s+:\s+(?:cmd|-?\d)", line)
    )
    round_markers = tuple(line for line in runtime_lines if _ROUND_MESSAGE.search(line))
    reset_events = tuple(line for line in runtime_lines if _ROUND_RESET_MESSAGE.search(line))
    rules_initialized = any(
        re.search(r"(?:empires game rules initialized|empires gamerules|game rules initialized)", line, re.IGNORECASE)
        for line in round_markers
    )
    faction_lines: list[str] = []
    for line in runtime_lines:
        if re.search(r"(?:brenodi|imperial|emp_imp|\bBE\b|northern|emp_nf|\bNF\b).*(?:team|faction)|(?:team|faction).*(?:brenodi|imperial|emp_imp|\bBE\b|northern|emp_nf|\bNF\b)", line, re.IGNORECASE):
            faction_lines.append(line)
    faction_evidence = tuple(dict.fromkeys(faction_lines))
    has_be = any(re.search(r"(?:brenodi|imperial|emp_imp|\bBE\b)", line, re.IGNORECASE) for line in faction_evidence)
    has_nf = any(re.search(r"(?:northern|emp_nf|\bNF\b)", line, re.IGNORECASE) for line in faction_evidence)
    if round_markers and not reset_events and stable_seconds >= _PTY_STABLE_SECONDS and has_be and has_nf:
        result = "ROUND INITIALIZATION VERIFIED"
    else:
        result = "ROUND INITIALIZATION NOT VERIFIED"
    return RoundRuntimeEvidence(
        result=result,
        rules_initialized=rules_initialized,
        faction_evidence=faction_evidence,
        round_markers=round_markers,
        reset_events=reset_events,
        stable_seconds=stable_seconds,
    )


def _enrich_runtime_log(
    runtime_log: RuntimeLogResult,
    process: ProcessOutcome,
    *,
    expected_counts: Sequence[tuple[str, int]] = RUNTIME_ENTITY_COUNTS,
) -> RuntimeLogResult:
    combined = "\n".join(process.lines)
    entity_evidence = parse_runtime_entity_evidence(combined, expected_counts=expected_counts)
    round_evidence = parse_round_evidence(combined, stable_seconds=process.stable_seconds)
    stages = list(runtime_log.observed_stages)
    timestamps = list(runtime_log.stage_timestamps)
    if entity_evidence.verification == "ENTITY INITIALIZATION VERIFIED" and LEVEL_LABELS[RuntimeLevel.ENTITIES_INITIALIZED] not in stages:
        stages.append(LEVEL_LABELS[RuntimeLevel.ENTITIES_INITIALIZED])
        timestamps.append((LEVEL_LABELS[RuntimeLevel.ENTITIES_INITIALIZED], float(len(process.lines))))
    if round_evidence.result == "ROUND INITIALIZATION VERIFIED" and LEVEL_LABELS[RuntimeLevel.ROUND_INITIALIZED] not in stages:
        stages.append(LEVEL_LABELS[RuntimeLevel.ROUND_INITIALIZED])
        timestamps.append((LEVEL_LABELS[RuntimeLevel.ROUND_INITIALIZED], float(len(process.lines))))
    return replace(
        runtime_log,
        observed_stages=tuple(stages),
        stage_timestamps=tuple(timestamps),
        entity_evidence=entity_evidence,
        round_evidence=round_evidence,
    )


def compare_runtime_observations(
    official: OfficialControlResult | None,
    generated_log: RuntimeLogResult | None,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return a portable official/generated comparison for the report."""

    official_warnings = set(official.runtime_log.warnings) if official else set()
    generated_warnings = set(generated_log.warnings) if generated_log else set()
    return (
        ("official_only_warnings", tuple(sorted(official_warnings - generated_warnings))),
        ("generated_only_warnings", tuple(sorted(generated_warnings - official_warnings))),
        ("common_warnings", tuple(sorted(official_warnings & generated_warnings))),
    )


def compare_runtime_results(
    official: OfficialControlResult | None,
    generated_log: RuntimeLogResult | None,
    generated_process: ProcessOutcome | None,
) -> tuple[tuple[str, object], ...]:
    """Compare the bounded official control and generated observations."""

    official_log = official.runtime_log if official else None
    return (
        ("official_stages", official_log.observed_stages if official_log else ()),
        ("generated_stages", generated_log.observed_stages if generated_log else ()),
        ("official_entity_verification", official.entity_evidence.verification if official and official.entity_evidence else "ENTITY INITIALIZATION NOT DIRECTLY OBSERVABLE"),
        ("generated_entity_verification", generated_log.entity_evidence.verification if generated_log and generated_log.entity_evidence else "ENTITY INITIALIZATION NOT DIRECTLY OBSERVABLE"),
        ("official_round_result", official.round_evidence.result if official and official.round_evidence else "ROUND INITIALIZATION NOT VERIFIED"),
        ("generated_round_result", generated_log.round_evidence.result if generated_log and generated_log.round_evidence else "ROUND INITIALIZATION NOT VERIFIED"),
        ("official_fatal_codes", tuple(item.code for item in official.diagnostics) if official else ()),
        ("generated_fatal_codes", tuple(item.code for item in generated_log.fatal_errors) if generated_log else ()),
        ("official_stable_seconds", official.process.stable_seconds if official else 0.0),
        ("generated_stable_seconds", generated_process.stable_seconds if generated_process else 0.0),
        ("official_shutdown", official_log.shutdown_result if official_log else "not attempted"),
        ("generated_shutdown", generated_log.shutdown_result if generated_log else "not attempted"),
    )


def parse_runtime_log(
    text: str,
    *,
    map_name: str,
    raw_log_evidence_paths: Sequence[Path] = (),
    shutdown_result: str = "not attempted",
) -> RuntimeLogResult:
    """Deterministically parse only locally evidenced runtime markers."""

    stages: list[str] = []
    timestamps: list[tuple[str, float]] = []
    fatal: list[RuntimeDiagnostic] = []
    warnings: list[str] = []
    entities: list[str] = []
    rounds: list[str] = []
    map_hits: list[str] = []
    for index, line in enumerate(text.splitlines()):
        line = line.rstrip("\r")
        lower = line.casefold()
        if index == 0 or "using shader api" in lower or "setting breakpad" in lower or "loaded " in lower and "vpk" in lower:
            if LEVEL_LABELS[RuntimeLevel.PROCESS_STARTED] not in stages:
                stages.append(LEVEL_LABELS[RuntimeLevel.PROCESS_STARTED])
                timestamps.append((LEVEL_LABELS[RuntimeLevel.PROCESS_STARTED], float(index)))
        for match in _MAP_LOAD.finditer(line):
            map_hits.append(match.group(1))
            if match.group(1) == map_name and "started map" in lower:
                if LEVEL_LABELS[RuntimeLevel.MAP_LOADED] not in stages:
                    stages.append(LEVEL_LABELS[RuntimeLevel.MAP_LOADED])
                    timestamps.append((LEVEL_LABELS[RuntimeLevel.MAP_LOADED], float(index)))
        if _is_console_listing_line(line):
            continue
        if _ENTITY_MESSAGE.search(line):
            entities.append(line)
            if LEVEL_LABELS[RuntimeLevel.ENTITIES_INITIALIZED] not in stages:
                stages.append(LEVEL_LABELS[RuntimeLevel.ENTITIES_INITIALIZED])
                timestamps.append((LEVEL_LABELS[RuntimeLevel.ENTITIES_INITIALIZED], float(index)))
        if _ROUND_MESSAGE.search(line):
            rounds.append(line)
            if LEVEL_LABELS[RuntimeLevel.ROUND_INITIALIZED] not in stages:
                stages.append(LEVEL_LABELS[RuntimeLevel.ROUND_INITIALIZED])
                timestamps.append((LEVEL_LABELS[RuntimeLevel.ROUND_INITIALIZED], float(index)))
        if _SPAWN_MESSAGE.search(line):
            if LEVEL_LABELS[RuntimeLevel.SPAWN_VERIFIED] not in stages:
                stages.append(LEVEL_LABELS[RuntimeLevel.SPAWN_VERIFIED])
                timestamps.append((LEVEL_LABELS[RuntimeLevel.SPAWN_VERIFIED], float(index)))
        if _WARNING.search(line):
            warnings.append(line)
        for code, pattern in _FATAL_PATTERNS:
            if pattern.search(line):
                fatal.append(RuntimeDiagnostic(code, line))
                break
    if any(hit != map_name for hit in map_hits) and LEVEL_LABELS[RuntimeLevel.MAP_LOADED] in stages:
        stages.remove(LEVEL_LABELS[RuntimeLevel.MAP_LOADED])
        timestamps = [item for item in timestamps if item[0] != LEVEL_LABELS[RuntimeLevel.MAP_LOADED]]
    return RuntimeLogResult(
        map_name=map_name,
        observed_stages=tuple(stages),
        stage_timestamps=tuple(timestamps),
        fatal_errors=tuple(fatal),
        warnings=tuple(warnings),
        entity_messages=tuple(entities),
        round_messages=tuple(rounds),
        shutdown_result=shutdown_result,
        raw_log_evidence_paths=tuple(raw_log_evidence_paths),
    )


def parse_console_status(text: str) -> ConsoleStatus | None:
    """Parse the Source ``status`` response emitted on a real console."""

    def field(pattern: str) -> str | None:
        matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
        return matches[-1].strip() if matches else None

    server_name = field(r"^\s*hostname\s*:\s*(.+?)\s*$")
    address = field(r"^\s*udp/ip\s*:\s*([^\s]+)")
    # cvarlist also advertises a `map : cmd` line; only the status field has
    # the trailing world-position marker.
    map_name = field(r"^\s*map\s*:\s*([^\s]+)\s+at:")
    app_value = field(r"^\s*server\s+appid\s*:\s*(\d+)\s*$")
    protocol_value = field(r"^\s*protocol\s+version\s*:\s*(\d+)\b")
    if not all((server_name, address, map_name, app_value, protocol_value)):
        return None
    try:
        return ConsoleStatus(server_name, int(protocol_value), address, map_name, int(app_value))
    except ValueError:
        return None


def validate_console_status(
    status: ConsoleStatus | None,
    *,
    expected_map: str,
    expected_port: int,
    expected_app_id: int = 460040,
) -> tuple[RuntimeDiagnostic, ...]:
    """Return structured failures for the official console proof."""

    if status is None:
        return (RuntimeDiagnostic("status_unavailable", "PTY status response did not contain all required fields"),)
    diagnostics: list[RuntimeDiagnostic] = []
    if status.map_name != expected_map:
        diagnostics.append(RuntimeDiagnostic("wrong_map", f"console status reported {status.map_name!r}, expected {expected_map!r}"))
    if status.address != f"127.0.0.1:{expected_port}":
        diagnostics.append(RuntimeDiagnostic("status_address_mismatch", f"console status reported {status.address!r}, expected loopback port {expected_port}"))
    if status.app_id != expected_app_id:
        diagnostics.append(RuntimeDiagnostic("status_app_id_mismatch", f"console status reported AppID {status.app_id}, expected {expected_app_id}"))
    if status.protocol <= 0:
        diagnostics.append(RuntimeDiagnostic("status_protocol_invalid", "console status reported an invalid protocol"))
    return tuple(diagnostics)


def _apply_console_status(runtime_log: RuntimeLogResult, process: ProcessOutcome, *, map_name: str) -> RuntimeLogResult:
    if not process.console_status or process.status_diagnostics:
        return runtime_log
    stages = list(runtime_log.observed_stages)
    timestamps = list(runtime_log.stage_timestamps)
    if LEVEL_LABELS[RuntimeLevel.MAP_LOADED] not in stages:
        stages.append(LEVEL_LABELS[RuntimeLevel.MAP_LOADED])
        timestamps.append((LEVEL_LABELS[RuntimeLevel.MAP_LOADED], float(len(process.lines))))
    return replace(
        runtime_log,
        map_name=map_name,
        observed_stages=tuple(stages),
        stage_timestamps=tuple(timestamps),
        console_status=process.console_status,
        status_verified=True,
        stable_seconds=process.stable_seconds,
    )


def _snapshot_files(root: Path) -> dict[str, tuple[int, int, str]]:
    result: dict[str, tuple[int, int, str]] = {}
    for relative_root in (Path("gameinfo.txt"), Path("cfg")):
        target = root / relative_root
        candidates = (target,) if target.is_file() else tuple(target.rglob("*") if target.is_dir() else ())
        for path in candidates:
            if path.is_file():
                rel = path.relative_to(root).as_posix()
                result[rel] = (path.stat().st_size, path.stat().st_mtime_ns, _digest(path))
    return result


def _snapshot_logs(log_dir: Path) -> dict[Path, tuple[int, int, str]]:
    if not log_dir.is_dir():
        return {}
    result: dict[Path, tuple[int, int, str]] = {}
    for path in log_dir.iterdir():
        if path.is_file():
            stat_result = path.stat()
            result[path] = (stat_result.st_size, stat_result.st_mtime_ns, _digest(path))
    return result


def _copy_changed_logs(log_dir: Path, before: Mapping[Path, tuple[int, int, str]], target: Path) -> tuple[Path, ...]:
    target.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    if not log_dir.is_dir():
        return ()
    for path in log_dir.iterdir():
        if not path.is_file():
            continue
        stat_result = path.stat()
        current = (stat_result.st_size, stat_result.st_mtime_ns, _digest(path))
        if before.get(path) == current:
            continue
        destination = target / path.name
        shutil.copy2(path, destination)
        copied.append(destination)
    return tuple(sorted(copied))


def _reader(stream, path: Path, lines: list[str], lock: threading.Lock) -> None:
    try:
        with path.open("w", encoding="utf-8", errors="replace", newline="\n") as output:
            for line in iter(stream.readline, ""):
                output.write(line)
                output.flush()
                with lock:
                    lines.append(line)
    finally:
        stream.close()


def _remaining_processes(pid: int) -> tuple[int, ...]:
    if Path("/proc").is_dir():
        return process_group_members(pid)
    children_file = Path(f"/proc/{pid}/task/{pid}/children")
    try:
        children = tuple(int(item) for item in children_file.read_text(encoding="ascii").split())
    except (OSError, ValueError):
        children = ()
    remaining: list[int] = []
    for child in (pid, *children):
        try:
            os.kill(child, 0)
        except OSError:
            continue
        remaining.append(child)
    return tuple(sorted(set(remaining)))


def _process_resource_sample(pid: int) -> dict[str, int] | None:
    """Read bounded local process observations without adding a dependency."""
    try:
        fields = Path(f"/proc/{pid}/statm").read_text(encoding="ascii").split()
        rss_pages = int(fields[1])
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        rss_bytes = rss_pages * page_size
        process_count = len(_remaining_processes(pid))
    except (OSError, ValueError, IndexError):
        return None
    return {"rss_bytes": rss_bytes, "process_count": process_count}


def _resource_observation(samples: Sequence[dict[str, int]]) -> dict[str, object] | None:
    if not samples:
        return None
    rss = [item["rss_bytes"] for item in samples]
    counts = [item["process_count"] for item in samples]
    return {
        "sample_count": len(samples),
        "rss_bytes": {"min": min(rss), "max": max(rss), "median": statistics.median(rss)},
        "process_count": {"min": min(counts), "max": max(counts), "median": statistics.median(counts)},
        "final": samples[-1],
    }


def _stop_process(process: subprocess.Popen[str], *, grace_seconds: float = 2.0) -> tuple[bool, bool, int | None]:
    if process.poll() is not None:
        return False, False, process.returncode
    graceful = False
    try:
        if process.stdin is not None:
            process.stdin.write("quit\n")
            process.stdin.flush()
        deadline = time.monotonic() + grace_seconds
        while time.monotonic() < deadline and process.poll() is None:
            time.sleep(0.05)
        graceful = process.poll() is not None
    except (BrokenPipeError, OSError):
        graceful = False
    if process.poll() is None:
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
        except OSError:
            pass
        try:
            process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except OSError:
                pass
            process.wait(timeout=grace_seconds)
        return graceful, True, process.returncode
    return graceful, False, process.returncode


def _prepare_child_environment(plan: RuntimePlan, run_root: Path, env: Mapping[str, str]) -> tuple[dict[str, str], Path]:
    child_env = dict(env)
    if plan.official_package:
        for key in tuple(child_env):
            if key.lower().startswith(("steam", "wine", "proton")) or key in {
                "LD_PRELOAD", "LD_LIBRARY_PATH", "FORCE", "DISPLAY", "WAYLAND_DISPLAY",
                "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR",
            }:
                child_env.pop(key)
    isolated = run_root / "runtime_env"
    for name in ("HOME", "TMPDIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME"):
        value = isolated / name.casefold()
        value.mkdir(parents=True, exist_ok=True)
        child_env[name] = os.fspath(value)
    if plan.steamclient_path is not None:
        if not plan.steamclient_path.is_file():
            raise FileNotFoundError(f"package steamclient.so is missing: {plan.steamclient_path}")
        staged = isolated / "home/.steam/sdk32/steamclient.so"
        staged.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(plan.steamclient_path, staged)
    if _file_kind(plan.server_path) == "native" and (plan.server_path.parent / "bin").is_dir():
        child_env["LD_LIBRARY_PATH"] = os.pathsep.join((os.fspath(plan.server_path.parent / "bin"), child_env.get("LD_LIBRARY_PATH", "")))
    return child_env, isolated


def _process_command(plan: RuntimePlan, run_root: Path, child_env: Mapping[str, str]) -> tuple[list[str], bool]:
    """Run official-package control inside the same private net boundary as D9."""

    if not plan.official_package or not plan.command or Path(plan.command[0]).name.casefold() != "srcds_run":
        return list(plan.command), False
    if os.name != "posix" or not shutil.which("bwrap"):
        raise OSError("official runtime control requires bubblewrap private namespace support")
    command = [
        "bwrap",
        "--die-with-parent",
        "--unshare-user",
        "--unshare-net",
        "--unshare-pid",
        "--unshare-ipc",
        "--ro-bind", "/", "/",
        "--tmpfs", "/tmp",
        "--bind", os.fspath(run_root), os.fspath(run_root),
        "--proc", "/proc",
        "--dev", "/dev",
    ]
    for name in ("HOME", "TMPDIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME"):
        command.extend(("--setenv", name, child_env[name]))
    command.extend((
        "--setenv", "TG_D9B_PRIVATE_NAMESPACE", "1",
        "--chdir", os.fspath(plan.server_path.parent),
        "--",
        *plan.command,
    ))
    return command, True


def _private_listener_error(listeners: Sequence[object], *, port: int) -> str | None:
    """Allow only dynamic wildcard sockets inside the private namespace."""

    if not any(
        getattr(item, "protocol", None) == "udp"
        and getattr(item, "address", None) == "127.0.0.1"
        and getattr(item, "port", None) == port
        for item in listeners
    ):
        return "owned loopback UDP game listener disappeared"
    for item in listeners:
        address = getattr(item, "address", None)
        if address is not None and not ipaddress.ip_address(address).is_loopback and address not in {"0.0.0.0", "::"}:
            return f"unexpected non-loopback listener: {getattr(item, 'protocol', 'unknown')}/{address}/{getattr(item, 'port', 0)}"
    return None


def _write_process_logs(stdout_path: Path, stderr_path: Path, stdout_text: str, stderr_text: str) -> tuple[str, ...]:
    stdout_path.write_text(stdout_text, encoding="utf-8", errors="replace", newline="\n")
    stderr_path.write_text(stderr_text, encoding="utf-8", errors="replace", newline="\n")
    return tuple(stdout_text.splitlines()) + tuple(stderr_text.splitlines())


def _read_pty_fd(fd: int) -> bytes:
    try:
        return os.read(fd, 65536)
    except BlockingIOError:
        return b""
    except OSError as error:
        # Linux PTY masters report EIO after the slave closes.
        if getattr(error, "errno", None) in {5, 9}:
            return b""
        raise


def _drain_pty(master_fd: int, stderr_fd: int | None, stdout_chunks: list[bytes], stderr_chunks: list[bytes]) -> None:
    descriptors = [master_fd]
    if stderr_fd is not None:
        descriptors.append(stderr_fd)
    for _index in range(32):
        readable, _, _ = select.select(descriptors, [], [], 0.0)
        if not readable:
            return
        for descriptor in readable:
            data = _read_pty_fd(descriptor)
            if not data:
                if descriptor in descriptors:
                    descriptors.remove(descriptor)
                continue
            if descriptor == master_fd:
                stdout_chunks.append(data)
            else:
                stderr_chunks.append(data)
        if not descriptors:
            return


def _stop_pty_process(process: subprocess.Popen[bytes], master_fd: int, stderr_fd: int | None, stdout_chunks: list[bytes], stderr_chunks: list[bytes], *, grace_seconds: float = 4.0) -> tuple[bool, bool, int | None, tuple[str, ...]]:
    commands: list[str] = []
    if process.poll() is None:
        try:
            os.write(master_fd, b"quit\n")
            commands.append("quit")
        except OSError:
            pass
        deadline = time.monotonic() + grace_seconds
        while time.monotonic() < deadline and process.poll() is None:
            _drain_pty(master_fd, stderr_fd, stdout_chunks, stderr_chunks)
            time.sleep(0.05)
    graceful = process.poll() is not None
    forced = False
    if process.poll() is None or _remaining_processes(process.pid):
        forced = True
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
        except OSError:
            pass
        try:
            process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except OSError:
                pass
            process.wait(timeout=grace_seconds)
    _drain_pty(master_fd, stderr_fd, stdout_chunks, stderr_chunks)
    # A wrapper may exit before its grandchildren. Never equate wrapper exit
    # with process-group cleanup.
    if _remaining_processes(process.pid):
        forced = True
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        end = time.monotonic() + grace_seconds
        while _remaining_processes(process.pid) and time.monotonic() < end:
            time.sleep(0.05)
    return graceful, forced, process.returncode, tuple(commands)


def _run_pty_process(plan: RuntimePlan, *, run_root: Path, env: Mapping[str, str], probe: SpawnProbe | None = None,
                     capture_metrics: bool = False) -> ProcessOutcome:
    if os.name != "posix" or pty is None:
        raise OSError("PTY console control is only available on POSIX hosts")
    child_env, isolated = _prepare_child_environment(plan, run_root, env)
    process_command, private_namespace = _process_command(plan, run_root, child_env)
    stdout_path = run_root / "stdout.log"
    stderr_path = run_root / "stderr.log"
    master_fd, slave_fd = pty.openpty()
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    commands: list[str] = []
    process: subprocess.Popen[bytes] | None = None
    timed_out = False
    ready = False
    status_since: float | None = None
    status: ConsoleStatus | None = None
    status_diagnostics: tuple[RuntimeDiagnostic, ...] = ()
    capabilities = ConsoleCapabilities()
    discovery_sent = False
    entity_dump_sent = False
    safety_history: list[dict] = []
    proof = SafetyProof()
    password = plan.command[plan.command.index("+sv_password") + 1]
    corrected = False
    query_token: str | None = None
    query_deadline = 0.0
    query_due = 0.0
    query_index = 0
    started = time.monotonic()
    stable_seconds = 0.0
    combined = ""
    resource_samples: list[dict[str, int]] = []

    def send(items: Sequence[str]) -> None:
        os.write(master_fd, ("\n".join(items) + "\n").encode("utf-8"))
        commands.extend("sv_password <temporary password>" if c.startswith("sv_password ") else c for c in items)

    def query(now: float) -> None:
        nonlocal query_token, query_deadline, query_index
        query_index += 1
        query_token = f"{query_index}_{uuid.uuid4().hex[:8]}"
        send(safety_query(query_token))
        query_deadline = now + 3.0
    try:
        process = subprocess.Popen(
            process_command,
            cwd=plan.server_path.parent,
            env=child_env,
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=subprocess.PIPE,
            shell=False,
            start_new_session=True,
            close_fds=True,
        )
        os.close(slave_fd)
        slave_fd = -1
        os.set_blocking(master_fd, False)
        if process.stderr is not None:
            os.set_blocking(process.stderr.fileno(), False)
        deadline = time.monotonic() + plan.timeout_seconds
        command_due = time.monotonic() + min(2.0, max(0.2, plan.timeout_seconds / 10.0))
        while process.poll() is None and time.monotonic() < deadline:
            _drain_pty(master_fd, process.stderr.fileno() if process.stderr is not None else None, stdout_chunks, stderr_chunks)
            if capture_metrics:
                sample = _process_resource_sample(process.pid)
                if sample is not None:
                    resource_samples.append(sample)
            stdout_text = b"".join(stdout_chunks).decode("utf-8", errors="replace")
            stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
            combined = stdout_text + "\n" + stderr_text
            if not discovery_sent and time.monotonic() >= command_due:
                send(("status", "version", *SAFE_CONSOLE_DISCOVERY_COMMANDS))
                discovery_sent = True
            capabilities = parse_console_capabilities(combined)
            if (
                discovery_sent
                and not entity_dump_sent
                and plan.map_name != "emp_canyon"
                and proof.verified
                and ENTITY_EDICT_DUMP_COMMAND in capabilities.commands
            ):
                # ``find_ent`` and ``ent_dump`` are cheat-gated on this
                # package.  The non-cheat edict listing is the only automatic
                # inventory probe; no cvar is changed to bypass that policy.
                inspection_commands = (ENTITY_EDICT_DUMP_COMMAND,)
                os.write(master_fd, ("\n".join(inspection_commands) + "\n").encode("ascii"))
                commands.extend(inspection_commands)
                entity_dump_sent = True
            parsed_status = parse_console_status(combined)
            if parsed_status is not None:
                status = parsed_status
                status_diagnostics = validate_console_status(status, expected_map=plan.map_name, expected_port=plan.port)
                if not status_diagnostics and status_since is None:
                    status_since = time.monotonic()
            now = time.monotonic()
            if status_diagnostics:
                break
            try:
                if probe is not None:
                    probe.refresh(combined)
                if status_since is not None and not corrected:
                    send(safety_corrections(password))
                    query(now)
                    corrected = True
                if query_token is not None:
                    values = parse_safety_reply(stdout_text, query_token)
                    if values is not None:
                        proof = verify_isolation(values, owned_listeners(process.pid), port=plan.port,
                            password=password, command=plan.command,
                            expected_cheats=probe.expected_cheats if probe else "0",
                            private_namespace=private_namespace)
                        safety_history.append({"t": now - started, **proof.portable()})
                        query_token = None
                        if not proof.verified:
                            status_diagnostics = (RuntimeDiagnostic("runtime_isolation_failed", "; ".join(proof.errors)),)
                            break
                        actions = (probe.on_verified(
                            now - started, commands=capabilities.commands,
                            map_status_confirmed=status is not None and not status_diagnostics)
                            if probe else ())
                        if actions:
                            send(actions)
                            query(now)
                        query_due = now + 2.0
                    elif now >= query_deadline:
                        status_diagnostics = (RuntimeDiagnostic("runtime_isolation_unavailable", "fresh effective safety cvar response missing"),)
                        break
                if corrected and query_token is None and now >= query_due:
                    send(("status", "version"))
                    query(now)
                if proof.verified:
                    current_listeners = owned_listeners(process.pid)
                    if private_namespace:
                        listener_error = _private_listener_error(current_listeners, port=plan.port)
                        if listener_error is not None:
                            status_diagnostics = (RuntimeDiagnostic("listener_changed", listener_error),)
                            safety_history.append({"t": now - started, "verified": False,
                                                   "listeners": [vars(item) for item in current_listeners]})
                            break
                        if current_listeners != proof.listeners:
                            proof = replace(proof, listeners=current_listeners)
                            safety_history.append({"t": now - started, "verified": True,
                                                   "listeners": [vars(item) for item in current_listeners]})
                    elif current_listeners != proof.listeners:
                        status_diagnostics = (RuntimeDiagnostic("listener_changed", "owned listener inventory changed after isolation proof"),)
                        safety_history.append({"t": now - started, "verified": False,
                                               "listeners": [vars(item) for item in current_listeners]})
                        break
            except (OSError, ValueError) as error:
                status_diagnostics = (RuntimeDiagnostic("observer_or_isolation_failed", str(error)),)
                break
            if (status_since is not None and now - status_since >= _PTY_STABLE_SECONDS
                and proof.verified and dict(proof.cvars).get("sv_cheats") == "0" and query_token is None
                and (probe is None or probe.ready)):
                stable_seconds = now - status_since
                ready = True
                break
            time.sleep(0.05)
        if process.poll() is None and not ready and not status_diagnostics:
            timed_out = True
        if probe is not None and process.poll() is None:
            send(("sv_cheats 0",))  # Also restore on every failure/timeout path.
        graceful, forced, return_code, stop_commands = _stop_pty_process(
            process,
            master_fd,
            process.stderr.fileno() if process.stderr is not None else None,
            stdout_chunks,
            stderr_chunks,
        )
        commands.extend(stop_commands)
        stdout_text = b"".join(stdout_chunks).decode("utf-8", errors="replace")
        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
        lines = _write_process_logs(stdout_path, stderr_path, stdout_text, stderr_text)
        if capture_metrics:
            sample = _process_resource_sample(process.pid)
            if sample is not None:
                resource_samples.append(sample)
        return ProcessOutcome(
            return_code=return_code,
            timed_out=timed_out,
            graceful_shutdown=graceful,
            forced_termination=forced,
            remaining_processes=_remaining_processes(process.pid),
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            lines=lines,
            console_status=status,
            status_diagnostics=status_diagnostics or ((RuntimeDiagnostic("status_unavailable", "PTY status response did not contain all required fields"),) if not status else ()),
            commands_sent=tuple(commands),
            stable_seconds=stable_seconds,
            console_capabilities=capabilities,
            safety_history=tuple(safety_history),
            observer=probe.portable() if probe else None,
            resource_observation=_resource_observation(resource_samples),
        )
    except BaseException:
        if process is not None:
            if probe is not None and process.poll() is None:
                try:
                    send(("sv_cheats 0",))
                except OSError:
                    pass
            _stop_pty_process(process, master_fd, process.stderr.fileno() if process.stderr is not None else None, stdout_chunks, stderr_chunks)
        raise
    finally:
        if slave_fd != -1:
            os.close(slave_fd)
        os.close(master_fd)
        if process is not None and process.stderr is not None:
            process.stderr.close()
        shutil.rmtree(isolated)


def run_bounded_process(plan: RuntimePlan, *, run_root: Path, env: Mapping[str, str], probe: SpawnProbe | None = None,
                        capture_metrics: bool = False) -> ProcessOutcome:
    if plan.pty_control:
        return _run_pty_process(plan, run_root=run_root, env=env, probe=probe, capture_metrics=capture_metrics)
    stdout_path = run_root / "stdout.log"
    stderr_path = run_root / "stderr.log"
    child_env, isolated = _prepare_child_environment(plan, run_root, env)
    try:
        process = subprocess.Popen(
            list(plan.command),
            cwd=plan.server_path.parent,
            env=child_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            shell=False,
            start_new_session=(os.name == "posix"),
        )
    except OSError:
        try:
            shutil.rmtree(isolated)
        except OSError:
            pass
        raise
    lines: list[str] = []
    lock = threading.Lock()
    stdout_thread = threading.Thread(target=_reader, args=(process.stdout, stdout_path, lines, lock), daemon=True)
    stderr_thread = threading.Thread(target=_reader, args=(process.stderr, stderr_path, lines, lock), daemon=True)
    stdout_thread.start()
    stderr_thread.start()
    deadline = time.monotonic() + plan.timeout_seconds
    timed_out = False
    stable_since: float | None = None
    readiness_observed = False
    try:
        while process.poll() is None and time.monotonic() < deadline:
            with lock:
                current_text = "\n".join(lines)
            parsed = parse_runtime_log(current_text, map_name=plan.map_name)
            if parsed.highest_level >= RuntimeLevel.MAP_LOADED and not parsed.fatal_errors:
                stable_since = stable_since or time.monotonic()
                if time.monotonic() - stable_since >= 0.5:
                    readiness_observed = True
                    break
            time.sleep(0.05)
    except BaseException:
        _stop_process(process)
        stdout_thread.join(timeout=2.0)
        stderr_thread.join(timeout=2.0)
        try:
            shutil.rmtree(isolated)
        except OSError:
            pass
        raise
    if process.poll() is None and not readiness_observed:
        timed_out = True
    graceful, forced, return_code = _stop_process(process)
    stdout_thread.join(timeout=2.0)
    stderr_thread.join(timeout=2.0)
    outcome = ProcessOutcome(
        return_code=return_code,
        timed_out=timed_out,
        graceful_shutdown=graceful,
        forced_termination=forced,
        remaining_processes=_remaining_processes(process.pid),
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        lines=tuple(lines),
    )
    try:
        shutil.rmtree(isolated)
    except OSError:
        pass
    return outcome


def deploy_bsp(source: Path, plan: RuntimePlan) -> tuple[Path, str]:
    target = plan.deploy_paths[0]
    if target.exists() or target.is_symlink():
        raise FileExistsError("refusing to overwrite deployment target")
    if target.parent.is_symlink() or not target.parent.is_dir():
        raise RuntimeError("unsafe or missing maps directory")
    source_digest = _digest(source)
    with source.open("rb") as source_stream, target.open("xb") as target_stream:
        shutil.copyfileobj(source_stream, target_stream, length=1024 * 1024)
    source_unchanged = _digest(source) == source_digest
    if not source_unchanged or target.stat().st_size != source.stat().st_size or _digest(target) != source_digest:
        raise RuntimeError("deployed BSP size or digest does not match source")
    return target, source_digest


def cleanup_deployment(plan: RuntimePlan, *, keep_artifacts: bool = False) -> CleanupResult:
    removed: list[Path] = []
    kept: list[Path] = []
    errors: list[RuntimeDiagnostic] = []
    for path in plan.remove_paths:
        if keep_artifacts:
            if path.exists():
                kept.append(path)
            continue
        try:
            if path.exists() or path.is_symlink():
                path.unlink()
                removed.append(path)
        except OSError as error:
            errors.append(RuntimeDiagnostic("cleanup_failure", f"could not remove {path}: {error}"))
    remaining = tuple(path for path in plan.remove_paths if path.exists() or path.is_symlink())
    if remaining and not keep_artifacts:
        errors.append(RuntimeDiagnostic("cleanup_failure", "deployed smoke files remain after cleanup"))
    return CleanupResult(not errors and (not remaining or keep_artifacts), tuple(removed), remaining, tuple(kept), tuple(errors))


def _snapshot_ephemeral_files(plan: RuntimePlan) -> tuple[Path, ...]:
    candidates = (
        plan.server_path.parent / "steam_appid.txt",
        plan.game_path / "steam_appid.txt",
        plan.game_path / "maps/graphs" / f"{plan.map_name}.ain",
    )
    return tuple(path for path in candidates if path.exists() or path.is_symlink())


def _new_runtime_log_paths(plan: RuntimePlan, before: Mapping[Path, tuple[int, int, str]]) -> tuple[Path, ...]:
    paths: list[Path] = []
    for log_dir in (plan.game_path / "logs", plan.server_path.parent / "logs"):
        if not log_dir.is_dir():
            continue
        for path in log_dir.iterdir():
            if path.is_file() and path not in before:
                paths.append(path)
    return tuple(dict.fromkeys(paths))


def _cleanup_runtime_side_effects(
    plan: RuntimePlan,
    *,
    before_ephemeral: Sequence[Path],
    before_logs: Mapping[Path, tuple[int, int, str]],
) -> tuple[RuntimeDiagnostic, ...]:
    diagnostics: list[RuntimeDiagnostic] = []
    preserved = set(before_ephemeral)
    for path in _snapshot_ephemeral_files(plan):
        if path in preserved:
            continue
        try:
            path.unlink()
        except OSError as error:
            diagnostics.append(RuntimeDiagnostic("cleanup_failure", f"could not remove run-created file {path}: {error}"))
    for path in _new_runtime_log_paths(plan, before_logs):
        try:
            path.unlink()
        except OSError as error:
            diagnostics.append(RuntimeDiagnostic("cleanup_failure", f"could not remove run-created log {path}: {error}"))
    return tuple(diagnostics)


def _collect_runtime_logs(plan: RuntimePlan, before_logs: Mapping[Path, tuple[int, int, str]], target: Path) -> tuple[Path, ...]:
    copied = list(_copy_changed_logs(plan.game_path / "logs", before_logs, target))
    root_logs = plan.server_path.parent / "logs"
    if root_logs != plan.game_path / "logs":
        copied.extend(_copy_changed_logs(root_logs, before_logs, target))
    return tuple(dict.fromkeys(copied))


def _run_official_control(resolution: RuntimeResolution, *, run_root: Path, timeout_seconds: float) -> OfficialControlResult:
    control_root = run_root / "official_control"
    control_root.mkdir(parents=True, exist_ok=True)
    plan = build_runtime_plan(
        resolution,
        map_name="emp_canyon",
        run_root=control_root,
        timeout_seconds=timeout_seconds,
        allow_existing_map=True,
    )
    before_logs: dict[Path, tuple[int, int, str]] = {}
    for log_dir in (plan.game_path / "logs", plan.server_path.parent / "logs"):
        before_logs.update(_snapshot_logs(log_dir))
    before_ephemeral = _snapshot_ephemeral_files(plan)
    process = run_bounded_process(plan, run_root=control_root, env=os.environ)
    changed_logs = _collect_runtime_logs(plan, before_logs, control_root / "runtime_logs")
    combined = "[harness] process started\n" + "\n".join(process.lines)
    runtime_log = parse_runtime_log(
        combined,
        map_name="emp_canyon",
        raw_log_evidence_paths=(process.stdout_path, process.stderr_path, *changed_logs),
        shutdown_result="graceful" if process.graceful_shutdown else "forced" if process.forced_termination else "not attempted",
    )
    runtime_log = _apply_console_status(runtime_log, process, map_name="emp_canyon")
    runtime_log = _enrich_runtime_log(runtime_log, process)
    diagnostics = list(runtime_log.fatal_errors)
    diagnostics.extend(process.status_diagnostics)
    if process.timed_out:
        diagnostics.append(RuntimeDiagnostic("process_timeout", "official control exceeded the finite timeout"))
    graceful_evidence = process.graceful_shutdown or "server_message: \"quit\"" in combined or "Server Quit" in combined
    if process.return_code not in (0, None) and not runtime_log.fatal_errors and not graceful_evidence:
        diagnostics.append(RuntimeDiagnostic("server_crash", f"official control exited with return code {process.return_code}"))
    if process.remaining_processes:
        diagnostics.append(RuntimeDiagnostic("child_process_remaining", f"remaining process IDs: {process.remaining_processes}"))
    diagnostics.extend(_cleanup_runtime_side_effects(plan, before_ephemeral=before_ephemeral, before_logs=before_logs))
    success = not diagnostics and runtime_log.status_verified and process.stable_seconds >= _PTY_STABLE_SECONDS
    classification = "OFFICIAL MAP LOAD VERIFIED BY CONSOLE" if success else "OFFICIAL MAP LOAD FAILED"
    return OfficialControlResult(
        success,
        classification,
        runtime_log,
        process,
        tuple(diagnostics),
        runtime_log.entity_evidence,
        runtime_log.round_evidence,
    )


def _classify(level: RuntimeLevel, diagnostics: Sequence[RuntimeDiagnostic], *, dry_run: bool = False) -> str:
    codes = {item.code for item in diagnostics}
    if dry_run:
        return "RUNTIME NOT TESTED"
    if {"map_not_found", "bsp_rejected", "missing_mandatory_entity", "invalid_keyvalue", "entity_creation_failure", "round_initialization_failure", "wrong_map", "status_unavailable", "status_address_mismatch", "status_app_id_mismatch", "status_protocol_invalid"} & codes:
        return "MAP LOAD FAILED"
    if {"runtime_library_failure", "server_crash", "process_timeout", "child_process_remaining", "game_configuration_changed"} & codes:
        return "MAP LOAD FAILED" if level >= RuntimeLevel.MAP_LOADED else "RUNTIME LAUNCH FAILED"
    if level == RuntimeLevel.NOT_TESTED:
        return "RUNTIME LAUNCH FAILED"
    if level >= RuntimeLevel.SPAWN_VERIFIED:
        return "SPAWN BEHAVIOR VERIFIED"
    if level >= RuntimeLevel.MAP_LOADED and not diagnostics:
        return "RUNTIME SMOKE PASSED WITH LIMITATIONS"
    if level >= RuntimeLevel.MAP_LOADED:
        return LEVEL_LABELS[level]
    return "RUNTIME LAUNCH FAILED"


def _write_text(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8", newline="\n")
    return path


def _jsonable_diagnostic(item: RuntimeDiagnostic) -> dict[str, str]:
    return {"code": item.code, "message": item.message, "severity": item.severity}


def _portable_runtime_text(value: str, root: Path, plan: RuntimePlan | None) -> str:
    """Remove known and absolute local paths from portable evidence text."""

    text = value
    paths = [root, PROJECT_ROOT]
    if plan is not None:
        paths.extend((plan.server_path, plan.game_path, plan.maps_path, plan.compiler_path))
    for path in sorted((path for path in paths if path), key=lambda item: len(os.fspath(item)), reverse=True):
        text = text.replace(os.fspath(path), "<local path>")
    text = re.sub(r"(?<![A-Za-z0-9_])/(?:[^\s/]+/)+[^\s/]*", "<absolute path>", text)
    text = re.sub(r"\b[A-Za-z]:\\[^\s]+", "<absolute path>", text)
    return text


def _portable_diagnostic(item: RuntimeDiagnostic, root: Path, plan: RuntimePlan | None) -> dict[str, str]:
    return {"code": item.code, "message": _portable_runtime_text(item.message, root, plan), "severity": item.severity}


def _portable_entity_evidence(evidence: RuntimeEntityEvidence | None, root: Path, plan: RuntimePlan | None) -> dict[str, object] | None:
    if evidence is None:
        return None
    return {
        "verification": evidence.verification,
        "expected_counts": dict(evidence.expected_counts),
        "observed_counts": dict(evidence.observed_counts),
        "missing_entities": list(evidence.missing_entities),
        "source": evidence.source,
        "inventory_command": evidence.inventory_command,
        "direct_evidence": [_portable_runtime_text(item, root, plan) for item in evidence.direct_evidence],
        "refinery_links": [list(item) for item in evidence.refinery_links],
        "resource_link_result": evidence.resource_link_result,
    }


def _portable_round_evidence(evidence: RoundRuntimeEvidence | None, root: Path, plan: RuntimePlan | None) -> dict[str, object] | None:
    if evidence is None:
        return None
    return {
        "result": evidence.result,
        "rules_initialized": evidence.rules_initialized,
        "faction_evidence": [_portable_runtime_text(item, root, plan) for item in evidence.faction_evidence],
        "round_markers": [_portable_runtime_text(item, root, plan) for item in evidence.round_markers],
        "reset_events": [_portable_runtime_text(item, root, plan) for item in evidence.reset_events],
        "stable_seconds": evidence.stable_seconds,
    }


def _portable_official_observations(official: OfficialControlResult | None, root: Path, plan: RuntimePlan | None) -> dict[str, object] | None:
    if official is None:
        return None
    runtime_log = official.runtime_log
    return {
        "observed_stages": list(runtime_log.observed_stages),
        "entity_evidence": _portable_entity_evidence(official.entity_evidence, root, plan),
        "round_evidence": _portable_round_evidence(official.round_evidence, root, plan),
        "warnings": [_portable_runtime_text(item, root, plan) for item in runtime_log.warnings],
        "fatal_errors": [_portable_diagnostic(item, root, plan) for item in official.diagnostics],
        "stable_seconds": official.process.stable_seconds,
    }


def _write_reports(result: RuntimeSmokeResult, plan: RuntimePlan | None) -> tuple[Path, Path, Path]:
    root = result.run_root
    runtime_log = result.runtime_log
    cleanup = result.cleanup
    compile_result = result.compile_result
    fresh_lin = tuple(sorted(path for path in root.rglob("*.lin") if path.is_file()))
    compile_payload = None
    if compile_result is not None:
        compile_payload = {
            "success": bool(getattr(compile_result, "success", False)),
            "stage": getattr(getattr(compile_result, "stage", None), "value", None),
            "return_code": getattr(compile_result, "return_code", None),
            "leak_policy": "reject_leaks",
            "fresh_lin_sidecars": [_portable_artifact_path(path, root) for path in fresh_lin],
            "accepted_bsp": _portable_artifact_path(getattr(compile_result, "output_bsp_path", None), root) if getattr(compile_result, "output_bsp_path", None) else None,
        }
    portable = {
        "schema": "terrain-generator-v2-runtime-smoke-3",
        "map_name": result.map_name,
        "success": result.success,
        "exit_code": result.exit_code,
        "runtime_level": int(result.level),
        "runtime_level_label": LEVEL_LABELS[result.level],
        "classification": result.classification,
        "staged_classifications": list(result.staged_classifications),
        "capability_note": "This is staged runtime evidence, not a playable, game-ready, production-ready, or multiplayer-ready claim.",
        "resolution": {
            "available": result.resolution.available,
            "selected_runtime": result.resolution.server_path.name if result.resolution.server_path else None,
            "launcher_mode": result.resolution.server_mode,
            "compiler": result.resolution.compiler_path.name if result.resolution.compiler_path else None,
            "compiler_launcher_mode": result.resolution.compiler_mode,
            "game_directory": "<configured local game directory>" if result.resolution.game_path else None,
            "official_package": result.resolution.official_package,
            "package_root": "<official server package>" if result.resolution.package_root else None,
            "vendor_launcher": "srcds_run" if result.resolution.vendor_launcher else None,
            "steamclient": "package steamclient.so" if result.resolution.steamclient_path else None,
            "evidence": list(result.resolution.evidence),
        },
        "plan": plan.portable(root) if plan else None,
        "compile": compile_payload,
        "artifact_digests": dict(result.artifact_digests),
        "entity_inventory": dict(result.entity_inventory),
        "observed_stages": list(runtime_log.observed_stages) if runtime_log else [],
        "stage_timestamps": list(runtime_log.stage_timestamps) if runtime_log else [],
        "stage_timestamp_basis": "combined captured stdout/stderr line ordinal, not wall-clock time",
        "fatal_errors": [_portable_diagnostic(item, root, plan) for item in result.diagnostics],
        "warnings": [_portable_runtime_text(item, root, plan) for item in result.warnings],
        "entity_messages": [_portable_runtime_text(item, root, plan) for item in (runtime_log.entity_messages if runtime_log else ())],
        "round_messages": [_portable_runtime_text(item, root, plan) for item in (runtime_log.round_messages if runtime_log else ())],
        "entity_verification": result.entity_evidence.verification if result.entity_evidence else "ENTITY INITIALIZATION NOT DIRECTLY OBSERVABLE",
        "expected_runtime_entity_inventory": dict(result.entity_evidence.expected_counts) if result.entity_evidence else dict(RUNTIME_ENTITY_COUNTS),
        "direct_runtime_entity_evidence": [_portable_runtime_text(item, root, plan) for item in (result.entity_evidence.direct_evidence if result.entity_evidence else ())],
        "runtime_entity_observed_counts": dict(result.entity_evidence.observed_counts) if result.entity_evidence else {},
        "resource_link_result": result.entity_evidence.resource_link_result if result.entity_evidence else "RESOURCE LINKS NOT DIRECTLY OBSERVABLE",
        "runtime_refinery_links": [list(item) for item in (result.entity_evidence.refinery_links if result.entity_evidence else ())],
        "round_state_result": result.round_evidence.result if result.round_evidence else "ROUND INITIALIZATION NOT VERIFIED",
        "round_evidence": _portable_round_evidence(result.round_evidence, root, plan),
        "official_observations": _portable_official_observations(result.official_control, root, plan),
        "warning_comparison": {key: [_portable_runtime_text(item, root, plan) for item in values] for key, values in result.warning_comparison},
        "official_generated_comparison": {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in result.runtime_comparison
        },
        "official_control": {
            "success": result.official_control.success,
            "classification": result.official_control.classification,
            "map_name": result.official_control.runtime_log.map_name,
            "status_verified": result.official_control.runtime_log.status_verified,
            "stable_seconds": result.official_control.process.stable_seconds,
            "reported_map": result.official_control.process.console_status.map_name if result.official_control.process.console_status else None,
            "reported_app_id": result.official_control.process.console_status.app_id if result.official_control.process.console_status else None,
            "discovered_commands": list(result.official_control.process.console_capabilities.commands),
            "discovered_cvars": list(result.official_control.process.console_capabilities.cvars),
            "commands_sent": list(result.official_control.process.commands_sent),
            "effective_safety": list(result.official_control.process.safety_history),
            "diagnostics": [_portable_diagnostic(item, root, plan) for item in result.official_control.diagnostics],
        } if result.official_control else None,
        "spawn_verification": "SPAWN BEHAVIOR VERIFIED" if result.level >= RuntimeLevel.SPAWN_VERIFIED else "SPAWN BEHAVIOR NOT TESTED",
        "resources_and_buildings": "Presence and links are inventoried; resource generation and building usability are not claimed.",
        "deployment": {
            "path": f"maps/{result.map_name}.bsp" if result.deployed_bsp_path else None,
            "sha256": result.deployed_bsp_digest,
            "source_unchanged": True if result.deployed_bsp_digest else None,
        },
        "game_configuration_unchanged": result.game_configuration_unchanged,
        "process": {
            "return_code": result.process.return_code if result.process else None,
            "timed_out": result.process.timed_out if result.process else False,
            "graceful_shutdown": result.process.graceful_shutdown if result.process else False,
            "forced_termination": result.process.forced_termination if result.process else False,
            "remaining_processes": list(result.process.remaining_processes) if result.process else [],
            "stdout": _portable_artifact_path(result.process.stdout_path, root) if result.process else None,
            "stderr": _portable_artifact_path(result.process.stderr_path, root) if result.process else None,
            "pty_console_control": result.process is not None and bool(result.plan and result.plan.pty_control),
            "commands_sent": list(result.process.commands_sent) if result.process else [],
            "effective_safety": list(result.process.safety_history) if result.process else [],
            "observer": result.process.observer if result.process else None,
            "discovered_commands": list(result.process.console_capabilities.commands) if result.process else [],
            "discovered_cvars": list(result.process.console_capabilities.cvars) if result.process else [],
            "diagnostic_evidence_lines": [_portable_runtime_text(item, root, plan) for item in (result.process.console_capabilities.evidence_lines if result.process else ())],
            "stable_seconds": result.process.stable_seconds if result.process else 0.0,
            "reported_server_name": result.process.console_status.server_name if result.process and result.process.console_status else None,
            "reported_protocol": result.process.console_status.protocol if result.process and result.process.console_status else None,
            "reported_map": result.process.console_status.map_name if result.process and result.process.console_status else None,
            "reported_app_id": result.process.console_status.app_id if result.process and result.process.console_status else None,
        },
        "cleanup": {
            "success": cleanup.success if cleanup else None,
            "removed": [_portable_artifact_path(path, root) for path in cleanup.removed_paths] if cleanup else [],
            "remaining": [f"maps/{result.map_name}.bsp" for _ in cleanup.remaining_paths] if cleanup else [],
            "kept_artifacts": [f"maps/{result.map_name}.bsp" for _ in cleanup.kept_paths] if cleanup else [],
        },
        "artifacts": {
            "terrain_source_vmf": "terrain_source.vmf",
            "starter_candidate_vmf": "starter_candidate.vmf",
            "compile_wrapper_vmf": "starter_compile_wrapper.vmf",
            "stdout": "stdout.log",
            "stderr": "stderr.log",
            "runtime_logs": "runtime_logs/",
        },
        "human_validation_required": True,
    }
    json_path = _write_text(root / "runtime-smoke-report.json", json.dumps(portable, indent=2, sort_keys=True) + "\n")
    markdown = [
        "# Empires runtime smoke report",
        "",
        f"- Map: `{result.map_name}`",
        f"- Result: **{result.classification}**",
        f"- Highest staged level: **{LEVEL_LABELS[result.level]}**",
        f"- Exit code: `{result.exit_code}`",
        "",
        "This report intentionally makes no playable, game-ready, production-ready, or multiplayer-ready claim.",
        "",
        "## Stages",
        "",
        *[f"- {item}" for item in result.staged_classifications],
        "",
        "## Runtime and compile",
        "",
        f"- Runtime: `{portable['resolution']['selected_runtime'] or 'not selected'}` ({portable['resolution']['launcher_mode']})",
        f"- Compiler: `{portable['resolution']['compiler'] or 'not selected'}` ({portable['resolution']['compiler_launcher_mode']})",
        f"- Official control: `{portable['official_control']['classification'] if portable['official_control'] else 'not required'}`",
        f"- Official/generated comparison: `{json.dumps(portable['official_generated_comparison'], sort_keys=True)}`",
        f"- Compile success: `{portable['compile']['success'] if portable['compile'] else 'not run'}`",
        f"- Leak policy: `{portable['compile']['leak_policy'] if portable['compile'] else 'not run'}`; fresh `.lin`: `{len(portable['compile']['fresh_lin_sidecars']) if portable['compile'] else 0}`",
        f"- Entity inventory: `{json.dumps(dict(result.entity_inventory), sort_keys=True)}`",
        "",
        "## Safety, shutdown, and cleanup",
        "",
        "- Dedicated server is preferred; full client fallback is not automatic.",
        "- Loopback/LAN, no-master, insecure VAC-free mode, unique port, shell-free arguments, and finite timeout are required by the plan.",
        f"- Shutdown: `{runtime_log.shutdown_result if runtime_log else 'not attempted'}`",
        f"- Cleanup: `{cleanup.success if cleanup else 'not run'}`",
        f"- Remaining deployed files: `{len(cleanup.remaining_paths) if cleanup else 0}`",
        f"- Game configuration unchanged: `{result.game_configuration_unchanged if result.game_configuration_unchanged is not None else 'not checked'}`",
        "",
        "## Evidence and limitations",
        "",
        "- `stdout.log`, `stderr.log`, and `runtime_logs/` retain raw evidence.",
        "- Official-package runs use the vendor `srcds_run`, package `steamclient.so`, isolated HOME, PTY `status`/`version`, live `cmdlist`/`cvarlist` discovery, and a twenty-second post-status stability window.",
        "- Runtime entity proof is separate from compile-time BSP inventory; unsupported mutation commands are never issued.",
        "- Spawn behavior is **SPAWN BEHAVIOR NOT TESTED** without direct player or bot evidence.",
        "- Resource generation, building usability, commander entry, vehicles, construction, and win conditions are outside this smoke.",
        "- Human/in-game validation remains required.",
        "",
        "## Diagnostics",
        "",
        *[f"- `{item.code}`: {item.message}" for item in result.diagnostics],
    ]
    markdown_path = _write_text(root / "runtime-smoke-report.md", "\n".join(markdown) + "\n")
    local_payload = {
        "portable_report": _portable_artifact_path(json_path, root),
        "configured_paths": {
            "server": os.fspath(result.resolution.server_path) if result.resolution.server_path else None,
            "game": os.fspath(result.resolution.game_path) if result.resolution.game_path else None,
            "maps": os.fspath(result.resolution.maps_path) if result.resolution.maps_path else None,
            "compiler": os.fspath(result.resolution.compiler_path) if result.resolution.compiler_path else None,
        },
        "full_command": list(plan.command) if plan else [],
        "diagnostics": [_jsonable_diagnostic(item) for item in result.diagnostics],
        "raw_log_evidence_paths": [os.fspath(path) for path in (runtime_log.raw_log_evidence_paths if runtime_log else ())],
    }
    local_path = _write_text(root / "runtime-smoke-local-diagnostics.json", json.dumps(local_payload, indent=2, sort_keys=True) + "\n")
    return json_path, markdown_path, local_path


def run_runtime_smoke(
    *,
    output: Path | None = None,
    timeout_seconds: float = 120.0,
    dry_run: bool = False,
    keep_artifacts: bool = False,
    server: Path | None = None,
    game: Path | None = None,
    compiler: Path | None = None,
    launcher: Sequence[str] | None = None,
    run_id: str | None = None,
    project_state: ProjectState | None = None,
) -> RuntimeSmokeResult:
    """Run one isolated PHA-D3 smoke, optionally using committed V2 state.

    The historical no-argument path retains its fixed regression fixture.
    ``project_state`` is the deployment-gate path and must contain the exact
    committed ``TerrainResult`` used for starter export.
    """

    resolution = discover_runtime(server=server, game=game, compiler=compiler, launcher=launcher)
    try:
        run_root = _make_run_root(output, resolution.game_path)
    except (OSError, ValueError) as error:
        fallback = Path(output or tempfile.gettempdir())
        diagnostic = RuntimeDiagnostic("harness_failure", str(error))
        return RuntimeSmokeResult(False, 2, RuntimeLevel.NOT_TESTED, "RUNTIME NOT TESTED", (), "", fallback, resolution, diagnostics=(diagnostic,))
    map_name = generate_map_name(short_commit=_git_short_commit(), run_id=run_id)
    diagnostics: list[RuntimeDiagnostic] = []
    if resolution.diagnostic:
        diagnostics.append(resolution.diagnostic)
    plan: RuntimePlan | None = None
    if resolution.available:
        try:
            plan = build_runtime_plan(resolution, map_name=map_name, run_root=run_root, timeout_seconds=timeout_seconds)
        except (OSError, ValueError, FileExistsError, PermissionError) as error:
            diagnostics.append(RuntimeDiagnostic("unsafe_configuration", str(error)))
    if dry_run or plan is None:
        result = RuntimeSmokeResult(
            success=dry_run and not diagnostics,
            exit_code=0 if dry_run and not diagnostics else 2,
            level=RuntimeLevel.NOT_TESTED,
            classification="RUNTIME NOT TESTED",
            staged_classifications=("configuration valid, no runtime launched",) if dry_run and not diagnostics else (),
            map_name=map_name,
            run_root=run_root,
            resolution=resolution,
            plan=plan,
            diagnostics=tuple(diagnostics),
        )
        paths = _write_reports(result, plan)
        return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})

    official_control: OfficialControlResult | None = None
    baseline_config = _snapshot_files(resolution.game_path)
    if resolution.official_package:
        try:
            official_control = _run_official_control(resolution, run_root=run_root, timeout_seconds=timeout_seconds)
        except (OSError, ValueError, FileExistsError, PermissionError) as error:
            diagnostics.append(RuntimeDiagnostic("official_control_failed", str(error)))
        if official_control is None or not official_control.success:
            if official_control is not None:
                diagnostics.extend(official_control.diagnostics)
            result = RuntimeSmokeResult(
                False,
                1,
                RuntimeLevel.NOT_TESTED,
                "OFFICIAL MAP LOAD FAILED",
                (),
                map_name,
                run_root,
                resolution,
                plan=plan,
                official_control=official_control,
                diagnostics=tuple(dict.fromkeys(diagnostics)),
                game_configuration_unchanged=baseline_config == _snapshot_files(resolution.game_path),
            )
            paths = _write_reports(result, plan)
            return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})

    try:
        committed_state, terrain, terrain_path, candidate_path, wrapper_path, expected_inventory, artifact_digests, _starter = _build_fixture(
            run_root,
            project_state=project_state,
        )
    except (OSError, ValueError) as error:  # fixture boundary turns into a structured harness result
        diagnostics.append(RuntimeDiagnostic("generated_map_failed", str(error)))
        result = RuntimeSmokeResult(False, 1, RuntimeLevel.NOT_TESTED, "RUNTIME LAUNCH FAILED", (), map_name, run_root, resolution, plan=plan, diagnostics=tuple(diagnostics))
        paths = _write_reports(result, plan)
        return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})
    compile_request = VBSPCompileRequest(
        input_vmf_path=wrapper_path,
        compiler_executable=resolution.compiler_path,
        game_path=resolution.game_path,
        launcher=resolution.compiler_launcher,
        timeout_seconds=timeout_seconds,
        working_directory=run_root,
        reject_leaks=True,
    )
    compile_result = VBSPCompileService().compile(compile_request)
    compile_log = run_root / "compiler-result.json"
    _write_text(
        compile_log,
        json.dumps(
            {
                "success": compile_result.success,
                "stage": compile_result.stage.value,
                "return_code": compile_result.return_code,
                "command": list(compile_result.command),
                "diagnostics": [_jsonable_diagnostic(RuntimeDiagnostic(item.code, item.message, item.severity.value)) for item in compile_result.diagnostics],
                "stdout": compile_result.stdout,
                "stderr": compile_result.stderr,
            },
            indent=2,
        )
        + "\n",
    )
    if not compile_result.success or compile_result.output_bsp_path is None:
        diagnostics.extend(RuntimeDiagnostic(item.code, item.message, item.severity.value) for item in compile_result.diagnostics)
        result = RuntimeSmokeResult(False, 1, RuntimeLevel.NOT_TESTED, "RUNTIME LAUNCH FAILED", (), map_name, run_root, resolution, plan=plan, compile_result=compile_result, diagnostics=tuple(diagnostics), entity_inventory=expected_inventory, artifact_digests=artifact_digests)
        paths = _write_reports(result, plan)
        return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})
    if tuple((path.name, _digest(path)) for path in (terrain_path, candidate_path, wrapper_path)) != artifact_digests:
        diagnostics.append(RuntimeDiagnostic("generated_artifact_changed", "terrain source VMF, starter VMF, or compile wrapper changed during compile"))
        result = RuntimeSmokeResult(False, 1, RuntimeLevel.NOT_TESTED, "RUNTIME LAUNCH FAILED", (), map_name, run_root, resolution, plan=plan, compile_result=compile_result, diagnostics=tuple(diagnostics), entity_inventory=expected_inventory, artifact_digests=artifact_digests)
        paths = _write_reports(result, plan)
        return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})
    inspection = inspect_bsp_entities(compile_result.output_bsp_path)
    diagnostics.extend(_validate_inventory(inspection))
    if diagnostics:
        result = RuntimeSmokeResult(False, 1, RuntimeLevel.NOT_TESTED, "MAP LOAD FAILED", (), map_name, run_root, resolution, plan=plan, compile_result=compile_result, bsp_inspection=inspection, diagnostics=tuple(diagnostics), entity_inventory=expected_inventory, artifact_digests=artifact_digests)
        paths = _write_reports(result, plan)
        return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})
    try:
        deployed, bsp_digest = deploy_bsp(compile_result.output_bsp_path, plan)
    except (OSError, RuntimeError, ValueError) as error:
        diagnostics.append(RuntimeDiagnostic("deployment_failed", str(error)))
        result = RuntimeSmokeResult(False, 1, RuntimeLevel.NOT_TESTED, "RUNTIME LAUNCH FAILED", (), map_name, run_root, resolution, plan=plan, compile_result=compile_result, bsp_inspection=inspection, diagnostics=tuple(diagnostics), entity_inventory=expected_inventory, artifact_digests=artifact_digests)
        paths = _write_reports(result, plan)
        return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})
    before_logs: dict[Path, tuple[int, int, str]] = {}
    for log_dir in (resolution.game_path / "logs", resolution.server_path.parent / "logs"):
        before_logs.update(_snapshot_logs(log_dir))
    before_ephemeral = _snapshot_ephemeral_files(plan)
    cleanup_complete = False

    def emergency_cleanup() -> None:
        nonlocal cleanup_complete
        if cleanup_complete:
            return
        cleanup_complete = True
        cleanup_deployment(plan, keep_artifacts=keep_artifacts)
        _cleanup_runtime_side_effects(plan, before_ephemeral=before_ephemeral, before_logs=before_logs)

    atexit.register(emergency_cleanup)
    try:
        process = run_bounded_process(plan, run_root=run_root, env=os.environ)
    except (OSError, ValueError) as error:
        diagnostics.append(RuntimeDiagnostic("runtime_launch_failed", str(error)))
        cleanup = cleanup_deployment(plan, keep_artifacts=keep_artifacts)
        cleanup_complete = True
        atexit.unregister(emergency_cleanup)
        diagnostics.extend(cleanup.diagnostics)
        diagnostics.extend(_cleanup_runtime_side_effects(plan, before_ephemeral=before_ephemeral, before_logs=before_logs))
        result = RuntimeSmokeResult(False, 2 if not cleanup.success else 1, RuntimeLevel.NOT_TESTED, "RUNTIME LAUNCH FAILED", (), map_name, run_root, resolution, plan=plan, compile_result=compile_result, bsp_inspection=inspection, cleanup=cleanup, diagnostics=tuple(diagnostics), entity_inventory=inspection.entity_counts, deployed_bsp_path=deployed, deployed_bsp_digest=bsp_digest, game_configuration_unchanged=baseline_config == _snapshot_files(resolution.game_path), artifact_digests=artifact_digests, official_control=official_control)
        paths = _write_reports(result, plan)
        return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})
    except BaseException:
        cleanup_deployment(plan, keep_artifacts=keep_artifacts)
        _cleanup_runtime_side_effects(plan, before_ephemeral=before_ephemeral, before_logs=before_logs)
        cleanup_complete = True
        atexit.unregister(emergency_cleanup)
        raise
    changed_logs = _collect_runtime_logs(plan, before_logs, run_root / "runtime_logs")
    combined = "[harness] process started\n" + "\n".join(process.lines)
    runtime_log = parse_runtime_log(combined, map_name=map_name, raw_log_evidence_paths=(process.stdout_path, process.stderr_path, *changed_logs), shutdown_result="graceful" if process.graceful_shutdown else "forced" if process.forced_termination else "not attempted")
    runtime_log = _apply_console_status(runtime_log, process, map_name=map_name)
    runtime_log = _enrich_runtime_log(runtime_log, process, expected_counts=expected_runtime_counts(inspection))
    if runtime_log.fatal_errors:
        diagnostics.extend(runtime_log.fatal_errors)
    diagnostics.extend(process.status_diagnostics)
    if process.timed_out:
        diagnostics.append(RuntimeDiagnostic("process_timeout", "runtime exceeded the finite timeout"))
    graceful_evidence = process.graceful_shutdown or "server_message: \"quit\"" in combined or "Server Quit" in combined
    if process.return_code not in (0, None) and not runtime_log.fatal_errors and not graceful_evidence:
        diagnostics.append(RuntimeDiagnostic("server_crash", f"runtime exited with return code {process.return_code}"))
    after_config = _snapshot_files(resolution.game_path)
    configuration_unchanged = baseline_config == after_config
    if not configuration_unchanged:
        diagnostics.append(RuntimeDiagnostic("game_configuration_changed", "runtime changed a gameinfo or cfg file"))
    cleanup = cleanup_deployment(plan, keep_artifacts=keep_artifacts)
    cleanup_complete = True
    atexit.unregister(emergency_cleanup)
    diagnostics.extend(cleanup.diagnostics)
    diagnostics.extend(_cleanup_runtime_side_effects(plan, before_ephemeral=before_ephemeral, before_logs=before_logs))
    if process.remaining_processes:
        diagnostics.append(RuntimeDiagnostic("child_process_remaining", f"remaining process IDs: {process.remaining_processes}"))
    level = runtime_log.highest_level
    if process.timed_out:
        level = RuntimeLevel.NOT_TESTED if level < RuntimeLevel.MAP_LOADED else level
    success = not diagnostics and cleanup.success and level >= RuntimeLevel.MAP_LOADED
    classification = _classify(level, diagnostics, dry_run=False)
    if process.timed_out:
        classification = "RUNTIME LAUNCH FAILED" if level < RuntimeLevel.MAP_LOADED else "MAP LOAD FAILED"
    staged = tuple(LEVEL_LABELS[item] for item in RuntimeLevel if item != RuntimeLevel.NOT_TESTED and item <= level)
    result = RuntimeSmokeResult(
        success,
        0 if success else 1,
        level,
        classification,
        staged,
        map_name,
        run_root,
        resolution,
        plan=plan,
        compile_result=compile_result,
        bsp_inspection=inspection,
        runtime_log=runtime_log,
        process=process,
        cleanup=cleanup,
        diagnostics=tuple(diagnostics),
        warnings=runtime_log.warnings,
        entity_inventory=inspection.entity_counts,
        deployed_bsp_path=deployed,
        deployed_bsp_digest=bsp_digest,
        game_configuration_unchanged=configuration_unchanged,
        official_control=official_control,
        entity_evidence=runtime_log.entity_evidence,
        round_evidence=runtime_log.round_evidence,
        warning_comparison=compare_runtime_observations(official_control, runtime_log),
        runtime_comparison=compare_runtime_results(official_control, runtime_log, process),
    )
    paths = _write_reports(result, plan)
    return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the optional bounded local Empires PHA-D3 runtime smoke")
    parser.add_argument("--dry-run", action="store_true", help="show and report the safe plan without compiling, deploying, or launching")
    parser.add_argument("--output", type=Path, help="external report/artifact directory")
    parser.add_argument("--timeout", type=float, default=120.0, help="finite runtime/compile timeout in seconds")
    parser.add_argument("--keep-artifacts", action="store_true", help="retain the uniquely deployed BSP for debugging")
    parser.add_argument("--server", type=Path, help="explicit dedicated server executable")
    parser.add_argument("--game", type=Path, help="explicit Empires game directory containing gameinfo.txt")
    parser.add_argument("--compiler", type=Path, help="explicit VBSP executable")
    parser.add_argument("--launcher", action="append", help="explicit launcher argument; repeat for each argument")
    parser.add_argument("--run-id", help="lowercase safe deterministic suffix for tests and reproducible reports")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.timeout <= 0.0 or not np.isfinite(args.timeout):
        print("Invalid --timeout: finite and greater than zero is required", file=sys.stderr)
        return 2
    try:
        result = run_runtime_smoke(
            output=args.output,
            timeout_seconds=args.timeout,
            dry_run=args.dry_run,
            keep_artifacts=args.keep_artifacts,
            server=args.server,
            game=args.game,
            compiler=args.compiler,
            launcher=args.launcher,
            run_id=args.run_id,
        )
    except (OSError, ValueError, FileExistsError, PermissionError) as error:
        print(f"Runtime smoke harness failure: {error}", file=sys.stderr)
        return 2
    print(f"Runtime smoke: {'PASS' if result.success else 'FAIL/NOT TESTED'}")
    print(f"Map: {result.map_name}")
    print(f"Highest verified level: {LEVEL_LABELS[result.level]}")
    print(f"Classification: {result.classification}")
    print(f"JSON report: {result.report_json or result.run_root / 'runtime-smoke-report.json'}")
    print(f"Markdown report: {result.report_markdown or result.run_root / 'runtime-smoke-report.md'}")
    if result.local_diagnostics:
        print(f"Local diagnostics: {result.local_diagnostics}")
    for item in result.diagnostics:
        print(f"{item.severity.upper()} {item.code}: {item.message}", file=sys.stderr)
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
