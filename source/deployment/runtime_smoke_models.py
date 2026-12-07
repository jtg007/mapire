"""Data models, constants, and portable-redaction helpers for Empires runtime smoke."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import os
from pathlib import Path
import re
from typing import Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]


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
