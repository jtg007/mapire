"""Console capability, entity/round evidence, and runtime log parsers."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
from typing import Sequence

from . import runtime_smoke_models as _models
from .runtime_smoke_models import (
    ConsoleCapabilities,
    ConsoleStatus,
    ENTITY_DUMP_COMMAND,
    ENTITY_EDICT_DUMP_COMMAND,
    ENTITY_INVENTORY_COMMAND,
    LEVEL_LABELS,
    OfficialControlResult,
    ProcessOutcome,
    RUNTIME_ENTITY_COUNTS,
    RoundRuntimeEvidence,
    RuntimeDiagnostic,
    RuntimeEntityEvidence,
    RuntimeLevel,
    RuntimeLogResult,
    UNSUPPORTED_ENTITY_COMMANDS,
    _CONSOLE_LISTING,
    _CVAR_PREFIXES,
    _ENTITY_MESSAGE,
    _FATAL_PATTERNS,
    _MAP_LOAD,
    _ROUND_MESSAGE,
    _ROUND_RESET_MESSAGE,
    _SPAWN_MESSAGE,
    _WARNING,
)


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
    if round_markers and not reset_events and stable_seconds >= _models._PTY_STABLE_SECONDS and has_be and has_nf:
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
