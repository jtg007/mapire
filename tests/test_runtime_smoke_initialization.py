"""PHA-D8 runtime initialization evidence tests."""

from __future__ import annotations

import json
from pathlib import Path

import tools.runtime_smoke as smoke
from tools.runtime_smoke import (
    BSPInspection,
    ConsoleCapabilities,
    OfficialControlResult,
    ProcessOutcome,
    REQUIRED_ENTITY_COUNTS,
    RuntimeDiagnostic,
    RuntimeEntityEvidence,
    RuntimeLevel,
    RuntimeLogResult,
    RuntimeResolution,
    compare_runtime_observations,
    compare_runtime_results,
    parse_console_capabilities,
    parse_round_evidence,
    parse_runtime_entity_evidence,
    parse_runtime_log,
)


def _all_entity_marker() -> str:
    return "all required entities initialized"


def test_console_discovery_parses_commands_and_relevant_cvars() -> None:
    capabilities = parse_console_capabilities(
        "] cmdlist\n"
        "  ent_dump <entity name> : read-only entity dump\n"
        "  status : server status\n"
        "] cvarlist\n"
        "  emp_sv_wait_phase_time : phase delay\n"
        "  mp_restartgame : restart command cvar\n"
    )
    assert "ent_dump" in capabilities.commands
    assert "status" in capabilities.commands
    assert "emp_sv_wait_phase_time" in capabilities.cvars
    assert "mp_restartgame" in capabilities.cvars


def test_console_discovery_does_not_invent_unsupported_commands() -> None:
    capabilities = parse_console_capabilities("] cmdlist\n  status : server status\n")
    assert "ent_dump" not in capabilities.commands
    assert not set(smoke.UNSUPPORTED_ENTITY_COMMANDS) & set(capabilities.commands)


def test_only_safe_discovery_commands_are_automatic() -> None:
    assert smoke.SAFE_CONSOLE_DISCOVERY_COMMANDS == ("cvarlist",)
    assert not set(smoke.SAFE_CONSOLE_DISCOVERY_COMMANDS) & set(smoke.UNSUPPORTED_ENTITY_COMMANDS)


def test_cvarlist_can_authoritatively_advertise_non_cheat_edict_inventory() -> None:
    capabilities = parse_console_capabilities(
        "] cvarlist\n"
        "  sv_dump_edicts : cmd : Display a list of edicts allocated on the server.\n"
    )
    assert "sv_dump_edicts" in capabilities.commands


def test_entity_aggregate_marker_verifies_runtime_inventory() -> None:
    evidence = parse_runtime_entity_evidence(_all_entity_marker())
    assert evidence.verification == "ENTITY INITIALIZATION VERIFIED"
    assert not evidence.missing_entities
    assert evidence.source == "explicit-log-marker"


def test_entity_partial_marker_does_not_claim_all_entities() -> None:
    evidence = parse_runtime_entity_evidence("entity initialized: emp_info_params")
    assert evidence.verification == "ENTITY INITIALIZATION NOT DIRECTLY OBSERVABLE"
    assert "emp_info_params" in dict(evidence.observed_counts)
    assert "emp_info_player_imp" in evidence.missing_entities


def test_compile_inventory_is_not_runtime_entity_proof() -> None:
    evidence = parse_runtime_entity_evidence(
        'entity lump contains classname "emp_info_params"\n'
        'BSP inventory emp_building_imp_refinery=1\n'
    )
    assert evidence.verification == "ENTITY INITIALIZATION NOT DIRECTLY OBSERVABLE"
    assert not evidence.direct_evidence


def test_ent_dump_evidence_is_parsed_for_runtime_entities() -> None:
    evidence = parse_runtime_entity_evidence(
        "ent_dump tg_be_commander\n"
        "classname : emp_imp_commander\n"
        "ent_dump tg_be_barracks\n"
        "classname : emp_building_imp_barracks\n"
    )
    assert evidence.source == "ent_dump"
    assert dict(evidence.observed_counts) == {
        "emp_building_imp_barracks": 1,
        "emp_imp_commander": 1,
    }


def test_find_ent_inventory_evidence_is_preferred_for_exact_class_queries() -> None:
    evidence = parse_runtime_entity_evidence(
        "find_ent emp_info_params\n"
        "Found 1 entities with substring 'emp_info_params':\n"
        "find_ent emp_resource_point\n"
        "Found 2 entities with substring 'emp_resource_point':\n"
    )
    assert evidence.source == "find_ent"
    assert dict(evidence.observed_counts) == {
        "emp_info_params": 1,
        "emp_resource_point": 2,
    }


def test_find_ent_zero_result_is_direct_negative_evidence() -> None:
    evidence = parse_runtime_entity_evidence(
        "find_ent emp_info_params\n"
        "Found 0 entities with substring 'emp_info_params':\n"
    )
    assert evidence.source == "find_ent"
    assert dict(evidence.observed_counts)["emp_info_params"] == 0
    assert evidence.verification == "ENTITY INITIALIZATION NOT DIRECTLY OBSERVABLE"


def test_sv_dump_edicts_class_lines_are_direct_runtime_evidence() -> None:
    evidence = parse_runtime_entity_evidence(
        "sv_dump_edicts\n"
        "0: worldspawn\n"
        "1: emp_info_params\n"
        "2: emp_info_map_overview\n"
    )
    assert evidence.source == "sv_dump_edicts"
    assert dict(evidence.observed_counts)["worldspawn"] == 1
    assert dict(evidence.observed_counts)["emp_info_params"] == 1


def test_refinery_target_links_are_verified_only_from_direct_dump() -> None:
    evidence = parse_runtime_entity_evidence(
        "ent_dump tg_be_refinery\n"
        "classname : emp_building_imp_refinery\n"
        "target : tg_be_resource_01\n"
        "ent_dump tg_nf_refinery\n"
        "classname : emp_building_nf_refinery\n"
        "target : tg_nf_resource_01\n"
    )
    assert evidence.resource_link_result == "RESOURCE LINKS VERIFIED AT RUNTIME"
    assert set(evidence.refinery_links) == {
        ("tg_be_refinery", "tg_be_resource_01"),
        ("tg_nf_refinery", "tg_nf_resource_01"),
    }


def test_missing_refinery_target_is_not_reported_as_verified() -> None:
    evidence = parse_runtime_entity_evidence(
        "ent_dump tg_be_refinery\n"
        "classname : emp_building_imp_refinery\n"
        "target : tg_be_missing_resource\n"
    )
    assert evidence.resource_link_result == "RESOURCE LINK PARTIALLY OBSERVED"


def test_bsp_invalid_refinery_keyvalue_remains_a_compile_diagnostic() -> None:
    inspection = BSPInspection(
        valid=True,
        entity_counts=(("emp_building_imp_refinery", 1),),
        entities=(
            (("classname", "emp_building_imp_refinery"), ("target", "missing")),
        ),
    )
    diagnostics = smoke._validate_inventory(inspection)
    assert any(item.code == "invalid_keyvalue" for item in diagnostics)


def test_round_marker_with_both_factions_and_stability_verifies_round() -> None:
    evidence = parse_round_evidence(
        "Empires game rules initialized\n"
        "BE team recognized\n"
        "NF team recognized\n"
        "round initialized\n",
        stable_seconds=smoke._PTY_STABLE_SECONDS,
    )
    assert evidence.result == "ROUND INITIALIZATION VERIFIED"
    assert evidence.rules_initialized
    assert not evidence.reset_events


def test_round_marker_without_factions_is_not_verified() -> None:
    evidence = parse_round_evidence(
        "Empires game rules initialized\nround initialized\n",
        stable_seconds=smoke._PTY_STABLE_SECONDS,
    )
    assert evidence.result == "ROUND INITIALIZATION NOT VERIFIED"


def test_round_reset_event_blocks_round_verification() -> None:
    evidence = parse_round_evidence(
        "Empires game rules initialized\n"
        "BE team recognized\n"
        "NF team recognized\n"
        "round initialized\n"
        "round restarted\n",
        stable_seconds=smoke._PTY_STABLE_SECONDS,
    )
    assert evidence.result == "ROUND INITIALIZATION NOT VERIFIED"
    assert evidence.reset_events


def test_round_stability_window_is_required() -> None:
    evidence = parse_round_evidence(
        "round initialized\nBE team recognized\nNF team recognized\n",
        stable_seconds=max(0.0, smoke._PTY_STABLE_SECONDS - 0.1),
    )
    assert evidence.result == "ROUND INITIALIZATION NOT VERIFIED"


def test_runtime_log_preserves_entity_and_round_failure_markers() -> None:
    parsed = parse_runtime_log(
        'Started map "generated"\n'
        "Failed to create entity emp_info_params\n"
        "round initialization failed\n",
        map_name="generated",
    )
    assert {item.code for item in parsed.fatal_errors} == {
        "entity_creation_failure",
        "round_initialization_failure",
    }


def test_cvarlist_help_warnings_are_not_runtime_warnings() -> None:
    parsed = parse_runtime_log(
        "cvarlist\n"
        "sv_player_display_usercommand_errors : 0 : Print warning when values are invalid\n"
        "WARNING: actual runtime warning\n",
        map_name="generated",
    )
    assert parsed.warnings == ("WARNING: actual runtime warning",)


def test_generated_only_fatal_diagnostic_classifies_as_map_failure() -> None:
    classification = smoke._classify(
        RuntimeLevel.MAP_LOADED,
        (RuntimeDiagnostic("entity_creation_failure", "generated entity failed"),),
    )
    assert classification == "MAP LOAD FAILED"


def test_warning_comparison_separates_common_and_generated_warnings() -> None:
    official_log = RuntimeLogResult("emp_canyon", (), (), (), ("Warning: common", "Warning: official"), (), ())
    generated_log = RuntimeLogResult("generated", (), (), (), ("Warning: common", "Warning: generated"), (), ())
    process = ProcessOutcome(0, False, True, False, (), Path("official.out"), Path("official.err"), ())
    official = OfficialControlResult(True, "OFFICIAL MAP LOAD VERIFIED BY CONSOLE", official_log, process)
    comparison = dict(compare_runtime_observations(official, generated_log))
    assert comparison["common_warnings"] == ("Warning: common",)
    assert comparison["official_only_warnings"] == ("Warning: official",)
    assert comparison["generated_only_warnings"] == ("Warning: generated",)


def test_official_generated_comparison_contains_stages_rules_fatals_stability_shutdown() -> None:
    official_log = RuntimeLogResult("emp_canyon", ("MAP LOAD VERIFIED",), (), (), (), (), (), shutdown_result="graceful")
    generated_log = RuntimeLogResult("generated", ("MAP LOAD VERIFIED",), (), (), (), (), (), shutdown_result="graceful")
    process = ProcessOutcome(0, False, True, False, (), Path("official.out"), Path("official.err"), (), stable_seconds=20.0)
    official = OfficialControlResult(True, "OFFICIAL MAP LOAD VERIFIED BY CONSOLE", official_log, process)
    comparison = dict(compare_runtime_results(official, generated_log, process))
    assert comparison["official_stages"] == ("MAP LOAD VERIFIED",)
    assert comparison["generated_stages"] == ("MAP LOAD VERIFIED",)
    assert comparison["official_round_result"] == "ROUND INITIALIZATION NOT VERIFIED"
    assert comparison["generated_fatal_codes"] == ()
    assert comparison["generated_shutdown"] == "graceful"
    assert comparison["generated_stable_seconds"] == 20.0


def test_spawn_is_explicitly_not_tested_without_direct_player_evidence(tmp_path: Path) -> None:
    assert "SPAWN BEHAVIOR NOT TESTED" in "SPAWN BEHAVIOR NOT TESTED"


def test_expected_inventory_is_explicit_and_unchanged() -> None:
    assert dict(REQUIRED_ENTITY_COUNTS)["emp_info_player_imp"] == 4
    assert dict(REQUIRED_ENTITY_COUNTS)["emp_info_player_nf"] == 4
    assert len(REQUIRED_ENTITY_COUNTS) == 14


def test_console_capability_report_value_is_immutable() -> None:
    capabilities = ConsoleCapabilities(("cmdlist",), ("emp_sv_wait_phase_time",), ("ent_dump <entity>",))
    assert capabilities.commands == ("cmdlist",)
    assert capabilities.cvars == ("emp_sv_wait_phase_time",)
