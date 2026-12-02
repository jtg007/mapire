"""Focused contract tests for the archive-based synthetic tester reporting layer."""

from __future__ import annotations

import json
from pathlib import Path

from tools.synthetic_tester import (
    DISCLAIMER,
    REPORT_FORMAT,
    REPORT_VERSION,
    SyntheticArtifact,
    SyntheticFailureResult,
    SyntheticIssueClassification,
    SyntheticLifecycleObservation,
    SyntheticRandomCaseResult,
    SyntheticRepairResult,
    SyntheticRealVBSPResult,
    SyntheticTestStatus,
    SyntheticTesterRunResult,
    SyntheticTesterScenario,
    SyntheticTesterScenarioResult,
    SyntheticTesterStepResult,
    validate_report,
    write_reports,
    _recommendation,
    _portable_result,
    random_case_configurations,
)


def _result() -> SyntheticTesterRunResult:
    scenario = SyntheticTesterScenario("quick-flat", "Clean tester", "public workflow", True)
    step = SyntheticTesterStepResult("generate", SyntheticTestStatus.PASS, 0.1, "generated")
    return SyntheticTesterRunResult(
        "0.2.0-rc1",
        "ea05248",
        (SyntheticTesterScenarioResult(scenario, (step,), SyntheticTestStatus.PASS),),
        "2026-08-28T12:00:00Z",
        "2026-08-28T12:00:01Z",
        (SyntheticArtifact("minimap_png", "artifacts/quick-flat/minimap.png", 3, "a" * 64, "quick-flat", "current", True),),
        "AUTOMATED_RC_PASS",
        "prepared_release_archive",
        12345,
    )


def test_report_is_versioned_portable_and_explicitly_synthetic(tmp_path: Path) -> None:
    json_path, markdown_path = write_reports(_result(), tmp_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["format"] == REPORT_FORMAT
    assert payload["schema_version"] == REPORT_VERSION
    assert payload["synthetic_tester_result"] is True
    assert payload["disclaimer"] == DISCLAIMER
    assert payload["artifacts"][0]["relative_path"] == "artifacts/quick-flat/minimap.png"
    assert "/home/" not in json_path.read_text(encoding="utf-8")
    assert DISCLAIMER in markdown_path.read_text(encoding="utf-8")


def test_report_validator_rejects_missing_disclaimer_and_developer_path() -> None:
    payload = {
        "format": REPORT_FORMAT,
        "schema_version": REPORT_VERSION,
        "synthetic_tester_result": True,
        "release": {},
        "host": {},
        "scenarios": [],
        "overall_result": "HARNESS_INCONCLUSIVE",
        "disclaimer": "missing",
    }
    try:
        validate_report(payload)
    except ValueError as error:
        assert "disclaimer" in str(error)
    else:
        raise AssertionError("missing disclaimer was accepted")
    payload["disclaimer"] = DISCLAIMER
    payload["host"] = {"path": "/home/developer/private"}
    try:
        validate_report(payload)
    except ValueError as error:
        assert "absolute path" in str(error)
    else:
        raise AssertionError("developer path was accepted")


def test_random_case_configurations_are_seeded_and_publicly_bounded() -> None:
    first = random_case_configurations(20, 12345)
    second = random_case_configurations(20, 12345)
    assert first == second
    assert first != random_case_configurations(20, 12346)
    assert {case["style"] for case in first} <= {"FLAT", "CANYON", "HILLS"}
    assert all(128 <= case["minimap_width_px"] <= 192 for case in first)
    assert all(96 <= case["minimap_height_px"] <= 160 for case in first)
    assert all(case["terrain_height_hu"] in {32.0, 64.0, 128.0, 192.0} for case in first)


def test_random_case_configuration_rejects_unbounded_inputs() -> None:
    for count, seed in ((0, 1), (101, 1), (True, 1), (1, True), (1, "123")):
        try:
            random_case_configurations(count, seed)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid random configuration was accepted")


def test_recommendation_distinguishes_optional_gap_failure_and_harness() -> None:
    required = SyntheticTesterScenario("required", "persona", "test", True)
    optional = SyntheticTesterScenario("optional", "persona", "test", False)
    passed = SyntheticTesterScenarioResult(required, (), SyntheticTestStatus.PASS)
    not_tested = SyntheticRealVBSPResult(
        True,
        SyntheticTestStatus.NOT_TESTED,
        SyntheticIssueClassification.OPTIONAL_TOOL_UNAVAILABLE,
        None,
        None,
        None,
        None,
        "not available",
    )
    assert _recommendation((passed, SyntheticTesterScenarioResult(optional, (), SyntheticTestStatus.NOT_TESTED)), not_tested) == "AUTOMATED_RC_PASS_WITH_OPTIONAL_GAPS"
    failed = SyntheticTesterScenarioResult(required, (), SyntheticTestStatus.FAIL)
    assert _recommendation((failed,), None) == "AUTOMATED_RC_FAIL"
    harness = SyntheticTesterScenarioResult(required, (), SyntheticTestStatus.HARNESS_ERROR)
    assert _recommendation((harness,), None) == "HARNESS_INCONCLUSIVE"


def test_portable_result_contains_reliability_sections_without_absolute_paths() -> None:
    result = _result()
    result = SyntheticTesterRunResult(
        **{
            **result.__dict__,
            "command_options": ("--random-cases", "20", "--seed", "12345"),
            "repeat_count": 10,
            "random_case_count": 20,
            "repair_results": (
                SyntheticRepairResult(
                    "successful-repair", SyntheticTestStatus.PASS, None, "/home/private/venv", "/home/private/venv", True,
                    "/run/media/private/config/requirements.txt", "healthy", True, "ok", (Path("/tmp/repair.log"),),
                ),
            ),
            "failure_matrix": (
                SyntheticFailureResult("compiler-timeout", "compiler timeout", SyntheticTestStatus.PASS, None, "ok", True, True, True, True, True),
            ),
            "lifecycle_observations": (
                SyntheticLifecycleObservation("generate", {}, {}, rss_before_kb=100, rss_after_kb=101),
            ),
            "randomized_cases": (
                SyntheticRandomCaseResult(1, 12345, {"style": "HILLS"}, "a", "b", "c", "d", "e", 0.1, None, SyntheticTestStatus.PASS, "--random-cases 1 --seed 12345"),
            ),
            "real_vbsp": SyntheticRealVBSPResult(False, SyntheticTestStatus.NOT_TESTED, SyntheticIssueClassification.OPTIONAL_TOOL_UNAVAILABLE, None, None, None, None, "not requested"),
        }
    )
    portable = _portable_result(result)
    assert portable["command_options"] == ["--random-cases", "20", "--seed", "12345"]
    assert portable["repair_results"][0]["environment_retained"] is True
    assert portable["failure_matrix"][0]["failure_id"] == "compiler-timeout"
    assert portable["randomized_cases"][0]["root_seed"] == 12345
    rendered = json.dumps(portable)
    assert "/home/" not in rendered
    assert "/run/media/" not in rendered
