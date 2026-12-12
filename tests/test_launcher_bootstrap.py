"""Controlled subprocess acceptance tests for the V2 launcher bootstrap."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Mapping

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX terrain.sh bootstrap launcher tests require a Unix shell",
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = REPOSITORY_ROOT / "terrain.sh"
V2_REQUIREMENTS = REPOSITORY_ROOT / "config" / "requirements.txt"
V2_PROBE = REPOSITORY_ROOT / "tools" / "v2_environment.py"


FAKE_PYTHON = r'''#!/bin/sh
set -eu

state_file="${FAKE_STATE_FILE:?FAKE_STATE_FILE is required}"
event_log="${FAKE_EVENT_LOG:?FAKE_EVENT_LOG is required}"

state_value() {
    key="$1"
    sed -n "s/^${key}=//p" "$state_file" | head -n 1
}

state_has() {
    needle="$1"
    values=",$(state_value missing),"
    case "$values" in
        *,"$needle",*) return 0 ;;
        *) return 1 ;;
    esac
}

emit_import() {
    label="$1"
    import_name="$2"
    package_name="$3"
    version=""
    status="ok"
    detail=""
    if [ "$(state_value health)" = "broken" ] && state_has "$label"; then
        status="broken"
        detail="shared library or ABI failure while importing $import_name"
    elif state_has "$label"; then
        status="missing"
        detail="No module named '$import_name'"
    elif [ "$label" = "ui" ] && { state_has PySide6 || state_has PIL || state_has numpy || state_has srctools; }; then
        status="broken"
        detail="nested V2 dependency import failed"
    elif [ "$package_name" != "project module" ]; then
        version="99.0"
    fi
    printf 'import\t%s\t%s\t%s\t%s\t%s\n' "$label" "$import_name" "$package_name" "$status" "$version"
    if [ -n "$detail" ]; then
        printf 'detail\t%s\t%s\n' "$label" "$detail"
    fi
}

if [ "${1:-}" = "--version" ]; then
    printf 'Python %s\n' "$(state_value version)"
    exit 0
fi

if [ "${1:-}" = "-c" ]; then
    exit 0
fi

if [ "${1:-}" = "-m" ] && [ "${2:-}" = "tools.v2_environment" ]; then
    printf 'interpreter\t%s\n' "$0"
    printf 'python_version\t%s\n' "$(state_value version)"
    if [ "$(state_value compatible)" = "no" ]; then
        printf 'python_compatible\tno\n'
    else
        printf 'python_compatible\tyes\n'
    fi
    printf 'minimum_python\t3.11\n'
    emit_import PySide6 PySide6 PySide6
    emit_import PIL PIL Pillow
    emit_import numpy numpy numpy
    emit_import srctools srctools srctools
    emit_import ui ui 'project module'
    if [ "$(state_value health)" = "healthy" ]; then
        printf 'healthy\tyes\n'
    else
        printf 'healthy\tno\n'
    fi
    exit 0
fi

if [ "${1:-}" = "-m" ] && [ "${2:-}" = "venv" ]; then
    target="$3"
    mkdir -p "$target/bin"
    cp "$0" "$target/bin/python"
    chmod +x "$target/bin/python"
    if [ "$(state_value venv_mode)" = "no_ensurepip" ]; then
        printf 'venv-partial-fail %s\n' "$target" >> "$event_log"
        printf 'The virtual environment was not created successfully because ensurepip is not available. On Debian/Ubuntu systems, you need to install the python3-venv package.\n' >&2
        exit 1
    fi
    cp "$0" "$target/bin/pip"
    chmod +x "$target/bin/pip"
    printf 'venv %s\n' "$target" >> "$event_log"
    exit 0
fi

if [ "${1:-}" = "-m" ] && [ "${2:-}" = "ensurepip" ]; then
    printf 'ensurepip\n' >> "$event_log"
    if [ "$(state_value ensurepip_mode)" = "fail" ]; then
        printf 'No module named ensurepip\n' >&2
        exit 1
    fi
    sed -i 's/^installer=.*/installer=ok/' "$state_file"
    exit 0
fi

if [ "${1:-}" = "-m" ] && [ "${2:-}" = "pip" ]; then
    {
        printf 'pip'
        for argument in "$@"; do printf ' <%s>' "$argument"; done
        printf '\n'
    } >> "$event_log"
    if [ "$(state_value installer)" = "missing_pip" ]; then
        printf '%s: No module named pip\n' "$0" >&2
        exit 1
    fi
    if [ "$(state_value installer)" = "fail_long" ]; then
        i=0
        while [ "$i" -lt 25 ]; do
            printf 'Collecting package-%s==1.0.0 from https://example.invalid/simple/package-%s/\n' "$i" "$i"
            i=$((i + 1))
        done
        printf 'ERROR: FINAL_DIAGNOSTIC_AT_TAIL_OF_PIP_OUTPUT\n' >&2
        exit 1
    fi
    if [ "$(state_value installer)" = "fail" ]; then
        printf 'fake offline package index failure\n' >&2
        exit 42
    fi
    after_install="$(state_value after_install)"
    if [ -n "$after_install" ]; then
        sed -i "s/^health=.*/health=$after_install/" "$state_file"
    else
        sed -i 's/^health=.*/health=healthy/' "$state_file"
        sed -i 's/^missing=.*/missing=/' "$state_file"
    fi
    exit 0
fi

if [ "${1:-}" = "-m" ] && [ "${2:-}" = "ui" ]; then
    {
        printf 'run'
        for argument in "$@"; do printf ' <%s>' "$argument"; done
        printf '\n'
    } >> "$event_log"
    exit "$(state_value gui_exit)"
fi

if { [ "${1:-}" = "-B" ] && [ "${2:-}" = "-m" ] && [ "${3:-}" = "source.compiler" ]; } ||
   { [ "${1:-}" = "-m" ] && [ "${2:-}" = "source.compiler" ]; }; then
    {
        printf 'run'
        for argument in "$@"; do printf ' <%s>' "$argument"; done
        printf '\n'
    } >> "$event_log"
    for argument in "$@"; do
        if [ "$argument" = "--help" ] || [ "$argument" = "-h" ]; then
            printf 'usage: python -m source.compiler [OPTIONS] target\n'
            exit 0
        fi
    done
    for argument in "$@"; do
        if [ "$argument" = "--json" ]; then
            printf '{"success": true}\n'
            exit "$(state_value compile_exit)"
        fi
    done
    exit "$(state_value compile_exit)"
fi

printf 'unexpected fake-python invocation:'
for argument in "$@"; do printf ' <%s>' "$argument"; done
printf '\n' >&2
exit 97
'''


def _write_executable(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)
    return path


def _write_state(path: Path, values: Mapping[str, str]) -> None:
    path.write_text(
        "\n".join(f"{key}={value}" for key, value in values.items()) + "\n",
        encoding="utf-8",
    )


def _context(tmp_path: Path, *, values: Mapping[str, str], with_venv: bool = False) -> dict[str, Path | dict[str, str]]:
    root = tmp_path / "tester project with spaces"
    (root / "config").mkdir(parents=True)
    (root / "tools").mkdir()
    shutil.copy2(LAUNCHER, root / "terrain.sh")
    shutil.copy2(V2_REQUIREMENTS, root / "config" / "requirements.txt")
    shutil.copy2(V2_PROBE, root / "tools" / "v2_environment.py")

    fake_bin = root / "fake-bin"
    fake_bin.mkdir()
    fake_python = _write_executable(fake_bin / "python3", FAKE_PYTHON)
    state_file = root / "fake-state.txt"
    event_log = root / "events.log"
    _write_state(
        state_file,
        {
            "version": "3.14.7",
            "compatible": "yes",
            "health": "healthy",
            "missing": "",
            "installer": "ok",
            "venv_mode": "ok",
            "ensurepip_mode": "ok",
            "after_install": "",
            "gui_exit": "0",
            "compile_exit": "0",
            **values,
        },
    )
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}{os.pathsep}{env.get('PATH', '')}"
    env["FAKE_STATE_FILE"] = str(state_file)
    env["FAKE_EVENT_LOG"] = str(event_log)
    env["NO_COLOR"] = "1"

    if with_venv:
        venv_python = root / "venv" / "bin" / "python"
        venv_python.parent.mkdir(parents=True)
        shutil.copy2(fake_python, venv_python)
        venv_python.chmod(0o755)
        sentinel = root / "venv" / "keep-me.txt"
        sentinel.write_text("existing environment", encoding="utf-8")
    return {
        "root": root,
        "state": state_file,
        "events": event_log,
        "env": env,
        "venv": root / "venv",
    }


def _run(context: Mapping[str, object], *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(Path(context["root"]) / "terrain.sh"), *arguments],
        cwd=context["root"],
        env=context["env"],  # type: ignore[arg-type]
        text=True,
        capture_output=True,
        check=False,
    )


def _events(context: Mapping[str, object]) -> str:
    event_path = Path(context["events"])
    return event_path.read_text(encoding="utf-8") if event_path.exists() else ""


def test_help_and_invalid_option_are_noninteractive() -> None:
    help_result = subprocess.run(["bash", str(LAUNCHER), "--help"], text=True, capture_output=True, check=False)
    assert help_result.returncode == 0
    assert "--doctor" in help_result.stdout
    assert "--setup-v2" in help_result.stdout

    invalid_result = subprocess.run(
        ["bash", str(LAUNCHER), "--does-not-exist"], text=True, capture_output=True, check=False
    )
    assert invalid_result.returncode != 0
    assert "Unknown option" in invalid_result.stdout
    assert "reinstall" not in invalid_result.stdout.lower()


def test_doctor_healthy_environment_reports_interpreter_imports_and_is_read_only(tmp_path: Path) -> None:
    context = _context(tmp_path, values={}, with_venv=True)
    launcher_bytes = (Path(context["root"]) / "terrain.sh").read_bytes()
    requirements_bytes = (Path(context["root"]) / "config" / "requirements.txt").read_bytes()

    result = _run(context, "--doctor")

    assert result.returncode == 0
    assert str(Path(context["venv"]) / "bin" / "python") in result.stdout
    assert "Python 3.14.7" in result.stdout
    assert "Python 3.11+" in result.stdout
    assert "PySide6: OK" in result.stdout
    assert "PIL: OK (package: Pillow" in result.stdout
    assert "numpy: OK" in result.stdout
    assert "srctools: OK (package: srctools" in result.stdout
    assert "ui: OK" in result.stdout
    assert "Environment is healthy" in result.stdout
    assert _events(context) == ""
    assert (Path(context["root"]) / "terrain.sh").read_bytes() == launcher_bytes
    assert (Path(context["root"]) / "config" / "requirements.txt").read_bytes() == requirements_bytes


@pytest.mark.parametrize(
    ("missing", "expected"),
    [
        ("PySide6", "PySide6: MISSING (package: PySide6"),
        ("PIL", "PIL: MISSING (package: Pillow"),
        ("numpy", "numpy: MISSING (package: numpy"),
        ("srctools", "srctools: MISSING (package: srctools"),
    ],
)
def test_doctor_reports_exact_missing_runtime_modules(tmp_path: Path, missing: str, expected: str) -> None:
    context = _context(tmp_path, values={"health": "missing", "missing": missing}, with_venv=True)

    result = _run(context, "--doctor")

    assert result.returncode != 0
    assert expected in result.stdout
    assert "Environment requires repair" in result.stdout
    assert "./terrain.sh --repair-v2" in result.stdout
    assert _events(context) == ""


def test_doctor_lists_several_missing_modules_and_broken_imports_separately(tmp_path: Path) -> None:
    missing_context = _context(
        tmp_path / "missing",
        values={"health": "missing", "missing": "PySide6,PIL,numpy"},
        with_venv=True,
    )
    missing_result = _run(missing_context, "--doctor")
    assert missing_result.returncode != 0
    for line in ("PySide6: MISSING", "PIL: MISSING", "numpy: MISSING"):
        assert line in missing_result.stdout

    broken_context = _context(
        tmp_path / "broken",
        values={"health": "broken", "missing": "PIL"},
        with_venv=True,
    )
    broken_result = _run(broken_context, "--doctor")
    assert broken_result.returncode != 0
    assert "PIL: BROKEN" in broken_result.stdout
    assert "import failed: shared library or ABI failure" in broken_result.stdout
    assert "PIL: MISSING" not in broken_result.stdout


def test_doctor_reports_incompatible_python_below_3_11(tmp_path: Path) -> None:
    context = _context(
        tmp_path,
        values={"version": "3.10.14", "compatible": "no", "health": "unhealthy"},
        with_venv=True,
    )

    result = _run(context, "--doctor")

    assert result.returncode != 0
    assert "Python 3.10.14" in result.stdout
    assert "incompatible (the repository requires Python 3.11+)" in result.stdout
    assert "requires Python 3.11+" in result.stdout
    assert "./terrain.sh --recreate-v2" in result.stdout
    assert _events(context) == ""


def test_missing_environment_is_reported_without_mutation_or_hidden_global_fallback(tmp_path: Path) -> None:
    context = _context(tmp_path, values={}, with_venv=False)

    result = _run(context, "--doctor")

    assert result.returncode != 0
    assert "state: missing" in result.stdout
    assert str(Path(context["venv"]) / "bin" / "python") in result.stdout
    assert "Bootstrap interpreter (setup only):" in result.stdout
    assert "Project environment is missing" in result.stdout
    assert "./terrain.sh --setup-v2" in result.stdout
    assert not Path(context["venv"]).exists()
    assert _events(context) == ""


def test_missing_optional_compiler_tools_do_not_block_healthy_v2(tmp_path: Path) -> None:
    context = _context(tmp_path, values={}, with_venv=True)
    tool_bin = Path(context["root"]) / "tools-only-bin"
    tool_bin.mkdir()
    for command_name in ("bash", "dirname", "sed", "head", "tr", "cut"):
        command_path = shutil.which(command_name)
        assert command_path is not None
        (tool_bin / command_name).symlink_to(command_path)
    environment = context["env"]
    assert isinstance(environment, dict)
    environment["PATH"] = os.pathsep.join(
        (str(Path(context["root"]) / "fake-bin"), str(tool_bin))
    )

    result = _run(context, "--doctor")

    assert result.returncode == 0
    assert "Wine: not detected" in result.stdout
    assert "VBSP: not configured" in result.stdout
    assert "Environment is healthy" in result.stdout


def test_unhealthy_gui_refuses_without_running_gui_and_shows_repair(tmp_path: Path) -> None:
    context = _context(tmp_path, values={"health": "missing", "missing": "PySide6,numpy"}, with_venv=True)

    result = _run(context, "--gui")

    assert result.returncode != 0
    assert "V2 launch blocked" in result.stdout
    assert "PySide6: MISSING" in result.stdout
    assert "numpy: MISSING" in result.stdout
    assert "./terrain.sh --repair-v2" in result.stdout
    assert _events(context) == ""


def test_setup_creates_environment_installs_authoritative_requirements_and_health_checks(tmp_path: Path) -> None:
    context = _context(tmp_path, values={"health": "missing", "missing": "PySide6,PIL,numpy"}, with_venv=False)

    result = _run(context, "--setup-v2")

    assert result.returncode == 0
    assert Path(context["venv"]).is_dir()
    assert "Creating project environment with:" in result.stdout
    assert "V2 setup completed successfully" in result.stdout
    events = _events(context)
    assert "venv " in events
    assert "pip <-m> <pip>" in events
    assert f"<-r> <{Path(context['root']) / 'config' / 'requirements.txt'}>" in events
    assert "Environment is healthy" in result.stdout


def test_repair_retains_existing_environment_and_runs_final_health_check(tmp_path: Path) -> None:
    context = _context(tmp_path, values={"health": "missing", "missing": "PIL"}, with_venv=True)
    sentinel = Path(context["venv"]) / "keep-me.txt"

    result = _run(context, "--repair-v2")

    assert result.returncode == 0
    assert sentinel.exists()
    assert "Repairing the existing project environment in place" in result.stdout
    assert "V2 repair completed successfully" in result.stdout
    assert "Environment is healthy" in result.stdout
    assert "pip <-m> <pip>" in _events(context)


def test_failed_installer_retains_environment_and_reports_retry_without_traceback(tmp_path: Path) -> None:
    context = _context(
        tmp_path,
        values={"health": "missing", "missing": "numpy", "installer": "fail"},
        with_venv=True,
    )

    result = _run(context, "--repair-v2")

    assert result.returncode != 0
    assert Path(context["venv"]).exists()
    assert "V2 dependency installation failed" in result.stdout
    assert "Traceback" not in result.stdout
    assert "repository files were not modified" in result.stdout
    assert "./terrain.sh --repair-v2" in result.stdout
    assert "/path/to/python -m ui" in result.stdout


def test_failed_final_health_check_prevents_launch(tmp_path: Path) -> None:
    context = _context(
        tmp_path,
        values={"health": "missing", "missing": "numpy", "after_install": "missing"},
        with_venv=True,
    )

    result = _run(context, "--repair-v2")

    assert result.returncode != 0
    assert "Repair finished without a healthy V2 environment" in result.stdout
    assert not any(
        line == "run" or line.startswith("run ")
        for line in _events(context).splitlines()
    )


def test_explicit_recreate_is_the_only_destructive_environment_action(tmp_path: Path) -> None:
    context = _context(tmp_path, values={"health": "missing", "missing": "PIL"}, with_venv=True)
    sentinel = Path(context["venv"]) / "keep-me.txt"

    doctor_result = _run(context, "--doctor")
    repair_result = _run(context, "--repair-v2")

    assert doctor_result.returncode != 0
    assert repair_result.returncode == 0
    assert sentinel.exists()
    assert "Explicitly replacing project environment" not in doctor_result.stdout + repair_result.stdout


def test_explicit_recreate_replaces_environment_only_when_requested(tmp_path: Path) -> None:
    context = _context(tmp_path, values={"health": "missing", "missing": "PIL"}, with_venv=True)
    sentinel = Path(context["venv"]) / "keep-me.txt"

    result = _run(context, "--recreate-v2")

    assert result.returncode == 0
    assert "Explicitly replacing project environment" in result.stdout
    assert not sentinel.exists()
    assert Path(context["venv"]).is_dir()
    assert "V2 setup completed successfully" in result.stdout


def test_healthy_gui_and_default_launch_use_project_python_and_same_v2_entrypoint(tmp_path: Path) -> None:
    gui_context = _context(tmp_path / "gui", values={}, with_venv=True)
    gui_result = _run(gui_context, "--gui")
    assert gui_result.returncode == 0
    assert "Selected interpreter:" in gui_result.stdout
    assert "Starting Mapire application" in gui_result.stdout
    assert "run <-m> <ui>" in _events(gui_context)

    default_context = _context(tmp_path / "default", values={}, with_venv=True)
    default_result = _run(default_context)
    assert default_result.returncode == 0
    assert "run <-m> <ui>" in _events(default_context)


def test_runtime_dependency_source_contains_only_actual_v2_packages() -> None:
    requirements = {
        line.strip()
        for line in V2_REQUIREMENTS.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert requirements == {"Pillow>=10.0", "numpy>=1.26", "PySide6>=6.6", "srctools>=2.7.0"}
    assert "worldengine" not in V2_REQUIREMENTS.read_text(encoding="utf-8")
    assert "vmflib" not in V2_REQUIREMENTS.read_text(encoding="utf-8")
    assert "pyqtgraph" not in V2_REQUIREMENTS.read_text(encoding="utf-8")
    assert "RUNTIME_IMPORTS" in V2_PROBE.read_text(encoding="utf-8")
    from tools.v2_environment import MIN_PYTHON, RUNTIME_IMPORTS

    assert MIN_PYTHON == (3, 11)
    assert set(RUNTIME_IMPORTS) == {"PySide6", "PIL", "numpy", "srctools", "ui"}


def test_compile_forwards_help_arguments_and_json_cleanly_to_source_compiler(tmp_path: Path) -> None:
    help_ctx = _context(tmp_path / "help", values={}, with_venv=True)
    help_res = _run(help_ctx, "--compile", "--help")
    assert help_res.returncode == 0
    assert "usage: python -m source.compiler" in help_res.stdout
    assert "run <-B> <-m> <source.compiler> <--help>" in _events(help_ctx)

    args_ctx = _context(tmp_path / "args", values={}, with_venv=True)
    args_res = _run(
        args_ctx,
        "--compile",
        "maps with spaces/my map.vmf",
        "--vbsp-only",
        "--profile",
        "fast_draft",
        "--baseline-vmf",
        "maps with spaces/base map.vmf",
    )
    assert args_res.returncode == 0
    assert (
        "run <-B> <-m> <source.compiler> <maps with spaces/my map.vmf> "
        "<--vbsp-only> <--profile> <fast_draft> <--baseline-vmf> <maps with spaces/base map.vmf>"
    ) in _events(args_ctx)

    json_ctx = _context(tmp_path / "json", values={}, with_venv=True)
    json_res = _run(json_ctx, "--compile", "maps/sample.vmf", "--json")
    assert json_res.returncode == 0
    assert "Selected interpreter:" not in json_res.stdout
    assert json_res.stdout.strip() == '{"success": true}'


def test_compile_propagates_exit_codes_and_blocks_unhealthy_environment(tmp_path: Path) -> None:
    fail_ctx = _context(tmp_path / "fail", values={"compile_exit": "2"}, with_venv=True)
    fail_res = _run(fail_ctx, "--compile", "missing.vmf")
    assert fail_res.returncode == 2
    assert "run <-B> <-m> <source.compiler> <missing.vmf>" in _events(fail_ctx)

    unhealthy_ctx = _context(
        tmp_path / "unhealthy",
        values={"health": "missing", "missing": "srctools"},
        with_venv=True,
    )
    blocked_res = _run(unhealthy_ctx, "--compile", "--help")
    assert blocked_res.returncode != 0
    assert "V2 launch blocked" in blocked_res.stdout
    assert "srctools: MISSING" in blocked_res.stdout
    assert _events(unhealthy_ctx) == ""


def test_documented_v2_entrypoints_are_explicit() -> None:
    root_readme = (REPOSITORY_ROOT / "README.md").read_text(encoding="utf-8")
    launcher_text = LAUNCHER.read_text(encoding="utf-8")
    ps1_text = (REPOSITORY_ROOT / "terrain.ps1").read_text(encoding="utf-8")
    assert "python -m ui" in root_readme
    assert "./terrain.sh --doctor" in root_readme
    assert "./terrain.sh --setup-v2" in root_readme
    assert "./terrain.sh --repair-v2" in root_readme
    assert "-m source.compiler" in launcher_text
    assert "tools/compile_vmf.py" not in launcher_text
    assert "tools/terrain_generator.py" not in launcher_text
    assert "tools/generate_organic_vmf.py" not in launcher_text
    assert "[switch]$Compile" in ps1_text
    assert "-m source.compiler" in ps1_text
    assert "tools/compile_vmf.py" not in ps1_text


def test_setup_cleans_up_partial_venv_and_reports_mint_hint_when_ensurepip_unavailable(tmp_path: Path) -> None:
    context = _context(
        tmp_path,
        values={"version": "3.12.3", "health": "missing", "missing": "PySide6", "venv_mode": "no_ensurepip"},
        with_venv=False,
    )
    # Isolate PATH so host `uv` (if installed on the developer machine) cannot mask python3-venv handling.
    tool_bin = Path(context["root"]) / "minimal-tools"
    tool_bin.mkdir()
    for cmd in ("bash", "dirname", "sed", "head", "tr", "cut", "rm", "mkdir", "cp", "chmod", "cat", "mktemp"):
        resolved = shutil.which(cmd)
        assert resolved is not None
        (tool_bin / cmd).symlink_to(resolved)
    env = context["env"]
    assert isinstance(env, dict)
    env["PATH"] = os.pathsep.join((str(Path(context["root"]) / "fake-bin"), str(tool_bin)))

    result = _run(context, "--setup-v2")

    assert result.returncode != 0
    assert not Path(context["venv"]).exists(), "half-created venv without pip must be cleaned up"
    assert "sudo apt update && sudo apt install python3.12-venv" in result.stdout
    assert "AppImage" in result.stdout
    assert "Project environment creation failed" in result.stdout


def test_setup_bootstraps_missing_pip_via_ensurepip_inside_existing_venv(tmp_path: Path) -> None:
    context = _context(
        tmp_path,
        values={"version": "3.12.3", "health": "missing", "missing": "PySide6", "installer": "missing_pip"},
        with_venv=True,
    )

    result = _run(context, "--setup-v2")

    assert result.returncode == 0
    assert "attempting to bootstrap pip via ensurepip" in result.stdout
    assert "V2 setup completed successfully" in result.stdout
    events = _events(context)
    assert "ensurepip\n" in events
    assert events.count("pip <-m> <pip>") == 2


def test_setup_selects_compatible_versioned_python_and_rejects_old_only_python(tmp_path: Path) -> None:
    def _isolated_tools(root: Path) -> Path:
        tool_bin = root / "minimal-tools"
        tool_bin.mkdir()
        for cmd in ("bash", "dirname", "sed", "head", "tr", "cut", "rm", "mkdir", "cp", "chmod", "cat", "mktemp"):
            resolved = shutil.which(cmd)
            assert resolved is not None
            (tool_bin / cmd).symlink_to(resolved)
        return tool_bin

    # 1) When python3 is 3.10.12 but python3.12 is present, --setup-v2 automatically chooses python3.12.
    ctx_fallback = _context(
        tmp_path / "fallback",
        values={"version": "3.12.3", "health": "missing", "missing": "PySide6"},
        with_venv=False,
    )
    fake_bin = Path(ctx_fallback["root"]) / "fake-bin"
    shutil.copy2(fake_bin / "python3", fake_bin / "python3.12")
    _write_executable(
        fake_bin / "python3",
        "#!/bin/sh\nif [ \"${1:-}\" = \"--version\" ]; then echo 'Python 3.10.12'; exit 0; fi\nexit 99\n",
    )
    fb_env = ctx_fallback["env"]
    assert isinstance(fb_env, dict)
    fb_env["PATH"] = os.pathsep.join((str(fake_bin), str(_isolated_tools(Path(ctx_fallback["root"])))))
    res_fallback = _run(ctx_fallback, "--setup-v2")
    assert res_fallback.returncode == 0
    assert "python3.12" in res_fallback.stdout
    assert "V2 setup completed successfully" in res_fallback.stdout

    # 2) When ONLY an older python3 (< 3.11) exists on PATH, --setup-v2 fails fast without creating a broken venv.
    ctx_old = _context(
        tmp_path / "old_only",
        values={"version": "3.10.12", "compatible": "no", "health": "unhealthy"},
        with_venv=False,
    )
    env = ctx_old["env"]
    assert isinstance(env, dict)
    env["PATH"] = os.pathsep.join(
        (str(Path(ctx_old["root"]) / "fake-bin"), str(_isolated_tools(Path(ctx_old["root"]))))
    )

    res_old = _run(ctx_old, "--setup-v2")
    assert res_old.returncode != 0
    assert "Bootstrap interpreter is too old" in res_old.stdout
    assert "requires Python 3.11+" in res_old.stdout
    assert not Path(ctx_old["venv"]).exists()


def test_recreate_when_missing_runs_setup_cleanly_and_failed_pip_shows_tail(tmp_path: Path) -> None:
    ctx_missing = _context(
        tmp_path / "recreate_missing",
        values={"health": "missing", "missing": "PIL"},
        with_venv=False,
    )
    res_recreate = _run(ctx_missing, "--recreate-v2")
    assert res_recreate.returncode == 0
    assert "V2 setup completed successfully" in res_recreate.stdout

    ctx_tail = _context(
        tmp_path / "pip_tail",
        values={"health": "missing", "missing": "PySide6", "installer": "fail_long"},
        with_venv=True,
    )
    res_tail = _run(ctx_tail, "--repair-v2")
    assert res_tail.returncode != 0
    assert "FINAL_DIAGNOSTIC_AT_TAIL_OF_PIP_OUTPUT" in res_tail.stdout
