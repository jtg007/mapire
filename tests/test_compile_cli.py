"""Offline mock-toolchain tests for ``python -m source.compiler`` CLI, staging, pakfile, delta, and Windows/Linux parity."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import zipfile

import pytest

from core import Base, Faction, GridSampling, Point2D, ProjectState, Route, RouteEndpoint, RouteType, TerrainSettings, TerrainStyle, generate_terrain, save_project
from source.compile_job_runner import PreparedCompileJob, execute_prepared_compile_job
from source.compiler import (
    CompileProfile,
    LightingCompileService,
    VBSPCompileRequest,
    VBSPCompileService,
    VBSPLaunchMode,
    VBSPLaunchResolution,
)
from source.compiler.cli import resolve_cli_toolchain, run_cli_compile
from source.compiler.detail_vbsp import DETAIL_VBSP_NAME
from source.compiler.pakfile import BSP_IDENT, HEADER_LUMPS, LUMP_ENTITIES, LUMP_PAKFILE, LUMP_TEXDATA_STRING_DATA

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_DETAIL_VBSP = 'detail\n{\n\tgrass02\n\t{\n\t\t"density" "600.0"\n\t\tGroup1\n\t\t{\n\t\t\t"alpha" "1"\n\t\t}\n\t}\n}\n'


def _build_minimal_bsp(*, detail_vbsp: str | None = None, materials: tuple[str, ...] = ()) -> bytes:
    """Create a valid minimal Source BSP v20 carrying worldspawn entities and optional texdata strings."""

    lines = ['{', '"classname" "worldspawn"']
    if detail_vbsp:
        lines.append(f'"detailvbsp" "{detail_vbsp}"')
    lines.append('}')
    ent_bytes = ("\n".join(lines) + "\n\x00").encode("latin-1")
    tex_bytes = ("".join(f"{mat}\x00" for mat in materials)).encode("latin-1")

    header_size = 8 + HEADER_LUMPS * 16 + 4
    header = bytearray(header_size)
    header[:4] = BSP_IDENT
    struct.pack_into("<i", header, 4, 20)

    ent_offset = header_size
    struct.pack_into("<iiii", header, 8 + LUMP_ENTITIES * 16, ent_offset, len(ent_bytes), 0, 0)
    tex_offset = ent_offset + len(ent_bytes)
    if tex_bytes:
        struct.pack_into("<iiii", header, 8 + LUMP_TEXDATA_STRING_DATA * 16, tex_offset, len(tex_bytes), 0, 0)
    return bytes(header) + ent_bytes + tex_bytes


def _read_bsp_pakfile_names(bsp_path: Path) -> set[str]:
    data = bsp_path.read_bytes()
    offset, length, _v, _f = struct.unpack_from("<iiii", data, 8 + LUMP_PAKFILE * 16)
    if length <= 0:
        return set()
    import io

    with zipfile.ZipFile(io.BytesIO(data[offset : offset + length])) as zf:
        return {info.filename for info in zf.infolist() if not info.is_dir()}


def _make_mock_empires(
    tmp_path: Path,
    *,
    with_lighting: bool = True,
    with_detail_vbsp: bool = True,
    windows_pe: bool = True,
) -> tuple[Path, Path]:
    empires_root = tmp_path / "Empires Install"
    game_dir = empires_root / "empires"
    bin_dir = empires_root / "bin"
    game_dir.mkdir(parents=True)
    bin_dir.mkdir(parents=True)
    (game_dir / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    if with_detail_vbsp:
        (game_dir / "detail.vbsp").write_text(BASE_DETAIL_VBSP, encoding="utf-8")
    payload = b"MZfake-pe" if windows_pe else b"\x7fELFfake-elf"
    (bin_dir / "vbsp.exe").write_bytes(payload)
    if with_lighting:
        (bin_dir / "vvis.exe").write_bytes(payload)
        (bin_dir / "vrad.exe").write_bytes(payload)
    return game_dir, bin_dir


def _write_vmf(path: Path, *, detail_vbsp: str | None = DETAIL_VBSP_NAME) -> Path:
    extra = f'\t"detailvbsp" "{detail_vbsp}"\n' if detail_vbsp else ""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'world\n{{\n\t"id" "1"\n\t"classname" "worldspawn"\n{extra}}}\n',
        encoding="utf-8",
    )
    return path


from source.compiler.process_runner import ProcessOutcome


def _install_mock_compiler_runner(
    monkeypatch: pytest.MonkeyPatch,
    *,
    detail_vbsp: str | None = DETAIL_VBSP_NAME,
    materials: tuple[str, ...] = (),
    vbsp_stdout_by_name: dict[str, str] | None = None,
    recorded_commands: list[list[str]] | None = None,
) -> list[list[str]]:
    commands = recorded_commands if recorded_commands is not None else []

    def _simulate(cmd: list[str], cwd: Path) -> tuple[int, str, str]:
        commands.append(cmd)
        lowered = " ".join(cmd).lower()
        if "vbsp" in lowered:
            vmf_arg = Path(cmd[-1])
            bsp_out = vmf_arg.with_suffix(".bsp")
            bsp_out.write_bytes(_build_minimal_bsp(detail_vbsp=detail_vbsp, materials=materials))
            stdout = (vbsp_stdout_by_name or {}).get(vmf_arg.name, "vbsp complete\n")
            return 0, stdout, ""
        if "vvis" in lowered or "vrad" in lowered:
            map_stem = cmd[-1]
            bsp_target = cwd / f"{map_stem}.bsp"
            assert bsp_target.is_file()
            # LightingCompileService validates that the BSP signature changed after VVIS/VRAD.
            bsp_target.write_bytes(bsp_target.read_bytes() + b"\x00\x00\x00\x00")
            stage_name = "vvis" if "vvis" in lowered else "vrad"
            return 0, f"{stage_name} complete\n", ""
        raise AssertionError(f"Unexpected mock compiler command: {cmd}")

    def fake_run(arguments, **kwargs):
        cmd = [str(part) for part in arguments]
        rc, out, err = _simulate(cmd, Path(kwargs["cwd"]))
        return subprocess.CompletedProcess(arguments, rc, out, err)

    def fake_cancellable(command, *, cwd, **kwargs):
        cmd = [str(part) for part in command]
        rc, out, err = _simulate(cmd, Path(cwd))
        return ProcessOutcome(returncode=rc, stdout=out, stderr=err, cancelled=False, timed_out=False)

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)
    monkeypatch.setattr("source.compiler.service.run_cancellable_process", fake_cancellable)
    monkeypatch.setattr("source.compiler.lighting.subprocess.run", fake_run)
    monkeypatch.setattr("source.compiler.lighting.run_cancellable_process", fake_cancellable)
    return commands


def test_python_module_help_exits_cleanly() -> None:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "cp1252"
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "source.compiler", "--help"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stdout is not None
    assert proc.stdout.isascii(), "CLI --help output must stay 7-bit ASCII for Windows cp1252 safety"
    for expected in ("--profile", "--vbsp-only", "--baseline-vmf", "--copy-to-game", "--output", "--json"):
        assert expected in proc.stdout


def test_cli_preflight_failures_return_exit_code_2_with_clean_diagnostics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("TG_EMPIRES_GAME_DIR", raising=False)
    monkeypatch.delenv("EMPIRES_GAME_DIR", raising=False)
    monkeypatch.delenv("TERRAIN_VBSP", raising=False)
    monkeypatch.setattr("source.compiler.cli.find_empires_game_dir", lambda: None)

    # 1) Missing target file
    rc = run_cli_compile([str(tmp_path / "does_not_exist.vmf"), "--json"])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["success"] is False
    assert payload["error_code"] == "input_missing"

    # 2) Existing VMF but missing game directory
    vmf = _write_vmf(tmp_path / "sample.vmf")
    rc = run_cli_compile([str(vmf), "--json"])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_code"] == "game_path_missing"

    # 3) Game dir exists without gameinfo.txt
    bad_game = tmp_path / "not_empires"
    bad_game.mkdir()
    rc = run_cli_compile([str(vmf), "--game", str(bad_game), "--json"])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_code"] == "gameinfo_missing"

    # 4) Valid game dir without vbsp.exe
    valid_game = tmp_path / "empires_only"
    valid_game.mkdir()
    (valid_game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    rc = run_cli_compile([str(vmf), "--game", str(valid_game), "--json"])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_code"] == "compiler_missing"

    # 5) Linux host with Windows vbsp.exe and no wine installed -> wine_unavailable
    game_dir, _bin_dir = _make_mock_empires(tmp_path)
    monkeypatch.setattr("source.compiler.launcher.shutil.which", lambda _name: None)
    rc = run_cli_compile([str(vmf), "--game", str(game_dir), "--json"], host_platform="Linux")
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_code"] == "wine_unavailable"

    # 6) Missing baseline VMF
    rc = run_cli_compile(
        [str(vmf), "--game", str(game_dir), "--baseline-vmf", str(tmp_path / "missing_base.vmf"), "--json"],
        host_platform="Windows",
    )
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_code"] == "baseline_vmf_invalid"


def test_resolve_cli_toolchain_windows_vs_linux_and_sdk_alias(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    game_dir, bin_dir = _make_mock_empires(tmp_path, windows_pe=True)

    # Windows runs vbsp.exe natively (empty launcher) and resolves game_dir from --sdk automatically.
    win_tc, err_code, err_msg = resolve_cli_toolchain(sdk_dir=bin_dir, host_platform="Windows")
    assert err_code is None and err_msg is None and win_tc is not None
    assert win_tc.game_dir == game_dir.resolve()
    assert win_tc.vbsp_executable == (bin_dir / "vbsp.exe").resolve()
    assert win_tc.vvis_executable == (bin_dir / "vvis.exe").resolve()
    assert win_tc.vrad_executable == (bin_dir / "vrad.exe").resolve()
    assert win_tc.launch_resolution.mode is VBSPLaunchMode.NATIVE
    assert win_tc.launch_resolution.launcher == ()

    # Linux resolves Wine automatically for Windows .exe tools.
    fake_wine = tmp_path / "bin" / "wine"
    fake_wine.parent.mkdir()
    fake_wine.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr("source.compiler.launcher.shutil.which", lambda cmd: str(fake_wine) if cmd == "wine" else None)

    lin_tc, err_code, _ = resolve_cli_toolchain(game_dir=game_dir, host_platform="Linux")
    assert err_code is None and lin_tc is not None
    assert lin_tc.launch_resolution.mode is VBSPLaunchMode.WINE
    assert lin_tc.launch_resolution.launcher == (str(fake_wine),)

    # Linux runs native ELF compilers directly without Wine.
    native_game, native_bin = _make_mock_empires(tmp_path / "native", windows_pe=False)
    native_tc, err_code, _ = resolve_cli_toolchain(game_dir=native_game, host_platform="Linux")
    assert err_code is None and native_tc is not None
    assert native_tc.launch_resolution.mode is VBSPLaunchMode.NATIVE
    assert native_tc.launch_resolution.launcher == ()


@pytest.mark.parametrize("detail_ref", (DETAIL_VBSP_NAME, "materials/vmf_generator_assets/auto_detail.vbsp"))
def test_cli_vmf_full_pipeline_stages_detail_packs_assets_and_copies_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    detail_ref: str,
) -> None:
    game_dir, _bin_dir = _make_mock_empires(tmp_path, with_lighting=True, with_detail_vbsp=True)
    src_dir = tmp_path / "src maps"
    vmf = _write_vmf(src_dir / "emp_test_cli.vmf", detail_vbsp=detail_ref)
    work_dir = tmp_path / "work stage"
    custom_out = tmp_path / "exported bundle"

    # Place a custom loose material inside work_dir so pakfile packs both the material and detail_vbsp.
    custom_mat = "custom_cli/test_blend"
    mat_dir = work_dir / "materials" / "custom_cli"
    mat_dir.mkdir(parents=True)
    (mat_dir / "test_blend.vmt").write_text('"LightmappedGeneric"\n{\n\t"$basetexture" "custom_cli/test_tex"\n}\n', encoding="utf-8")
    (mat_dir / "test_tex.vtf").write_bytes(b"VTF\x00fake")

    commands = _install_mock_compiler_runner(
        monkeypatch,
        detail_vbsp=detail_ref,
        materials=(custom_mat,),
    )

    rc = run_cli_compile(
        [
            str(vmf),
            "--game",
            str(game_dir),
            "--work-dir",
            str(work_dir),
            "--profile",
            "final_hdr",
            "--output",
            str(custom_out),
            "--copy-to-game",
            "--json",
        ],
        host_platform="Windows",
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["success"] is True
    assert payload["profile"] == "final_hdr"
    assert payload["launcher"] == "Native"
    assert len(commands) == 3  # VBSP -> VVIS -> VRAD
    assert "-StaticPropPolys" in commands[2]
    assert "-both" in commands[2]

    # Source directory stayed clean (staging happened in work_dir).
    assert not (src_dir / "emp_test_cli.bsp").exists()
    staged_bsp = work_dir / "emp_test_cli.bsp"
    assert staged_bsp.is_file()

    # Detail VBSP was staged into game_dir and embedded into the BSP pakfile along with custom VMT/VTF.
    assert (game_dir / Path(detail_ref)).is_file()
    packed_names = _read_bsp_pakfile_names(staged_bsp)
    assert detail_ref in packed_names
    assert "materials/custom_cli/test_blend.vmt" in packed_names
    assert "materials/custom_cli/test_tex.vtf" in packed_names
    assert detail_ref in payload["pakfile"]["packed"]

    # Output copy and client game deploy both succeeded.
    assert (custom_out / "maps" / "emp_test_cli.bsp").is_file()
    assert (game_dir / "maps" / "emp_test_cli.bsp").is_file()


def test_cli_vbsp_only_no_pak_and_recompile_cleans_stale_bsp(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    game_dir, _bin_dir = _make_mock_empires(tmp_path, with_lighting=True)
    vmf = _write_vmf(tmp_path / "quick_geo.vmf")
    # Pre-existing stale BSP must be cleaned automatically on recompile.
    stale_bsp = vmf.with_suffix(".bsp")
    stale_bsp.write_bytes(b"STALE")
    direct_out = tmp_path / "copy" / "direct.bsp"

    commands = _install_mock_compiler_runner(monkeypatch)
    rc = run_cli_compile(
        [
            str(vmf),
            "--game",
            str(game_dir),
            "--vbsp-only",
            "--no-pak",
            "--output",
            str(direct_out),
            "--json",
        ],
        host_platform="Windows",
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["success"] is True
    assert payload["profile"] == "vbsp_only"
    assert "pakfile" not in payload
    assert len(commands) == 1
    assert stale_bsp.read_bytes().startswith(BSP_IDENT)
    assert direct_out.is_file() and direct_out.read_bytes() == stale_bsp.read_bytes()


def test_cli_recompile_reports_bsp_locked_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    game_dir, _bin_dir = _make_mock_empires(tmp_path)
    vmf = _write_vmf(tmp_path / "locked_map.vmf")

    def _fail_lock(_path: Path, *, strict_bsp: bool = False):
        raise PermissionError("file in use by hl2.exe")

    monkeypatch.setattr("source.compiler.cli.cleanup_compile_artifacts", _fail_lock)
    rc = run_cli_compile([str(vmf), "--game", str(game_dir), "--json"], host_platform="Windows")
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_code"] == "bsp_locked"


def test_cli_project_json_compile_exports_starter_packs_and_seeds_cubemaps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    game_dir, _bin_dir = _make_mock_empires(tmp_path)
    state = ProjectState(
        map_name="cli_starter_proj",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        seed=7,
        be_base=Base(Faction.BE, -2400.0, 0.0),
        nf_base=Base(Faction.NF, 2400.0, 0.0),
        routes=(
            Route(
                "r1",
                RouteType.MAIN,
                (Point2D(-2400.0, 0.0), Point2D(2400.0, 0.0)),
                1024.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.base(Faction.NF),
            ),
        ),
        terrain_settings=TerrainSettings(style=TerrainStyle.CANYON),
    )
    terrain = generate_terrain(state, sampling=GridSampling(17, 17))
    state = replace(state, terrain_result=terrain)
    project_path = tmp_path / "cli_starter_proj.tgv2.json"
    save_project(state, project_path)

    work_dir = tmp_path / "proj_work"
    commands = _install_mock_compiler_runner(monkeypatch)
    rc = run_cli_compile(
        [
            str(project_path),
            "--game",
            str(game_dir),
            "--work-dir",
            str(work_dir),
            "--profile",
            "fast_draft",
            "--no-fast",
            "--props",
            "0",
            "--json",
        ],
        host_platform="Windows",
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["success"] is True
    assert payload["map_name"] == "cli_starter_proj"
    assert len(commands) == 3
    # --no-fast overrides fast_draft's VVIS -fast flag
    assert "-fast" not in commands[1]
    assert "-both" in commands[2]
    assert payload.get("fallback_cubemaps_seeded", 0) >= 1
    assert (work_dir / "cli_starter_proj_compile_wrapper.vmf").is_file()
    assert (work_dir / "cli_starter_proj_compile_wrapper.bsp").is_file()


def test_cli_baseline_vmf_compile_delta_passes_unchanged_and_blocks_new_regressions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    game_dir, _bin_dir = _make_mock_empires(tmp_path, with_lighting=False)
    base_dir = tmp_path / "baseline_dir"
    baseline = _write_vmf(base_dir / "emp_orig.vmf", detail_vbsp=None)
    baseline_sha = hashlib.sha256(baseline.read_bytes()).hexdigest()

    exported = _write_vmf(tmp_path / "work" / "emp_orig_mapire.vmf", detail_vbsp=None)

    # Case 1: Both baseline and exported share the exact same pre-existing leak -> PASS (no regressions).
    _install_mock_compiler_runner(
        monkeypatch,
        detail_vbsp=None,
        vbsp_stdout_by_name={
            "emp_orig.vmf": "**** leaked ****\nBrush 42: areaportal brush doesn't touch two areas\n",
            "emp_orig_mapire.vmf": "**** leaked ****\nBrush 42: areaportal brush doesn't touch two areas\n",
        },
    )
    rc_ok = run_cli_compile(
        [
            str(exported),
            "--game",
            str(game_dir),
            "--vbsp-only",
            "--no-pak",
            "--baseline-vmf",
            str(baseline),
            "--json",
        ],
        host_platform="Windows",
    )
    assert rc_ok == 0
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["success"] is True
    assert ok_payload["delta"]["no_regressions"] is True
    # Baseline directory stays 100% untouched (isolated temp staging for baseline VBSP).
    assert sorted(p.name for p in base_dir.iterdir()) == ["emp_orig.vmf"]
    assert hashlib.sha256(baseline.read_bytes()).hexdigest() == baseline_sha

    # Case 2: Clean baseline, exported introduces a NEW leak -> FAIL with vbsp_delta_regression.
    _install_mock_compiler_runner(
        monkeypatch,
        detail_vbsp=None,
        vbsp_stdout_by_name={
            "emp_orig.vmf": "vbsp clean\n",
            "emp_orig_mapire.vmf": "**** leaked ****\n",
        },
    )
    rc_fail = run_cli_compile(
        [
            str(exported),
            "--game",
            str(game_dir),
            "--vbsp-only",
            "--no-pak",
            "--baseline-vmf",
            str(baseline),
            "--json",
        ],
        host_platform="Windows",
    )
    assert rc_fail == 1
    fail_payload = json.loads(capsys.readouterr().out)
    assert fail_payload["success"] is False
    assert fail_payload["error_code"] == "vbsp_delta_regression"
    assert fail_payload["delta"]["no_regressions"] is False
    assert fail_payload["delta"]["new_leak"] is True
    assert sorted(p.name for p in base_dir.iterdir()) == ["emp_orig.vmf"]


def test_execute_prepared_compile_job_runs_compile_delta_directly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    game_dir, bin_dir = _make_mock_empires(tmp_path, with_lighting=False)
    baseline = _write_vmf(tmp_path / "base" / "base.vmf", detail_vbsp=None)
    target = _write_vmf(tmp_path / "exp" / "exp.vmf", detail_vbsp=None)

    _install_mock_compiler_runner(
        monkeypatch,
        detail_vbsp=None,
        vbsp_stdout_by_name={
            "base.vmf": "clean\n",
            "exp.vmf": "Brush 99: areaportal error touching one area\n",
        },
    )
    vbsp_req = VBSPCompileRequest(
        input_vmf_path=target,
        compiler_executable=bin_dir / "vbsp.exe",
        game_path=game_dir,
        working_directory=target.parent,
        reject_leaks=False,
    )
    job = PreparedCompileJob(
        target_kind="vmf_scene",
        artifact_compile_target="starter",
        source_vmf_path=baseline,
        compile_input_vmf_path=target,
        clean_map_name="exp",
        overview_root=target.parent,
        staged_in_temp=True,
        compile_profile=CompileProfile.FAST_DRAFT,
        compile_profile_label="Fast Draft",
        launch_resolution=VBSPLaunchResolution((), VBSPLaunchMode.NATIVE, bin_dir / "vbsp.exe", "Native"),
        vbsp_request=vbsp_req,
        lighting_request=None,
        lighting_warning=None,
        pak_request=None,
        deploy_config=None,
        delta_baseline_vmf_path=baseline,
        fail_on_delta_regression=True,
    )
    executed = execute_prepared_compile_job(
        job,
        vbsp_service=VBSPCompileService(),
        lighting_service=LightingCompileService(),
    )
    assert executed.compile_delta_report is not None
    assert executed.compile_delta_report.no_regressions is False
    assert executed.compile_delta_report.new_areaportal_errors
    assert executed.compile_result.success is False
    assert any(d.code == "vbsp_delta_regression" for d in executed.compile_result.diagnostics)


def test_build_map_uses_platform_aware_launcher_instead_of_hardcoded_wine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tools import build_map

    game_dir, _bin_dir = _make_mock_empires(tmp_path)
    vmf = _write_vmf(tmp_path / "bm_sample.vmf")
    commands = _install_mock_compiler_runner(monkeypatch)
    monkeypatch.setattr(build_map, "current_host_platform", lambda: "Windows")

    rc = build_map.main(
        [str(vmf), "--map-name", "bm_sample", "--game", str(game_dir), "--no-deploy", "--no-pak"]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["success"] is True
    assert len(commands) == 3
    # On Windows, no "wine" prefix is prepended to vbsp/vvis/vrad.
    assert all(cmd[0].lower() != "wine" for cmd in commands)


def test_cli_linux_wine_pipeline_candidate_dir_and_human_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    game_dir, _bin_dir = _make_mock_empires(tmp_path, with_lighting=True, windows_pe=True)
    fake_wine = tmp_path / "bin" / "wine"
    fake_wine.parent.mkdir()
    fake_wine.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr("source.compiler.launcher.shutil.which", lambda cmd: str(fake_wine) if cmd == "wine" else None)

    cand_dir = tmp_path / "candidate_run"
    _write_vmf(cand_dir / "emp_cand_compile_wrapper.vmf", detail_vbsp="auto_detail.vbsp")

    commands = _install_mock_compiler_runner(monkeypatch, detail_vbsp="auto_detail.vbsp")
    rc = run_cli_compile(
        [
            str(cand_dir),
            "--game",
            str(game_dir),
            "--profile",
            "quick_hdr",
        ],
        host_platform="Linux",
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Compile succeeded:" in stdout
    assert "Launcher: Wine" in stdout
    assert "Pakfile: 1 packed, 0 missing" in stdout
    assert len(commands) == 3
    assert all(cmd[0] == str(fake_wine) for cmd in commands)
    assert "-fast" in commands[1]
    assert "-hdr" in commands[2]
    assert "auto_detail.vbsp" in _read_bsp_pakfile_names(cand_dir / "emp_cand_compile_wrapper.bsp")
