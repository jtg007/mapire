"""Domain tests for Stage 3 post-compile VVIS visibility telemetry & Empires edict budget reporting."""

from __future__ import annotations

import struct
from pathlib import Path

from PySide6.QtWidgets import QApplication

from source.compiler import (
    CompileDiagnostic,
    CompileProfile,
    CompileResult,
    CompileStage,
    DiagnosticSeverity,
    EMPIRES_MIN_FREE_EDICTS_RECOMMENDED,
    HIGH_PVS_VISIBLE_WARNING_PCT,
    SOURCE_MAX_EDICTS,
    LightingCompileRequest,
    LightingCompileResult,
    VBSPCompileRequest,
    analyze_bsp_edict_budget,
    analyze_entity_list_edict_budget,
    attach_compile_performance_telemetry,
    build_compile_performance_report,
    format_compile_performance_headline,
    format_compile_performance_report,
    parse_vvis_telemetry,
)
from ui.artifacts_panel import ArtifactsPanel
from ui.compile_worker import CompileWorker
from ui.editor_session import ArtifactState


def _app() -> QApplication:
    inst = QApplication.instance()
    return inst if isinstance(inst, QApplication) else QApplication([])


def _write_synthetic_bsp(path: Path, entity_lump_text: str) -> Path:
    """Write a minimal valid Source VBSP v20 file carrying an entity lump (lump 0)."""

    lump0_bytes = (entity_lump_text + "\x00").encode("latin-1")
    header_size = 8 + 64 * 16 + 4  # magic + version + 64 lumps (16 bytes each) + mapRevision
    buf = bytearray(header_size)
    struct.pack_into("<4sI", buf, 0, b"VBSP", 20)
    # Lump 0 (LUMP_ENTITIES): fileofs, filelen, version, fourCC
    struct.pack_into("<IIII", buf, 8, header_size, len(lump0_bytes), 0, 0)
    path.write_bytes(bytes(buf) + lump0_bytes)
    return path


def _entity_block(classname: str, extra: str = "") -> str:
    return f'{{\n"classname" "{classname}"\n{extra}}}\n'


def test_parse_vvis_telemetry_full_mode_computes_pvs_percentage() -> None:
    sample_log = (
        "--- vbsp ---\n"
        "Valve Software - vbsp.exe\n"
        "writing map.bsp\n"
        "--- vvis ---\n"
        "Valve Software - vvis.exe\n"
        "4 threads\n"
        "reading map.bsp\n"
        "reading map.prt\n"
        " 740 portalclusters\n"
        "2292 numportals\n"
        "BasePortalVis:       0...1...2...3...4...5...6...7...8...9...10 (0)\n"
        "PortalFlow:          0...1...2...3...4...5...6...7...8...9...10 (11)\n"
        "Optimized: 142 visible clusters (0.00%)\n"
        "Total clusters visible: 204980\n"
        "Average clusters visible: 277\n"
        "Building PAS...\n"
        "Average clusters audible: 612\n"
        "visdatasize:141234  compressed from 142080\n"
        "11 seconds elapsed\n"
        "--- vrad ---\n"
        "45 seconds elapsed\n"
    )
    tel = parse_vvis_telemetry(sample_log, vvis_fast_requested=False)
    assert tel.vvis_ran is True
    assert tel.vvis_mode == "full"
    assert tel.portalclusters == 740
    assert tel.numportals == 2292
    assert tel.avg_clusters_visible == 277.0
    assert tel.avg_pvs_visible_pct == 37.4
    assert tel.vvis_elapsed_seconds == 11.0


def test_parse_vvis_telemetry_parses_minutes_and_hours_elapsed() -> None:
    minute_log = (
        "--- vvis ---\n"
        "1455 portalclusters\n"
        "4390 numportals\n"
        "Average clusters visible: 589\n"
        "1 minute, 58 seconds elapsed\n"
    )
    tel_min = parse_vvis_telemetry(minute_log, vvis_fast_requested=False)
    assert tel_min.vvis_elapsed_seconds == 118.0
    assert tel_min.avg_pvs_visible_pct == 40.5

    hour_log = (
        "--- vvis ---\n"
        "2000 portalclusters\n"
        "6000 numportals\n"
        "Average clusters visible: 800\n"
        "1 hour, 2 minutes, 3 seconds elapsed\n"
    )
    tel_hr = parse_vvis_telemetry(hour_log, vvis_fast_requested=False)
    assert tel_hr.vvis_elapsed_seconds == 3723.0

    exact_min_log = (
        "--- vvis ---\n"
        "500 portalclusters\n"
        "1000 numportals\n"
        "Average clusters visible: 200\n"
        "2 minutes elapsed\n"
    )
    tel_exact = parse_vvis_telemetry(exact_min_log, vvis_fast_requested=False)
    assert tel_exact.vvis_elapsed_seconds == 120.0


def test_vvis_warnings_for_fast_mode_and_high_pvs_visible() -> None:
    fast_log = (
        "--- vvis ---\n"
        "fastvis = true\n"
        " 832 portalclusters\n"
        "1911 numportals\n"
        "Average clusters visible: 790\n"
        "1 seconds elapsed\n"
    )
    report = build_compile_performance_report(
        fast_log,
        vvis_fast_requested=True,
        compile_profile=CompileProfile.FINAL_HDR,
    )
    assert report.vvis.vvis_mode == "fast"
    assert report.vvis.avg_pvs_visible_pct is not None
    assert report.vvis.avg_pvs_visible_pct > HIGH_PVS_VISIBLE_WARNING_PCT
    codes = {w.code for w in report.warnings}
    assert "vvis_fast_mode_active" in codes
    assert "vvis_high_pvs_visible" in codes
    assert all(w.severity is DiagnosticSeverity.WARNING for w in report.warnings)
    summary = format_compile_performance_report(report)
    assert "VVIS mode: -fast" in summary
    assert "Average PVS Visible: 95.0%" in summary
    assert "WARNING [vvis_fast_mode_active]" in summary
    assert "WARNING [vvis_high_pvs_visible]" in summary


def test_edict_budget_filters_non_edict_classes_and_flags_low_headroom(tmp_path: Path) -> None:
    # Build a healthy Empires map BSP with ~60 networked runtime entities + hundreds of compile-only/non-edict entries.
    blocks = [_entity_block("worldspawn")]
    blocks.extend(_entity_block("emp_info_player_imp") for _ in range(16))
    blocks.extend(_entity_block("emp_info_player_nf") for _ in range(16))
    blocks.extend(_entity_block("emp_resource_point") for _ in range(6))
    blocks.extend(
        _entity_block(cls)
        for cls in (
            "emp_info_params",
            "emp_info_map_overview",
            "emp_imp_commander",
            "emp_nf_commander",
            "env_fog_controller",
            "env_tonemap_controller",
            "water_lod_control",
            "logic_auto",
        )
    )
    # Non-edict / compile-stripped entities MUST NOT count against the 2048 server edict budget.
    blocks.extend(_entity_block("prop_static") for _ in range(250))
    blocks.extend(_entity_block("info_lighting") for _ in range(150))
    blocks.extend(_entity_block("func_detail") for _ in range(40))
    blocks.extend(_entity_block("func_viscluster") for _ in range(12))
    blocks.extend(_entity_block("info_overlay") for _ in range(80))
    blocks.extend(_entity_block("infodecal") for _ in range(30))
    blocks.extend(_entity_block("light_environment") for _ in range(1))
    blocks.extend(_entity_block("env_cubemap") for _ in range(16))

    healthy_bsp = _write_synthetic_bsp(tmp_path / "emp_healthy.bsp", "".join(blocks))
    budget = analyze_bsp_edict_budget(healthy_bsp)
    assert budget.max_edicts == SOURCE_MAX_EDICTS == 2048
    assert budget.used_edicts == 1 + 16 + 16 + 6 + 8  # 47 networked edicts
    assert budget.free_edicts == 2048 - 47
    assert budget.free_edicts >= EMPIRES_MIN_FREE_EDICTS_RECOMMENDED
    assert budget.non_edict_entities == 250 + 150 + 40 + 12 + 80 + 30 + 1 + 16

    clean_report = build_compile_performance_report(
        "--- vvis ---\n740 portalclusters\n2292 numportals\nAverage clusters visible: 277\n11 seconds elapsed\n",
        bsp_path=healthy_bsp,
        vvis_fast_requested=False,
        compile_profile=CompileProfile.FINAL_HDR,
    )
    assert clean_report.edicts == budget
    assert clean_report.warnings == ()

    # Over-budget map (> 848 networked entities -> < 1200 free edicts for 40-64p Empires) triggers warning.
    crowded_ents = [{"classname": "worldspawn"}] + [{"classname": "env_sprite"} for _ in range(900)]
    crowded = analyze_entity_list_edict_budget(crowded_ents)
    assert crowded.used_edicts == 901
    assert crowded.free_edicts == 1147 < EMPIRES_MIN_FREE_EDICTS_RECOMMENDED

    crowded_bsp = _write_synthetic_bsp(
        tmp_path / "emp_crowded.bsp",
        _entity_block("worldspawn") + "".join(_entity_block("env_sprite") for _ in range(900)),
    )
    warn_report = build_compile_performance_report(
        "--- vvis ---\n400 portalclusters\n900 numportals\nAverage clusters visible: 120\n3 seconds elapsed\n",
        bsp_path=crowded_bsp,
        vvis_fast_requested=False,
    )
    assert any(w.code == "edict_budget_low_headroom" for w in warn_report.warnings)


def test_compile_worker_and_artifacts_panel_surface_vvis_and_edict_telemetry(tmp_path: Path) -> None:
    _app()
    vmf_path = tmp_path / "emp_telemetry.vmf"
    vmf_path.write_text('world { "id" "1" "classname" "worldspawn" }\n', encoding="utf-8")
    bsp_path = _write_synthetic_bsp(
        tmp_path / "emp_telemetry.bsp",
        _entity_block("worldspawn")
        + _entity_block("emp_info_params")
        + _entity_block("env_fog_controller")
        + _entity_block("prop_static"),
    )
    exe = tmp_path / "vbsp.exe"
    exe.write_bytes(b"")
    vvis_exe = tmp_path / "vvis.exe"
    vvis_exe.write_bytes(b"")
    vrad_exe = tmp_path / "vrad.exe"
    vrad_exe.write_bytes(b"")
    game_dir = tmp_path / "empires"
    game_dir.mkdir()

    class _FakeVBSP:
        def compile(self, _req):
            return CompileResult(True, CompileStage.VBSP, 0, ("vbsp",), "vbsp ok\n", "", bsp_path, 1.0, ())

    class _FakeLight:
        def compile(self, _req):
            vvis_out = (
                " 600 portalclusters\n"
                "1500 numportals\n"
                "Average clusters visible: 390\n"
                "4 seconds elapsed\n"
            )
            vvis_res = CompileResult(True, CompileStage.VVIS, 0, ("vvis", "-fast"), vvis_out, "", bsp_path, 4.0, ())
            vrad_res = CompileResult(True, CompileStage.VRAD, 0, ("vrad",), "vrad ok\n", "", bsp_path, 3.0, ())
            return LightingCompileResult(True, (vvis_res, vrad_res), bsp_path, 7.0, ())

    req = VBSPCompileRequest(vmf_path, exe, game_dir)
    lreq = LightingCompileRequest(bsp_path, game_dir, vvis_exe, vrad_exe, fast=True)
    worker = CompileWorker(req, service=_FakeVBSP(), lighting_request=lreq, lighting_service=_FakeLight())
    emitted: list[CompileResult] = []
    worker.succeeded.connect(emitted.append)
    worker.run()

    assert len(emitted) == 1
    res = emitted[0]
    assert res.success and res.performance_report is not None
    perf = res.performance_report
    assert perf.vvis.portalclusters == 600
    assert perf.vvis.numportals == 1500
    assert perf.vvis.avg_pvs_visible_pct == 65.0
    assert perf.vvis.vvis_mode == "fast"
    assert perf.edicts is not None and perf.edicts.used_edicts == 3 and perf.edicts.free_edicts == 2045
    diag_codes = {d.code for d in res.diagnostics}
    assert "vvis_fast_mode_active" in diag_codes
    assert "vvis_high_pvs_visible" in diag_codes

    # Verify ArtifactsPanel renders the compact headline + full telemetry block cleanly.
    panel = ArtifactsPanel()
    try:
        panel.set_state(
            ArtifactState(
                starter_bsp_path=bsp_path,
                starter_compile_result=res,
                compile_target="starter",
                compile_profile_label="Quick HDR",
            )
        )
        assert "Compile performance:" in panel.paths_text
        assert "PVS 65.0%" in panel.paths_text
        assert "Edicts: 3/2048" in panel.paths_text
        assert "Compile Performance Telemetry" in panel.details_text
        assert "vvis_fast_mode_active" in panel.details_text
        assert "vvis_high_pvs_visible" in panel.details_text
        assert format_compile_performance_headline(perf) in panel.paths_text
    finally:
        panel.close()
