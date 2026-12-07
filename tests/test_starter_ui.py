"""GUI wiring for the separate Empires starter candidate artifact."""

from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from core import GridSampling, generate_terrain
from core import TerrainResult
from source.compiler import CompileResult, CompileStage
from tests.fixtures.project import phase1_project
from ui import ProjectController
from ui.main_window import COMPILER_PATH_KEY, GAME_DIR_KEY, MainWindow


def _prepared(monkeypatch, tmp_path, *, settings=None, export_name="starter.vmf"):
    app = QApplication.instance() or QApplication([])
    controller = ProjectController(phase1_project())
    controller.replace_terrain(generate_terrain(controller.state, sampling=GridSampling(9, 5)))
    wine = tmp_path / "fake-wine"
    wine.write_text("#!/bin/sh\n", encoding="utf-8")
    window = MainWindow(controller, settings=settings, wine_executable=wine)
    window.show()
    app.processEvents()
    path = tmp_path / export_name
    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(path), "VMF map (*.vmf)")),
    )
    window._export_starter_vmf()
    window.wait_for_pending_io()
    return app, window, path


def _wait(app, window) -> None:
    deadline = time.monotonic() + 10.0
    while window.session.compile_state.running and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert not window.session.compile_state.running


def test_starter_ui_001_export_is_separate_and_warns_about_runtime_status(monkeypatch, tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    controller = ProjectController(phase1_project())
    controller.replace_terrain(generate_terrain(controller.state, sampling=GridSampling(9, 5)))
    window = MainWindow(controller)
    window.show()
    app.processEvents()
    path = tmp_path / "starter.vmf"
    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(path), "VMF map (*.vmf)")),
    )

    # Direct 1-click BSP compile is available as soon as terrain exists (auto-stages VMF if not exported yet).
    assert window._actions["compile_starter"].isEnabled()
    window._export_starter_vmf()
    window.wait_for_pending_io()

    assert path.is_file()
    # Exporting a starter VMF also generates the Empires overview minimap files in game layout.
    assert (tmp_path / "materials" / "maps" / "starter.vtf").is_file()
    assert (tmp_path / "materials" / "maps" / "starter.vmt").is_file()
    assert (tmp_path / "resource" / "maps" / "starter.txt").is_file()
    assert window.session.artifacts.starter_vmf_path == path
    assert window._actions["compile_starter"].isEnabled()
    assert window.terrain_workflow_panel.compile_starter_button.isEnabled()
    assert "Not verified in a running Empires match" in window.statusBar().currentMessage()
    assert "Empires starter candidate VMF" in window.artifacts_panel.paths_text
    window.hide()
    window.deleteLater()
    app.processEvents()


def test_starter_ui_002_compile_uses_starter_wrapper_and_leak_policy(monkeypatch, tmp_path) -> None:
    compiler = tmp_path / "vbsp.exe"
    compiler.write_bytes(b"native")
    game = tmp_path / "game"
    game.mkdir()
    (game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    settings.setValue(GAME_DIR_KEY, str(game))
    app, window, export_path = _prepared(monkeypatch, tmp_path, settings=settings, export_name="starter.v2.vmf")
    requests = []
    compiler_starts = []
    game_starts = []

    class ControlledService:
        def compile(self, request):
            requests.append(request)
            request.output_bsp_path.write_bytes(b"starter BSP")
            return CompileResult(
                success=True,
                stage=CompileStage.OUTPUT_VALIDATION,
                return_code=0,
                command=request.command,
                stdout="starter compile",
                stderr="",
                output_bsp_path=request.output_bsp_path,
                duration_seconds=0.0,
                diagnostics=(),
            )

    monkeypatch.setattr("ui.compile_worker.VBSPCompileService", ControlledService)

    def choose_compiler(parent, title, start, file_filter):
        compiler_starts.append(start)
        return str(compiler), "Executables (*.exe)"

    def choose_game(parent, title, start):
        game_starts.append(start)
        return str(game)

    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getOpenFileName",
        staticmethod(choose_compiler),
    )
    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getExistingDirectory",
        staticmethod(choose_game),
    )
    try:
        window._compile_starter()
        _wait(app, window)
        assert len(requests) == 1
        assert requests[0].reject_leaks is True
        assert requests[0].input_vmf_path.name == "starter_v2_compile_starter.vmf"
        assert export_path.is_file()
        assert window.session.artifacts.starter_bsp_path == requests[0].output_bsp_path
        assert window.session.artifacts.bsp_path is None
        assert "Compile succeeded (Starter candidate)" in window.artifacts_panel.details_text

        assert settings.value(COMPILER_PATH_KEY) == str(compiler)
        window._compile_starter()
        _wait(app, window)
        # Game dir was already configured; VBSP was prompted once (not in bin/) and remembered for the second run.
        assert compiler_starts == [""]
        assert game_starts == []
    finally:
        window.wait_for_appearance()
        window.hide()
        window.deleteLater()
        app.processEvents()


def _starter_compile_setup(monkeypatch, tmp_path, *, with_lighting_tools: bool):
    app, window, export_path = _prepared(monkeypatch, tmp_path)
    compiler = tmp_path / "vbsp.exe"
    compiler.write_bytes(b"native")
    if with_lighting_tools:
        (tmp_path / "vvis.exe").write_bytes(b"native")
        (tmp_path / "vrad.exe").write_bytes(b"native")
    game = tmp_path / "game"
    game.mkdir()
    (game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")

    class VbspService:
        def compile(self, request):
            request.output_bsp_path.write_bytes(b"starter BSP")
            return CompileResult(True, CompileStage.OUTPUT_VALIDATION, 0, request.command, "vbsp log", "",
                                 request.output_bsp_path, 0.0, ())

    monkeypatch.setattr("ui.compile_worker.VBSPCompileService", VbspService)
    monkeypatch.setattr("ui.main_window.QFileDialog.getOpenFileName",
                        staticmethod(lambda *a, **k: (str(compiler), "Executables (*.exe)")))
    monkeypatch.setattr("ui.main_window.QFileDialog.getExistingDirectory", staticmethod(lambda *a, **k: str(game)))
    return app, window


def test_starter_ui_003_lighting_runs_after_vbsp(monkeypatch, tmp_path) -> None:
    from source.compiler import LightingCompileResult

    calls = []

    class LightingService:
        def compile(self, request):
            calls.append(request)
            stage = lambda s, log: CompileResult(True, s, 0, (), log, "", request.bsp_path, 0.0, ())
            return LightingCompileResult(True, (stage(CompileStage.VVIS, "vvis log"), stage(CompileStage.VRAD, "vrad log")),
                                         request.bsp_path, 0.0, ())

    pak_requests = []

    def fake_pack(request):
        from source.compiler import PakResult
        pak_requests.append(request)
        return PakResult(True, request.bsp_path, packed=("materials/skybox/x.vtf",))

    monkeypatch.setattr("ui.compile_worker.LightingCompileService", LightingService)
    monkeypatch.setattr("ui.compile_worker.pack_custom_assets", fake_pack)
    app, window = _starter_compile_setup(monkeypatch, tmp_path, with_lighting_tools=True)
    try:
        window._compile_starter()
        _wait(app, window)
        assert len(calls) == 1 and calls[0].vvis_executable.name == "vvis.exe"
        result = window.session.artifacts.starter_compile_result
        assert result.success and "vvis log" in result.stdout and "vrad log" in result.stdout
        # D-152: the lit BSP gets its custom assets & minimap embedded, searched beside the exported VMF first.
        assert len(pak_requests) == 1 and pak_requests[0].bsp_path == calls[0].bsp_path
        assert pak_requests[0].search_roots == (calls[0].bsp_path.parent,)
        assert pak_requests[0].minimap_name == "starter"
        assert "--- pakfile ---" in result.stdout and "materials/skybox/x.vtf" in result.stdout
        assert "--- deploy ---" in result.stdout
        # Compiled BSP and Empires minimap assets are installed into the right Empires folders.
        game_dir = pak_requests[0].game_path
        assert (game_dir / "maps" / "starter.bsp").is_file()
        assert (game_dir / "materials" / "maps" / "starter.vtf").is_file()
        assert (game_dir / "materials" / "maps" / "starter.vmt").is_file()
        assert (game_dir / "resource" / "maps" / "starter.txt").is_file()
        assert window.session.artifacts.deployed_bsp_path == game_dir / "maps" / "starter.bsp"
    finally:
        window.hide(); window.deleteLater(); app.processEvents()


def test_starter_ui_004_lighting_failure_is_reported_not_hidden(monkeypatch, tmp_path) -> None:
    from source.compiler import CompileDiagnostic, LightingCompileResult

    class LightingService:
        def compile(self, request):
            bad = CompileResult(False, CompileStage.VRAD, 1, (), "", "", None, 0.0, (CompileDiagnostic("vrad_failed", "x"),))
            return LightingCompileResult(False, (bad,), None, 0.0, bad.diagnostics)

    monkeypatch.setattr("ui.compile_worker.LightingCompileService", LightingService)
    app, window = _starter_compile_setup(monkeypatch, tmp_path, with_lighting_tools=True)
    try:
        window._compile_starter()
        _wait(app, window)
        result = window.session.artifacts.starter_compile_result
        assert not result.success and result.stage is CompileStage.VRAD
        assert window.session.artifacts.starter_bsp_path is None
    finally:
        window.hide(); window.deleteLater(); app.processEvents()


def test_starter_ui_005_missing_lighting_tools_warn(monkeypatch, tmp_path) -> None:
    app, window = _starter_compile_setup(monkeypatch, tmp_path, with_lighting_tools=False)
    try:
        window._compile_starter()
        _wait(app, window)
        result = window.session.artifacts.starter_compile_result
        assert result.success
        assert [d.code for d in result.diagnostics] == ["lighting_tools_missing"]
    finally:
        window.hide(); window.deleteLater(); app.processEvents()


def test_starter_ui_006_auto_discovers_tools_in_empires_bin_without_dialogs(monkeypatch, tmp_path) -> None:
    from source.compiler import LightingCompileResult

    empires_root = tmp_path / "Empires"
    game = empires_root / "empires"
    bin_dir = empires_root / "bin"
    game.mkdir(parents=True)
    bin_dir.mkdir(parents=True)
    (game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    vbsp = bin_dir / "vbsp.exe"
    vvis = bin_dir / "vvis.exe"
    vrad = bin_dir / "vrad.exe"
    for tool in (vbsp, vvis, vrad):
        tool.write_bytes(b"native")

    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    settings.setValue(GAME_DIR_KEY, str(game))
    app, window, _ = _prepared(monkeypatch, tmp_path, settings=settings)

    vbsp_requests = []
    lighting_requests = []

    class VbspService:
        def compile(self, request):
            vbsp_requests.append(request)
            request.output_bsp_path.write_bytes(b"starter BSP")
            return CompileResult(True, CompileStage.OUTPUT_VALIDATION, 0, request.command, "vbsp log", "",
                                 request.output_bsp_path, 0.0, ())

    class LightingService:
        def compile(self, request):
            lighting_requests.append(request)
            stage = lambda s, log: CompileResult(True, s, 0, (), log, "", request.bsp_path, 0.0, ())
            return LightingCompileResult(True, (stage(CompileStage.VVIS, "vvis log"), stage(CompileStage.VRAD, "vrad log")),
                                         request.bsp_path, 0.0, ())

    def fail_dialog(*args, **kwargs):
        raise AssertionError("No file dialog should open when Empires game dir and bin tools are present")

    monkeypatch.setattr("ui.compile_worker.VBSPCompileService", VbspService)
    monkeypatch.setattr("ui.compile_worker.LightingCompileService", LightingService)
    pak_requests = []

    def fake_pack(request):
        from source.compiler import PakResult
        pak_requests.append(request)
        return PakResult(True, request.bsp_path)

    monkeypatch.setattr("ui.compile_worker.pack_custom_assets", fake_pack)
    monkeypatch.setattr("ui.main_window.QFileDialog.getOpenFileName", staticmethod(fail_dialog))
    monkeypatch.setattr("ui.main_window.QFileDialog.getExistingDirectory", staticmethod(fail_dialog))
    try:
        window._compile_starter()
        _wait(app, window)
        assert len(vbsp_requests) == 1
        assert vbsp_requests[0].compiler_executable == vbsp
        assert vbsp_requests[0].game_path == game
        assert len(lighting_requests) == 1
        assert lighting_requests[0].vvis_executable == vvis
        assert lighting_requests[0].vrad_executable == vrad
        assert lighting_requests[0].game_path == game
        assert len(pak_requests) == 1 and pak_requests[0].game_path == game
        assert window.session.artifacts.starter_compile_result.success
    finally:
        window.wait_for_appearance()
        window.hide(); window.deleteLater(); app.processEvents()


def test_starter_ui_007_picking_game_dir_auto_discovers_empires_bin_tools(monkeypatch, tmp_path) -> None:
    empires_root = tmp_path / "Empires"
    game = empires_root / "empires"
    bin_dir = empires_root / "bin"
    game.mkdir(parents=True)
    bin_dir.mkdir(parents=True)
    (game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    vbsp = bin_dir / "vbsp.exe"
    vbsp.write_bytes(b"native")

    app, window, _ = _prepared(monkeypatch, tmp_path, settings=None)
    vbsp_requests = []
    game_dialog_calls = []

    class VbspService:
        def compile(self, request):
            vbsp_requests.append(request)
            request.output_bsp_path.write_bytes(b"starter BSP")
            return CompileResult(True, CompileStage.OUTPUT_VALIDATION, 0, request.command, "vbsp log", "",
                                 request.output_bsp_path, 0.0, ())

    def choose_game(parent, title, start):
        game_dialog_calls.append(start)
        return str(game)

    def fail_vbsp_dialog(*args, **kwargs):
        raise AssertionError("VBSP dialog should not open when Empires/bin/vbsp.exe exists")

    monkeypatch.setattr("ui.compile_worker.VBSPCompileService", VbspService)
    monkeypatch.setattr("ui.main_window.QFileDialog.getExistingDirectory", staticmethod(choose_game))
    monkeypatch.setattr("ui.main_window.QFileDialog.getOpenFileName", staticmethod(fail_vbsp_dialog))
    try:
        window._compile_starter()
        _wait(app, window)
        assert len(game_dialog_calls) == 1
        assert len(vbsp_requests) == 1
        assert vbsp_requests[0].compiler_executable == vbsp
        assert vbsp_requests[0].game_path == game
    finally:
        window.hide(); window.deleteLater(); app.processEvents()


def test_starter_ui_008_find_compile_tools_helpers(tmp_path) -> None:
    from source.game_paths import find_lighting_executables, find_vbsp_executable

    empires = tmp_path / "Empires"
    game = empires / "empires"
    parent_bin = empires / "bin"
    game_bin = game / "bin"
    game.mkdir(parents=True)
    (game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")

    assert find_vbsp_executable(None) is None
    assert find_vbsp_executable(game) is None

    # Fallback to <game_dir>/bin when <Empires>/bin has no vbsp.
    game_bin.mkdir()
    fallback_vbsp = game_bin / "vbsp.exe"
    fallback_vbsp.write_bytes(b"MZ")
    assert find_vbsp_executable(game) == fallback_vbsp

    # Standard <Empires>/bin takes precedence over <game_dir>/bin.
    parent_bin.mkdir()
    main_vbsp = parent_bin / "vbsp.exe"
    main_vvis = parent_bin / "vvis.exe"
    main_vrad = parent_bin / "vrad.exe"
    for tool in (main_vbsp, main_vvis, main_vrad):
        tool.write_bytes(b"MZ")
    assert find_vbsp_executable(game) == main_vbsp
    assert find_lighting_executables(main_vbsp, game) == (main_vvis, main_vrad)

    # Custom compiler folder without vvis/vrad falls back to <Empires>/bin.
    custom_vbsp = tmp_path / "custom" / "vbsp.exe"
    custom_vbsp.parent.mkdir()
    custom_vbsp.write_bytes(b"MZ")
    assert find_lighting_executables(custom_vbsp, game) == (main_vvis, main_vrad)


def test_starter_ui_009_compile_from_empires_maps_dir_stays_clean(monkeypatch, tmp_path) -> None:
    """Saving a VMF inside <empires>/maps/ must not leave *_compile_starter.bsp or maps/materials/ behind."""

    from source.compiler import CompileResult, CompileStage

    app, window, _unused = _prepared(monkeypatch, tmp_path)
    empires_root = tmp_path / "Empires"
    game = empires_root / "empires"
    maps_dir = game / "maps"
    bin_dir = empires_root / "bin"
    maps_dir.mkdir(parents=True)
    bin_dir.mkdir(parents=True)
    (game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    (bin_dir / "vbsp.exe").write_bytes(b"native")

    vmf_in_maps = maps_dir / "my_battle.vmf"
    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getSaveFileName",
        staticmethod(lambda *a, **k: (str(vmf_in_maps), "Valve Map (*.vmf)")),
    )
    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getExistingDirectory",
        staticmethod(lambda *a, **k: str(game)),
    )

    requests = []

    class VbspService:
        def compile(self, request):
            requests.append(request)
            request.output_bsp_path.write_bytes(b"compiled BSP")
            return CompileResult(
                True, CompileStage.OUTPUT_VALIDATION, 0, request.command, "vbsp log", "",
                request.output_bsp_path, 0.0, (),
            )

    monkeypatch.setattr("ui.compile_worker.VBSPCompileService", VbspService)
    try:
        window._export_starter_vmf()
        window.wait_for_pending_io()
        assert vmf_in_maps.is_file()
        # Exporting inside <game>/maps/ writes overview assets into <game>/materials/maps and <game>/resource/maps,
        # NOT into <game>/maps/materials/.
        assert not (maps_dir / "materials").exists()
        assert not (maps_dir / "resource").exists()
        assert (game / "materials" / "maps" / "my_battle.vtf").is_file()
        assert (game / "materials" / "maps" / "my_battle.vmt").is_file()
        assert (game / "resource" / "maps" / "my_battle.txt").is_file()
        assert (maps_dir / "my_battle.res").is_file()
        res_text = (maps_dir / "my_battle.res").read_text(encoding="utf-8")
        assert '"maps/my_battle.bsp" "file"' in res_text
        assert '"maps/my_battle.res" "file"' in res_text
        assert '"resource/maps/my_battle.txt" "file"' in res_text

        window._compile_starter()
        _wait(app, window)
        assert len(requests) == 1
        # Intermediate *_compile_starter.vmf/.bsp must be staged outside <game>/maps/.
        assert requests[0].input_vmf_path.parent.resolve() != maps_dir.resolve()
        assert not list(maps_dir.glob("*_compile_starter*"))
        assert (maps_dir / "my_battle.bsp").is_file()
        assert (maps_dir / "my_battle.res").is_file()
        assert window.session.artifacts.starter_bsp_path == maps_dir / "my_battle.bsp"
        assert window.session.artifacts.deployed_bsp_path == maps_dir / "my_battle.bsp"
    finally:
        window.hide()
        window.deleteLater()
        app.processEvents()


def test_compile_starter_in_custom_folder_places_bsp_in_local_maps_without_wrapper_clutter(
    tmp_path: Path, monkeypatch
) -> None:
    from source.compiler import CompileResult, CompileStage

    app, window, _unused = _prepared(monkeypatch, tmp_path)
    empires_root = tmp_path / "Empires"
    game = empires_root / "empires"
    custom_dir = game / "custom" / "emp_procedural_smallcanyon"
    bin_dir = empires_root / "bin"
    custom_dir.mkdir(parents=True)
    bin_dir.mkdir(parents=True)
    (game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    (bin_dir / "vbsp.exe").write_bytes(b"native")
    vmf_in_custom = custom_dir / "emp_procedural_smallcanyon.vmf"

    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getSaveFileName",
        staticmethod(lambda *a, **k: (str(vmf_in_custom), "Valve Map (*.vmf)")),
    )
    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getExistingDirectory",
        staticmethod(lambda *a, **k: str(game)),
    )

    requests = []

    class VbspService:
        def compile(self, request):
            requests.append(request)
            request.output_bsp_path.write_bytes(b"VBSP" + b"\x00" * 32)
            return CompileResult(
                True, CompileStage.OUTPUT_VALIDATION, 0, request.command, "vbsp log", "",
                request.output_bsp_path, 0.0, (),
            )

    monkeypatch.setattr("ui.compile_worker.VBSPCompileService", VbspService)
    try:
        window._export_starter_vmf()
        window.wait_for_pending_io()
        assert vmf_in_custom.is_file()
        assert (custom_dir / "maps" / "emp_procedural_smallcanyon.res").is_file()

        window._compile_starter()
        _wait(app, window)
        assert len(requests) == 1
        # Intermediate *_compile_starter.* must be staged outside <game>/custom/
        assert not list(custom_dir.glob("*_compile_starter*"))
        # Clean <map>.bsp lands directly in <save_folder>/maps/ beside <map>.res AND in <game>/maps/
        assert (custom_dir / "maps" / "emp_procedural_smallcanyon.bsp").is_file()
        assert (custom_dir / "maps" / "emp_procedural_smallcanyon.res").is_file()
        assert (game / "maps" / "emp_procedural_smallcanyon.bsp").is_file()
        assert window.session.artifacts.starter_bsp_path == custom_dir / "maps" / "emp_procedural_smallcanyon.bsp"
        assert window.session.artifacts.deployed_bsp_path == game / "maps" / "emp_procedural_smallcanyon.bsp"
    finally:
        window.hide()
        window.deleteLater()
        app.processEvents()


def test_one_click_direct_compile_stages_starter_vmf_without_prior_export(tmp_path, monkeypatch) -> None:
    """Clicking Compile BSP directly after terrain generation (without prior VMF export) must not crash."""

    app = QApplication.instance() or QApplication([])
    empires_root = tmp_path / "Empires"
    game = empires_root / "empires"
    bin_dir = empires_root / "bin"
    game.mkdir(parents=True)
    bin_dir.mkdir(parents=True)
    (game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    (bin_dir / "vbsp.exe").write_bytes(b"native")

    settings = QSettings(str(tmp_path / "ui_direct.ini"), QSettings.Format.IniFormat)
    settings.setValue(GAME_DIR_KEY, str(game))
    settings.setValue(COMPILER_PATH_KEY, str(bin_dir / "vbsp.exe"))

    controller = ProjectController(phase1_project())
    controller.replace_terrain(generate_terrain(controller.state, sampling=GridSampling(9, 5)))
    wine = tmp_path / "fake-wine"
    wine.write_text("#!/bin/sh\n", encoding="utf-8")
    window = MainWindow(controller, settings=settings, wine_executable=wine)
    window.show()
    app.processEvents()

    requests = []

    class VbspService:
        def compile(self, request):
            requests.append(request)
            request.output_bsp_path.write_bytes(b"VBSP" + b"\x00" * 32)
            return CompileResult(
                True, CompileStage.OUTPUT_VALIDATION, 0, request.command, "vbsp log", "",
                request.output_bsp_path, 0.0, (),
            )

    monkeypatch.setattr("ui.compile_worker.VBSPCompileService", VbspService)
    try:
        assert window.session.artifacts.starter_vmf_path is None
        window._compile_starter()
        _wait(app, window)
        assert len(requests) == 1
        assert requests[0].input_vmf_path.is_file()
        assert window.session.artifacts.starter_bsp_path is not None
        assert window.session.artifacts.starter_bsp_path.is_file()
        assert window.session.artifacts.deployed_bsp_path is not None
        assert window.session.artifacts.deployed_bsp_path.is_file()
    finally:
        window.hide()
        window.deleteLater()
        app.processEvents()
