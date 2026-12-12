"""Focused release-candidate tests for PHA-C8J tester enablement."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace

from core import CLIP_MATERIAL_ALL, MinimapSettings, analyze_terrain, load_project, render_minimap
from source import SourceExportSettings, build_vmf_document, write_vmf_file
from source.vmf_scene import compare_vmf_structure
from source.vmf_scene_io_service import (
    VmfSceneExportRequest,
    VmfSceneIoService,
    VmfSceneLoadRequest,
    VmfSidecarLoadRequest,
    VmfSidecarSaveRequest,
)
from tools.prepare_release import prepare_archive
from tools.release_info import load_release_info, source_commit
from tools.release_manifest import CHECK_NAMES, build_manifest, manifest_json


REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_ROOT = REPO_ROOT / "examples" / "v2"
VERSION_COMMAND = (
    [sys.executable, "-m", "tools.release_info"]
    if sys.platform == "win32"
    else ["bash", str(REPO_ROOT / "terrain.sh"), "--version"]
)
SMOKE_COMMAND = [sys.executable, "-m", "tools.release_smoke"]


def test_authoritative_release_identifier_and_version_command_are_consistent() -> None:
    info = load_release_info(REPO_ROOT)
    config = json.loads((REPO_ROOT / "config" / "release.json").read_text(encoding="utf-8"))
    assert config["release_identifier"] == info.release_identifier

    first = subprocess.run(VERSION_COMMAND, cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", check=False)
    second = subprocess.run(VERSION_COMMAND, cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", check=False)
    assert first.returncode == second.returncode == 0
    assert first.stdout == second.stdout
    assert first.stderr == second.stderr == ""
    assert info.product_name in first.stdout
    assert f"Release: {info.release_identifier}" in first.stdout
    assert f"Status: {info.release_status}" in first.stdout
    assert f"Source commit: {source_commit(REPO_ROOT)}" in first.stdout


def test_release_identity_is_not_manually_duplicated_in_runtime_sources() -> None:
    info = load_release_info(REPO_ROOT)
    source_files = (
        REPO_ROOT / "terrain.sh",
        REPO_ROOT / "core" / "release_info.py",
        REPO_ROOT / "tools" / "release_info.py",
        REPO_ROOT / "tools" / "release_manifest.py",
        REPO_ROOT / "tools" / "prepare_release.py",
        REPO_ROOT / "ui" / "app.py",
        REPO_ROOT / "ui" / "main_window.py",
    )
    for path in source_files:
        assert info.release_identifier not in path.read_text(encoding="utf-8")
    assert list((REPO_ROOT / "config").glob("release*.json")) == [REPO_ROOT / "config" / "release.json"]


def test_public_ui_title_exposes_product_name_without_version() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from ui import ProjectController, new_project_state
    from ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow(ProjectController(new_project_state()))
    info = load_release_info(REPO_ROOT)
    assert window.windowTitle().startswith(f"{info.product_name} —")
    assert info.release_identifier not in window.windowTitle()
    window.close()
    window.deleteLater()
    app.processEvents()


def test_every_example_loads_as_schema_valid_and_has_no_absolute_path() -> None:
    examples = sorted(EXAMPLE_ROOT.glob("*.tgv2.json"))
    assert len(examples) >= 2
    absolute_patterns = (str(REPO_ROOT), "/home/", "/run/media/", "C:\\", "D:\\")
    for path in examples:
        state = load_project(path)
        assert state.schema_version == 3
        payload = json.loads(path.read_text(encoding="utf-8"))
        strings = json.dumps(payload, ensure_ascii=False)
        assert not any(pattern in strings for pattern in absolute_patterns)


def test_inputs_only_example_is_read_only_and_does_not_generate() -> None:
    path = EXAMPLE_ROOT / "tester_quick_flat.tgv2.json"
    before = path.read_bytes()
    state = load_project(path)
    assert state.terrain_result is None
    assert path.read_bytes() == before


def test_generated_example_restores_exact_terrain_snapshot() -> None:
    path = EXAMPLE_ROOT / "tester_hills_reference.tgv2.json"
    before = path.read_bytes()
    first = load_project(path)
    second = load_project(path)
    assert first.terrain_result is not None
    assert second.terrain_result == first.terrain_result
    assert first.terrain_result.heightfield.values.flags.writeable is False
    assert path.read_bytes() == before


def test_examples_render_analyze_export_and_reimport_without_mutation(tmp_path: Path) -> None:
    vmf_service = VmfSceneIoService()
    for path in sorted(EXAMPLE_ROOT.glob("*.tgv2.json")):
        before = path.read_bytes()
        state = load_project(path)
        terrain = state.terrain_result
        if terrain is None:
            from core import GridSampling, generate_terrain

            terrain = generate_terrain(state, sampling=GridSampling(9, 7))
            # The normal export requires the committed snapshot; committing
            # freshly generated terrain is the intended workflow, not a mutation
            # of the example file (which is verified byte-identical below).
            state = replace(state, terrain_result=terrain)
        assert analyze_terrain(state, terrain, settings=state.terrain_analysis_settings) is not None
        minimap = render_minimap(
            state,
            terrain,
            MinimapSettings(state.minimap_width_px, state.minimap_height_px),
        )
        minimap.save_png(tmp_path / f"{path.stem}.png")
        document = build_vmf_document(
            state,
            terrain,
            SourceExportSettings(
                power=2,
                tiles_x=2,
                tiles_y=1,
                base_brush_depth_hu=max(1.0, terrain.max_height_hu - terrain.min_height_hu + 1.0),
                material="dev/dev_measuregeneric01",
            ),
        )
        vmf_path = tmp_path / f"{path.stem}.vmf"
        write_vmf_file(document, vmf_path)
        vmf_before = vmf_path.read_bytes()

        loaded = vmf_service.load_scene(
            VmfSceneLoadRequest(
                vmf_path=vmf_path,
                use_disk_cache=False,
                load_sidecar=False,
                build_preview_package=False,
            )
        )
        backend = loaded.backend
        assert backend.displacement_engine.patch_count == 2
        assert loaded.analysis_report is not None

        bounds = backend.surface.bounds
        cx = 0.5 * (bounds.min_x + bounds.max_x)
        cy = 0.5 * (bounds.min_y + bounds.max_y)
        backend.add_block_volume_box(cx - 128.0, cy - 128.0, cx + 128.0, cy + 128.0, full_height=True, material=CLIP_MATERIAL_ALL)
        sidecar = vmf_service.save_sidecar(
            VmfSidecarSaveRequest(
                overlay=backend.overlay,
                source_vmf_path=vmf_path,
                target_path=tmp_path / f"{path.stem}.mapire.json",
            )
        )
        reloaded_overlay = vmf_service.load_sidecar(VmfSidecarLoadRequest(sidecar.saved_path)).overlay
        assert reloaded_overlay.to_dict() == backend.overlay.to_dict()

        merged_path = tmp_path / f"{path.stem}_mapire.vmf"
        exported = vmf_service.export_scene(
            VmfSceneExportRequest(
                source_vmf_path=vmf_path,
                overlay=reloaded_overlay,
                output_vmf_path=merged_path,
            )
        )
        assert exported.report.block_volumes_added_count == 1
        assert compare_vmf_structure(vmf_path, merged_path).is_lossless
        assert vmf_path.read_bytes() == vmf_before
        assert path.read_bytes() == before


def test_release_smoke_is_offline_bounded_and_nonfatal_without_real_vbsp() -> None:
    import time

    started = time.monotonic()
    first = subprocess.run(SMOKE_COMMAND, cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", check=False)
    elapsed_first = time.monotonic() - started
    second = subprocess.run(SMOKE_COMMAND, cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", check=False)
    assert first.returncode == second.returncode == 0
    assert first.stdout == second.stdout
    assert first.stderr == second.stderr == ""
    assert elapsed_first < 40.0, f"release_smoke exceeded 40s budget ({elapsed_first:.2f}s)"
    assert "V2 release smoke: PASS" in first.stdout
    assert "Non-destructive VMF overlay: PASS" in first.stdout
    assert "network: not used" in first.stdout
    assert "Real Wine/VBSP: optional and not required" in first.stdout
    smoke_source = (REPO_ROOT / "tools" / "release_smoke.py").read_text(encoding="utf-8")
    assert "vmf_import" not in smoke_source
    assert "imported_map" not in smoke_source
    assert "VmfSceneIoService" in smoke_source
    assert "compare_vmf_structure" in smoke_source


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX terrain.sh launcher help check")
def test_quickstart_commands_are_present_in_launcher_help() -> None:
    help_result = subprocess.run(
        ["bash", str(REPO_ROOT / "terrain.sh"), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert help_result.returncode == 0
    quickstart = (REPO_ROOT / "wiki" / "Getting-Started.md").read_text(encoding="utf-8")
    for option in ("--version", "--doctor", "--setup-v2", "--repair-v2", "--gui", "--smoke-v2"):
        assert option in help_result.stdout
        assert f"./terrain.sh {option}" in quickstart


def test_release_manifest_contains_actual_identity_checks_and_archive_policy(tmp_path: Path) -> None:
    manifest = build_manifest(REPO_ROOT)
    info = load_release_info(REPO_ROOT)
    assert manifest["release_identifier"] == info.release_identifier
    assert manifest["source_commit"] == source_commit(REPO_ROOT)
    assert set(manifest["checks"]) == set(CHECK_NAMES)
    assert manifest["runtime_requirements"] == "config/requirements.txt"
    assert manifest["known_limitations"] == "wiki/Known-Limitations.md"
    assert manifest["examples"] == [
        "examples/v2/tester_hills_reference.tgv2.json",
        "examples/v2/tester_quick_flat.tgv2.json",
    ]
    assert "venv" in manifest["archive_policy"]["excluded"]
    assert "AGENTS_old.md" in manifest["archive_policy"]["excluded"]
    output = tmp_path / "tester-release.tar.gz"
    prepare_archive(REPO_ROOT, output, checks=("standard_suite=passed", "core_boundary=passed"))
    with tarfile.open(output, "r:gz") as archive:
        names = tuple(member.name for member in archive.getmembers())
        assert any(name.endswith("/release/manifest.json") for name in names)
        assert any(name.endswith("/wiki/Home.md") for name in names)
        assert all("/venv/" not in name and "__pycache__" not in name for name in names)
        assert all(not name.endswith((".pyc", ".bsp", ".vmf", ".png", ".raw")) for name in names)
        assert all(not name.endswith("/AGENTS_old.md") for name in names)
        private_patterns = (
            re.compile(rb"/home/[A-Za-z0-9_.-]+/"),
            re.compile(rb"/run/media/[A-Za-z0-9_.-]+/"),
            re.compile(rb"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/SteamLibrary", re.IGNORECASE),
            re.compile(rb"\b192\.168\.[0-9]+\.[0-9]+\b"),
            re.compile(rb"public ip:\s*[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+", re.IGNORECASE),
            re.compile(rb"\[U:1:[0-9]+\]"),
        )
        for member in archive.getmembers():
            if not member.isfile():
                continue
            data = archive.extractfile(member).read()
            for pattern in private_patterns:
                match = pattern.search(data)
                assert match is None, f"Private pattern {match.group(0)!r} leaked into {member.name}"
        manifest_member = next(name for name in names if name.endswith("/release/manifest.json"))
        bundled = json.loads(archive.extractfile(manifest_member).read())
        assert bundled["release_identifier"] == info.release_identifier
        assert bundled["source_commit"] == source_commit(REPO_ROOT)
    assert manifest_json(manifest).endswith("\n")


def test_release_materials_state_scope_and_dependency_policy_are_explicit() -> None:
    limitations = (REPO_ROOT / "wiki" / "Known-Limitations.md").read_text(encoding="utf-8")
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    wiki_home = (REPO_ROOT / "wiki" / "Home.md").read_text(encoding="utf-8")
    for phrase in (
        "power 4",
        "VBSP",
        "displacement",
        "VVIS",
        "VRAD",
    ):
        assert phrase.casefold() in limitations.casefold()
    assert "Mapire" in readme
    assert "Mapire" in wiki_home
    import tomllib

    requirements = {
        line.strip()
        for line in (REPO_ROOT / "config" / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pyproject_deps = set(pyproject["project"]["dependencies"])
    assert requirements == pyproject_deps == {"Pillow>=10.0", "numpy>=1.26", "PySide6>=6.6", "srctools>=2.7.0"}
    assert not (REPO_ROOT / "AGENTS_old.md").exists()
