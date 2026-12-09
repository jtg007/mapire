"""Headless unit and integration tests for EditorSession, WorkspaceCoordinator, VmfSceneIoService, and ExportAndCompileService (Stage 6b).

Covers without instantiating a single Qt widget or ``QApplication``:
1. Dual-mode session lifecycle (Procedural Project <-> Non-Destructive VMF Overlay)
   including seamless ``SceneBackend`` / ``ProceduralSceneBackend`` switching via
   ``active_backend()``.
2. Unified dirty, undo, redo, reset, and save routing across both modes with zero
   cross-mode state pollution.
3. Atomic invalidation of all cached export, VMF, compile, and preview artifacts
   on command execution, undo, redo, mode switches, ``game_dir`` changes, and reloads.
4. End-to-end immutable DTO roundtrips and error/cancellation paths across
   ``VmfSceneIoService`` and ``ExportAndCompileService``.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from srctools import VMF
from srctools.keyvalues import Keyvalues

from core import (
    AddManualProp, AddTexturePaintStrokes, GridSampling, ManualProp, Point2D,
    SetSeed, SkyboxSettings, StructureKind, TerrainAnalysisSettings,
    TerrainStyle, TexturePaintMode, TexturePaintStroke, generate_terrain,
)
from core.scene import (
    EntityOverride, PROCEDURAL_CAPABILITIES, ProceduralSceneBackend, SceneBackend,
    VmfOverlayDocument, VmfOverlaySceneBackend, save_overlay_sidecar,
)
from source import (
    CompileDiagnostic, CompilePreparationResult, CompileResult, CompileStage,
    DiagnosticSeverity, ExportAndCompileService, MinimapExportRequest,
    StarterVmfExportRequest, TerrainVmfExportRequest, VmfPreviewBuildRequest,
    VmfSceneExportRequest, VmfSceneIoService, VmfSceneLoadRequest,
    VmfSidecarLoadRequest, VmfSidecarSaveRequest, VmfSkyboxPatchRequest,
)
from source.compiler import BSP_HEADER_MAGIC, CompileProfile, LightingCompileResult
from source.vmf_skybox_patch import VMFSkyboxPatchError
from tests.fixtures.project import phase1_project
from ui.editor_session import ArtifactState, EditorMode, EditorSession
from ui.project_controller import ProjectController
from ui.tools import EditorTool
from ui.workspace_coordinator import WorkspaceCoordinator


# ---------------------------------------------------------------------------
# Synthetic Offline Fixtures
# ---------------------------------------------------------------------------


def _procedural_base_state():
    base = phase1_project()
    return replace(
        base, map_name="emp_stage6b_canyon", minimap_width_px=64, minimap_height_px=64,
        terrain_settings=replace(base.terrain_settings, style=TerrainStyle.CANYON, terrain_height_hu=256.0, cover_density=1.5),
        terrain_analysis_settings=TerrainAnalysisSettings(max_slope_degrees=40.0),
    )


def _attach_fast_terrain(controller: ProjectController):
    terrain = generate_terrain(controller.generation_state, sampling=GridSampling(9, 7))
    assert controller.attach_terrain_result(
        terrain, generation_revision=controller.generation_revision, generation_state=controller.generation_state
    )
    return terrain


def _disp_rows(power: int, *, normal: str = "0 0 1", dist: str = "0", alpha: str = "0") -> tuple[str, str, str]:
    size = (1 << power) + 1
    n_lines, d_lines, a_lines = [], [], []
    for r in range(size):
        n_lines.append(f'\t\t\t\t"row{r}" "{" ".join([normal] * size)}"')
        d_lines.append(f'\t\t\t\t"row{r}" "{" ".join([dist] * size)}"')
        a_lines.append(f'\t\t\t\t"row{r}" "{" ".join([alpha] * size)}"')
    return "\n".join(n_lines), "\n".join(d_lines), "\n".join(a_lines)


def _write_synthetic_vmf(path: Path) -> Path:
    """Write an offline Source VMF with 2 shared-seam displacements, a world solid, and Empires entities."""

    n_txt, d_txt, a_txt = _disp_rows(2)
    zero_offsets = n_txt.replace("0 0 1", "0 0 0")

    def _side(sid: int, plane: str, mat: str, uax: str, vax: str, extra: str = "") -> str:
        return (
            f'\t\tside\n\t\t{{\n\t\t\t"id" "{sid}"\n\t\t\t"plane" "{plane}"\n'
            f'\t\t\t"material" "{mat}"\n\t\t\t"uaxis" "{uax}"\n\t\t\t"vaxis" "{vax}"\n'
            f'\t\t\t"rotation" "0"\n\t\t\t"lightmapscale" "16"\n\t\t\t"smoothing_groups" "0"\n{extra}\t\t}}'
        )

    def _disp_solid(solid_id: int, side_base: int, x0: int, x1: int) -> str:
        disp = (
            f'\t\t\tdispinfo\n\t\t\t{{\n\t\t\t\t"power" "2"\n\t\t\t\t"startposition" "[{x0} -512 0]"\n'
            f'\t\t\t\t"elevation" "0"\n\t\t\t\t"subdiv" "0"\n'
            f'\t\t\t\tnormals\n\t\t\t\t{{\n{n_txt}\n\t\t\t\t}}\n'
            f'\t\t\t\tdistances\n\t\t\t\t{{\n{d_txt}\n\t\t\t\t}}\n'
            f'\t\t\t\toffsets\n\t\t\t\t{{\n{zero_offsets}\n\t\t\t\t}}\n'
            f'\t\t\t\toffset_normals\n\t\t\t\t{{\n{n_txt}\n\t\t\t\t}}\n'
            f'\t\t\t\talphas\n\t\t\t\t{{\n{a_txt}\n\t\t\t\t}}\n'
            f'\t\t\t\ttriangle_tags\n\t\t\t\t{{\n\t\t\t\t}}\n'
            f'\t\t\t\tallowed_verts\n\t\t\t\t{{\n\t\t\t\t\t"10" "-1 -1 -1 -1 -1 -1 -1 -1 -1 -1"\n\t\t\t\t}}\n'
            f'\t\t\t}}\n'
        )
        sides = "\n".join((
            _side(side_base, f"({x0} 512 0) ({x1} 512 0) ({x1} -512 0)", "NATURE/BLENDGRASSGRAVEL001A", "[1 0 0 0] 0.25", "[0 -1 0 0] 0.25", disp),
            _side(side_base + 1, f"({x0} -512 -64) ({x1} -512 -64) ({x1} 512 -64)", "TOOLS/TOOLSNODRAW", "[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"),
            _side(side_base + 2, f"({x0} 512 0) ({x0} -512 0) ({x0} -512 -64)", "TOOLS/TOOLSNODRAW", "[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),
            _side(side_base + 3, f"({x1} -512 0) ({x1} 512 0) ({x1} 512 -64)", "TOOLS/TOOLSNODRAW", "[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),
            _side(side_base + 4, f"({x1} 512 0) ({x0} 512 0) ({x0} 512 -64)", "TOOLS/TOOLSNODRAW", "[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),
            _side(side_base + 5, f"({x0} -512 0) ({x1} -512 0) ({x1} -512 -64)", "TOOLS/TOOLSNODRAW", "[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),
        ))
        return f'\tsolid\n\t{{\n\t\t"id" "{solid_id}"\n{sides}\n\t}}'

    vmf_text = f"""versioninfo
{{
\t"editorversion" "400"
\t"editorbuild" "8864"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}}
world
{{
\t"id" "1"
\t"mapversion" "1"
\t"classname" "worldspawn"
\t"skyname" "sky_day01_01"
{_disp_solid(10, 100, -512, 0)}
{_disp_solid(20, 200, 0, 512)}
}}
entity
{{
\t"id" "501"
\t"classname" "prop_static"
\t"origin" "-256 0 0"
\t"angles" "0 45 0"
\t"model" "models/props_foliage/tree_pine04.mdl"
}}
entity
{{
\t"id" "502"
\t"classname" "emp_imp_commander"
\t"origin" "-384 0 16"
\t"angles" "0 0 0"
}}
entity
{{
\t"id" "503"
\t"classname" "emp_nf_commander"
\t"origin" "384 0 16"
\t"angles" "0 180 0"
}}
entity
{{
\t"id" "504"
\t"classname" "env_fog_controller"
\t"origin" "0 0 64"
\t"fogenable" "1"
\t"fogcolor" "180 195 210"
\t"fogstart" "2000"
\t"fogend" "22000"
\t"farz" "65536"
\t"spawnflags" "1"
}}
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(vmf_text, encoding="utf-8")
    return path


def _make_fake_empires_env(root: Path, *, include_lighting_tools: bool = True) -> tuple[Path, Path]:
    """Create a minimal cross-platform fake Empires directory + VBSP/VVIS/VRAD executables."""

    sdk_root = root / "Empires"
    game_dir = sdk_root / "empires"
    bin_dir = sdk_root / "bin"
    (game_dir / "maps").mkdir(parents=True, exist_ok=True)
    bin_dir.mkdir(parents=True, exist_ok=True)
    (game_dir / "gameinfo.txt").write_text('"GameInfo"\n{\n\tgame "Empires"\n}\n', encoding="utf-8")
    (sdk_root / "hl2.exe").write_bytes(b"MZ_FAKE_HL2")
    vbsp = bin_dir / "vbsp.exe"
    vbsp.write_bytes(b"MZ_FAKE_VBSP")
    if include_lighting_tools:
        (bin_dir / "vvis.exe").write_bytes(b"MZ_FAKE_VVIS")
        (bin_dir / "vrad.exe").write_bytes(b"MZ_FAKE_VRAD")
    return game_dir, vbsp


def _write_minimal_source_bsp(path: Path) -> Path:
    """Write a minimal valid Source BSP v20 header with 64 zero-length lump entries (1036 bytes)."""

    import struct

    header = bytearray(8 + 64 * 16 + 4)
    header[0:4] = BSP_HEADER_MAGIC
    struct.pack_into("<i", header, 4, 20)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(header))
    return path


# ---------------------------------------------------------------------------
# 1. Dual-Mode Session Lifecycle & SceneBackend / ProceduralSceneBackend Seam
# ---------------------------------------------------------------------------


def test_dual_mode_lifecycle_and_active_scene_backend_handoff(tmp_path: Path) -> None:
    ctrl = ProjectController(_procedural_base_state())
    coord = WorkspaceCoordinator(ctrl)
    session = coord.session

    # Before terrain exists: procedural mode active, active_backend() is None
    assert coord.mode is EditorMode.PROCEDURAL
    assert session.is_procedural_mode is True
    assert session.is_vmf_overlay_mode is False
    assert coord.capabilities == PROCEDURAL_CAPABILITIES
    assert coord.active_backend() is None
    assert session.allowed_editor_tools() is None

    # Generate terrain -> active_backend() exposes ProceduralSceneBackend via SceneBackend protocol
    terrain = _attach_fast_terrain(ctrl)
    proc_backend = coord.active_backend()
    assert isinstance(proc_backend, ProceduralSceneBackend)
    assert isinstance(proc_backend, SceneBackend)
    assert proc_backend.scene_name == "emp_stage6b_canyon"
    assert proc_backend.surface.primary_heightfield is terrain.heightfield
    hit = proc_backend.surface.sample_ground(0.0, 0.0)
    assert hit is not None
    # Repeated active_backend() calls on the same revision reuse the cached ProceduralSceneBackend
    assert coord.active_backend() is proc_backend

    # Unified scene_analysis() works directly on ProceduralSceneBackend
    proc_scene_report = coord.scene_analysis()
    assert proc_scene_report is not None
    assert proc_scene_report.scene_name == "emp_stage6b_canyon"

    # Mutating procedural props advances state_revision and refreshes ProceduralSceneBackend atomically
    ctrl.add_manual_prop("rock_large", 128.0, -128.0)
    proc_backend_after_prop = coord.active_backend()
    assert isinstance(proc_backend_after_prop, ProceduralSceneBackend)
    assert proc_backend_after_prop is not proc_backend
    assert any(obj.kind == "prop" for obj in proc_backend_after_prop.objects.active_objects())

    # Open non-destructive VMF scene -> transitions cleanly to VMF_OVERLAY mode & VmfOverlaySceneBackend
    vmf_path = _write_synthetic_vmf(tmp_path / "emp_test_overlay.vmf")
    loaded = coord.open_vmf_scene(vmf_path, use_disk_cache=False)
    assert coord.mode is EditorMode.VMF_OVERLAY
    assert session.is_vmf_overlay_mode is True
    assert session.active_document_path == vmf_path
    vmf_backend = coord.active_backend()
    assert vmf_backend is loaded.backend
    assert isinstance(vmf_backend, VmfOverlaySceneBackend)
    assert isinstance(vmf_backend, SceneBackend)
    assert coord.capabilities.read_only_base is True
    assert coord.capabilities.supports_procedural_generation is False
    allowed_tools = session.allowed_editor_tools()
    assert allowed_tools is not None
    assert EditorTool.SCULPT in allowed_tools
    assert EditorTool.TEXTURE_PAINT in allowed_tools  # unlocked in VMF 3b for displacement VMFs
    assert EditorTool.STRUCTURE in allowed_tools  # unlocked in VMF 6b for func_detail structures
    assert EditorTool.CURVE_ROUTE not in allowed_tools
    assert "[VMF Overlay] emp_test_overlay.vmf" in session.window_title()

    # Procedural command dispatch through coordinator is locked while VMF overlay is active
    with pytest.raises(RuntimeError, match="locked"):
        coord.execute(SetSeed(777))

    # Unified scene_analysis() now analyzes the active VmfOverlaySceneBackend
    vmf_scene_report = coord.scene_analysis()
    assert vmf_scene_report is not None
    assert vmf_scene_report.scene_name == "emp_test_overlay"

    # Close VMF scene -> returns cleanly to procedural mode and restores ProceduralSceneBackend
    coord.close_vmf_scene()
    assert coord.mode is EditorMode.PROCEDURAL
    assert session.is_procedural_mode is True
    restored_backend = coord.active_backend()
    assert isinstance(restored_backend, ProceduralSceneBackend)
    assert restored_backend.scene_name == "emp_stage6b_canyon"
    assert any(obj.kind == "prop" for obj in restored_backend.objects.active_objects())


# ---------------------------------------------------------------------------
# 2. Unified Dirty, Undo, Redo, Reset & Save Routing Without Cross-Pollution
# ---------------------------------------------------------------------------


def test_unified_dirty_undo_redo_reset_and_save_routing_isolated_per_mode(tmp_path: Path) -> None:
    ctrl = ProjectController(_procedural_base_state())
    coord = WorkspaceCoordinator(ctrl)

    assert not coord.is_dirty
    assert not coord.can_undo
    assert not coord.can_redo
    # Staging pending map config matching existing state does NOT falsely flag dirty
    coord.stage_pending_map_config(ctrl.state.map_config_text)
    assert not coord.is_dirty
    coord.stage_pending_map_config("emp_sv_reinforcements_be 250")
    assert coord.is_dirty is True
    coord.stage_pending_map_config(ctrl.state.map_config_text)
    assert not coord.is_dirty
    _attach_fast_terrain(ctrl)

    # Procedural edits + buffered map config
    initial_seed = ctrl.state.seed
    coord.execute(SetSeed(initial_seed + 11))
    _attach_fast_terrain(ctrl)
    coord.execute(
        AddManualProp(
            ManualProp(prop_id="mp-1", kind_id="rock_large", x=256.0, y=256.0, yaw_degrees=30.0)
        )
    )
    coord.stage_pending_map_config("emp_sv_reinforcements_be 250")

    proc_rev_before_vmf = ctrl.state_revision
    proc_undo_depth_before_vmf = ctrl.history.undo_depth
    assert coord.is_dirty is True
    assert coord.can_undo is True
    assert proc_undo_depth_before_vmf == 2

    # Enter VMF Overlay mode: active mode starts clean with empty overlay history,
    # while procedural unsaved state remains preserved underneath!
    vmf_path = _write_synthetic_vmf(tmp_path / "routing_map.vmf")
    orig_vmf_sha = hashlib.sha256(vmf_path.read_bytes()).hexdigest()
    coord.open_vmf_scene(vmf_path, use_disk_cache=False, build_preview_package=False)

    assert coord.mode is EditorMode.VMF_OVERLAY
    assert coord.is_dirty is False
    assert coord.session.has_any_unsaved_changes is True
    assert coord.can_undo is False
    assert coord.can_redo is False

    # Perform 2 VMF overlay edits (entity add + overlay route using resolved track width)
    added = coord.scene_controller.add_entity(
        "prop_static",
        (64.0, 64.0, 0.0),
        model="models/props_foliage/rock_coast02a.mdl",
    )
    assert added is not None
    route = coord.add_vmf_overlay_route(((-256.0, -128.0), (256.0, 128.0)))
    assert route is not None
    assert coord.is_dirty is True
    assert coord.can_undo is True

    # Undo twice & Redo once in VMF mode: procedural timeline must stay 100% untouched!
    assert coord.undo() is True
    assert coord.can_redo is True
    assert coord.scene_controller.vmf_backend.overlay.routes == ()
    assert coord.undo() is True
    assert coord.scene_controller.vmf_backend.objects.get(added.object_id) is None
    assert coord.undo() is False  # VMF stack exhausted; does NOT spill into procedural stack!

    assert ctrl.state_revision == proc_rev_before_vmf
    assert ctrl.history.undo_depth == proc_undo_depth_before_vmf
    assert ctrl.state.seed == initial_seed + 11
    assert len(ctrl.state.manual_props) == 1

    assert coord.redo() is True
    assert coord.scene_controller.vmf_backend.objects.get(added.object_id) is not None
    assert coord.is_dirty is True

    # Unified Save in VMF mode writes sidecar (*.mapire.json) and marks VMF overlay clean
    vmf_save = coord.save()
    assert vmf_save.mode is EditorMode.VMF_OVERLAY
    assert vmf_save.saved_path.name == "routing_map.mapire.json"
    assert vmf_save.saved_path.is_file()
    assert coord.is_dirty is False
    assert hashlib.sha256(vmf_path.read_bytes()).hexdigest() == orig_vmf_sha
    # Procedural project underneath is still unsaved
    assert coord.session.is_procedural_dirty is True

    # Reset in VMF mode clears overlay back to base without touching procedural project
    coord.reset_active_document()
    assert coord.scene_controller.vmf_backend.objects.get(added.object_id) is None
    assert not coord.can_undo
    assert ctrl.state.seed == initial_seed + 11

    # Return to procedural mode -> procedural Undo/Redo and Save work cleanly
    coord.close_vmf_scene()
    assert coord.mode is EditorMode.PROCEDURAL
    assert coord.is_dirty is True
    assert coord.can_undo is True

    assert coord.undo() is True  # undoes AddManualProp
    assert ctrl.state.manual_props == ()
    assert coord.redo() is True  # redoes AddManualProp
    assert len(ctrl.state.manual_props) == 1

    project_file = tmp_path / "saved_stage6b.json"
    proc_save = coord.save(project_file)
    assert proc_save.mode is EditorMode.PROCEDURAL
    assert proc_save.saved_path == project_file
    assert project_file.is_file()
    # Pending map config was flushed automatically before saving!
    assert ctrl.state.map_config_text == "emp_sv_reinforcements_be 250"
    assert coord.is_dirty is False
    assert coord.session.has_any_unsaved_changes is False


# ---------------------------------------------------------------------------
# 3. Atomic Invalidation of Cached Export / VMF / Preview Artifacts
# ---------------------------------------------------------------------------


def test_atomic_artifact_invalidation_in_procedural_mode(tmp_path: Path) -> None:
    ctrl = ProjectController(_procedural_base_state())
    coord = WorkspaceCoordinator(ctrl)
    session = coord.session
    terrain = _attach_fast_terrain(ctrl)

    def _export_all(tag: str) -> None:
        coord.export_terrain_vmf(tmp_path / f"{tag}_terrain.vmf")
        coord.export_starter_vmf(tmp_path / f"{tag}_starter.vmf")
        coord.export_minimap(tmp_path / f"{tag}_minimap.png", size_px=128)
        session.bind_appearance_cache(
            rgb_2d=np.zeros((16, 16, 3), dtype=np.uint8),
            rgb_3d=np.zeros((16, 16, 3), dtype=np.uint8),
            terrain=ctrl.terrain_result,
            longest_side_px=16,
        )

    _export_all("r0")
    assert session.terrain_vmf_document is not None
    assert session.starter_vmf_document is not None
    assert session.artifacts.terrain_vmf_path is not None
    assert session.artifacts.starter_vmf_path is not None
    assert session.artifacts.minimap_path is not None
    assert session.cached_appearance_rgb_for(terrain) is not None

    # A) Starter-only gameplay edit (Structure): invalidates starter VMF & minimap, preserves bare terrain VMF
    ctrl.add_structure(StructureKind.BUNKER, 128.0, 128.0)
    assert session.starter_vmf_document is None
    assert session.artifacts.starter_vmf_path is None
    assert session.artifacts.deployed_minimap_path is None
    assert session.artifacts.minimap_path is None
    assert session.terrain_vmf_document is not None
    assert session.artifacts.terrain_vmf_path is not None

    # B) Texture paint / export-geometry edit: invalidates bare terrain VMF & appearance cache too
    ctrl.add_texture_paint_strokes(
        (
            TexturePaintStroke(
                mode=TexturePaintMode.CLIFF_ROCK,
                points=(Point2D(0.0, 0.0), Point2D(128.0, 128.0)),
                radius_hu=256.0,
                strength=0.8,
            ),
        )
    )
    assert session.terrain_vmf_document is None
    assert session.artifacts.terrain_vmf_path is None
    assert session.cached_appearance_rgb_for(terrain) is None

    # C) Undo & Redo invalidation: re-export at current revision, then Undo -> 0 stale artifacts!
    _export_all("r2")
    assert session.terrain_vmf_document is not None
    assert session.starter_vmf_document is not None
    assert session.artifacts.minimap_path is not None

    assert coord.undo() is True  # undoes texture paint stroke
    assert session.terrain_vmf_document is None
    assert session.starter_vmf_document is None
    assert session.artifacts.terrain_vmf_path is None
    assert session.artifacts.starter_vmf_path is None
    assert session.artifacts.minimap_path is None

    # Redo back to r2 must NOT resurrect invalidated artifact paths
    assert coord.redo() is True
    assert session.terrain_vmf_document is None
    assert session.starter_vmf_document is None
    assert session.artifacts.terrain_vmf_path is None
    assert session.artifacts.starter_vmf_path is None
    assert session.artifacts.minimap_path is None

    # D) Terrain-generating edit (SetSeed): immediately invalidates ALL artifacts even while terrain is retained
    _export_all("r3")
    assert session.terrain_vmf_document is not None
    assert session.starter_vmf_document is not None
    ctrl.set_seed(ctrl.state.seed + 99)
    assert ctrl.terrain_generation_pending is True
    assert session.terrain_vmf_document is None
    assert session.starter_vmf_document is None
    assert session.artifacts == ArtifactState(project_path=None)
    assert session.appearance_cache.rgb_2d is None

    # E) Project reload & new_project reset all artifacts atomically
    _attach_fast_terrain(ctrl)
    proj_path = tmp_path / "reload_me.json"
    coord.save(proj_path)
    _export_all("r4")
    assert session.artifacts.starter_vmf_path is not None

    coord.open_project(proj_path)
    assert session.terrain_vmf_document is None
    assert session.starter_vmf_document is None
    assert session.artifacts == ArtifactState(project_path=proj_path)

    coord.new_project()
    assert session.artifacts == ArtifactState(project_path=None)


def test_atomic_artifact_invalidation_across_mode_switches_and_vmf_edits(tmp_path: Path) -> None:
    ctrl = ProjectController(_procedural_base_state())
    coord = WorkspaceCoordinator(ctrl)
    session = coord.session
    _attach_fast_terrain(ctrl)

    coord.export_terrain_vmf(tmp_path / "before_switch_terrain.vmf")
    coord.export_starter_vmf(tmp_path / "before_switch_starter.vmf")
    assert session.terrain_vmf_document is not None
    assert session.starter_vmf_document is not None

    # Mode switch Procedural -> VMF Overlay clears procedural caches and binds VMF preview package
    vmf_path = _write_synthetic_vmf(tmp_path / "switch_scene.vmf")
    loaded = coord.open_vmf_scene(vmf_path, use_disk_cache=False, build_preview_package=True)
    assert session.terrain_vmf_document is None
    assert session.starter_vmf_document is None
    assert session.artifacts.terrain_vmf_path is None
    assert session.artifacts.starter_vmf_path is None
    assert session.vmf_preview_package is loaded.preview_package
    assert session.vmf_preview_package is not None
    assert session.is_vmf_preview_overlay_current is True

    # Export VMF scene -> vmf_export_result & last_export_report bound to current overlay revision
    exp_0 = coord.export_vmf_scene(tmp_path / "switch_scene_out0.vmf")
    assert session.vmf_export_result is exp_0
    assert coord.scene_controller.last_export_report is exp_0.report

    # VMF overlay command immediately invalidates vmf_export_result, last_export_report, and marks preview overlay dirty
    placed = coord.scene_controller.add_entity("prop_static", (32.0, 32.0, 0.0), model="models/props/crate.mdl")
    assert placed is not None
    assert session.vmf_export_result is None
    assert coord.scene_controller.last_export_report is None
    assert session.is_vmf_preview_overlay_current is False

    # Refreshing prop overlay updates preview package to current overlay_revision without reloading base VMF
    refreshed_pkg = coord.refresh_vmf_preview_prop_overlay()
    assert refreshed_pkg is not None
    assert session.is_vmf_preview_overlay_current is True

    # Export again at revision 1, then Undo & Redo -> vmf_export_result atomically cleared!
    exp_1 = coord.export_vmf_scene(tmp_path / "switch_scene_out1.vmf")
    assert session.vmf_export_result is exp_1
    assert coord.undo() is True
    assert session.vmf_export_result is None
    assert coord.scene_controller.last_export_report is None
    assert coord.redo() is True
    assert session.vmf_export_result is None

    # Loading a sidecar invalidates vmf_export_result atomically
    sidecar_path = coord.save_vmf_sidecar(tmp_path / "custom.mapire.json").saved_path
    coord.export_vmf_scene(tmp_path / "switch_scene_out2.vmf")
    assert session.vmf_export_result is not None
    coord.load_vmf_sidecar(sidecar_path)
    assert session.vmf_export_result is None

    # Changing game_dir invalidates VMF preview package and 3D viewport sync atomically
    session.mark_viewport_3d_synced()
    assert session.is_viewport_3d_synced is True
    fake_game_dir, _vbsp = _make_fake_empires_env(tmp_path / "fake_sdk")
    coord.set_game_dir(fake_game_dir)
    assert session.vmf_preview_package is None
    assert session.is_viewport_3d_synced is False

    # Closing VMF scene clears all VMF state and 3D viewport sync cleanly
    session.mark_viewport_3d_synced()
    assert session.is_viewport_3d_synced is True
    coord.close_vmf_scene()
    assert session.is_viewport_3d_synced is False
    assert session.vmf_preview_package is None
    assert session.vmf_preview_error is None
    assert session.vmf_export_result is None


# ---------------------------------------------------------------------------
# 4. Full DTO Roundtrips & Error Paths Across VmfSceneIoService & ExportAndCompileService
# ---------------------------------------------------------------------------


def test_vmf_scene_io_service_dto_roundtrips_and_error_paths(monkeypatch, tmp_path: Path) -> None:
    svc = VmfSceneIoService()
    vmf_path = _write_synthetic_vmf(tmp_path / "service_roundtrip.vmf")
    orig_bytes = vmf_path.read_bytes()

    # DTO immutability check
    load_req = VmfSceneLoadRequest(vmf_path=vmf_path, use_disk_cache=False, build_preview_package=True)
    with pytest.raises(FrozenInstanceError):
        load_req.use_disk_cache = True  # type: ignore[misc]

    # 1. Offline VMF load + preview package build
    loaded = svc.load_scene(load_req)
    assert loaded.backend.scene_name == "service_roundtrip"
    assert loaded.preview_package is not None
    assert loaded.preview_error is None
    assert "Warning:" not in loaded.status_message

    # 2. Explicit preview failure surfacing (never silently swallowed!)
    def _boom(*_args, **_kwargs):
        raise RuntimeError("corrupt VPK header")

    monkeypatch.setattr("source.vmf_scene.build_vmf_preview_package", _boom)
    failed_preview = svc.build_preview_package(VmfPreviewBuildRequest(backend=loaded.backend))
    assert failed_preview.available is False
    assert failed_preview.preview_package is None
    assert failed_preview.error_message == "RuntimeError: corrupt VPK header"

    loaded_with_warn = svc.load_scene(load_req)
    assert loaded_with_warn.preview_package is None
    assert loaded_with_warn.preview_error == "RuntimeError: corrupt VPK header"
    assert "Warning: VMF preview assets unavailable (RuntimeError: corrupt VPK header)" in loaded_with_warn.status_message

    # 3. Sidecar save, load, orphan/SHA mismatch reconciliation, and non-destructive export
    backend = loaded.backend
    backend.place_faction_commander("BE", -128.0, 64.0)
    backend.apply_displacement_stroke("raise", ((0.0, 0.0),), radius_hu=256.0, strength=24.0)
    backend.add_block_volume_box(-64.0, -64.0, 64.0, 64.0, full_height=True)

    sc_path = tmp_path / "roundtrip.mapire.json"
    saved_sc = svc.save_sidecar(
        VmfSidecarSaveRequest(
            overlay=backend.overlay,
            source_vmf_path=vmf_path,
            target_path=sc_path,
        )
    )
    assert saved_sc.saved_path == sc_path
    loaded_sc = svc.load_sidecar(VmfSidecarLoadRequest(sc_path))
    assert loaded_sc.overlay == backend.overlay

    # Inject orphaned Hammer ID & mismatched SHA-256 to verify reconciliation diagnostics
    mismatched_doc = replace(
        loaded_sc.overlay,
        source_vmf_sha256="0" * 64,
        entity_overrides=(
            *loaded_sc.overlay.entity_overrides,
            EntityOverride(hammer_id=999999, op="delete"),
        ),
    )
    mismatch_sc_path = tmp_path / "mismatch.mapire.json"
    save_overlay_sidecar(mismatched_doc, mismatch_sc_path)
    applied_sc = svc.apply_sidecar(backend, mismatch_sc_path)
    assert not applied_sc.reconciliation.sha256_matches
    assert len(applied_sc.reconciliation.conflicts) == 1
    assert "orphaned Hammer-ID conflicts" in applied_sc.status_message
    assert "SHA-256 mismatch!" in applied_sc.status_message

    # Non-destructive guard: exporting onto source_vmf_path MUST fail with ValueError
    with pytest.raises(ValueError):
        svc.export_scene(
            VmfSceneExportRequest(
                source_vmf_path=vmf_path,
                overlay=loaded_sc.overlay,
                output_vmf_path=vmf_path,
            )
        )

    out_vmf = svc.default_export_path(vmf_path)
    exported = svc.export_scene(
        VmfSceneExportRequest(
            source_vmf_path=vmf_path,
            overlay=loaded_sc.overlay,
            output_vmf_path=out_vmf,
        )
    )
    assert exported.output_path == out_vmf
    assert out_vmf.is_file()
    assert vmf_path.read_bytes() == orig_bytes
    parsed_out = VMF.parse(Keyvalues.parse(out_vmf.read_text(encoding="utf-8"), str(out_vmf)))
    assert len(parsed_out.entities) >= 4

    # 4. VMF skybox patch roundtrip + corrupt VMF error path
    patch_target = tmp_path / "sky_patch_target.vmf"
    patch_target.write_bytes(orig_bytes)
    sky_settings = SkyboxSettings(
        panorama_path=str(tmp_path / "dummy_pano.png"),
        panorama_sha256="a" * 64,
        skyname="emp_custom_sky01",
        face_size_px=1024,
        vtf_format="bgr888",
        sun_pitch_degrees=-40.0,
        sun_yaw_degrees=120.0,
    )
    patched = svc.patch_vmf_skybox(VmfSkyboxPatchRequest(vmf_path=patch_target, skybox=sky_settings))
    assert patched.patch_result.output_path == patch_target
    assert patched.patch_result.backup_path is not None and patched.patch_result.backup_path.is_file()
    assert '"skyname" "emp_custom_sky01"' in patch_target.read_text(encoding="utf-8")

    bad_vmf = tmp_path / "corrupt.vmf"
    bad_vmf.write_text('world\n{\n\t"id" "1"\n', encoding="utf-8")
    with pytest.raises(VMFSkyboxPatchError):
        svc.patch_vmf_skybox(VmfSkyboxPatchRequest(vmf_path=bad_vmf, skybox=sky_settings))


def test_export_and_compile_service_dto_roundtrips_compile_execution_and_error_paths(tmp_path: Path) -> None:
    ctrl = ProjectController(_procedural_base_state())
    export_svc = ExportAndCompileService()
    coord = WorkspaceCoordinator(
        ctrl,
        export_service=export_svc,
        host_platform="Windows",
    )
    terrain = _attach_fast_terrain(ctrl)

    # 1. Minimap exports (domain terrain PNG + custom RGB override TGA)
    png_res = coord.export_minimap(tmp_path / "exports" / "overview.png", size_px=128)
    assert png_res.output_path.is_file()
    custom_rgb = np.full((32, 48, 3), 120, dtype=np.uint8)
    tga_res = export_svc.export_minimap(
        MinimapExportRequest(
            state=ctrl.state,
            terrain=terrain,
            output_path=tmp_path / "exports" / "custom_mode.tga",
            rendered_rgb_override=custom_rgb,
        )
    )
    assert tga_res.output_path.suffix == ".tga"
    assert tga_res.output_path.is_file()

    with pytest.raises(ValueError, match="rendered_rgb_override"):
        export_svc.export_minimap(
            MinimapExportRequest(
                state=ctrl.state,
                terrain=terrain,
                output_path=tmp_path / "exports" / "bad.png",
                rendered_rgb_override=np.zeros((16, 16), dtype=np.uint8),
            )
        )

    # 2. Terrain VMF & Empires Starter VMF exports + Hard Source Engine rules verification
    terrain_out = tmp_path / "exports" / "styled_terrain.vmf"
    t_res = export_svc.export_terrain_vmf(
        TerrainVmfExportRequest(state=ctrl.state, terrain=terrain, output_path=terrain_out)
    )
    assert t_res.output_path == terrain_out and terrain_out.is_file()
    assert t_res.vis_status_text

    starter_out = tmp_path / "exports" / "emp_stage6b_canyon.vmf"
    s_res = export_svc.export_starter_vmf(
        StarterVmfExportRequest(
            state=replace(ctrl.state, map_config_text="emp_sv_vote_commander_time 60"),
            terrain=terrain,
            output_path=starter_out,
            compile_profile=CompileProfile.FAST_DRAFT,
        )
    )
    assert s_res.output_path == starter_out and starter_out.is_file()
    assert s_res.overview_vtf_path.is_file()
    assert s_res.overview_vmt_path.is_file()
    assert s_res.overview_txt_path.is_file()
    assert s_res.res_file_path.is_file()
    assert s_res.deployed_map_cfg_path is not None and s_res.deployed_map_cfg_path.is_file()

    starter_vmf = VMF.parse(Keyvalues.parse(starter_out.read_text(encoding="utf-8"), str(starter_out)))
    fogs = [e for e in starter_vmf.entities if e["classname"] == "env_fog_controller"]
    sky_cams = [e for e in starter_vmf.entities if e["classname"] == "sky_camera"]
    assert len(fogs) == 1
    assert fogs[0]["fogenable"] == "1"
    assert fogs[0]["spawnflags"] == "1"
    assert float(fogs[0]["farz"]) >= 49152.0
    if sky_cams:
        assert float(sky_cams[0]["fogstart"]) == pytest.approx(float(fogs[0]["fogstart"]))
        assert float(sky_cams[0]["fogend"]) == pytest.approx(float(fogs[0]["fogend"]))

    # 3. Compile preflight failure paths (missing terrain VMF, missing compiler, missing gameinfo.txt)
    game_dir, vbsp_exe = _make_fake_empires_env(tmp_path / "sdk")
    coord.set_game_dir(game_dir)

    missing_terrain_vmf_prep = coord.prepare_compile(starter=False, compiler_executable=vbsp_exe)
    assert not missing_terrain_vmf_prep.success
    assert missing_terrain_vmf_prep.error_code == "terrain_vmf_missing"

    coord.export_terrain_vmf(terrain_out)
    missing_compiler_prep = coord.prepare_compile(
        starter=False,
        compiler_executable=tmp_path / "nonexistent_vbsp.exe",
    )
    assert not missing_compiler_prep.success
    assert coord.artifacts.launch_resolution is not None
    assert not coord.artifacts.launch_resolution.available

    empty_game_dir = tmp_path / "no_gameinfo_dir"
    empty_game_dir.mkdir()
    abort_staging_dir = tmp_path / "should_not_stage"
    missing_gameinfo_prep = coord.prepare_compile(
        starter=True,
        compiler_executable=vbsp_exe,
        game_dir=empty_game_dir,
        staging_base_dir=abort_staging_dir,
    )
    assert not missing_gameinfo_prep.success
    assert missing_gameinfo_prep.error_code == "gameinfo_missing"
    # Fast-fail toolchain check must NOT wastefully stage VMF or synthesize VTFs before validating gameinfo.txt
    assert not abort_staging_dir.exists()

    # 4. Synchronous headless execution of Starter compile job (VBSP + VVIS/VRAD + Pakfile + Cubemaps + Deploy)
    starter_prep: CompilePreparationResult = coord.prepare_compile(
        starter=True,
        compiler_executable=vbsp_exe,
        game_dir=game_dir,
        staging_base_dir=tmp_path / "staging",
    )
    job = starter_prep.require_job()
    assert job.target_kind == "starter"
    assert job.lighting_request is not None
    assert job.pak_request is not None

    class _FakeVbspService:
        def compile(self, request, *, cancel_event=None):
            del cancel_event
            _write_minimal_source_bsp(request.output_bsp_path)
            return CompileResult(
                True, CompileStage.OUTPUT_VALIDATION, 0, request.command,
                "vbsp ok\n", "", request.output_bsp_path, 0.05, (),
            )

    class _FakeLightingService:
        def compile(self, request, *, cancel_event=None, stage_callback=None):
            del cancel_event
            if stage_callback is not None:
                stage_callback(CompileStage.VVIS)
                stage_callback(CompileStage.VRAD)
            vvis_res = CompileResult(True, CompileStage.VVIS, 0, ("vvis.exe",), "vvis ok\n", "", request.bsp_path, 0.02, ())
            vrad_res = CompileResult(True, CompileStage.VRAD, 0, ("vrad.exe",), "vrad ok\n", "", request.bsp_path, 0.03, ())
            return LightingCompileResult(True, (vvis_res, vrad_res), request.bsp_path, 0.05, ())

    progress_steps: list[int] = []
    executed, summary = coord.execute_compile_job(
        job,
        vbsp_service=_FakeVbspService(),  # type: ignore[arg-type]
        lighting_service=_FakeLightingService(),  # type: ignore[arg-type]
        progress_callback=lambda pct, _msg: progress_steps.append(pct),
    )
    assert executed.compile_result.success is True
    assert summary.succeeded is True
    assert 100 in progress_steps
    assert coord.artifacts.deployed_bsp_path == game_dir / "maps" / "emp_stage6b_canyon.bsp"
    assert coord.artifacts.deployed_bsp_path.is_file()

    # Empires launch plan & popen execution now succeed via WorkspaceCoordinator
    launched_cmds: list[list[str]] = []
    launch_res = coord.launch_map_in_empires(
        popen_fn=lambda cmd, **_kw: (launched_cmds.append(list(cmd)), SimpleNamespace(pid=4242))[1]
    )
    assert launch_res.launched is True
    assert launched_cmds and "+map" in launched_cmds[0]

    # 5.Compile cancellation & failure formatting paths
    cancel_ev = Event()
    cancel_ev.set()
    _exec_cancel, cancel_summary = coord.execute_compile_job(
        job,
        vbsp_service=_FakeVbspService(),  # type: ignore[arg-type]
        cancel_event=cancel_ev,
    )
    assert cancel_summary.cancelled is True
    assert not cancel_summary.succeeded

    class _FailingVbspService:
        def compile(self, request, *, cancel_event=None):
            del cancel_event
            return CompileResult(
                success=False,
                stage=CompileStage.VBSP,
                return_code=1,
                command=request.command,
                stdout="Entity prop_static leaked!\n",
                stderr="Fatal leak\n",
                output_bsp_path=None,
                duration_seconds=0.01,
                diagnostics=(
                    CompileDiagnostic("bsp_leaked", "Map has a hull leak", DiagnosticSeverity.ERROR),
                ),
            )

    _exec_fail, fail_summary = coord.execute_compile_job(
        job,
        vbsp_service=_FailingVbspService(),  # type: ignore[arg-type]
    )
    assert not fail_summary.succeeded
    assert fail_summary.error_headline == "Compile failed at vbsp: Map has a hull leak"
    assert fail_summary.error_details is not None and "[bsp_leaked]" in fail_summary.error_details

    # 6. Non-destructive VMF overlay compile preparation & execution
    vmf_path = _write_synthetic_vmf(tmp_path / "overlay_compile_src.vmf")
    coord.open_vmf_scene(vmf_path, use_disk_cache=False, build_preview_package=False)
    coord.scene_controller.place_vmf_commander("NF", 256.0, 128.0)
    vmf_prep = coord.prepare_compile(
        compiler_executable=vbsp_exe,
        game_dir=game_dir,
        staging_base_dir=tmp_path / "vmf_staging",
    )
    vmf_job = vmf_prep.require_job()
    assert vmf_job.target_kind == "vmf_scene"
    assert vmf_job.compile_input_vmf_path.is_file()
    assert vmf_job.compile_input_vmf_path != vmf_path

    _vmf_exec, vmf_summary = coord.execute_compile_job(
        vmf_job,
        vbsp_service=_FakeVbspService(),  # type: ignore[arg-type]
        lighting_service=_FakeLightingService(),  # type: ignore[arg-type]
    )
    assert vmf_summary.succeeded is True
    assert coord.artifacts.deployed_bsp_path == game_dir / "maps" / "overlay_compile_src_mapire.bsp"


def test_workspace_action_state_qa_scenarios_launch_recovery_and_module_size_guard(tmp_path: Path) -> None:
    game_dir, _vbsp = _make_fake_empires_env(tmp_path / "sdk_recovery")
    state = replace(_procedural_base_state(), map_name="emp_recovered_map")
    _write_minimal_source_bsp(game_dir / "maps" / "emp_recovered_map.bsp")

    coord = WorkspaceCoordinator(
        ProjectController(state),
        game_dir=game_dir,
        host_platform="Windows",
    )

    # Fresh session recovers previously deployed BSP for launch & DX9 cubemap planning
    assert coord.artifacts.deployed_bsp_path is None
    launch_plan = coord.current_empires_launch_plan()
    assert launch_plan is not None and launch_plan.available
    assert launch_plan.map_name == "emp_recovered_map"
    cubemap_plan = coord.current_cubemap_build_plan()
    assert cubemap_plan is not None and cubemap_plan.map_name == "emp_recovered_map"

    # Before terrain generation: export/compile disabled, launch enabled via recovered BSP
    act_before = coord.action_state()
    assert act_before.procedural_active is True
    assert act_before.can_export_starter_vmf is False
    assert act_before.compile_starter_available is False
    assert act_before.launch_empires_available is True

    # Attach terrain & export terrain VMF -> all procedural export & compile gates open
    _attach_fast_terrain(coord.project_controller)
    assert coord.rush_timing() is not None
    assert "VIS" in coord.vis_status_text()
    coord.export_terrain_vmf(tmp_path / "emp_recovered_map_terrain.vmf")
    act_ready = coord.action_state()
    assert act_ready.can_export_minimap is True
    assert act_ready.can_export_terrain_vmf is True
    assert act_ready.can_export_starter_vmf is True
    assert act_ready.compile_terrain_available is True
    assert act_ready.compile_starter_available is True

    # Launch options JSON roundtrip & compile profile switch
    spec = coord.set_compile_profile("fast_draft")
    assert coord.session.compile_profile is CompileProfile.FAST_DRAFT
    assert spec.profile is CompileProfile.FAST_DRAFT
    raw_opts = coord.serialize_launch_options(coord.session.launch_options)
    assert coord.deserialize_launch_options(raw_opts) == coord.session.launch_options

    # QA scenario catalog & loading resets session cleanly into procedural mode
    scenarios = coord.list_qa_scenarios()
    assert len(scenarios) >= 1
    loaded_scen = coord.open_qa_scenario(scenarios[0][0])
    assert coord.project_controller.state.map_name == loaded_scen.map_name
    assert not coord.is_dirty

    # Verify all new Stage 6b modules and test suite remain strictly below the 1,000-line AGENTS.md ceiling
    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "source/compile_job_runner.py",
        "source/vmf_scene_io_service.py",
        "source/export_and_compile_service.py",
        "ui/editor_session.py",
        "ui/workspace_coordinator.py",
        "tests/test_editor_session_and_services.py",
    ):
        line_count = len((repo_root / rel).read_text(encoding="utf-8").splitlines())
        assert line_count < 1000, f"{rel} exceeded 1,000 lines ({line_count} lines)"
