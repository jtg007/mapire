"""Four-layer architecture AST boundary tests (core / source / ui / tools).

Enforces the layer guardrails documented in ``AGENTS.md`` with zero exceptions:
- ``core/`` must stay completely free of Qt, OpenGL, ``srctools``, ``source/``,
  ``ui/``, ``tools/``, and legacy V1 modules.
- ``source/`` must never import ``ui/``, Qt/OpenGL, or ``tools/``.
- ``ui/`` must never import ``tools/``.
"""

from __future__ import annotations

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_IMPORT_ROOTS = {
    "PySide6",
    "Qt",
    "vmflib",
    "pyqtgraph",
    "OpenGL",
    "srctools",
    "source",
    "src",
    "ui",
    "tools",
    "steam_paths",
    "terrain_pipeline",
    "qt_widgets",
    "compiler",
    "deployment",
}

SOURCE_FORBIDDEN_ROOTS = frozenset(
    {
        "PySide6",
        "Qt",
        "OpenGL",
        "qt_widgets",
        "ui",
        "tools",
    }
)

UI_FORBIDDEN_ROOTS = frozenset({"tools", "mapire_native"})

SOURCE_SERVICE_MODULES: dict[str, str] = {
    "source/compile_job_runner.py": "PreparedCompileJob",
    "source/export_and_compile_service.py": "ExportAndCompileService",
    "source/export_compile_types.py": "StarterVmfExportRequest",
    "source/vmf_scene_io_service.py": "VmfSceneIoService",
}

UI_APPLICATION_MODULES: dict[str, str] = {
    "ui/command_palette_service.py": "CommandPaletteService",
    "ui/editor_session.py": "EditorSession",
    "ui/vmf_editing_service.py": "VmfEditingService",
    "ui/vmf_empires_service.py": "VmfEmpiresService",
    "ui/vmf_optimization_service.py": "VmfOptimizationService",
    "ui/vmf_selection_service.py": "VmfSelectionService",
    "ui/vmf_workflow_service.py": "VmfWorkflowService",
    "ui/workspace_compile_service.py": "WorkspaceCompileService",
    "ui/workspace_coordinator.py": "WorkspaceCoordinator",
    "ui/workspace_io_snapshots.py": "WorkspaceAsyncIoGateway",
    "ui/workspace_io_types.py": "ObjectIdentity",
    "ui/mprefab_service.py": "MprefabLibraryService",
    "ui/project_controller.py": "ProjectController",
    "ui/scene_controller.py": "SceneController",
    "ui/studio_clipboard.py": "ProceduralClipboardSnapshot",
    "ui/derived_view_cache.py": "DerivedViewCache",
}

ALLOWED_HEADLESS_UI_MODULES = frozenset(
    {
        "ui.command_palette_service",
        "ui.derived_view_cache",
        "ui.editor_session",
        "ui.minimap_viewport",
        "ui.mprefab_service",
        "ui.project_controller",
        "ui.scene_controller",
        "ui.scene_controller_vmf_ops",
        "ui.studio_clipboard",
        "ui.tool_groups",
        "ui.tools",
        "ui.vmf_editing_service",
        "ui.vmf_empires_service",
        "ui.vmf_optimization_service",
        "ui.vmf_selection_service",
        "ui.vmf_workflow_service",
        "ui.walkability_view",
        "ui.workspace_compile_service",
        "ui.workspace_coordinator",
        "ui.workspace_io_snapshots",
        "ui.workspace_io_types",
    }
)

UI_WIDGET_FORBIDDEN_TOKENS = (
    "main_window",
    "map_editor",
    "viewport_3d",
    "panel",
    "dock",
    "dialog",
    "widget",
    "worker",
    "presenter",
    "chrome",
    "bridge",
    "inspector_ui",
    "map_overlay",
    "selection_context_bar",
    "tool_options_bar",
    "simple_mode",
    "notifications",
    "branding",
    "theme",
)

MAIN_WINDOW_MODULE = "ui/main_window.py"
MAIN_WINDOW_MAX_LINES = 1245
UI_VIEW_HELPER_MAX_LINES = 1000
WORKSPACE_COORDINATOR_MODULE = "ui/workspace_coordinator.py"
WORKSPACE_COORDINATOR_MAX_LINES = 650
VIEWPORT_3D_MODULE = "ui/viewport_3d.py"
VIEWPORT_3D_MAX_LINES = 5967
TOOL_OPTIONS_BAR_MODULE = "ui/tool_options_bar.py"
TOOL_OPTIONS_BAR_MAX_LINES = 1400

HIGH_WATER_MARK_MODULES: dict[str, int] = {
    "ui/gl_scene_3d.py": 1610,
    "ui/vmf_topdown_renderer.py": 871,
    "core/scene/vmf_backend.py": 852,
    "core/scene/bvh.py": 698,
}

STAGE_6C_UI_VIEW_HELPERS: tuple[str, ...] = (
    "ui/appearance_view_bridge.py",
    "ui/export_compile_presenter.py",
    "ui/main_window_chrome.py",
    "ui/studio_workspace_tabs.py",
    "ui/terrain_generation_bridge.py",
    "ui/vmf_overlay_presenter.py",
    "ui/vmf_selection_presenter.py",
)

STUDIO_UI_VIEW_MODULES: tuple[str, ...] = (
    "ui/collapsible_drawer.py",
    "ui/command_palette_popup.py",
    "ui/gl_buffer_streaming.py",
    "ui/gl_canvas_surface.py",
    "ui/gl_graphics_profile.py",
    "ui/gl_program_cache.py",
    "ui/gl_prop_instance_cache.py",
    "ui/inspector_filter_bar.py",
    "ui/inspector_model_preview_3d.py",
    "ui/inspector_preview_raster.py",
    "ui/playtest_spawn_3d.py",
    "ui/procedural_gizmo_bridge_3d.py",
    "ui/procedural_selection_card.py",
    "ui/scrub_slider.py",
    "ui/studio_controls.py",
    "ui/studio_shortcut_guards.py",
    "ui/studio_tab_pages.py",
    "ui/tool_options_sections.py",
    "ui/transform_gizmo_3d.py",
    "ui/transform_gizmo_mesh_3d.py",
    "ui/viewport_3d_gl_passes.py",
    "ui/viewport_3d_scene_sync.py",
    "ui/viewport_3d_vmf_mesh.py",
    "ui/viewport_context_menu.py",
    "ui/viewport_quickstart_overlay.py",
    "ui/vmf_build_tab.py",
    "ui/vmf_check_tab.py",
    "ui/vmf_collision_ghost_3d.py",
    "ui/vmf_cordon_overlay.py",
    "ui/vmf_entity_essential_card.py",
    "ui/vmf_fgd_property_list.py",
    "ui/vmf_live_lights_3d.py",
    "ui/vmf_mprefab_bridge.py",
    "ui/vmf_picking_3d.py",
    "ui/vmf_scene_tab.py",
    "ui/vmf_tool_options_strip.py",
    "ui/vmf_topdown_cpu.py",
    "ui/vmf_viewport_3d_controller.py",
    "ui/vmf_world_style_tab.py",
    "ui/z_cutaway_controller.py",
)

STUDIO_CORE_MODULES: tuple[str, ...] = (
    "core/mesh_geometry.py",
    "core/native_backend.py",
    "core/scene/bvh_composite.py",
    "core/scene/bvh_native.py",
    "core/scene/overlay.py",
    "core/scene/overlay_history.py",
    "core/scene/transform_gizmo.py",
    "core/scene/vmf_backend_ops.py",
    "core/scene/vmf_bsp_rescue.py",
    "core/scene/vmf_clipboard.py",
    "core/scene/vmf_collision_ghost.py",
    "core/scene/vmf_cordon.py",
    "core/scene/vmf_entity_pick_index.py",
    "core/scene/vmf_io_mutations.py",
    "core/scene/vmf_io_picker.py",
    "core/scene/vmf_lights.py",
    "core/scene/vmf_math.py",
    "core/scene/vmf_mprefab.py",
    "core/scene/vmf_non_entity_pick_index.py",
    "core/scene/vmf_object_adapters.py",
    "core/scene/vmf_overlay_domains.py",
    "core/scene/vmf_quick_hide.py",
    "core/scene/vmf_surface_store.py",
    "core/scene/vmf_symmetry.py",
    "core/terrain/sculpt_incremental.py",
)

STAGE_7A_UI_WORKERS: tuple[str, ...] = (
    "ui/export_io_worker.py",
    "ui/post_sculpt_worker.py",
    "ui/rush_timing_worker.py",
    "ui/vmf_io_worker.py",
    "ui/vpk_asset_worker.py",
)

STAGE_7B_SOURCE_MODULES: tuple[str, ...] = (
    "source/compiler/cli.py",
    "source/compiler/__main__.py",
    "source/compiler/detail_vbsp.py",
    "source/pbr_textures.py",
    "source/vmf_scene/compile_delta.py",
    "source/vmf_scene/cordon_export.py",
)

STAGE_7C_BOUNDED_MODULES: tuple[str, ...] = (
    "source/vmf/raw_parser.py",
    "tools/release_smoke.py",
)

AP9_UI_VIEW_MODULES: tuple[str, ...] = (
    "ui/sculpt_controller_3d.py",
)

AP10_UI_VIEW_MODULES: tuple[str, ...] = (
    "ui/ghost_gizmo_3d.py",
    "ui/pad_gizmo_3d.py",
)

AP12_BOUNDED_MODULES: tuple[str, ...] = (
    "core/empires_build_catalog.py",
    "core/empires_build_rules.py",
    "ui/building_visualizer_tool.py",
)

AP15A_UI_VIEW_HELPERS: tuple[str, ...] = (
    "ui/route_track_options.py",
)

AP15A_BOUNDED_MODULES: tuple[str, ...] = (
    "ui/textures_panel.py",
    *AP15A_UI_VIEW_HELPERS,
)

AP15B_UI_VIEW_HELPERS: tuple[str, ...] = (
    "ui/base_starter_options.py",
    "ui/tool_groups.py",
    "ui/tool_rail.py",
    "ui/tool_submode_bar.py",
)

AP13_UI_VIEW_HELPERS: tuple[str, ...] = (
    "ui/viewport_header_style.py",
)

AP14_UI_VIEW_MODULES: tuple[str, ...] = (
    "ui/minimap_viewport.py",
    "ui/minimap_scene_renderer.py",
    "ui/minimap_preview.py",
    "ui/minimap_dock.py",
)

VMF0_UI_VIEW_MODULES: tuple[str, ...] = (
    "ui/vmf_inspector_panel.py",
)

VMF1_UI_VIEW_MODULES: tuple[str, ...] = (
    "ui/vmf_fgd_kv_editor.py",
    "ui/vmf_outliner_panel.py",
    "ui/vmf_batch_edit_bar.py",
    "ui/vmf_selection_2d.py",
)

VMF1_CORE_MODULES: tuple[str, ...] = (
    "core/scene/entity_catalog.py",
    "core/scene/vmf_query.py",
    "core/scene/vmf_batch_ops.py",
)

VMF2_UI_VIEW_MODULES: tuple[str, ...] = (
    "ui/vmf_atmosphere_panel.py",
    "ui/vmf_audit_dialog.py",
    "ui/vmf_leak_overlay_3d.py",
    "ui/vmf_tools_presenter.py",
)

VMF2_CORE_MODULES: tuple[str, ...] = (
    "core/scene/vmf_atmosphere.py",
    "core/scene/vmf_audit.py",
)

VMF2_SOURCE_MODULES: tuple[str, ...] = (
    "source/vmf_scene/atmosphere_export.py",
    "source/vmf_scene/audit.py",
    "source/vmf_scene/leak_pointfile.py",
)

VMF3_UI_VIEW_MODULES: tuple[str, ...] = (
    "ui/vmf_zone_inspector.py",
    "ui/vmf_route_edit_2d.py",
    "ui/vmf_sculpt_tools_3d.py",
)

VMF3_CORE_MODULES: tuple[str, ...] = (
    "core/scene/vmf_displacements.py",
    "core/scene/vmf_reground.py",
    "core/scene/vmf_zone_edit.py",
)

VMF4_UI_VIEW_MODULES: tuple[str, ...] = (
    "ui/vmf_empires_panel.py",
    "ui/vmf_io_editor.py",
    "ui/vmf_io_overlay_3d.py",
    "ui/vmf_io_overlay_2d.py",
    "ui/vmf_empires_presenter.py",
)

VMF4_CORE_MODULES: tuple[str, ...] = (
    "core/scene/vmf_empires_params.py",
    "core/scene/vmf_prefabs.py",
    "core/scene/vmf_io_graph.py",
    "core/scene/vmf_balance_audit.py",
)

VMF4_SOURCE_MODULES: tuple[str, ...] = (
    "source/vmf_scene/minimap_bridge.py",
    "source/vmf_scene/empires_export.py",
)

VMF5_UI_VIEW_MODULES: tuple[str, ...] = (
    "ui/vmf_material_swap_dialog.py",
    "ui/vmf_vis_overlay_3d.py",
    "ui/vmf_optimization_presenter.py",
)

VMF5_CORE_MODULES: tuple[str, ...] = (
    "core/scene/vmf_materials.py",
    "core/scene/vmf_lightmap_opt.py",
    "core/scene/vmf_vis_helpers.py",
)

VMF5_SOURCE_MODULES: tuple[str, ...] = (
    "source/vmf_scene/material_export.py",
    "source/vmf_scene/vis_helpers_export.py",
)

VMF6_UI_VIEW_MODULES: tuple[str, ...] = (
    "ui/vmf_visgroups_widget.py",
    "ui/vmf_structures_dialog.py",
    "ui/vmf_structures_overlay_3d.py",
    "ui/vmf_sanitizer_dialog.py",
    "ui/vmf_rebase_dialog.py",
    "ui/vmf_workflow_presenter.py",
)

VMF6_CORE_MODULES: tuple[str, ...] = (
    "core/scene/vmf_visgroups.py",
    "core/scene/vmf_structures.py",
    "core/scene/vmf_sanitizer.py",
    "core/scene/vmf_rebase.py",
    "core/scene/vmf_selection.py",
)

VMF6_SOURCE_MODULES: tuple[str, ...] = (
    "source/vmf_scene/visgroups.py",
    "source/vmf_scene/instance_export.py",
    "source/vmf_scene/sanitizer_export.py",
)

MPREFAB_CORE_MODULES: tuple[str, ...] = (
    "core/mprefab.py",
    "core/mprefab_geometry.py",
    "core/prop_snap.py",
    "core/symmetry/mprefabs.py",
    "core/terrain/prefab_pocket.py",
)

MPREFAB_SOURCE_MODULES: tuple[str, ...] = (
    "source/mprefab_bundle.py",
    "source/mprefab_export.py",
)

MPREFAB_TOOLS_MODULES: tuple[str, ...] = (
    "tools/compile_blender_prefab.py",
)

MPREFAB_UI_VIEW_MODULES: tuple[str, ...] = (
    "ui/mprefab_worker.py",
    "ui/mprefab_inline_editor.py",
    "ui/blender_prefabs_dialog.py",
    "ui/mprefab_2d_bridge.py",
    "ui/mprefab_viewport_bridge.py",
    "ui/prop_snap_controller_3d.py",
)

BSP_IMPORT_SOURCE_MODULES: tuple[str, ...] = (
    "source/vmf_scene/bsp_geometry.py",
    "source/vmf_scene/bsp_lumps.py",
    "source/vmf_scene/bsp_decompiler.py",
    "source/vmf_scene/compile_staging.py",
)

BSP_IMPORT_UI_VIEW_MODULES: tuple[str, ...] = (
    "ui/bsp_import_dialog.py",
)

DESKTOP_PROBEFAHRT_TOOLS_MODULES: tuple[str, ...] = (
    "tools/desktop_probefahrt.py",
    "tools/desktop_probefahrt_steps.py",
)

REMOVED_LEGACY_VMF_IMPORT_PATHS: tuple[str, ...] = (
    "source/vmf_import",
    "core/imported_map",
    "ui/imported_geometry_panel.py",
    "ui/imported_geometry_worker.py",
)

REMOVED_LEGACY_VMF_IMPORT_MODULES: tuple[str, ...] = (
    "source.vmf_import",
    "core.imported_map",
    "ui.imported_geometry_panel",
    "ui.imported_geometry_worker",
)

FORBIDDEN_MAIN_WINDOW_CACHE_ATTRS = frozenset(
    {
        "_artifacts",
        "_terrain_vmf_document",
        "_starter_vmf_document",
        "_vmf_preview_package",
        "_last_state",
        "_draft_state",
        "_draft_history",
        "_draft_redo",
        "_draft_redo_base",
        "_rush_cache_key",
        "_rush_cache_refs",
        "_rush_cache_result",
        "_vis_status_cache_key",
        "_vis_status_text",
        "_last_appearance_px",
        "_last_2d_appearance_rgb",
        "_last_2d_appearance_qimage",
        "_last_2d_appearance_props_shown",
        "_last_3d_appearance_rgb",
        "_last_appearance_terrain",
        "_last_appearance_prop_key",
        "_compile_running",
        "_compile_target_kind",
        "_compile_run_id",
        "_compile_staged_in_temp",
        "_last_compile_error_details",
        "_compile_profile",
        "_launch_options",
        "_pending_map_config_text",
        "_game_dir",
        "_project_dir",
        "_last_synced_symmetry_key",
        "_viewport_3d_scene_key",
        "_compile_host_platform",
        "_configured_launcher",
        "_wine_executable",
    }
)


def _import_root(module_name: str) -> str:
    return module_name.split(".", 1)[0]


def _collect_forbidden_imports(
    layer_dir: Path,
    forbidden_roots: set[str] | frozenset[str],
) -> set[tuple[str, str]]:
    """Return ``(repo_relative_posix_path, target_module)`` pairs matching ``forbidden_roots``."""

    violations: set[tuple[str, str]] = set()
    for source_path in sorted(layer_dir.rglob("*.py")):
        rel_path = source_path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _import_root(alias.name) in forbidden_roots:
                        violations.add((rel_path, alias.name))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if _import_root(node.module) not in forbidden_roots:
                    continue
                if "." not in node.module:
                    for alias in node.names:
                        target = f"{node.module}.{alias.name}" if alias.name != "*" else node.module
                        violations.add((rel_path, target))
                else:
                    violations.add((rel_path, node.module))
    return violations


def test_core_has_no_forbidden_framework_or_v1_imports() -> None:
    violations = _collect_forbidden_imports(REPO_ROOT / "core", FORBIDDEN_IMPORT_ROOTS)
    assert not violations, f"core/ imports forbidden modules: {sorted(violations)}"


def test_source_has_no_ui_qt_or_tools_imports() -> None:
    violations = _collect_forbidden_imports(REPO_ROOT / "source", SOURCE_FORBIDDEN_ROOTS)
    assert not violations, f"source/ imports forbidden UI/Qt/GL/tools modules: {sorted(violations)}"


def test_ui_has_no_tools_imports() -> None:
    violations = _collect_forbidden_imports(REPO_ROOT / "ui", UI_FORBIDDEN_ROOTS)
    assert not violations, f"ui/ imports forbidden tools or direct mapire_native modules: {sorted(violations)}"


def _resolve_all_imports_in_file(source_path: Path) -> set[str]:
    """Resolve every absolute and package-relative import target inside *source_path*."""

    rel_parts = source_path.relative_to(REPO_ROOT).with_suffix("").parts
    pkg_parts = rel_parts[:-1]
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if not node.module:
                    continue
                targets.add(node.module)
                for alias in node.names:
                    if alias.name != "*":
                        targets.add(f"{node.module}.{alias.name}")
            else:
                up = node.level - 1
                anchor = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else ()
                base_parts = (*anchor, *node.module.split(".")) if node.module else anchor
                base_mod = ".".join(base_parts)
                if base_mod:
                    targets.add(base_mod)
                for alias in node.names:
                    if alias.name != "*":
                        candidate = f"{base_mod}.{alias.name}" if base_mod else alias.name
                        targets.add(candidate)
    return targets


def _defined_class_names(source_path: Path) -> set[str]:
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    return {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}


def test_source_services_have_no_ui_qt_or_tools_imports() -> None:
    """ExportAndCompileService and VmfSceneIoService must stay 100% free of ui/PySide6/Qt/tools."""

    forbidden_roots = {"ui", "PySide6", "Qt", "QtWidgets", "QtCore", "QtGui", "OpenGL", "qt_widgets", "tools"}
    violations: list[tuple[str, str]] = []
    for rel_path, expected_cls in SOURCE_SERVICE_MODULES.items():
        path = REPO_ROOT / rel_path
        assert path.is_file(), f"Missing required service module: {rel_path}"
        assert expected_cls in _defined_class_names(path), f"{rel_path} must define {expected_cls}"
        for target in sorted(_resolve_all_imports_in_file(path)):
            if _import_root(target) in forbidden_roots:
                violations.append((rel_path, target))
    assert not violations, f"Source services import forbidden UI/Qt/tools modules: {violations}"


def test_editor_session_and_workspace_coordinator_have_no_qt_or_widget_imports() -> None:
    """EditorSession/WorkspaceCoordinator (and all headless UI sibling helpers) must stay free of Qt & widgets."""

    forbidden_roots = {"PySide6", "Qt", "QtWidgets", "QtCore", "QtGui", "QtOpenGL", "OpenGL", "qt_widgets", "tools"}
    violations: list[tuple[str, str]] = []

    for rel_path, expected_cls in UI_APPLICATION_MODULES.items():
        path = REPO_ROOT / rel_path
        assert path.is_file(), f"Missing required application module: {rel_path}"
        assert expected_cls in _defined_class_names(path), f"{rel_path} must define {expected_cls}"

    # Verify both the application layer modules and every module in ALLOWED_HEADLESS_UI_MODULES
    # so transitive widget/Qt coupling through a sibling helper is impossible.
    modules_to_audit = {
        *(REPO_ROOT / rel for rel in UI_APPLICATION_MODULES),
        *(REPO_ROOT / f"{mod.replace('.', '/')}.py" for mod in ALLOWED_HEADLESS_UI_MODULES),
    }
    for path in sorted(modules_to_audit):
        rel_path = path.relative_to(REPO_ROOT).as_posix()
        for target in sorted(_resolve_all_imports_in_file(path)):
            root = _import_root(target)
            if root in forbidden_roots:
                violations.append((rel_path, target))
                continue
            if root == "ui":
                parts = target.split(".")
                if len(parts) == 1:
                    # Importing bare ``ui`` executes ``ui/__init__.py`` which pulls Qt panels!
                    violations.append((rel_path, target))
                    continue
                ui_submodule = f"ui.{parts[1]}"
                if ui_submodule not in ALLOWED_HEADLESS_UI_MODULES:
                    violations.append((rel_path, target))
                    continue
                if any(tok in parts[1] for tok in UI_WIDGET_FORBIDDEN_TOKENS):
                    violations.append((rel_path, target))
    assert not violations, (
        f"Headless EditorSession/WorkspaceCoordinator layer coupled to Qt or UI widgets: {violations}"
    )


def _collect_self_assigned_and_defined_attrs(source_path: Path) -> set[tuple[str, int]]:
    """Collect every ``self.<attr> = ...``, ``setattr(self, '<attr>', ...)``, and method/property name."""

    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    found: set[tuple[str, int]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                ):
                    found.add((target.attr, node.lineno))
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            target = node.target
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
            ):
                found.add((target.attr, node.lineno))
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "setattr"
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "self"
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
            ):
                found.add((node.args[1].value, node.lineno))
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    found.add((item.name, item.lineno))
    return found


def test_main_window_and_stage6c_view_helpers_have_zero_source_or_tools_imports() -> None:
    """MainWindow and extracted Qt view helpers must route all Source I/O via WorkspaceCoordinator."""

    forbidden_roots = {"source", "tools", "srctools"}
    violations: list[tuple[str, str]] = []
    for rel_path in (
        MAIN_WINDOW_MODULE,
        *STAGE_6C_UI_VIEW_HELPERS,
        *AP9_UI_VIEW_MODULES,
        *AP10_UI_VIEW_MODULES,
        *AP15A_UI_VIEW_HELPERS,
        *AP15B_UI_VIEW_HELPERS,
        *AP13_UI_VIEW_HELPERS,
        *AP14_UI_VIEW_MODULES,
        *VMF0_UI_VIEW_MODULES,
        *VMF1_UI_VIEW_MODULES,
        *VMF2_UI_VIEW_MODULES,
        *VMF3_UI_VIEW_MODULES,
        *VMF4_UI_VIEW_MODULES,
        *VMF5_UI_VIEW_MODULES,
        *VMF6_UI_VIEW_MODULES,
        *MPREFAB_UI_VIEW_MODULES,
        *BSP_IMPORT_UI_VIEW_MODULES,
        *STUDIO_UI_VIEW_MODULES,
        *STUDIO_CORE_MODULES,
    ):
        path = REPO_ROOT / rel_path
        assert path.is_file(), f"Missing expected Stage 6c / AP 9 / AP 10 UI view module: {rel_path}"
        for target in sorted(_resolve_all_imports_in_file(path)):
            if _import_root(target) in forbidden_roots:
                violations.append((rel_path, target))
    assert not violations, (
        f"MainWindow / Stage 6c UI view helpers import forbidden source/tools modules: {violations}"
    )


def test_main_window_and_stage6_modules_respect_line_count_ratchets() -> None:
    """Enforce falling HWM ratchets on MainWindow / legacy large modules and < 1,000 lines on all bounded modules."""

    mw_path = REPO_ROOT / MAIN_WINDOW_MODULE
    mw_lines = len(mw_path.read_text(encoding="utf-8").splitlines())
    assert mw_lines <= MAIN_WINDOW_MAX_LINES, (
        f"{MAIN_WINDOW_MODULE} has {mw_lines} lines (must stay <= {MAIN_WINDOW_MAX_LINES})"
    )

    vp3d_path = REPO_ROOT / VIEWPORT_3D_MODULE
    vp3d_lines = len(vp3d_path.read_text(encoding="utf-8").splitlines())
    assert vp3d_lines <= VIEWPORT_3D_MAX_LINES, (
        f"{VIEWPORT_3D_MODULE} has {vp3d_lines} lines (must stay <= {VIEWPORT_3D_MAX_LINES}; "
        f"extract new 3D logic into focused <1,000-line ui/ submodules)"
    )

    tob_path = REPO_ROOT / TOOL_OPTIONS_BAR_MODULE
    tob_lines = len(tob_path.read_text(encoding="utf-8").splitlines())
    assert tob_lines <= TOOL_OPTIONS_BAR_MAX_LINES, (
        f"{TOOL_OPTIONS_BAR_MODULE} has {tob_lines} lines (must stay <= {TOOL_OPTIONS_BAR_MAX_LINES}; "
        f"extract new tool-bar logic into focused <1,000-line ui/ submodules)"
    )

    wc_path = REPO_ROOT / WORKSPACE_COORDINATOR_MODULE
    wc_lines = len(wc_path.read_text(encoding="utf-8").splitlines())
    assert wc_lines < WORKSPACE_COORDINATOR_MAX_LINES, (
        f"{WORKSPACE_COORDINATOR_MODULE} has {wc_lines} lines (must stay < {WORKSPACE_COORDINATOR_MAX_LINES}; "
        f"delegate VMF orchestration to ui/vmf_editing_service.py)"
    )

    hwm_exceeded: list[tuple[str, int, int]] = []
    for rel_path, max_lines in HIGH_WATER_MARK_MODULES.items():
        line_count = len((REPO_ROOT / rel_path).read_text(encoding="utf-8").splitlines())
        if line_count > max_lines:
            hwm_exceeded.append((rel_path, line_count, max_lines))
    assert not hwm_exceeded, (
        f"High-water-mark ratchets exceeded (extract new features into <1,000-line submodules): {hwm_exceeded}"
    )

    oversized: list[tuple[str, int]] = []
    bounded_modules = (
        *STAGE_6C_UI_VIEW_HELPERS,
        *STAGE_7A_UI_WORKERS,
        *STAGE_7B_SOURCE_MODULES,
        *STAGE_7C_BOUNDED_MODULES,
        *AP9_UI_VIEW_MODULES,
        *AP10_UI_VIEW_MODULES,
        *AP12_BOUNDED_MODULES,
        *AP15A_BOUNDED_MODULES,
        *AP15B_UI_VIEW_HELPERS,
        *AP13_UI_VIEW_HELPERS,
        *AP14_UI_VIEW_MODULES,
        *VMF0_UI_VIEW_MODULES,
        *VMF1_UI_VIEW_MODULES,
        *VMF1_CORE_MODULES,
        *VMF2_UI_VIEW_MODULES,
        *VMF2_CORE_MODULES,
        *VMF2_SOURCE_MODULES,
        *VMF3_UI_VIEW_MODULES,
        *VMF3_CORE_MODULES,
        *VMF4_UI_VIEW_MODULES,
        *VMF4_CORE_MODULES,
        *VMF4_SOURCE_MODULES,
        *VMF5_UI_VIEW_MODULES,
        *VMF5_CORE_MODULES,
        *VMF5_SOURCE_MODULES,
        *VMF6_UI_VIEW_MODULES,
        *VMF6_CORE_MODULES,
        *VMF6_SOURCE_MODULES,
        *MPREFAB_CORE_MODULES,
        *MPREFAB_SOURCE_MODULES,
        *MPREFAB_TOOLS_MODULES,
        *MPREFAB_UI_VIEW_MODULES,
        "ui/mprefab_service.py",
        *BSP_IMPORT_SOURCE_MODULES,
        *BSP_IMPORT_UI_VIEW_MODULES,
        *DESKTOP_PROBEFAHRT_TOOLS_MODULES,
        *STUDIO_UI_VIEW_MODULES,
        *STUDIO_CORE_MODULES,
        "core/symmetry/map_zones.py",
        "ui/editor_session.py",
        "ui/scene_controller.py",
        "ui/scene_controller_vmf_ops.py",
        "ui/studio_clipboard.py",
        "ui/vmf_editing_service.py",
        "ui/vmf_empires_service.py",
        "ui/vmf_optimization_service.py",
        "ui/vmf_selection_service.py",
        "ui/vmf_workflow_service.py",
        "ui/workspace_compile_service.py",
        "ui/workspace_coordinator.py",
        "ui/workspace_io_snapshots.py",
        "ui/workspace_io_types.py",
        *SOURCE_SERVICE_MODULES.keys(),
    )
    for rel_path in bounded_modules:
        path = REPO_ROOT / rel_path
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        if line_count >= UI_VIEW_HELPER_MAX_LINES:
            oversized.append((rel_path, line_count))
    assert not oversized, (
        f"Stage 6 modules must stay strictly < {UI_VIEW_HELPER_MAX_LINES} lines: {oversized}"
    )


def test_main_window_and_view_helpers_hold_no_removed_side_caches() -> None:
    """Removed session/artifact/compile/appearance side caches must never reappear on MainWindow or view helpers."""

    reintroduced: list[tuple[str, str, int]] = []
    for rel_path in (MAIN_WINDOW_MODULE, *STAGE_6C_UI_VIEW_HELPERS):
        path = REPO_ROOT / rel_path
        for attr, lineno in sorted(_collect_self_assigned_and_defined_attrs(path)):
            if attr in FORBIDDEN_MAIN_WINDOW_CACHE_ATTRS:
                reintroduced.append((rel_path, attr, lineno))
    assert not reintroduced, (
        f"Forbidden side-cache attributes reintroduced onto MainWindow / view helpers: {reintroduced}"
    )


def test_legacy_vmf_import_stack_is_completely_removed() -> None:
    """Enforce Stage 7c retirement: legacy vmf_import / imported_map / imported_geometry modules stay gone."""

    remaining = [rel for rel in REMOVED_LEGACY_VMF_IMPORT_PATHS if (REPO_ROOT / rel).exists()]
    assert not remaining, f"Retired legacy vmf_import paths still exist: {remaining}"

    lingering_imports: list[tuple[str, str]] = []
    for layer in ("core", "source", "ui", "tools"):
        for source_path in sorted((REPO_ROOT / layer).rglob("*.py")):
            rel_path = source_path.relative_to(REPO_ROOT).as_posix()
            for target in sorted(_resolve_all_imports_in_file(source_path)):
                if any(
                    target == retired or target.startswith(f"{retired}.")
                    for retired in REMOVED_LEGACY_VMF_IMPORT_MODULES
                ):
                    lingering_imports.append((rel_path, target))
    assert not lingering_imports, f"Retired legacy vmf_import imports remain: {lingering_imports}"
