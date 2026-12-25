"""Stateless Qt action, menu, toolbar, dialog, and active-tool banner builders for MainWindow.

Contains pure Qt widget construction and presentation helpers with zero domain/session
state and zero ``source.*`` or ``tools.*`` dependencies.
"""

from __future__ import annotations

import html as html_lib
from pathlib import Path
import re
from typing import Any, Callable

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSizePolicy,
    QSplitter,
    QToolBar,
    QToolButton,
    QWidget,
)

from core import MapZoneKind, SymmetryFixOptions, SymmetryMode, format_symmetry_report, map_zone_spec

from .branding import mapire_pixmap, ui_icon
from .map_overlay import TOOL_INFO
from .mcp_live_hud import McpLiveHudWidget
from .studio_tab_pages import VmfOverlayModeBanner
from .tools import EditorTool


def build_main_window_actions(window: Any) -> dict[str, QAction]:
    """Create and connect the canonical ``MainWindow`` action table."""

    actions: dict[str, QAction] = {}
    actions["new"] = QAction(ui_icon("new", 14), "New", window)
    actions["new"].setShortcut(QKeySequence.StandardKey.New)
    actions["new"].triggered.connect(window._new_project)
    actions["open"] = QAction(ui_icon("open", 14), "Open…", window)
    actions["open"].setShortcut(QKeySequence.StandardKey.Open)
    actions["open"].setToolTip("Open a Mapire project (.json), Source VMF (.vmf), or compiled BSP (.bsp) (Ctrl+O).")
    actions["open"].triggered.connect(window._open_project)
    actions["save"] = QAction(ui_icon("save", 14), "Save", window)
    actions["save"].setShortcut(QKeySequence.StandardKey.Save)
    actions["save"].triggered.connect(window._save_project)
    actions["save_as"] = QAction("Save As…", window)
    actions["save_as"].setShortcut(QKeySequence("Ctrl+Shift+S"))
    actions["save_as"].triggered.connect(window._save_project_as)

    actions["undo"] = QAction(ui_icon("undo", 14), "Undo", window)
    undo_shortcuts = list(QKeySequence.keyBindings(QKeySequence.StandardKey.Undo))
    ctrl_z = QKeySequence("Ctrl+Z")
    if ctrl_z not in undo_shortcuts:
        undo_shortcuts.append(ctrl_z)
    actions["undo"].setShortcuts(undo_shortcuts)
    actions["undo"].triggered.connect(window._undo)

    actions["redo"] = QAction(ui_icon("redo", 14), "Redo", window)
    redo_shortcuts = [QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")]
    for seq in QKeySequence.keyBindings(QKeySequence.StandardKey.Redo):
        if seq not in redo_shortcuts:
            redo_shortcuts.append(seq)
    actions["redo"].setShortcuts(redo_shortcuts)
    actions["redo"].triggered.connect(window._redo)

    actions["copy"] = QAction("Copy Selection", window)
    actions["copy"].setShortcut(QKeySequence("Ctrl+C"))
    actions["copy"].setToolTip("Copy the selected object(s) to the Studio clipboard (Ctrl+C).")
    actions["copy"].triggered.connect(lambda: window.copy_selection())

    actions["paste"] = QAction("Paste at Cursor", window)
    actions["paste"].setShortcut(QKeySequence("Ctrl+V"))
    actions["paste"].setToolTip("Paste copied object(s) at the current 2D/3D mouse cursor position (Ctrl+V).")
    actions["paste"].triggered.connect(lambda: window.paste_clipboard_at())

    actions["duplicate"] = QAction("Duplicate Selection", window)
    actions["duplicate"].setShortcut(QKeySequence("Ctrl+D"))
    actions["duplicate"].setToolTip("Duplicate the selected object(s) (Ctrl+D).")
    actions["duplicate"].triggered.connect(window._duplicate_selection)

    actions["fix_symmetry"] = QAction("Fix Symmetry", window)
    actions["fix_symmetry"].setShortcut(QKeySequence("Ctrl+Shift+M"))
    actions["fix_symmetry"].setToolTip(
        "Balance bases, resources, junctions, routes, plots, props & sculpts symmetrically "
        "without destroying layout structure (Ctrl+Shift+M)."
    )
    actions["fix_symmetry"].triggered.connect(
        lambda: window._on_fix_symmetry_requested(SymmetryFixOptions())
    )

    actions["new_blank_vmf"] = QAction("New Blank VMF (Hammer Void)…", window)
    actions["new_blank_vmf"].setToolTip(
        "Create a persistent empty Source/Empires .vmf (0 solids, 0 entities, 16-HU structural grid) "
        "to build a map from scratch in Hammer order."
    )
    actions["new_blank_vmf"].triggered.connect(window._new_blank_vmf_dialog)
    actions["open_vmf_scene"] = QAction("Open VMF Scene (Non-Destructive Overlay)…", window)
    actions["open_vmf_scene"].setToolTip(
        "Load an existing Source/Empires VMF (or BSP) non-destructively for 2D/3D inspection & analysis."
    )
    actions["open_vmf_scene"].triggered.connect(window._open_vmf_scene_dialog)
    actions["import_bsp_scene"] = QAction("Import BSP Scene (Decompile → VMF)…", window)
    actions["import_bsp_scene"].setToolTip(
        "Decompile a compiled Source .bsp into a clean base .vmf and open it in non-destructive VMF overlay mode."
    )
    actions["import_bsp_scene"].triggered.connect(window._import_bsp_scene_dialog)
    actions["export_vmf_scene"] = QAction("Export VMF Scene (_mapire.vmf)…", window)
    actions["export_vmf_scene"].setToolTip(
        "Export the loaded VMF scene deterministically to a new file without overwriting the original."
    )
    actions["export_vmf_scene"].triggered.connect(window._export_vmf_scene_dialog)
    actions["close_vmf_scene"] = QAction("Close VMF Scene (Project Mode)", window)
    actions["close_vmf_scene"].triggered.connect(window._close_vmf_scene)

    actions["analyze"] = QAction("Analyze", window)
    actions["analyze"].triggered.connect(window._analyze)

    actions["generate_terrain"] = QAction("Generate Terrain", window)
    actions["generate_terrain"].triggered.connect(window._generate_terrain)
    actions["compare_seeds"] = QAction("Compare Variants…", window)
    actions["compare_seeds"].triggered.connect(window._compare_seeds)
    actions["batch_textures"] = QAction("Batch Textures…", window)
    actions["batch_textures"].setToolTip(
        "Search & replace textures in this project or across multiple Mapire project (.json) files."
    )
    actions["batch_textures"].triggered.connect(window._open_batch_textures_dialog)
    actions["blender_prefabs"] = QAction("Blender Prefabs (.mprefab)…", window)
    actions["blender_prefabs"].setToolTip(
        "Import, preview, hot-reload (.blend), and place custom Blender .mprefab buildings & props."
    )
    actions["blender_prefabs"].triggered.connect(window._open_blender_prefabs_dialog)

    actions["export_minimap"] = QAction("Export Minimap…", window)
    actions["export_minimap"].triggered.connect(window._export_minimap)
    actions["export_vmf"] = QAction("Export Terrain VMF…", window)
    actions["export_vmf"].triggered.connect(window._export_terrain_vmf)
    actions["compile_vmf"] = QAction("Compile Terrain VMF…", window)
    actions["compile_vmf"].triggered.connect(window._compile_vmf)
    actions["export_starter_vmf"] = QAction("Export Empires Starter VMF…", window)
    actions["export_starter_vmf"].triggered.connect(window._export_starter_vmf)
    actions["compile_starter"] = QAction("Compile Starter Candidate…", window)
    actions["compile_starter"].triggered.connect(window._compile_starter)
    actions["cancel_compile"] = QAction("Cancel Compile", window)
    actions["cancel_compile"].setEnabled(False)
    actions["cancel_compile"].triggered.connect(window._cancel_compile)

    actions["launch_empires"] = QAction("Launch Map in Empires", window)
    actions["launch_empires"].setEnabled(False)
    actions["launch_empires"].triggered.connect(window._launch_map_in_empires)
    actions["compile_and_play"] = QAction(ui_icon("play", 13, "#8ac0ff"), "Compile && Play", window)
    actions["compile_and_play"].setShortcut(QKeySequence("F9"))
    actions["compile_and_play"].setEnabled(False)
    actions["compile_and_play"].setToolTip(
        "1-Click Compile & Play (F9): compile and launch this map directly in Empires."
    )
    actions["compile_and_play"].triggered.connect(window._compile_and_play)
    actions["launch_options"] = QAction("Empires Launch Options…", window)
    actions["launch_options"].setToolTip(
        "Configure how Empires launches (Steam vs direct, Windowed/Borderless/Fullscreen, resolution, extra flags)."
    )
    actions["launch_options"].triggered.connect(window._open_launch_options_dialog)
    actions["build_cubemaps"] = QAction("Build Cubemaps (DX9)…", window)
    actions["build_cubemaps"].setEnabled(False)
    actions["build_cubemaps"].setToolTip(
        "Optional post-compile pass: runs Empires DX9 client to bake real HDR+LDR env_cubemap reflections."
    )
    actions["build_cubemaps"].triggered.connect(window._build_cubemaps_via_empires)

    actions["fit"] = QAction("Fit Map", window)
    actions["fit"].triggered.connect(window._fit_map)
    actions["props"] = QAction(ui_icon("props", 14), "Props", window)
    actions["props"].setCheckable(True)
    actions["props"].setChecked(True)
    actions["props"].setShortcut(QKeySequence("Ctrl+Shift+P"))
    actions["props"].setToolTip(
        "Show or hide trees, rocks, bushes and placed props in 2D and 3D views (Ctrl+Shift+P)."
    )
    actions["props"].toggled.connect(window._on_props_action_toggled)

    actions["skybox"] = QAction(ui_icon("skybox", 14), "Skybox", window)
    actions["skybox"].setCheckable(True)
    actions["skybox"].setChecked(False)
    actions["skybox"].setShortcut(QKeySequence("Ctrl+Shift+B"))
    actions["skybox"].setToolTip(
        "Show or hide the playable skybox walls & ceiling bounds in 2D and 3D views (Ctrl+Shift+B)."
    )
    actions["skybox"].toggled.connect(window._on_skybox_action_toggled)

    actions["expert_mode"] = QAction("Expert mode", window)
    actions["expert_mode"].setCheckable(True)
    actions["expert_mode"].setShortcut(QKeySequence("Ctrl+E"))
    actions["expert_mode"].setToolTip(
        "Expand or collapse all Advanced / Fine-Tune drawers across the Studio tabs (Ctrl+E)."
    )
    actions["expert_mode"].toggled.connect(window.set_expert_mode)

    actions["minimap_panel"] = QAction("Minimap Panel", window)
    actions["minimap_panel"].setCheckable(True)
    actions["minimap_panel"].setChecked(True)
    actions["minimap_panel"].setShortcut(QKeySequence("Ctrl+M"))
    actions["minimap_panel"].setToolTip("Show or hide the pinned right-side minimap panel (Ctrl+M).")
    actions["minimap_panel"].toggled.connect(window._on_minimap_panel_action_toggled)

    actions["game_dir"] = QAction("Empires Game Folder…", window)
    actions["game_dir"].setToolTip(
        "Folder with Empires' gameinfo.txt; its textures give the terrain view the in-game look."
    )
    actions["game_dir"].triggered.connect(window._choose_game_dir)

    actions["controls_guide"] = QAction("Controls && Tools Guide…", window)
    actions["controls_guide"].setShortcut(QKeySequence("F1"))
    actions["controls_guide"].setToolTip(
        "Show quick reference for workflow, mouse controls, 3D camera & all tools (F1)."
    )
    actions["controls_guide"].triggered.connect(window._show_controls_guide)

    actions["command_palette"] = QAction("Command Palette…", window)
    actions["command_palette"].setIconText("⌕  Search && Goto…   Ctrl+K")
    actions["command_palette"].setShortcut(QKeySequence("Ctrl+K"))
    actions["command_palette"].setShortcutContext(Qt.ShortcutContext.WindowShortcut)
    actions["command_palette"].setToolTip(
        "Search commands, tools, assets, entities, #HammerID, sectors (C4), X Y Z, and camera bookmarks (Ctrl+K)."
    )
    actions["command_palette"].triggered.connect(lambda: window.open_command_palette())
    return actions


def populate_menus_and_toolbar(
    window: QMainWindow,
    actions: dict[str, QAction],
    *,
    product_name: str,
    qa_scenarios: tuple[tuple[str, str], ...],
    on_open_qa_scenario: Callable[[str], None],
    on_close_vmf_scene: Callable[[], None] | None = None,
) -> tuple[QAction, VmfOverlayModeBanner]:
    """Populate the ``QMainWindow`` menu bar and branded top toolbar; return ``(expert_menu_action, vmf_mode_banner)``."""

    file_menu = window.menuBar().addMenu("File")
    for name in ("new", "open", "save", "save_as"):
        file_menu.addAction(actions[name])
    file_menu.addSeparator()
    file_menu.addAction(actions["new_blank_vmf"])
    file_menu.addAction(actions["open_vmf_scene"])
    file_menu.addAction(actions["import_bsp_scene"])
    file_menu.addAction(actions["export_vmf_scene"])
    file_menu.addAction(actions["close_vmf_scene"])
    file_menu.addSeparator()
    file_menu.addAction(actions["export_starter_vmf"])

    edit_menu = window.menuBar().addMenu("Edit")
    edit_menu.addAction(actions["undo"])
    edit_menu.addAction(actions["redo"])
    edit_menu.addSeparator()
    edit_menu.addAction(actions["copy"])
    edit_menu.addAction(actions["paste"])
    edit_menu.addAction(actions["duplicate"])
    edit_menu.addAction(actions["fix_symmetry"])
    edit_menu.addSeparator()
    edit_menu.addAction(actions["command_palette"])

    # Keep Ctrl+Shift+P / Ctrl+Shift+B active on the window without duplicating View menu items.
    window.addAction(actions["props"])
    window.addAction(actions["skybox"])

    view_menu = window.menuBar().addMenu("View")
    view_menu.addAction(actions["minimap_panel"])
    view_menu.addSeparator()
    view_menu.addAction(actions["game_dir"])
    view_menu.addAction(actions["expert_mode"])

    terrain_menu = window.menuBar().addMenu("Terrain")
    terrain_menu.addAction(actions["generate_terrain"])
    terrain_menu.addAction(actions["compare_seeds"])
    terrain_menu.addSeparator()
    terrain_menu.addAction(actions["batch_textures"])
    terrain_menu.addAction(actions["blender_prefabs"])

    build_menu = window.menuBar().addMenu("Build")
    build_menu.addAction(actions["export_starter_vmf"])
    build_menu.addAction(actions["compile_starter"])
    build_menu.addAction(actions["cancel_compile"])
    build_menu.addSeparator()
    build_menu.addAction(actions["launch_empires"])
    build_menu.addAction(actions["launch_options"])
    build_menu.addAction(actions["build_cubemaps"])

    expert_menu = window.menuBar().addMenu("Expert")
    expert_menu_action = expert_menu.menuAction()
    expert_menu.addAction(actions["analyze"])
    expert_menu.addSeparator()
    expert_menu.addAction(actions["export_minimap"])
    expert_menu.addAction(actions["export_vmf"])
    expert_menu.addAction(actions["compile_vmf"])
    expert_menu.addSeparator()
    qa_menu = expert_menu.addMenu("New QA Scenario")
    for scenario_id, display_name in qa_scenarios:
        qa_action = QAction(display_name, window)
        qa_action.triggered.connect(
            lambda _checked=False, identifier=scenario_id: on_open_qa_scenario(identifier)
        )
        qa_menu.addAction(qa_action)

    help_menu = window.menuBar().addMenu("Help")
    help_menu.addAction(actions["controls_guide"])

    toolbar = QToolBar("File / Edit", window)
    toolbar.setMovable(False)
    toolbar.setIconSize(QSize(14, 14))
    toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

    brand_wrap = QWidget(toolbar)
    brand_layout = QHBoxLayout(brand_wrap)
    brand_layout.setContentsMargins(4, 0, 8, 0)
    brand_layout.setSpacing(6)
    brand_ico = QLabel(brand_wrap)
    brand_ico.setPixmap(mapire_pixmap(20))
    brand_ico.setFixedSize(20, 20)
    brand_lbl = QLabel(product_name, brand_wrap)
    brand_lbl.setObjectName("brandBadge")
    brand_layout.addWidget(brand_ico)
    brand_layout.addWidget(brand_lbl)
    toolbar.addWidget(brand_wrap)
    toolbar.addSeparator()

    toolbar.addAction(actions["new"])
    toolbar.addAction(actions["open"])
    toolbar.addAction(actions["save"])
    toolbar.addSeparator()
    toolbar.addAction(actions["undo"])
    toolbar.addAction(actions["redo"])
    toolbar.addSeparator()
    toolbar.addAction(actions["command_palette"])
    palette_button = toolbar.widgetForAction(actions["command_palette"])
    if palette_button is not None:
        palette_button.setObjectName("commandPaletteButton")
    spacer = QWidget(toolbar)
    spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    toolbar.addWidget(spacer)
    vmf_mode_banner = VmfOverlayModeBanner(toolbar)
    vmf_mode_banner.close_requested.connect(
        on_close_vmf_scene if on_close_vmf_scene is not None else actions["close_vmf_scene"].trigger
    )
    banner_action = toolbar.addWidget(vmf_mode_banner)
    vmf_mode_banner.bind_toolbar_action(banner_action)
    mcp_live_hud = McpLiveHudWidget(toolbar)
    toolbar.addWidget(mcp_live_hud)
    window.mcp_live_hud = mcp_live_hud
    toolbar.addAction(actions["compile_and_play"])
    compile_play_button = toolbar.widgetForAction(actions["compile_and_play"])
    if compile_play_button is not None:
        compile_play_button.setObjectName("compilePlayButton")
    window.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)
    return expert_menu_action, vmf_mode_banner


def format_vmf_overlay_tool_banner_html(
    tool: EditorTool,
    *,
    is_3d: bool,
    tool_options_bar: Any,
    building_visualizer_state: Any,
) -> str:
    """Return contextual HTML instructions for *tool* when editing a non-destructive VMF overlay."""

    if tool is EditorTool.MEASURE:
        return "<b>VMF Overlay · Measure (L):</b> Drag across the map for 3D BVH distance, slope &amp; sightline check."
    if tool is EditorTool.BUILDING_VISUALIZER:
        spec = building_visualizer_state.current_spec
        return (
            f"<b>VMF Overlay · Building Visualizer:</b> Preview {spec.display_title} "
            f"({spec.length_hu:.0f}×{spec.width_hu:.0f} HU) · <b>Q / E</b> rotate · <b>Click</b> pin/unpin."
        )
    if tool is EditorTool.ARTILLERY_RANGE:
        return (
            "<b>VMF Overlay · Artillery Range (Y):</b> Small 7.6k · Med 10.3k · HE 12.1k · Ranged 16.3k HU · "
            "<b>Click</b> pin/unpin."
        )
    if tool is EditorTool.SCULPT:
        return (
            f"<b>VMF Sculpt ({tool_options_bar.vmf_sculpt_mode}):</b> Left-drag directly on VMF displacements "
            f"(size {tool_options_bar.sculpt_radius_hu:.0f}, auto seam-stitching · <b>[ / ]</b> size · "
            "<b>Alt+drag</b> orbit · <b>Ctrl+Z</b> undo)."
        )
    if tool is EditorTool.WALKABILITY_ZONE:
        z_label = "Full Height" if tool_options_bar.walkability_vmf_full_height else "Roof → Sky"
        if tool_options_bar.walkability_brush_mode == "unblock":
            return (
                f"<b>VMF Zones (Unblock -):</b> Click any Mapire zone box/polygon to remove it "
                f"(radius {tool_options_bar.walkability_radius_hu:.0f} · <b>[ / ]</b> size · <b>Ctrl+Z</b> undo)."
            )
        zone_kind = getattr(tool_options_bar, "walkability_zone_kind", MapZoneKind.CLIP_ALL)
        spec = map_zone_spec(zone_kind)
        target_name = spec.brush_material if spec.is_world_clip else (spec.classname or spec.brush_material)
        draw_shape = str(getattr(tool_options_bar, "walkability_draw_shape", "box") or "box")
        is_poly = draw_shape == "polygon"
        shape_label = "Poly" if is_poly else "Box"
        meta_parts = [
            html_lib.escape(spec.label),
            f"<code>{html_lib.escape(target_name)}</code>",
            shape_label,
            z_label,
        ]
        if spec.supports_team:
            team = str(getattr(tool_options_bar, "walkability_zone_team", "ALL") or "ALL").upper()
            if team != "ALL":
                meta_parts.append(f"Team {html_lib.escape(team)}")
        if spec.kind is MapZoneKind.TRIGGER_HURT:
            dmg = int(getattr(tool_options_bar, "walkability_zone_damage", 200))
            meta_parts.append(f"{dmg} DMG")
        if is_poly:
            action = (
                "Click polygon vertices (<b>Enter / Double-click</b> finish · "
                "<b>Right-click</b> undo vertex · <b>Esc</b> cancel)"
            )
        else:
            action = "Left-drag a box (or click) over any building, roof, or lane"
        return f"<b>VMF Zones ({' · '.join(meta_parts)}):</b> {action} · <b>Ctrl+Z</b> undo."
    if tool is EditorTool.BUILD_PLOT:
        return "<b>VMF Build Plot:</b> Click on VMF displacements to flatten a smooth circular build pad at ground height."
    if tool is EditorTool.BE_BASE:
        return (
            "<b>VMF BE Base (B):</b> Click in 2D or 3D to place/move <code>emp_imp_commander</code> (+16 HU). "
            "Use the dedicated <b>Barracks / Refinery / Vehicle Factory</b> buttons under Bases &amp; Buildings."
        )
    if tool is EditorTool.NF_BASE:
        return (
            "<b>VMF NF Base (N):</b> Click in 2D or 3D to place/move <code>emp_nf_commander</code> (+90 HU). "
            "Use the dedicated <b>Barracks / Refinery / Vehicle Factory</b> buttons under Bases &amp; Buildings."
        )
    if tool is EditorTool.RESOURCE:
        return "<b>VMF Resource (R):</b> Click in 2D or 3D to add a linked <code>emp_resource_point</code> + prop pair."
    if tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE):
        return (
            "<b>VMF Overlay · Road Route:</b> Click waypoints on VMF terrain · "
            "<b>Double-click / Enter</b> to finish road overlay &amp; blend path · <b>Esc</b> cancel."
        )
    if tool is EditorTool.PROP:
        return "<b>VMF Overlay · Place Prop/Entity (O):</b> Click in 2D or 3D to place the selected Empires asset (ground-snapped)."
    if tool is EditorTool.DELETE:
        return "<b>VMF Overlay · Delete (X):</b> Click a prop/entity to non-destructively hide/remove it (Ctrl+Z undoes)."
    if is_3d:
        return "<b>VMF Overlay · 3D Edit:</b> Click/drag prop to move on 3D mesh · Drag ground to orbit · Right-drag + WASD to fly."
    return "<b>VMF Overlay · 2D Edit:</b> Click/drag prop to move · Drag empty space to pan · Scroll to zoom · Switch to <b>3D</b>."


def format_symmetry_measurement_summary(measurement: Any) -> str:
    """Format a concise status-pill label for a symmetry measurement."""

    label = {
        SymmetryMode.POINT_180: "180°",
        SymmetryMode.MIRROR_X: "Mirror X",
        SymmetryMode.MIRROR_Y: "Mirror Y",
        SymmetryMode.QUAD_XY: "4-Way",
        SymmetryMode.OFF: "Auto",
    }[measurement.mode]
    if measurement.is_symmetric:
        return f"Already symmetric ({label})"
    parts = [f"max Δ {measurement.max_position_error_hu:.0f} HU"]
    if measurement.total_unmatched:
        parts.append(f"{measurement.total_unmatched} unmatched")
    if getattr(measurement, "map_zone_attribute_mismatches", 0):
        parts.append(f"{measurement.map_zone_attribute_mismatches} zone team/attr")
    return f"{label} · {' · '.join(parts)}"


def format_fix_symmetry_outcome_message(result: Any, *, quad_xy_is_symmetric: bool) -> str:
    """Format user-visible feedback after invoking ``fix_symmetry``."""

    if result.changed:
        return format_symmetry_report(result.report)
    label = {
        SymmetryMode.POINT_180: "180° Point",
        SymmetryMode.MIRROR_X: "Mirror X",
        SymmetryMode.MIRROR_Y: "Mirror Y",
        SymmetryMode.QUAD_XY: "4-Way (↔ X + ↕ Y)",
        SymmetryMode.OFF: "Auto",
    }[result.report.mode]
    if result.report.warnings:
        return f"Warning: {result.report.warnings[0]}"
    if result.report.mode is SymmetryMode.POINT_180 and not quad_xy_is_symmetric:
        return (
            "Already 180° symmetric (BE = NF distance). "
            "Use Fix Sym ▾ → Straighten 4-Way (↔ X + ↕ Y) to align axes."
        )
    return f"Map is already symmetric ({label})."


_HTML_TAG_RE = re.compile(r"<[^>]+>")


def setup_status_bar_tool_chrome(
    window: QMainWindow,
    on_guide_clicked: Callable[[], None],
) -> tuple[QLabel, QLabel, QToolButton]:
    """Mount non-overlapping status hint, map-size readout, and compact ``? Guide`` in ``QStatusBar``."""

    bar = window.statusBar()
    hint_label = QLabel("", bar)
    hint_label.setObjectName("statusToolHint")
    hint_label.setTextFormat(Qt.TextFormat.PlainText)
    bar.addWidget(hint_label, 1)

    # Prevent Qt QStatusBar.showMessage() from ever painting on top of statusToolHint.
    def _on_status_message_changed(msg: str) -> None:
        hint_label.setVisible(not bool(msg))

    bar.messageChanged.connect(_on_status_message_changed)

    map_size_label = QLabel("", bar)
    map_size_label.setObjectName("statusMapSizeLabel")
    map_size_label.setTextFormat(Qt.TextFormat.PlainText)
    bar.addPermanentWidget(map_size_label)

    guide_btn = QToolButton(bar)
    guide_btn.setObjectName("statusGuideButton")
    guide_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    guide_btn.setIcon(ui_icon("guide", 13))
    guide_btn.setIconSize(QSize(13, 13))
    guide_btn.setText(" Guide")
    guide_btn.setToolTip("Open quick guide for tools, mouse & 3D camera controls (F1).")
    guide_btn.clicked.connect(on_guide_clicked)
    bar.addPermanentWidget(guide_btn)
    return hint_label, map_size_label, guide_btn


def format_status_bar_tool_hint(
    tool: EditorTool,
    action_html: str,
    *,
    is_3d: bool = False,
    gesture_active: bool = False,
) -> str:
    """Return a calm, single-line plain-text status-bar hint for *tool*."""

    plain = " ".join(html_lib.unescape(_HTML_TAG_RE.sub("", action_html)).split())
    title, key, _how = TOOL_INFO[tool]
    prefix = f"{'3D ' if is_3d else ''}{title} ({key})"
    if plain.startswith("VMF "):
        body = plain
    elif plain:
        body = f"{prefix} · {plain}"
    else:
        body = prefix
    if tool is not EditorTool.SELECT or gesture_active:
        esc_note = "Esc: Cancel" if gesture_active else "Esc: Select"
        if "Esc" not in body:
            body = f"{body} · {esc_note}"
    return body


def sync_workspace_tool_availability(
    tool_rail: Any,
    map_editor: Any,
    viewport_3d: Any | None,
    allowed_tools: frozenset[EditorTool] | None,
    *,
    visible_tools: frozenset[EditorTool] | None = None,
) -> None:
    """Propagate declarative ``WorkspaceActionState`` tool gating across rail, shortcuts, 2D & 3D bars."""

    tool_rail.set_enabled_tools(allowed_tools, visible=visible_tools)
    map_editor.set_allowed_tools(allowed_tools, visible=visible_tools)
    if viewport_3d is not None:
        viewport_3d.tool_palette.set_enabled_tools(allowed_tools, visible=visible_tools)
        viewport_3d._sync_prop_options()
    fallback = tool_rail.resolve_fallback_tool(map_editor.current_tool)
    if fallback is not map_editor.current_tool:
        map_editor.set_tool(fallback)


def sync_mprefab_placement_between_views(placement: Any, target_view: Any) -> None:
    """Propagate active ``.mprefab`` placement (asset, yaw, z-offset) or cancellation across 2D/3D."""

    if placement is not None and getattr(placement, "active_asset_id", None):
        target_view.start_mprefab_placement(
            placement.active_asset_id,
            yaw_degrees=placement.yaw_degrees,
            z_offset_hu=placement.z_offset_hu,
        )
    else:
        target_view.cancel_mprefab_placement()


def confirm_overwrite_dialog(parent: QWidget, path: Path) -> bool:
    """Prompt for confirmation before replacing an existing file on disk."""

    if not path.exists():
        return True
    answer = QMessageBox.question(
        parent,
        "Overwrite existing file?",
        f"{path} already exists. Replace it?",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    return answer == QMessageBox.StandardButton.Yes


def prompt_discard_unsaved_dialog(
    parent: QWidget,
    title: str,
    text: str,
) -> QMessageBox.StandardButton:
    """Prompt Save / Discard / Cancel when unsaved project or VMF overlay changes exist."""

    return QMessageBox.warning(
        parent,
        title,
        text,
        QMessageBox.StandardButton.Save
        | QMessageBox.StandardButton.Discard
        | QMessageBox.StandardButton.Cancel,
        QMessageBox.StandardButton.Save,
    )


def read_persisted_workspace_settings(
    settings: Any,
    *,
    project_dir_key: str,
    compile_profile_key: str,
    launch_options_key: str,
) -> tuple[Path | None, str | None, str]:
    """Read stored project dir, compile profile, and launch options JSON from QSettings."""

    stored_project_dir: Path | None = None
    stored_profile: str | None = None
    stored_launch_json = ""
    if settings is not None:
        raw_proj = settings.value(project_dir_key, "", type=str)
        if raw_proj and Path(raw_proj).is_dir():
            stored_project_dir = Path(raw_proj)
        stored_profile = settings.value(compile_profile_key, "", type=str) or None
        stored_launch_json = settings.value(launch_options_key, "", type=str)
    return stored_project_dir, stored_profile, stored_launch_json


def assemble_central_workspace_splitter(
    window: QMainWindow,
    tool_rail: QWidget,
    map_stack: QWidget,
    right_splitter: QWidget,
    workflow_tabs: QWidget,
    *,
    min_sidebar_width_px: int,
) -> QSplitter:
    """Build and install the central horizontal splitter hosting the rail, viewport stack, and right dock."""

    workspace_row = QWidget(window)
    workspace_layout = QHBoxLayout(workspace_row)
    workspace_layout.setContentsMargins(0, 0, 0, 0)
    workspace_layout.setSpacing(0)
    workspace_layout.addWidget(tool_rail, 0)
    workspace_layout.addWidget(map_stack, 1)

    workflow_tabs.setMinimumWidth(min_sidebar_width_px)
    splitter = QSplitter(Qt.Orientation.Horizontal, window)
    splitter.setHandleWidth(1)
    splitter.addWidget(workspace_row)
    splitter.addWidget(right_splitter)
    splitter.setStretchFactor(0, 1)
    splitter.setStretchFactor(1, 0)
    splitter.setChildrenCollapsible(False)

    central = QWidget(window)
    central_layout = QHBoxLayout(central)
    central_layout.setContentsMargins(0, 0, 0, 0)
    central_layout.setSpacing(0)
    central_layout.addWidget(splitter, 1)
    window.setCentralWidget(central)
    return splitter


__all__ = [
    "assemble_central_workspace_splitter",
    "build_main_window_actions",
    "confirm_overwrite_dialog",
    "format_fix_symmetry_outcome_message",
    "format_status_bar_tool_hint",
    "format_symmetry_measurement_summary",
    "format_vmf_overlay_tool_banner_html",
    "populate_menus_and_toolbar",
    "prompt_discard_unsaved_dialog",
    "read_persisted_workspace_settings",
    "setup_status_bar_tool_chrome",
    "sync_mprefab_placement_between_views",
    "sync_workspace_tool_availability",
]
