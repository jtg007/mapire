"""Stateless Qt tab, mode-chrome, viewport-sync, and action-refresh helper for MainWindow.

Extracted in Etappe 0 to give ``ui/main_window.py`` >300 lines of structural headroom
with zero behavioral changes, zero domain/artifact side caches, and zero ``source.*``
or ``tools.*`` imports.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QFrame,
    QLineEdit,
    QPlainTextEdit,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QWidget,
)

from core import CoreError, Point2D, SymmetryFixOptions, SymmetryMode, resolve_symmetry_mode

from .branding import ui_icon
from .collapsible_drawer import ActivePageStack
from .command_palette_popup import CommandPaletteController
from .main_window_chrome import (
    format_fix_symmetry_outcome_message,
    format_status_bar_tool_hint,
    format_symmetry_measurement_summary,
    format_vmf_overlay_tool_banner_html,
    sync_mprefab_placement_between_views,
    sync_workspace_tool_availability,
)
from .map_overlay import TOOL_INFO, VIEW_3D
from .procedural_selection_card import describe_procedural_selection
from .simple_mode import map_check_items
from .studio_clipboard import (
    ProceduralClipboardSnapshot,
    copy_procedural_selection,
    paste_procedural_clipboard_at,
)
from .studio_shortcut_guards import (
    ActiveDragShortcutFilter as _ActiveDragShortcutFilter,
    find_ambiguous_window_shortcuts,
)
from .studio_tab_pages import (
    STUDIO_DEFAULT_SIDEBAR_WIDTH_PX,
    STUDIO_TAB_LABELS_PROCEDURAL,
    STUDIO_TAB_LABELS_VMF,
)
from .tools import EditorTool, SelectionKind
from .viewport_3d import TerrainViewport3D
from .viewport_context_menu import StudioContextMenuController
from .vmf_viewport_3d_controller import (
    cursor_world_xyz_3d,
    has_active_vmf_canvas_gesture_3d,
    pick_vmf_side_id_at_cursor_3d,
)
from .z_cutaway_controller import ZCutawayController

if TYPE_CHECKING:
    from .main_window import MainWindow


class StudioWorkspaceTabsController:
    """Stateless Qt view helper wiring workflow tabs, 2D/3D viewports, and window refresh."""

    def __init__(self, window: MainWindow) -> None:
        self._win = window
        self._mode_slots: list[ActivePageStack] = []
        self._tab_scrolls: list[QScrollArea] = []
        self._procedural_clipboard: ProceduralClipboardSnapshot | None = None
        self.context_menu_controller = StudioContextMenuController(window)
        self.z_cutaway_controller = ZCutawayController(window)
        self.command_palette_controller = CommandPaletteController(window)
        self._quick_hide_shortcuts: tuple[QShortcut, ...] = ()
        self._drag_shortcut_filter: _ActiveDragShortcutFilter | None = None

    def make_scrollable_tab(self, widget: QWidget) -> QScrollArea:
        area = QScrollArea(self._win)
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        area.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        area.setWidget(widget)
        return area

    def populate_workflow_tabs(self) -> tuple[int, ...]:
        """Populate the 4 unified Studio tabs shared across Procedural and VMF/BSP modes."""
        w = self._win
        tabs = w.workflow_tabs
        self._mode_slots.clear()
        self._tab_scrolls.clear()
        vmf = w.vmf_inspector_panel
        slot_specs: tuple[tuple[str, str, QWidget, QWidget], ...] = (
            (STUDIO_TAB_LABELS_PROCEDURAL[0], "map_tab", w.terrain_workflow_panel, vmf.scene_tab),
            (STUDIO_TAB_LABELS_PROCEDURAL[1], "style_tab", w.procedural_world_style_tab, vmf.world_style_tab),
            (STUDIO_TAB_LABELS_PROCEDURAL[2], "check_tab", w.procedural_check_tab, vmf.check_tab),
            (STUDIO_TAB_LABELS_PROCEDURAL[3], "build_tab", w.procedural_build_tab, vmf.build_tab),
        )
        tabs.setIconSize(QSize(13, 13))
        for label, icon_name, proc_page, vmf_page in slot_specs:
            slot = ActivePageStack(tabs)
            slot.addWidget(proc_page)
            slot.addWidget(vmf_page)
            slot.setCurrentIndex(0)
            scroll = self.make_scrollable_tab(slot)
            idx = tabs.addTab(scroll, ui_icon(icon_name, 13, "#969fae"), label)
            tabs.setTabToolTip(idx, label.replace("&&", "&"))
            self._mode_slots.append(slot)
            self._tab_scrolls.append(scroll)
        return ()

    def apply_initial_sidebar_width(self) -> None:
        """Apply the calm Studio sidebar default width once at startup (never resized by drawers)."""
        w = self._win
        total = max(w.main_splitter.width(), w.width() - 12, 900)
        column = STUDIO_DEFAULT_SIDEBAR_WIDTH_PX
        w.main_splitter.setSizes([max(400, total - column), column])

    def set_workspace_mode(self, vmf_active: bool, scene_name: str = "") -> None:
        """Switch all 4 unified Studio tabs seamlessly between Procedural and VMF/BSP mode."""
        w = self._win
        w._vmf_presenter.commit_active_preview(refresh_panel=False)
        flag = bool(vmf_active)
        labels = STUDIO_TAB_LABELS_VMF if flag else STUDIO_TAB_LABELS_PROCEDURAL
        page_index = 1 if flag else 0
        for idx, (slot, scroll) in enumerate(zip(self._mode_slots, self._tab_scrolls)):
            slot.setCurrentIndex(page_index)
            w.workflow_tabs.setTabText(idx, labels[idx])
            scroll.verticalScrollBar().setValue(0)
        w.vmf_mode_banner.set_vmf_active(flag, scene_name)
        self.sync_mode_shortcuts(flag)
        self.sync_procedural_selection_ui()
        if flag:
            w.workflow_tabs.setCurrentIndex(0)

    def connect_panel_and_editor_signals(self) -> None:
        w = self._win
        w.workflow_tabs.currentChanged.connect(
            lambda _idx: w._vmf_presenter.commit_active_preview(refresh_panel=True)
        )
        tp = w.terrain_workflow_panel
        tp.generate_requested.connect(w._generate_terrain)
        tp.export_minimap_requested.connect(w._export_minimap)
        tp.export_vmf_requested.connect(w._export_terrain_vmf)
        tp.export_starter_vmf_requested.connect(w._export_starter_vmf)
        tp.compile_requested.connect(w._compile_vmf)
        tp.compile_starter_requested.connect(w._compile_starter)
        tp.cancel_compile_requested.connect(w._cancel_compile)
        tp.launch_empires_requested.connect(w._launch_map_in_empires)
        tp.launch_options_requested.connect(w._open_launch_options_dialog)
        tp.build_cubemaps_requested.connect(w._build_cubemaps_via_empires)
        tp.compile_profile_changed.connect(w._export_presenter.on_compile_profile_changed)
        w.artifacts_panel.map_config_changed.connect(w._on_map_config_edited)
        w.artifacts_panel.launch_options_requested.connect(w._open_launch_options_dialog)
        w.artifacts_panel.build_cubemaps_requested.connect(w._build_cubemaps_via_empires)
        tp.set_compile_profile(w.session.compile_profile)
        tp.walkability_zone_clicked.connect(w._walkability_zone_clicked)
        tp.compare_variants_requested.connect(w._compare_seeds)
        tp.vegetation_changed.connect(lambda: w._schedule_auto_terrain_update())
        tp.terrain_settings_edited.connect(
            lambda: w._schedule_auto_terrain_update() if tp.auto_update_enabled else None
        )
        tp.random_variant_applied.connect(w._terrain_bridge.on_random_variant_applied)
        tp.selection_card.mirror_requested.connect(self._on_procedural_card_mirror)
        tp.selection_card.focus_requested.connect(self._on_procedural_card_focus)
        tp.selection_card.delete_requested.connect(self._on_procedural_card_delete)
        tp.selection_card.layout_edited.connect(lambda: w._schedule_auto_terrain_update())
        w.procedural_world_style_tab.inspect_selection_requested.connect(self._focus_procedural_map_tab)
        w.procedural_check_tab.inspect_selection_requested.connect(self._focus_procedural_map_tab)
        w.procedural_build_tab.inspect_selection_requested.connect(self._focus_procedural_map_tab)
        w.procedural_check_tab.generate_terrain_requested.connect(w._generate_terrain)
        w.procedural_check_tab.fix_symmetry_requested.connect(
            lambda: w._on_fix_symmetry_requested(SymmetryFixOptions())
        )

        ed = w.map_editor
        ed.set_embedded_palette_visible(False)
        ed.set_external_banner_active(True)
        ed.selection_changed.connect(w._selection_changed)
        ed.selection_changed.connect(self.sync_procedural_selection_ui)
        ed.message.connect(w.statusBar().showMessage)
        ed.context_changed.connect(w._refresh_active_tool_banner)
        ed.layout_edited.connect(lambda: w._schedule_auto_terrain_update())
        ed.view_mode_changed.connect(w._on_map_view_mode_changed)
        ed.overlays_changed.connect(w._on_2d_overlays_changed)
        ed.tool_changed.connect(w._on_2d_tool_changed)
        ed.layers_bar.symmetry_changed.connect(w._on_2d_symmetry_changed)
        ed.layers_bar.fix_symmetry_requested.connect(w._on_fix_symmetry_requested)
        ed.layers_bar.set_symmetry_status_provider(w._symmetry_status_summary)
        ed.layers_bar.snap_changed.connect(w._on_2d_snap_changed)
        ed.layers_bar.snap_mode_changed.connect(
            lambda m: w._viewport_3d.set_snap_mode(m, emit=False) if w._viewport_3d is not None else None
        )
        ed.viewport_changed.connect(w.minimap_widget.set_viewport_bounds)
        ed.context_menu_requested.connect(
            lambda gpos, wxyz: self.context_menu_controller.show_viewport_menu(gpos, wxyz, is_3d=False)
        )
        self.z_cutaway_controller.attach_2d(ed)
        w.vmf_inspector_panel.entity_context_menu_requested.connect(
            lambda gpos: self.context_menu_controller.show_viewport_menu(gpos, None, is_3d=False, outliner_only=True)
        )
        w.vmf_inspector_panel.inspect_selection_requested.connect(self._focus_vmf_inspector_tab)
        w.minimap_widget.pan_requested.connect(w._on_minimap_pan)
        self._install_quick_hide_shortcuts()
        self.command_palette_controller.install_shortcuts()
        self._install_active_drag_shortcut_filter()

    def _focus_vmf_inspector_tab(self) -> None:
        w = self._win
        w.workflow_tabs.setCurrentIndex(0)
        w.vmf_inspector_panel.scene_tab.set_scene_view_mode("inspector")

    def _focus_procedural_map_tab(self) -> None:
        self._win.workflow_tabs.setCurrentIndex(0)

    def _active_procedural_selections(self) -> list[Any]:
        w = self._win
        is_3d = w._viewport_3d is not None and w.map_stack.currentWidget() is w._viewport_3d
        if is_3d and w._viewport_3d is not None:
            return list(w._viewport_3d._multi_selection) or (
                [w._viewport_3d.selection] if w._viewport_3d.selection is not None else []
            )
        return list(w.map_editor._multi_selection) or (
            [w.map_editor.selection] if w.map_editor.selection is not None else []
        )

    def _active_procedural_symmetry_mode(self) -> SymmetryMode:
        w = self._win
        is_3d = w._viewport_3d is not None and w.map_stack.currentWidget() is w._viewport_3d
        return w._viewport_3d.symmetry_mode if (is_3d and w._viewport_3d is not None) else w.map_editor.symmetry_mode

    def sync_procedural_selection_ui(self, _selection: Any = None) -> None:
        w = self._win
        banners = (
            w.procedural_world_style_tab.selection_banner,
            w.procedural_check_tab.selection_banner,
            w.procedural_build_tab.selection_banner,
        )
        if w.session.is_vmf_overlay_mode:
            w.terrain_workflow_panel.selection_card.set_selections(())
            for banner in banners:
                banner.set_selection("")
            return
        sels = self._active_procedural_selections()
        sym = self._active_procedural_symmetry_mode()
        w.terrain_workflow_panel.selection_card.set_selections(sels, symmetry_mode=sym)
        desc = describe_procedural_selection(w.project_controller, sels)
        for banner in banners:
            if desc is None:
                banner.set_selection("")
            else:
                banner.set_selection(desc[0], subtitle=desc[1], accent_color=desc[2])

    def _on_procedural_card_mirror(self) -> None:
        w = self._win
        if w.session.is_vmf_overlay_mode:
            return
        sels = [s for s in self._active_procedural_selections() if w.project_controller.selection_exists(s)]
        if not sels:
            return
        sym = self.effective_symmetry_mode(self._active_procedural_symmetry_mode())
        try:
            res = w.project_controller.mirror_selections(sels, symmetry_mode=sym)
        except CoreError as exc:
            w.statusBar().showMessage(f"Mirror failed: {exc}")
            return
        if res.changed:
            w._schedule_auto_terrain_update()
            w.statusBar().showMessage(
                f"Mirrored selection ({res.mode.value}: {res.created} created, {res.synced} synced).", 2500
            )
        else:
            w.statusBar().showMessage(f"Selection already mirrored ({res.mode.value}).", 2500)

    def _on_procedural_card_focus(self, x: float, y: float, z: float) -> None:
        w = self._win
        w.map_editor.pan_to_world(x, y)
        if w._viewport_3d is not None:
            w._viewport_3d.focus_world(x, y, z)

    def _on_procedural_card_delete(self) -> None:
        w = self._win
        if w.session.is_vmf_overlay_mode:
            return
        sels = [s for s in self._active_procedural_selections() if w.project_controller.selection_exists(s)]
        if not sels:
            return
        sym = self._active_procedural_symmetry_mode()
        w.project_controller.delete_selections(sels, symmetry_mode=sym)
        if w._viewport_3d is not None:
            w._viewport_3d._multi_selection = []
            w._viewport_3d._set_selection_3d(None)
        w.map_editor._multi_selection = []
        w.map_editor._set_selection(None)
        w._schedule_auto_terrain_update()
        self.sync_procedural_selection_ui()

    def _install_active_drag_shortcut_filter(self) -> None:
        w = self._win
        if self._drag_shortcut_filter is None:
            self._drag_shortcut_filter = _ActiveDragShortcutFilter(self, w)
        w.installEventFilter(self._drag_shortcut_filter)
        w.map_editor.installEventFilter(self._drag_shortcut_filter)

    def has_active_edit_drag_gesture(self) -> bool:
        """Return True while a continuous 2D or 3D editing drag/gizmo/marquee/sculpt gesture is active."""
        w = self._win
        ed = w.map_editor
        if ed._has_active_left_drag() or ed._panning:
            return True
        vp = w._viewport_3d
        if vp is not None:
            if has_active_vmf_canvas_gesture_3d(vp.canvas):
                return True
            if getattr(vp._sculpt_3d, "is_active", False):
                return True
            if any(
                x is not None
                for x in (
                    vp._drag_selection,
                    vp._sculpt_points,
                    vp._paint_points,
                    vp._prop_spray_points,
                    vp._prop_erase_points,
                    vp._bend_3d,
                    vp._pad_gizmo_3d.active_resize,
                    vp._measure_start,
                    getattr(vp._map_zone_3d, "box_start", None),
                )
            ):
                return True
        return False

    def has_active_drag_gesture(self) -> bool:
        """Return True while any continuous 2D or 3D viewport drag, camera look, gizmo, or marquee is active."""
        if self.has_active_edit_drag_gesture():
            return True
        vp = self._win._viewport_3d
        return vp is not None and getattr(vp.canvas, "_drag_mode", None) is not None

    def sync_mode_shortcuts(self, vmf_active: bool) -> None:
        """Keep ``H``/``Shift+H``/``Alt+H`` conflict-free between Procedural and VMF modes."""
        w = self._win
        flag = bool(vmf_active)
        for sc in self._quick_hide_shortcuts:
            sc.setEnabled(flag)
        bv_action = w.map_editor.tool_actions.get(EditorTool.BUILDING_VISUALIZER)
        if bv_action is not None:
            if flag:
                bv_action.setShortcut(QKeySequence())
            else:
                _title, key, _how = TOOL_INFO[EditorTool.BUILDING_VISUALIZER]
                bv_action.setShortcut(QKeySequence(key))

    def _install_quick_hide_shortcuts(self) -> None:
        w = self._win
        sc_hide = QShortcut(QKeySequence("H"), w)
        sc_hide.setObjectName("quick_hide_H")
        sc_hide.activated.connect(lambda: self.trigger_quick_hide_shortcut("hide"))
        sc_iso = QShortcut(QKeySequence("Shift+H"), w)
        sc_iso.setObjectName("quick_isolate_ShiftH")
        sc_iso.activated.connect(lambda: self.trigger_quick_hide_shortcut("isolate"))
        sc_unhide = QShortcut(QKeySequence("Alt+H"), w)
        sc_unhide.setObjectName("quick_unhide_AltH")
        sc_unhide.activated.connect(lambda: self.trigger_quick_hide_shortcut("unhide"))
        self._quick_hide_shortcuts = (sc_hide, sc_iso, sc_unhide)
        self.sync_mode_shortcuts(bool(w.session.is_vmf_overlay_mode))

    def trigger_quick_hide_shortcut(self, action: str) -> bool:
        w = self._win
        if not w.session.is_vmf_overlay_mode:
            return False
        if self.has_active_drag_gesture():
            return False
        if self._active_text_focus_widget() is not None:
            return False
        is_3d = w._viewport_3d is not None and w.map_stack.currentWidget() is w._viewport_3d
        if is_3d and w._viewport_3d is not None:
            from .playtest_mode_3d import PlaytestMode

            if w._viewport_3d.playtest_mode is not PlaytestMode.EDITOR:
                return False
        wf_pres = w._vmf_presenter.workflow_presenter
        if action == "unhide":
            return wf_pres.on_quick_unhide_all()
        fallback_side: int | None = None
        if is_3d and w._viewport_3d is not None and not w.scene_controller.selected_object_ids:
            fallback_side = pick_vmf_side_id_at_cursor_3d(w._viewport_3d.canvas)
        if action == "isolate":
            return wf_pres.on_quick_isolate(fallback_side_id=fallback_side)
        return wf_pres.on_quick_hide(fallback_side_id=fallback_side)

    def sync_checkable_action(self, key: str, enabled: bool) -> None:
        act = self._win._actions.get(key)
        if act is not None and act.isChecked() != bool(enabled):
            act.blockSignals(True)
            act.setChecked(bool(enabled))
            act.blockSignals(False)

    def set_expert_mode(self, expert: bool, *, expert_mode_key: str) -> None:
        """Progressive disclosure: expand/collapse all Advanced drawers without any sidebar width jump."""
        w = self._win
        expert = bool(expert)
        self.sync_checkable_action("expert_mode", expert)
        w._expert_menu_action.setVisible(expert)
        w.terrain_workflow_panel.set_expert_mode(expert)
        w.skybox_panel.set_expert_mode(expert)
        w.textures_panel.set_expert_mode(expert)
        w.procedural_check_tab.set_expert_mode(expert)
        w.artifacts_panel.set_expert_mode(expert)
        w.vmf_inspector_panel.set_expert_mode(expert)
        w.minimap_dock.set_expert_mode(expert)
        sync_workspace_tool_availability(
            w.tool_rail, w.map_editor, w._viewport_3d, w.session.allowed_editor_tools()
        )
        if w._settings is not None:
            w._settings.setValue(expert_mode_key, expert)
        w.statusBar().showMessage(
            "Expert mode active — all procedural fine-tuning sections expanded (Ctrl+E to collapse)."
            if expert
            else "Streamlined Studio view — expand any section or press Ctrl+E for fine-tuning.",
            3000,
        )

    def ensure_viewport_3d(self) -> TerrainViewport3D:
        w = self._win
        if w._viewport_3d is None:
            vp = TerrainViewport3D(w.project_controller, w)
            vp.set_defer_sculpt_views(True)
            vp.set_embedded_palette_visible(False)
            vp.set_external_banner_active(True)
            vp.view_selected.connect(lambda view: w.map_editor.set_view_mode(view, user=True))
            vp.overlays_changed.connect(w._on_3d_overlays_changed)
            vp.tool_changed.connect(w._on_3d_tool_changed)
            vp.selection_changed.connect(w._selection_changed)
            vp.selection_changed.connect(self.sync_procedural_selection_ui)
            vp.symmetry_changed.connect(w._on_3d_symmetry_changed)
            vp.fix_symmetry_requested.connect(w._on_fix_symmetry_requested)
            vp.fix_symmetry_button.set_status_provider(w._symmetry_status_summary)
            vp.snap_changed.connect(w._on_3d_snap_changed)
            vp.snap_mode_changed.connect(w.map_editor.set_snap_mode)
            vp.message.connect(w.statusBar().showMessage)
            vp.context_changed.connect(w._refresh_active_tool_banner)
            vp.layout_edited.connect(lambda: w._schedule_auto_terrain_update())
            vp.viewport_changed.connect(w.minimap_widget.set_viewport_bounds)
            vp.context_menu_requested.connect(
                lambda gpos, wxyz: self.context_menu_controller.show_viewport_menu(gpos, wxyz, is_3d=True)
            )
            self.z_cutaway_controller.attach_3d(vp)
            w._vmf_presenter.connect_viewport_3d(vp)
            vp.set_tool(w.map_editor.current_tool, emit=False)
            vp.set_symmetry_mode(w.map_editor.symmetry_mode, emit=False)
            vp.set_snap_grid_hu(w.map_editor.snap_grid_hu, emit=False)
            vp.set_snap_mode(w.map_editor.snap_mode, emit=False)
            vp.set_tactical_overlay_states(
                w._building_visualizer_state,
                w._artillery_range_state,
            )
            vp.tactical_overlays_changed.connect(w._on_3d_tactical_overlays_changed)
            vp.tool_options_bar.blender_prefabs_requested.connect(w._open_blender_prefabs_dialog)
            if w.session.game_dir is not None:
                vp.canvas._game_dir = w.session.game_dir
            w.map_stack.addWidget(vp)
            w._viewport_3d = vp
            if self._drag_shortcut_filter is not None:
                vp.installEventFilter(self._drag_shortcut_filter)
                vp.canvas.installEventFilter(self._drag_shortcut_filter)
            cache = w.session.appearance_cache
            if cache.rgb_3d is not None and cache.terrain_ref is w.project_controller.terrain_result:
                vp.set_appearance_rgb(cache.rgb_3d, cache.terrain_ref)
        return w._viewport_3d

    def refresh_active_tool_banner(self, *, push_status: bool = False) -> None:
        w = self._win
        is_3d = w._viewport_3d is not None and w.map_stack.currentWidget() is w._viewport_3d
        if w.session.is_vmf_overlay_mode:
            tool = w.map_editor.current_tool
            bar = (
                w._viewport_3d.tool_options_bar
                if (is_3d and w._viewport_3d is not None)
                else w.map_editor.tool_options_bar
            )
            html = format_vmf_overlay_tool_banner_html(
                tool,
                is_3d=is_3d,
                tool_options_bar=bar,
                building_visualizer_state=w._building_visualizer_state,
            )
            gesture = False
        elif is_3d and w._viewport_3d is not None:
            tool, html, gesture = w._viewport_3d.active_context()
        else:
            tool, html, gesture = w.map_editor.active_context()
        w.tool_rail.set_current(tool)
        hint = format_status_bar_tool_hint(tool, html, is_3d=is_3d, gesture_active=gesture)
        w.status_tool_hint_label.setText(hint)
        if push_status:
            w.statusBar().showMessage(hint, 2800)

    def sync_viewport_3d_scene(self) -> None:
        w = self._win
        if w._viewport_3d is None:
            return
        vmf_backend = w.scene_controller.vmf_backend
        if vmf_backend is not None:
            prev_key = w.session.last_synced_viewport_3d_key
            same_vmf = (
                prev_key is not None
                and len(prev_key) >= 2
                and prev_key[0] == "vmf"
                and getattr(prev_key[1], "target", None) is vmf_backend
            )
            w._viewport_3d.set_scene_backend(
                vmf_backend,
                w.scene_controller.enabled_inspection_layers,
                reset_camera=not same_vmf,
                selected_object_id=w.scene_controller.selected_object_id,
                selected_object_ids=w.scene_controller.selected_object_ids,
                selected_refs=w.scene_controller.selected_refs,
                preview_package=w.session.vmf_preview_package,
            )
            w.session.mark_viewport_3d_synced()
            return
        if w.session.is_viewport_3d_synced:
            return
        if w._viewport_3d.canvas._scene_backend is not None:
            w._viewport_3d.set_scene_backend(None)
        w._mprefab_prefetcher.prefetch_state_definitions(
            w.project_controller.draft_state, canvas=w._viewport_3d.canvas
        )
        w._viewport_3d.set_scene(
            w.project_controller.state,
            w.project_controller.terrain_result,
            w.map_editor.overlay_flags,
        )
        w.session.mark_viewport_3d_synced()

    def on_map_view_mode_changed(self, view: str) -> None:
        w = self._win
        w._vmf_presenter.commit_active_preview(refresh_panel=True)
        has_3d = w.project_controller.terrain_result is not None or w.session.is_vmf_overlay_mode
        if view == VIEW_3D and has_3d:
            w.map_editor.commit_active_sculpt()
            vp = w._ensure_viewport_3d()
            vp.set_tool(w.map_editor.current_tool, emit=False)
            vp.tool_options_bar.sync_sculpt_options_from(w.map_editor.tool_options_bar)
            vp.tool_options_bar.vmf_options_strip.sync_from_other(w.map_editor.tool_options_bar.vmf_options_strip)
            vp.set_symmetry_mode(w.map_editor.symmetry_mode, emit=False)
            vp.set_snap_grid_hu(w.map_editor.snap_grid_hu, emit=False)
            vp.set_snap_mode(w.map_editor.snap_mode, emit=False)
            vp.set_overlay_flags(w.map_editor.overlay_flags)
            sync_mprefab_placement_between_views(w.map_editor._mprefab_placement, vp)
            w._sync_viewport_3d_scene()
            if vp.has_deferred_gpu_grass() and not w._terrain_bridge.running:
                w._post_sculpt_bridge.schedule_refresh(include_3d_gpu=True)
            w.map_stack.setCurrentWidget(vp)
            vp.view_switch.set_view(VIEW_3D, True)
            vp._emit_minimap_box()
            vp.canvas.setFocus()
        else:
            if w._viewport_3d is not None and w.map_stack.currentWidget() is w._viewport_3d:
                w._viewport_3d.commit_active_sculpt()
                w.map_editor.tool_options_bar.sync_sculpt_options_from(w._viewport_3d.tool_options_bar)
                w.map_editor.tool_options_bar.vmf_options_strip.sync_from_other(
                    w._viewport_3d.tool_options_bar.vmf_options_strip
                )
                sync_mprefab_placement_between_views(w._viewport_3d._mprefab_3d.placement, w.map_editor)
            w.map_stack.setCurrentWidget(w.map_editor)
            w.map_editor._emit_viewport_bounds()
            w.map_editor.setFocus()
        w._update_route_inspector()
        self.sync_procedural_selection_ui()
        w._refresh_active_tool_banner()

    def toggle_overlay_flag(self, *, skybox: bool | None = None, props: bool | None = None) -> None:
        w = self._win
        flags = w.map_editor.overlay_flags
        if skybox is not None:
            flags = replace(flags, skybox=bool(skybox))
        if props is not None:
            flags = replace(flags, props=bool(props))
        w.map_editor.set_overlay_flags(flags)
        if w._viewport_3d is not None:
            w._viewport_3d.set_overlay_flags(flags)

    def on_2d_overlays_changed(self, flags: Any) -> None:
        w = self._win
        self.sync_checkable_action("skybox", bool(flags.skybox))
        self.sync_checkable_action("props", bool(flags.props))
        w._apply_2d_appearance_for_props()
        w.minimap_widget.update()
        if w._viewport_3d is not None:
            w._viewport_3d.set_overlay_flags(flags)

    def on_3d_overlays_changed(self, flags: Any) -> None:
        w = self._win
        self.sync_checkable_action("skybox", bool(flags.skybox))
        self.sync_checkable_action("props", bool(flags.props))
        w.map_editor.set_overlay_flags(flags)
        w.minimap_widget.update()

    def on_2d_tool_changed(self) -> None:
        w = self._win
        w._vmf_presenter.commit_active_preview(refresh_panel=True)
        w.tool_rail.set_current(w.map_editor.current_tool)
        if w.map_editor.current_tool is not EditorTool.SELECT:
            w.quickstart_overlay.dismiss()
        if w._viewport_3d is not None:
            w._viewport_3d.set_tool(w.map_editor.current_tool, emit=False)
        w._refresh_active_tool_banner(push_status=True)

    def on_3d_tool_changed(self, tool: EditorTool) -> None:
        w = self._win
        w._vmf_presenter.commit_active_preview(refresh_panel=True)
        w.tool_rail.set_current(tool)
        w.map_editor.set_tool(tool)
        w._refresh_active_tool_banner(push_status=True)

    def clear_tactical_overlay_pins(self) -> None:
        w = self._win
        w._building_visualizer_state.clear_pins()
        w._building_visualizer_state.invalidate_cache()
        w._artillery_range_state.clear_pins()
        w._artillery_range_state.invalidate_cache()
        w.map_editor.sync_tactical_overlay_widgets()
        if w._viewport_3d is not None:
            w._viewport_3d.sync_tactical_overlay_widgets()

    def sync_symmetry_from_state(self, *, force: bool = False) -> None:
        w = self._win
        key = (w.project_controller.document_revision, w.project_controller.state.symmetry_mode)
        if not force and key == w.session.last_synced_symmetry_key:
            return
        w.session.mark_symmetry_synced()
        mode = w.project_controller.state.symmetry_mode
        if w.map_editor.symmetry_mode is not mode:
            w.map_editor.set_symmetry_mode(mode)
        if w._viewport_3d is not None and w._viewport_3d.symmetry_mode is not mode:
            w._viewport_3d.set_symmetry_mode(mode, emit=False)

    def on_symmetry_changed(self, mode: SymmetryMode, *, from_3d: bool) -> None:
        w = self._win
        if from_3d:
            w.map_editor.set_symmetry_mode(mode)
        elif w._viewport_3d is not None:
            w._viewport_3d.set_symmetry_mode(mode, emit=False)
        if w.session.is_vmf_overlay_mode:
            w._vmf_presenter.empires_presenter.on_header_symmetry_mode_changed(mode)
            return
        if w.session.is_procedural_mode:
            w.project_controller.set_symmetry_mode(mode)
            w.session.mark_symmetry_synced()

    def effective_symmetry_mode(self, requested: SymmetryMode) -> SymmetryMode:
        w = self._win
        if requested is not SymmetryMode.OFF:
            return requested
        if w.map_editor.symmetry_mode is not SymmetryMode.OFF:
            return w.map_editor.symmetry_mode
        return resolve_symmetry_mode(w.project_controller.state, SymmetryMode.OFF)

    def symmetry_status_summary(self, requested: SymmetryMode) -> str:
        mode = self.effective_symmetry_mode(requested)
        return format_symmetry_measurement_summary(self._win.project_controller.measure_symmetry(mode))

    def on_fix_symmetry_requested(self, options: SymmetryFixOptions) -> None:
        w = self._win
        if w.session.is_vmf_overlay_mode:
            return
        had_terrain = w.project_controller.terrain_result is not None
        effective_opts = replace(options, mode=self.effective_symmetry_mode(options.mode))
        try:
            result = w.project_controller.fix_symmetry(effective_opts)
        except CoreError as exc:
            w.statusBar().showMessage(f"Fix Symmetry failed: {exc}")
            return
        quad_sym = (
            w.project_controller.measure_symmetry(SymmetryMode.QUAD_XY).is_symmetric
            if not result.changed and result.report.mode is SymmetryMode.POINT_180
            else False
        )
        w.statusBar().showMessage(format_fix_symmetry_outcome_message(result, quad_xy_is_symmetric=quad_sym))
        if result.changed and had_terrain and result.terrain_invalidated:
            if w.project_controller.terrain_generation_pending:
                w._schedule_auto_terrain_update()
            else:
                w._generate_terrain()

    def update_route_inspector(self) -> None:
        w = self._win
        if w._viewport_3d is not None and w.map_stack.currentWidget() is w._viewport_3d:
            w._viewport_3d._sync_prop_options()
            w._viewport_3d._position_floating()
        else:
            w.map_editor._sync_prop_options()
            w.map_editor._position_floating_controls()

    def refresh_window(self) -> None:
        w = self._win
        ctrl = w.project_controller
        session = w.session
        gen_running = w._terrain_bridge.running
        w._sync_symmetry_from_state()
        w.map_editor.refresh()
        if w._viewport_3d is not None and w.map_stack.currentWidget() is w._viewport_3d:
            if ctrl.terrain_result is None and not session.is_vmf_overlay_mode:
                w.map_stack.setCurrentWidget(w.map_editor)
            else:
                w._sync_viewport_3d_scene()

        sculpt_pending = ctrl.sculpt_views_pending
        w.analysis_panel.set_result(ctrl.analysis)
        if not sculpt_pending:
            w._rush_bridge.sync_or_request()
        check_items = map_check_items(
            ctrl.analysis,
            ctrl.terrain_result,
            ctrl.terrain_analysis,
            ctrl.sightlines,
            terrain_stale=ctrl.terrain_generation_pending,
            vmf_backend=session.scene_controller.vmf_backend if session.is_vmf_overlay_mode else None,
        )
        w.map_check_panel.set_items(check_items)
        if not session.is_vmf_overlay_mode:
            w.procedural_check_tab.update_health_summary(
                check_items,
                has_terrain=(ctrl.terrain_result is not None),
                terrain_stale=ctrl.terrain_generation_pending,
            )

        io_running = w.io_busy
        act = w._workspace.action_state(
            generation_running=gen_running,
            cubemap_running=w._export_presenter.cubemap_running,
            io_running=io_running,
            product_name=w._release_info.product_name,
        )
        display_art = session.display_artifacts

        w.terrain_workflow_panel.refresh(
            ctrl.state,
            ctrl.terrain_result,
            ctrl.minimap_result,
            gen_running,
            act.compile_terrain_available,
            draft_state=ctrl.state,
            terrain_stale=ctrl.terrain_generation_pending,
            starter_compile_available=act.compile_starter_available,
            launch_empires_available=act.launch_empires_available,
            launch_empires_tooltip=act.launch_empires_tooltip,
            build_cubemaps_available=act.build_cubemaps_available,
            build_cubemaps_tooltip=act.build_cubemaps_tooltip,
            vis_status_text=(
                "Updating VIS summary…" if sculpt_pending else w._workspace.vis_status_text()
            ),
        )
        w.terrain_workflow_panel.set_compile_resolution(display_art.launch_resolution)
        w.terrain_analysis_panel.set_result(
            ctrl.terrain_result,
            ctrl.terrain_analysis,
            ctrl.terrain_analysis_error,
            sightlines=ctrl.sightlines,
            sightlines_error=ctrl.sightlines_error,
        )
        if session.pending_map_config_text is None:
            w.artifacts_panel.set_map_config(ctrl.state.map_name, ctrl.state.map_config_text)
        else:
            w.artifacts_panel.map_config_widget.set_map_name(ctrl.state.map_name)
        w.artifacts_panel.set_cubemap_action_state(
            act.build_cubemaps_available,
            act.build_cubemaps_tooltip,
            busy=w._export_presenter.cubemap_running,
            status_text=display_art.cubemap_status_text,
        )
        w.artifacts_panel.set_state(display_art, terrain_stale=ctrl.terrain_generation_pending)

        actions = w._actions
        actions["save"].setEnabled(act.can_save)
        actions["undo"].setEnabled(act.can_undo)
        actions["redo"].setEnabled(act.can_redo)
        actions["generate_terrain"].setEnabled(act.procedural_active and not gen_running)
        actions["compare_seeds"].setEnabled(act.procedural_active and not gen_running)
        actions["batch_textures"].setEnabled(act.procedural_active)
        actions["fix_symmetry"].setEnabled(act.procedural_active)
        actions["open_vmf_scene"].setEnabled(not io_running and not session.compile_state.running)
        actions["import_bsp_scene"].setEnabled(not io_running and not session.compile_state.running)
        actions["export_vmf_scene"].setEnabled(act.can_export_vmf_scene)
        actions["close_vmf_scene"].setEnabled(act.vmf_overlay_active and not io_running)
        actions["export_minimap"].setEnabled(act.can_export_minimap)
        actions["export_vmf"].setEnabled(act.can_export_terrain_vmf)
        actions["compile_vmf"].setEnabled(act.compile_vmf_action_enabled)
        actions["export_starter_vmf"].setEnabled(act.can_export_starter_vmf)
        actions["compile_starter"].setEnabled(
            act.procedural_active and not gen_running and act.compile_starter_available
        )
        actions["cancel_compile"].setEnabled(act.cancel_compile_enabled)
        actions["launch_empires"].setEnabled(act.launch_empires_available)
        actions["build_cubemaps"].setEnabled(act.build_cubemaps_available)

        can_compile_or_play = (
            session.compile_state.running
            or act.launch_empires_available
            or (act.procedural_active and not gen_running and act.compile_starter_available)
            or (act.vmf_overlay_active and act.compile_vmf_action_enabled)
        )
        cp_act = actions.get("compile_and_play")
        if cp_act is not None:
            cp_act.setEnabled(bool(can_compile_or_play))
            if session.compile_state.running:
                cp_act.setText("Cancel Compile")
                cp_act.setToolTip("Stop the running VBSP / VVIS / VRAD compile job.")
            elif act.launch_empires_available and not session.is_dirty and not ctrl.terrain_generation_pending:
                cp_act.setText("Play in Empires")
                cp_act.setToolTip("Compiled map is up to date — launch directly in Empires (F9).")
            else:
                cp_act.setText("Compile && Play")
                cp_act.setToolTip("1-Click Compile & Play (F9): compile and launch directly in Empires.")

        state = ctrl.state
        has_map_content = bool(
            act.vmf_overlay_active
            or ctrl.terrain_result is not None
            or state.bases
            or state.routes
            or state.resources
            or state.junctions
            or state.manual_props
            or state.structures
            or state.mprefab_instances
            or state.map_zones
        )
        w.minimap_dock.set_has_map_content(has_map_content)
        w.quickstart_overlay.set_empty_project_eligible(not has_map_content and not gen_running)

        # Live status dot on the Check tab (index 2) without changing tabText contract
        if w.workflow_tabs.count() > 2:
            if not has_map_content:
                w.workflow_tabs.setTabIcon(2, ui_icon("check_tab", 13, "#969fae"))
                w.workflow_tabs.setTabToolTip(2, "Check — generate or open a map to inspect playability")
            else:
                warn_count = sum(1 for _sec, lvl, _txt in check_items if lvl in ("warn", "error"))
                if warn_count > 0:
                    w.workflow_tabs.setTabIcon(2, ui_icon("status_warn", 12))
                    w.workflow_tabs.setTabToolTip(
                        2, f"Check — {warn_count} playability notice{'s' if warn_count != 1 else ''}"
                    )
                else:
                    w.workflow_tabs.setTabIcon(2, ui_icon("status_ok", 12))
                    w.workflow_tabs.setTabToolTip(2, "Check — all playability checks passed")

        size_lbl = getattr(w, "status_map_size_label", None)
        if size_lbl is not None:
            if act.vmf_overlay_active:
                scene_name = session.vmf_source_path.name if session.vmf_source_path is not None else "VMF"
                size_lbl.setText(f"VMF · {scene_name}")
            else:
                size_lbl.setText(f"{state.map_width_hu / 1024:g}k × {state.map_height_hu / 1024:g}k HU")

        w.terrain_workflow_panel.setEnabled(act.procedural_active)
        w.minimap_panel.setEnabled(True)
        w.minimap_panel.set_scene_backend(
            w.scene_controller.vmf_backend if act.vmf_overlay_active else None,
            preview_package=session.vmf_preview_package if act.vmf_overlay_active else None,
        )
        w.skybox_panel.setEnabled(act.procedural_active)
        w.textures_panel.setEnabled(act.procedural_active)
        sync_workspace_tool_availability(w.tool_rail, w.map_editor, w._viewport_3d, act.allowed_tools)
        self.sync_mode_shortcuts(act.vmf_overlay_active)
        w._update_route_inspector()
        self.sync_procedural_selection_ui()
        w.setWindowTitle(act.window_title)

    # ------------------------------------------------------------------ Studio Clipboard (Ctrl+C / Ctrl+V)

    def _active_text_focus_widget(self):
        fw = QApplication.focusWidget()
        if isinstance(fw, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
            return fw
        return None

    def has_clipboard_items(self) -> bool:
        w = self._win
        if w.session.is_vmf_overlay_mode:
            return w._workspace.vmf_editing.selection.has_clipboard
        return self._procedural_clipboard is not None and not self._procedural_clipboard.is_empty

    def copy_selection(self, *, from_shortcut: bool = True) -> bool:
        w = self._win
        if self.has_active_drag_gesture():
            return False
        if from_shortcut:
            fw = self._active_text_focus_widget()
            if fw is not None and hasattr(fw, "copy"):
                fw.copy()
                return True
        if w.session.is_vmf_overlay_mode:
            return w._vmf_presenter.selection_presenter.on_copy_selection()
        is_3d = w._viewport_3d is not None and w.map_stack.currentWidget() is w._viewport_3d
        if is_3d and w._viewport_3d is not None:
            sels = w._viewport_3d._multi_selection or ([w._viewport_3d.selection] if w._viewport_3d.selection is not None else [])
        else:
            sels = w.map_editor._multi_selection or ([w.map_editor.selection] if w.map_editor.selection is not None else [])
        snap = copy_procedural_selection(w.project_controller, sels)
        if snap is None or snap.is_empty:
            w.statusBar().showMessage("Nothing selected to copy.")
            return False
        self._procedural_clipboard = snap
        w.statusBar().showMessage(
            f"Copied {snap.total_count} object{'s' if snap.total_count != 1 else ''} — press Ctrl+V to paste at cursor."
        )
        return True

    def paste_clipboard_at(self, world_xyz: tuple[float, float, float] | None = None) -> bool:
        w = self._win
        if self.has_active_drag_gesture():
            return False
        if world_xyz is None:
            fw = self._active_text_focus_widget()
            if fw is not None and hasattr(fw, "paste"):
                fw.paste()
                return True
        is_3d = w._viewport_3d is not None and w.map_stack.currentWidget() is w._viewport_3d
        if world_xyz is not None:
            target_xyz = (float(world_xyz[0]), float(world_xyz[1]), float(world_xyz[2]))
        elif is_3d and w._viewport_3d is not None:
            target_xyz = cursor_world_xyz_3d(w._viewport_3d.canvas)
        else:
            target_xyz = w.map_editor.cursor_world_xyz()

        if w.session.is_vmf_overlay_mode:
            return w._vmf_presenter.selection_presenter.on_paste_at(
                target_xyz, ground_snap=(world_xyz is None and not is_3d)
            )
        if self._procedural_clipboard is None or self._procedural_clipboard.is_empty:
            w.statusBar().showMessage("Clipboard is empty — copy an object first with Ctrl+C.")
            return False
        sym = w._viewport_3d.symmetry_mode if (is_3d and w._viewport_3d is not None) else w.map_editor.symmetry_mode
        created = paste_procedural_clipboard_at(
            w.project_controller,
            self._procedural_clipboard,
            Point2D(target_xyz[0], target_xyz[1]),
            symmetry_mode=sym,
        )
        if not created:
            return False
        if is_3d and w._viewport_3d is not None:
            w._viewport_3d._multi_selection = list(created)
            w._viewport_3d._set_selection_3d(created[0], preserve_multi=len(created) > 1)
        else:
            w.map_editor._multi_selection = list(created)
            w.map_editor._set_selection(created[0], preserve_multi=len(created) > 1)
            w.map_editor.refresh()
        if any(
            s.kind not in (
                SelectionKind.PROP,
                SelectionKind.PROP_ZONE,
                SelectionKind.MAP_ZONE,
                SelectionKind.STRUCTURE,
                SelectionKind.MPREFAB,
            )
            for s in created
        ):
            w._schedule_auto_terrain_update()
        w.statusBar().showMessage(
            f"Pasted {len(created)} object{'s' if len(created) != 1 else ''} at "
            f"({target_xyz[0]:.0f}, {target_xyz[1]:.0f}) (Ctrl+Z to undo)"
        )
        return True


__all__ = ["StudioWorkspaceTabsController", "find_ambiguous_window_shortcuts"]
