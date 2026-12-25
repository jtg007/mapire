"""Stateless window-refresh, procedural selection card & clipboard helpers for StudioWorkspaceTabsController.

Behavior-neutral structural extraction from ``ui/studio_workspace_tabs.py`` (Etappe 4b.0)
keeping ``ui/studio_workspace_tabs.py`` well under 850 lines with zero domain side caches
and zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QLineEdit,
    QPlainTextEdit,
    QTextEdit,
)

from core import CoreError, Point2D, SymmetryMode

from .branding import ui_icon
from .main_window_chrome import sync_workspace_tool_availability
from .procedural_selection_card import describe_procedural_selection
from .simple_mode import map_check_items
from .studio_clipboard import (
    copy_procedural_selection,
    paste_procedural_clipboard_at,
)
from .studio_exclusive_ops import sync_exclusive_weather_drawers
from .tools import SelectionKind
from .vmf_viewport_3d_controller import cursor_world_xyz_3d

if TYPE_CHECKING:
    from .main_window import MainWindow
    from .studio_workspace_tabs import StudioWorkspaceTabsController


def active_procedural_selections(window: MainWindow) -> list[Any]:
    """Return active procedural selections from the currently shown 2D or 3D viewport."""
    is_3d = window._viewport_3d is not None and window.map_stack.currentWidget() is window._viewport_3d
    if is_3d and window._viewport_3d is not None:
        return list(window._viewport_3d._multi_selection) or (
            [window._viewport_3d.selection] if window._viewport_3d.selection is not None else []
        )
    return list(window.map_editor._multi_selection) or (
        [window.map_editor.selection] if window.map_editor.selection is not None else []
    )


def active_procedural_symmetry_mode(window: MainWindow) -> SymmetryMode:
    """Return active procedural symmetry mode from the currently shown 2D or 3D viewport."""
    is_3d = window._viewport_3d is not None and window.map_stack.currentWidget() is window._viewport_3d
    return (
        window._viewport_3d.symmetry_mode
        if (is_3d and window._viewport_3d is not None)
        else window.map_editor.symmetry_mode
    )


def sync_procedural_selection_ui(window: MainWindow) -> None:
    """Refresh procedural selection card and cross-tab selection banners."""
    banners = (
        window.procedural_world_style_tab.selection_banner,
        window.procedural_check_tab.selection_banner,
        window.procedural_build_tab.selection_banner,
    )
    if window.session.is_vmf_overlay_mode:
        window.terrain_workflow_panel.selection_card.set_selections(())
        for banner in banners:
            banner.set_selection("")
        return
    sels = active_procedural_selections(window)
    sym = active_procedural_symmetry_mode(window)
    window.terrain_workflow_panel.selection_card.set_selections(sels, symmetry_mode=sym)
    desc = describe_procedural_selection(window.project_controller, sels)
    for banner in banners:
        if desc is None:
            banner.set_selection("")
        else:
            banner.set_selection(desc[0], subtitle=desc[1], accent_color=desc[2])


def handle_procedural_card_mirror(ctrl: StudioWorkspaceTabsController, window: MainWindow) -> None:
    """Mirror active procedural selections according to effective symmetry mode."""
    if window.session.is_vmf_overlay_mode:
        return
    sels = [s for s in active_procedural_selections(window) if window.project_controller.selection_exists(s)]
    if not sels:
        return
    sym = ctrl.effective_symmetry_mode(active_procedural_symmetry_mode(window))
    try:
        res = window.project_controller.mirror_selections(sels, symmetry_mode=sym)
    except CoreError as exc:
        window.statusBar().showMessage(f"Mirror failed: {exc}")
        return
    if res.changed:
        window._schedule_auto_terrain_update()
        window.statusBar().showMessage(
            f"Mirrored selection ({res.mode.value}: {res.created} created, {res.synced} synced).", 2500
        )
    else:
        window.statusBar().showMessage(f"Selection already mirrored ({res.mode.value}).", 2500)


def handle_procedural_card_delete(window: MainWindow) -> None:
    """Delete active procedural selections and clear 2D/3D selection state."""
    if window.session.is_vmf_overlay_mode:
        return
    sels = [s for s in active_procedural_selections(window) if window.project_controller.selection_exists(s)]
    if not sels:
        return
    sym = active_procedural_symmetry_mode(window)
    window.project_controller.delete_selections(sels, symmetry_mode=sym)
    if window._viewport_3d is not None:
        window._viewport_3d._multi_selection = []
        window._viewport_3d._set_selection_3d(None)
    window.map_editor._multi_selection = []
    window.map_editor._set_selection(None)
    window._schedule_auto_terrain_update()
    sync_procedural_selection_ui(window)


def refresh_studio_window(tabs_ctrl: StudioWorkspaceTabsController, window: MainWindow) -> None:
    """Synchronize all panels, check indicators, actions, and status chrome for ``MainWindow``."""
    w = window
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
        compiled_in_session = bool(
            session.artifacts.starter_compile_result is not None
            and session.artifacts.starter_compile_result.success
            and session.artifacts.deployed_bsp_path is not None
        )
        if session.compile_state.running:
            cp_act.setText("Cancel Compile")
            cp_act.setToolTip("Stop the running VBSP / VVIS / VRAD compile job.")
        elif act.launch_empires_available and compiled_in_session and not session.is_dirty and not ctrl.terrain_generation_pending:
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
    tabs_ctrl.sync_mode_shortcuts(act.vmf_overlay_active)
    w._update_route_inspector()
    tabs_ctrl.sync_procedural_selection_ui()
    sync_exclusive_weather_drawers(w)
    w.setWindowTitle(act.window_title)


def active_text_focus_widget() -> Any:
    """Return the active text/spinbox focus widget if text shortcuts should pass through."""
    fw = QApplication.focusWidget()
    if isinstance(fw, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
        return fw
    return None


def copy_studio_selection(
    tabs_ctrl: StudioWorkspaceTabsController,
    window: MainWindow,
    *,
    from_shortcut: bool = True,
) -> bool:
    """Execute Studio clipboard copy across Procedural and VMF modes."""
    if tabs_ctrl.has_active_drag_gesture():
        return False
    if from_shortcut:
        fw = active_text_focus_widget()
        if fw is not None and hasattr(fw, "copy"):
            fw.copy()
            return True
    if window.session.is_vmf_overlay_mode:
        return window._vmf_presenter.selection_presenter.on_copy_selection()
    sels = active_procedural_selections(window)
    snap = copy_procedural_selection(window.project_controller, sels)
    if snap is None or snap.is_empty:
        window.statusBar().showMessage("Nothing selected to copy.")
        return False
    tabs_ctrl._procedural_clipboard = snap
    window.statusBar().showMessage(
        f"Copied {snap.total_count} object{'s' if snap.total_count != 1 else ''} — press Ctrl+V to paste at cursor."
    )
    return True


def paste_studio_clipboard_at(
    tabs_ctrl: StudioWorkspaceTabsController,
    window: MainWindow,
    world_xyz: tuple[float, float, float] | None = None,
) -> bool:
    """Execute Studio clipboard paste across Procedural and VMF modes."""
    if tabs_ctrl.has_active_drag_gesture():
        return False
    if world_xyz is None:
        fw = active_text_focus_widget()
        if fw is not None and hasattr(fw, "paste"):
            fw.paste()
            return True
    is_3d = window._viewport_3d is not None and window.map_stack.currentWidget() is window._viewport_3d
    if world_xyz is not None:
        target_xyz = (float(world_xyz[0]), float(world_xyz[1]), float(world_xyz[2]))
    elif is_3d and window._viewport_3d is not None:
        target_xyz = cursor_world_xyz_3d(window._viewport_3d.canvas)
    else:
        target_xyz = window.map_editor.cursor_world_xyz()

    if window.session.is_vmf_overlay_mode:
        return window._vmf_presenter.selection_presenter.on_paste_at(
            target_xyz, ground_snap=(world_xyz is None and not is_3d)
        )
    clip = tabs_ctrl._procedural_clipboard
    if clip is None or clip.is_empty:
        window.statusBar().showMessage("Clipboard is empty — copy an object first with Ctrl+C.")
        return False
    sym = active_procedural_symmetry_mode(window)
    created = paste_procedural_clipboard_at(
        window.project_controller,
        clip,
        Point2D(target_xyz[0], target_xyz[1]),
        symmetry_mode=sym,
    )
    if not created:
        return False
    if is_3d and window._viewport_3d is not None:
        window._viewport_3d._multi_selection = list(created)
        window._viewport_3d._set_selection_3d(created[0], preserve_multi=len(created) > 1)
    else:
        window.map_editor._multi_selection = list(created)
        window.map_editor._set_selection(created[0], preserve_multi=len(created) > 1)
        window.map_editor.refresh()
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
        window._schedule_auto_terrain_update()
    window.statusBar().showMessage(
        f"Pasted {len(created)} object{'s' if len(created) != 1 else ''} at "
        f"({target_xyz[0]:.0f}, {target_xyz[1]:.0f}) (Ctrl+Z to undo)"
    )
    return True


__all__ = [
    "active_procedural_selections",
    "active_procedural_symmetry_mode",
    "active_text_focus_widget",
    "copy_studio_selection",
    "handle_procedural_card_delete",
    "handle_procedural_card_mirror",
    "paste_studio_clipboard_at",
    "refresh_studio_window",
    "sync_procedural_selection_ui",
]
