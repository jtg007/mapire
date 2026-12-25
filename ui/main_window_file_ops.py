"""Project file open/save, QA scenario, game-dir, and dialog helpers for ``MainWindow``.

Behavior-neutral structural extraction from ``ui/main_window.py`` keeping
``MainWindow`` well below its line-count ratchet with zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtWidgets import QDialog, QFileDialog, QInputDialog, QMessageBox

from core import CoreError
from core.seamless_live_workflow import resolve_promote_vmf_path
from core.structural_grid_guard import DEFAULT_BLANK_VMF_GRID_HU, VALID_STRUCTURAL_GRID_HU

from .batch_textures_dialog import BatchTexturesDialog
from .main_window_chrome import confirm_overwrite_dialog, prompt_discard_unsaved_dialog
from .map_overlay import VIEW_LAYOUT
from .project_controller import new_project_state
from .tools import EditorTool
from .workspace_coordinator import UNIFIED_OPEN_FILE_FILTER

if TYPE_CHECKING:
    from .main_window import MainWindow


def choose_game_dir(win: MainWindow, *, file_dialog_cls: Any, game_dir_key: str) -> None:
    start = str(win.session.game_dir) if win.session.game_dir is not None else ""
    chosen = file_dialog_cls.getExistingDirectory(
        win, "Choose the Empires game folder (contains gameinfo.txt)", start
    )
    if not chosen:
        return
    if not win._workspace.validate_game_dir(chosen):
        QMessageBox.warning(win, "Not an Empires game folder", f"{chosen} has no gameinfo.txt.")
        return
    resolved = win._workspace.set_game_dir(chosen)
    if win._settings is not None:
        win._settings.setValue(game_dir_key, chosen)
    if win._viewport_3d is not None:
        win._viewport_3d.canvas._game_dir = resolved
        win._sync_viewport_3d_scene()
    win.textures_panel.refresh_catalog()
    win._request_appearance()


def open_batch_textures_dialog(win: MainWindow) -> None:
    catalog, thumb_cache = win.textures_panel.catalog_and_cache()
    BatchTexturesDialog(
        win.project_controller,
        catalog=catalog,
        thumbnail_cache=thumb_cache,
        entries=win.textures_panel.usable_entries(),
        game_dir=win.session.game_dir,
        parent=win,
    ).exec()


def compare_seeds_dialog(win: MainWindow, *, seed_sweep_dialog_cls: Any) -> int | None:
    if not win.terrain_workflow_panel.settings_panel.apply_controls_to_draft():
        return None
    dialog = seed_sweep_dialog_cls(win.project_controller.generation_state, win)
    if dialog.exec() != QDialog.DialogCode.Accepted or dialog.selected_seed is None:
        return None
    win.project_controller.set_seed(dialog.selected_seed)
    win.statusBar().showMessage(f"Seed set to {dialog.selected_seed}; generate terrain to apply it.")
    return dialog.selected_seed


def new_project_action(win: MainWindow) -> None:
    if win.session.is_vmf_overlay_mode and not win._confirm_discard_for_mode("vmf_overlay"):
        return
    if not win._confirm_discard_if_dirty():
        return
    win._vmf_presenter.cancel_active_io()
    win._export_presenter.cancel_active_export()
    win._post_sculpt_bridge.cancel_active()
    win._rush_bridge.cancel_active()
    if win.session.is_vmf_overlay_mode:
        win._vmf_presenter.close_vmf_scene()
    win._studio_tabs.command_palette_controller.service.bookmarks.clear_procedural()
    win._workspace.new_project(new_project_state())
    win.map_stack.setCurrentWidget(win.map_editor)
    win.map_editor.set_tool(EditorTool.SELECT)
    win.map_editor._set_selection(None)
    win._clear_tactical_overlay_pins()
    win._sync_symmetry_from_state(force=True)
    win.map_editor.set_view_mode(VIEW_LAYOUT)
    win.map_editor.fit_map()
    win.quickstart_overlay.reset_dismissed()
    win._refresh()


def new_blank_vmf_action(
    win: MainWindow,
    *,
    file_dialog_cls: Any = QFileDialog,
    input_dialog_cls: Any = QInputDialog,
) -> Path | None:
    """Create a persistent empty Hammer-void ``.vmf`` on disk and open it in VMF overlay mode."""
    if win._terrain_bridge.running or win.io_busy:
        return None
    if win.session.is_vmf_overlay_mode and not win._confirm_discard_for_mode("vmf_overlay"):
        return None
    if not win._confirm_discard_if_dirty():
        return None

    suggested = resolve_promote_vmf_path("emp_blank_map")
    suggested.parent.mkdir(parents=True, exist_ok=True)
    chosen, _ = file_dialog_cls.getSaveFileName(
        win,
        "Create New Blank VMF (Hammer Void)",
        str(suggested),
        "Source VMF Maps (*.vmf)",
    )
    if not chosen:
        return None

    grid_labels = [
        f"{g} HU" + (" (Default)" if g == DEFAULT_BLANK_VMF_GRID_HU else "")
        for g in VALID_STRUCTURAL_GRID_HU
    ]
    grid_choice, accepted = input_dialog_cls.getItem(
        win,
        "Structural Worldspawn Grid",
        "Choose structural grid snapping for worldspawn brushes:",
        grid_labels,
        0,
        False,
    )
    if not accepted:
        return None
    grid_hu = VALID_STRUCTURAL_GRID_HU[
        grid_labels.index(grid_choice) if grid_choice in grid_labels else 0
    ]

    try:
        written = win._workspace.create_blank_vmf_file(
            chosen,
            structural_grid_hu=grid_hu,
            overwrite=True,
            write_initial_sidecar=True,
        )
    except (OSError, ValueError, CoreError) as exc:
        QMessageBox.critical(win, "Could not create blank VMF", str(exc))
        return None

    win.open_vmf_scene(written.vmf_path)
    win.statusBar().showMessage(
        f"Created blank VMF {written.vmf_path.name} ({grid_hu} HU structural grid).",
        4000,
    )
    return written.vmf_path


def open_qa_scenario_action(win: MainWindow, identifier: str) -> None:
    if win._terrain_bridge.running or win.io_busy:
        return
    if win.session.is_vmf_overlay_mode and not win._confirm_discard_for_mode("vmf_overlay"):
        return
    if not win._confirm_discard_if_dirty():
        return
    win._vmf_presenter.cancel_active_io()
    win._export_presenter.cancel_active_export()
    win._post_sculpt_bridge.cancel_active()
    win._rush_bridge.cancel_active()
    if win.session.is_vmf_overlay_mode:
        win._vmf_presenter.close_vmf_scene()
    try:
        win._workspace.open_qa_scenario(identifier)
    except (CoreError, OSError, ValueError) as error:
        QMessageBox.critical(win, "QA scenario could not be loaded", str(error))
        return
    win.map_editor.set_tool(EditorTool.SELECT)
    win.map_editor._set_selection(None)
    win._sync_symmetry_from_state(force=True)
    win.statusBar().showMessage(
        f"Loaded {identifier} from data configuration; generating its flat terrain. "
        "Build regions remain candidates until Empires accepts native placement."
    )
    win._generate_terrain()


def open_project_file_action(win: MainWindow, path: str | Path) -> bool:
    try:
        win._vmf_presenter.cancel_active_io()
        win._export_presenter.cancel_active_export()
        win._post_sculpt_bridge.cancel_active()
        win._rush_bridge.cancel_active()
        if win.session.is_vmf_overlay_mode:
            win._vmf_presenter.close_vmf_scene()
        win._studio_tabs.command_palette_controller.service.bookmarks.clear_procedural()
        win._workspace.open_project(path)
        win._persist_project_dir()
        win.map_editor.set_tool(EditorTool.SELECT)
        win.map_editor._set_selection(None)
        win._clear_tactical_overlay_pins()
        win._sync_symmetry_from_state(force=True)
        return True
    except (CoreError, OSError, ValueError) as error:
        QMessageBox.critical(win, "Open failed", str(error))
        return False


def confirm_discard_for_mode(win: MainWindow, dirty_mode_value: str | None) -> bool:
    if dirty_mode_value is None:
        return True
    if dirty_mode_value == "vmf_overlay":
        if not win.session.is_vmf_overlay_dirty:
            return True
        answer = prompt_discard_unsaved_dialog(
            win, "Unsaved VMF overlay changes", "The current VMF overlay has unsaved changes."
        )
        if answer == QMessageBox.StandardButton.Save:
            return win._save_project()
        return answer == QMessageBox.StandardButton.Discard
    return win._confirm_discard_if_dirty()


def open_project_dialog(win: MainWindow, *, file_dialog_cls: Any) -> None:
    proj_dir = win.session.project_dir
    start_dir = str(proj_dir) if proj_dir is not None and proj_dir.is_dir() else ""
    path, _ = file_dialog_cls.getOpenFileName(
        win,
        "Open Mapire Project or Source Map",
        start_dir,
        UNIFIED_OPEN_FILE_FILTER,
    )
    if path:
        win.open_workspace_file(path, interactive_bsp=True)


def save_project_action(win: MainWindow) -> bool:
    win.flush_pending_post_sculpt_sync()
    if win.session.is_vmf_overlay_mode:
        try:
            saved = win._workspace.save()
            win._vmf_presenter.sync_views(refresh_panel=True)
            win.statusBar().showMessage(saved.status_message)
            return True
        except Exception as error:
            QMessageBox.critical(win, "Overlay save failed", str(error))
            return False
    if win.session.project_path is None:
        return win._save_project_as()
    win._flush_pending_map_config()
    try:
        saved = win._workspace.save()
    except (CoreError, OSError, ValueError) as error:
        QMessageBox.critical(win, "Save failed", str(error))
        return False
    win._persist_project_dir()
    win.statusBar().showMessage(saved.status_message)
    win._refresh()
    return True


def save_project_as_dialog(win: MainWindow, *, file_dialog_cls: Any) -> bool:
    win.flush_pending_post_sculpt_sync()
    win._flush_pending_map_config()
    proj_dir = win.session.project_dir
    suggested_name = win._workspace.suggested_project_filename()
    start_path = (
        str(proj_dir / suggested_name)
        if proj_dir is not None and proj_dir.is_dir()
        else suggested_name
    )
    path, selected_filter = file_dialog_cls.getSaveFileName(
        win,
        "Save Mapire Project",
        start_path,
        "Mapire Project (*.json);;All files (*)",
    )
    if not path:
        return False
    target = Path(path)
    if not target.suffix and (
        not selected_filter or selected_filter.startswith(("Mapire Project", "V2 Project"))
    ):
        target = target.with_suffix(".json")
        if not confirm_overwrite_dialog(win, target):
            return False
    try:
        saved = win._workspace.save(target)
    except (CoreError, OSError, ValueError) as error:
        QMessageBox.critical(win, "Save failed", str(error))
        return False
    win._persist_project_dir()
    win.statusBar().showMessage(saved.status_message)
    win._refresh()
    return True


def confirm_discard_if_dirty(win: MainWindow) -> bool:
    if not win.project_controller.dirty:
        return True
    answer = prompt_discard_unsaved_dialog(
        win, "Unsaved changes", "The current project has unsaved changes."
    )
    if answer == QMessageBox.StandardButton.Save:
        if win.session.is_vmf_overlay_mode:
            win._vmf_presenter.close_vmf_scene()
        return win._save_project()
    return answer == QMessageBox.StandardButton.Discard


__all__ = [
    "choose_game_dir",
    "compare_seeds_dialog",
    "confirm_discard_for_mode",
    "confirm_discard_if_dirty",
    "new_project_action",
    "open_batch_textures_dialog",
    "open_project_dialog",
    "open_project_file_action",
    "open_qa_scenario_action",
    "save_project_action",
    "save_project_as_dialog",
]
