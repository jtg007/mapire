"""MainWindow bridge for Blender ``.mprefab`` / Direct ``.glb`` lifecycle & unified open/drop routing.

Owns off-thread ``GlbImportRunner`` and ``MprefabScanRunner`` workers so dropping or opening
a ``.glb`` or ``.mprefab`` on the Studio window / 3D viewport runs with **0 main-thread I/O**,
registers immediately in ``ProjectController`` / ``MprefabLibraryService``, invalidates stale
Stage-A scale caches on hot-reload, activates placement, and presents clear node-level collision
diagnostics on validation failure. Zero ``source.*`` or ``tools.*`` imports (< 1,000 lines).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from PySide6.QtCore import QObject, Slot
from PySide6.QtWidgets import QDialog, QMessageBox

from .blender_prefabs_dialog import BlenderPrefabsDialog
from .glb_import_dialog import GlbImportDialog
from .glb_import_worker import GlbImportRunner
from .mprefab_service import (
    DEFAULT_GLB_SCALE_PRESET,
    GlbImportOutcome,
    MprefabCatalogItem,
    invalidate_mprefab_scale_status,
)
from .mprefab_worker import MprefabScanRunner

if TYPE_CHECKING:
    from .main_window import MainWindow


class MprefabWindowBridge(QObject):
    """Thin Qt view helper owning MainWindow's ``.mprefab`` / ``.glb`` dialog, drop & reload lifecycle."""

    def __init__(self, window: MainWindow) -> None:
        super().__init__(window)
        self._win = window
        self._glb_runner = GlbImportRunner(window._mprefab_service, self)
        self._glb_runner.status_changed.connect(self._on_glb_status_changed)
        self._glb_runner.compile_completed.connect(self._on_glb_compile_completed)

        self._drop_scan_runner = MprefabScanRunner(window._mprefab_service, self)
        self._drop_scan_runner.import_completed.connect(self._on_bundle_drop_completed)

        self._last_glb_outcome: GlbImportOutcome | None = None

    @property
    def glb_runner(self) -> GlbImportRunner:
        return self._glb_runner

    @property
    def last_glb_outcome(self) -> GlbImportOutcome | None:
        return self._last_glb_outcome

    def set_glb_compile_runner(self, runner: Callable[..., Any] | None) -> None:
        """Inject a mock StudioMDL compile runner for headless / unit tests."""

        self._glb_runner.set_compile_runner(runner)

    def open_blender_prefabs_dialog(self) -> None:
        w = self._win
        if w._blender_prefabs_dialog is not None:
            w._blender_prefabs_dialog.raise_()
            w._blender_prefabs_dialog.activateWindow()
            return
        dlg = BlenderPrefabsDialog(
            w.project_controller,
            service=w._mprefab_service,
            project_dir_provider=lambda: w.session.project_dir,
            game_dir_provider=lambda: w.session.game_dir,
            parent=w,
        )
        w._blender_prefabs_dialog = dlg
        dlg.message.connect(w.statusBar().showMessage)
        dlg.definition_reloaded.connect(w._on_mprefab_definition_reloaded)
        dlg.place_requested.connect(w._start_mprefab_placement)
        try:
            dlg.exec()
        finally:
            dlg.shutdown()
            if w._blender_prefabs_dialog is dlg:
                w._blender_prefabs_dialog = None
            dlg.deleteLater()

    def start_mprefab_placement(self, asset_id: str) -> None:
        w = self._win
        if w.session.is_vmf_overlay_mode and w.scene_controller.selected_object_ids:
            w.workspace_coordinator.vmf_editing.select_objects(())
            w._vmf_presenter.sync_views(refresh_panel=True)
        w.map_editor.start_mprefab_placement(asset_id)
        if w._viewport_3d is not None:
            w._viewport_3d.start_mprefab_placement(asset_id)
            if w.map_stack.currentWidget() is w._viewport_3d:
                w._viewport_3d.canvas.setFocus()
        else:
            w.map_editor.setFocus()
        w._mprefab_prefetcher.prefetch_state_definitions(
            w.project_controller.draft_state,
            canvas=w._viewport_3d.canvas if w._viewport_3d is not None else None,
        )
        w._refresh_active_tool_banner()
        mode_tag = "VMF scene" if w.session.is_vmf_overlay_mode else "map"
        w.statusBar().showMessage(
            f"Placing prefab {asset_id} in {mode_tag} — click in 2D/3D viewport ([ / ] rotate, Esc cancel)."
        )

    def on_mprefab_definition_reloaded(self, asset_id: str) -> None:
        w = self._win
        defn = next(
            (d for d in w.project_controller.draft_state.mprefab_definitions if d.asset_id == asset_id),
            None,
        )
        if defn is not None and defn.bundle_path:
            invalidate_mprefab_scale_status(defn.bundle_path)
            w._mprefab_prefetcher.invalidate_bundle(defn.bundle_path)
            w._mprefab_prefetcher.prefetch_definition(
                defn,
                force_reload=True,
                canvas=w._viewport_3d.canvas if w._viewport_3d is not None else None,
            )
            if w.session.is_vmf_overlay_mode:
                w._vmf_presenter.selection_presenter.on_mprefab_definition_reloaded(defn)

    def on_mprefab_model_ready(self, model_path: str, skin: int, parsed: Any, force_replace: bool) -> None:
        w = self._win
        if w._closing or w._viewport_3d is None:
            return
        w._mprefab_prefetcher.apply_ready_to_canvas(w._viewport_3d.canvas, model_path, skin, parsed, force_replace)
        w._viewport_3d.canvas.refresh_mprefab_render()
        w._viewport_3d._refresh_tool_overlay()

    # ------------------------------------------------------------------ Off-Thread .glb & .mprefab Drop-in

    def import_glb_async(
        self,
        glb_path: str | Path,
        *,
        asset_id: str | None = None,
        output_path: str | Path | None = None,
        cache_root: str | Path | None = None,
        scale_preset: str | float = DEFAULT_GLB_SCALE_PRESET,
        collision_mode: str = "auto",
        surfaceprop: str = "concrete",
        auto_place: bool = True,
        hot_reload: bool = False,
        interactive: bool = False,
        studiomdl_executable: str | Path | None = None,
    ) -> bool:
        """Import or hot-reload a ``.glb`` asynchronously (0 main-thread disk I/O)."""

        w = self._win
        gp = Path(glb_path).expanduser().resolve()
        if interactive and w.isVisible():
            dlg = GlbImportDialog(gp, service=w._mprefab_service, parent=w)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return False
            opts = dlg.selected_options()
            asset_id = opts.asset_id
            scale_preset = opts.scale_preset
            collision_mode = opts.collision_mode
            surfaceprop = opts.surfaceprop

        existing_defs = tuple(w.project_controller.draft_state.mprefab_definitions)
        started = self._glb_runner.start_compile(
            gp,
            asset_id=asset_id,
            output_path=output_path,
            cache_root=cache_root,
            scale_preset=scale_preset,
            collision_mode=collision_mode,
            surfaceprop=surfaceprop,
            game_dir=w.session.game_dir,
            studiomdl_executable=studiomdl_executable,
            imported_defs=existing_defs,
            auto_place=auto_place,
            hot_reload=hot_reload,
        )
        if not started:
            w.statusBar().showMessage("A .glb import is already in progress…")
        return started

    @Slot(str)
    def _on_glb_status_changed(self, text: str) -> None:
        if not self._win._closing:
            self._win.statusBar().showMessage(text)

    @Slot(object, bool, bool)
    def _on_glb_compile_completed(self, outcome: GlbImportOutcome, auto_place: bool, hot_reload: bool) -> None:
        w = self._win
        if w._closing:
            return
        self._last_glb_outcome = outcome
        if not outcome.ok or outcome.item is None:
            msg = outcome.error or "Failed to import .glb model."
            w.statusBar().showMessage(f".glb import failed: {msg}")
            if w.isVisible():
                QMessageBox.warning(w, ".glb Import Failed", msg)
            return

        defn = outcome.item.definition
        already = hot_reload or any(d.asset_id == defn.asset_id for d in w.project_controller.draft_state.mprefab_definitions)
        refresh_fn = getattr(w.project_controller, "refresh_mprefab_definition", None)
        if already and callable(refresh_fn):
            refresh_fn(defn)
        else:
            w.project_controller.register_mprefab_definition(defn)
        self.on_mprefab_definition_reloaded(defn.asset_id)

        warn_note = f" ({len(outcome.warnings)} collision warning)" if outcome.warnings else ""
        verb = "Hot-reloaded" if already else "Imported"
        w.statusBar().showMessage(
            f"{verb} .glb '{defn.asset_id}' ({defn.collision_mode}, {defn.collision_solid_count} solid(s)){warn_note}."
        )
        if auto_place and not hot_reload:
            self.start_mprefab_placement(defn.asset_id)

    @Slot(object, str)
    def _on_bundle_drop_completed(self, item: MprefabCatalogItem | None, err: str) -> None:
        w = self._win
        if w._closing:
            return
        if err or item is None:
            msg = err or "Failed to load .mprefab bundle."
            w.statusBar().showMessage(f".mprefab import failed: {msg}")
            if w.isVisible():
                QMessageBox.warning(w, "Prefab Import Failed", msg)
            return
        defn = item.definition
        already = any(d.asset_id == defn.asset_id for d in w.project_controller.draft_state.mprefab_definitions)
        refresh_fn = getattr(w.project_controller, "refresh_mprefab_definition", None)
        if already and callable(refresh_fn):
            refresh_fn(defn)
        else:
            w.project_controller.register_mprefab_definition(defn)
        self.on_mprefab_definition_reloaded(defn.asset_id)
        self.start_mprefab_placement(defn.asset_id)

    # ------------------------------------------------------------------ Unified Open / Drag-and-Drop

    def open_workspace_file(
        self,
        path: str | Path,
        *,
        interactive_bsp: bool = False,
        check_dirty: bool = True,
    ) -> bool:
        """Unified Open/Drop entrypoint delegating format, dirty, and mode routing to ``WorkspaceCoordinator``."""

        w = self._win
        plan = w._workspace.plan_open_file(path)
        if not plan.supported:
            if plan.error_message:
                w.statusBar().showMessage(plan.error_message)
                if w.isVisible():
                    QMessageBox.warning(w, "Cannot open file", plan.error_message)
            return False
        if check_dirty and plan.requires_dirty_confirmation:
            if not w._confirm_discard_for_mode(plan.dirty_mode_value):
                return False
        if plan.kind == "project_json":
            return w.open_project_file(plan.path)
        if plan.kind == "vmf_scene":
            return w.open_vmf_scene(plan.path)
        if plan.kind == "bsp_scene":
            if interactive_bsp:
                w._vmf_presenter.import_bsp_scene_dialog(plan.path)
                return True
            return w.import_bsp_scene(plan.path)
        if plan.kind == "glb_model":
            return self.import_glb_async(plan.path, auto_place=True, interactive=interactive_bsp)
        if plan.kind == "mprefab_bundle":
            w.statusBar().showMessage(f"Loading {plan.path.name}…")
            self._drop_scan_runner.load_single_bundle(
                plan.path,
                imported_defs=tuple(w.project_controller.draft_state.mprefab_definitions),
            )
            return True
        if plan.kind == "sidecar_json":
            try:
                applied = w._workspace.load_vmf_sidecar(plan.path)
                w._vmf_presenter.sync_views(refresh_panel=True)
                w.statusBar().showMessage(applied.status_message)
                return True
            except Exception as error:
                QMessageBox.critical(w, "Overlay load failed", str(error))
                return False
        return False

    def handle_drag_enter(self, event: Any) -> None:
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            paths = [u.toLocalFile() for u in mime.urls() if u.isLocalFile()]
            if self._win._workspace.select_dropped_file(paths) is not None:
                event.acceptProposedAction()
                return
        event.ignore()

    def handle_drop(self, event: Any) -> None:
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            paths = [u.toLocalFile() for u in mime.urls() if u.isLocalFile()]
            chosen = self._win._workspace.select_dropped_file(paths, require_existing_file=True)
            if chosen is not None:
                event.acceptProposedAction()
                self.open_workspace_file(chosen, interactive_bsp=True)
                return
        event.ignore()

    def wait_for_idle(self, timeout_ms: int = 10000) -> None:
        self._glb_runner.wait_for_idle(timeout_ms)
        self._drop_scan_runner.wait_for_idle(timeout_ms)

    def shutdown(self) -> None:
        self._glb_runner.shutdown()
        self._drop_scan_runner.shutdown()


__all__ = ["MprefabWindowBridge"]
