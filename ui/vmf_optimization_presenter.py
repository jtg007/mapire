"""Qt presenter coordinator for VMF 5 Material Swap, Displacement Lightmaps, VIS Helpers & Auto-Cubemaps.

Zero ``source.*`` or ``tools.*`` imports. Routes all MaterialCatalog scans, preview material
batch rebuilds, and Auto-``env_cubemap`` planning off the Qt main thread via cancellable
:class:`ui.vmf_io_worker.VmfSceneIoWorker` jobs while pushing live 2D/3D previews.
"""

from __future__ import annotations

from threading import Event
from typing import TYPE_CHECKING, Callable

from PySide6.QtCore import QObject, Qt, QThread, Slot
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox

from core.scene import (
    VmfAutoCubemapPlan,
    VmfLightmapOptimizationPlan,
    VmfMaterialInventory,
)

from .vmf_io_worker import (
    VmfIoWorkerFailure,
    VmfIoWorkerOutcome,
    VmfSceneIoWorker,
    cancel_vmf_io_worker,
    drain_vmf_io_thread,
    finalize_vmf_io_thread,
    start_vmf_io_thread,
    stop_vmf_io_thread,
)
from .vmf_material_swap_dialog import VmfMaterialSwapDialog
from .vmf_optimization_service import (
    VmfAutoCubemapPlanSnapshot,
    VmfMaterialInventorySnapshot,
    VmfPreviewMaterialRefreshSnapshot,
)
from .workspace_coordinator import WorkspaceCoordinator

if TYPE_CHECKING:
    from .map_editor import MapEditor
    from .viewport_3d import TerrainViewport3D
    from .vmf_inspector_panel import VmfInspectorPanel


class VmfOptimizationPresenter(QObject):
    """Qt coordinator for VMF 5a–5c Material Swap, Lightmap Tuning, VIS Helpers & Auto-Cubemaps."""

    def __init__(
        self,
        window: QMainWindow,
        workspace: WorkspaceCoordinator,
        *,
        inspector: VmfInspectorPanel,
        map_editor: MapEditor,
        get_viewport_3d: Callable[[], TerrainViewport3D | None],
        sync_views: Callable[[bool], None],
        focus_position: Callable[[float, float, float], None],
        is_closing: Callable[[], bool] = lambda: False,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._workspace = workspace
        self._inspector = inspector
        self._map_editor = map_editor
        self._get_viewport_3d = get_viewport_3d
        self._sync_views = sync_views
        self._focus_position = focus_position
        self._is_closing = is_closing

        self._dialog: VmfMaterialSwapDialog | None = None
        self._job_id: int = 0
        self._thread: QThread | None = None
        self._worker: VmfSceneIoWorker | None = None
        self._cancel_event: Event | None = None
        self._last_synced_backend_id: int | None = None
        self._last_synced_mat_rev: int = -1

    @property
    def _opt(self):
        return self._workspace.vmf_editing.optimization

    @property
    def dialog(self) -> VmfMaterialSwapDialog | None:
        return self._dialog

    @property
    def bg_running(self) -> bool:
        return self._thread is not None

    def cancel_active_bg(self) -> None:
        self._job_id += 1
        if self._cancel_event is not None:
            self._cancel_event.set()
        cancel_vmf_io_worker(self._worker)

    def wait_for_bg(self) -> None:
        drain_vmf_io_thread(lambda: self._thread, on_idle=self._on_bg_finished)

    def shutdown(self) -> None:
        self.cancel_active_bg()
        self._set_3d_face_pick_active(False)
        if self._dialog is not None:
            self._dialog.close()
            self._dialog = None
        th, wk = self._thread, self._worker
        self._thread = None
        self._worker = None
        self._cancel_event = None
        stop_vmf_io_thread(th, wk, disconnect_finished=True, delete_later=False)

    def connect_signals(self) -> None:
        self._inspector.material_swap_requested.connect(lambda: self.open_dialog(0))
        self._inspector.vis_lightmap_tools_requested.connect(lambda: self.open_dialog(1))
        self._inspector.face_pick_eyedropper_toggled.connect(self._on_inline_face_pick_toggled)
        self._inspector.face_uv_changed.connect(self.on_side_uv_override)
        self._inspector.face_uv_reset_requested.connect(self.on_side_uv_reset)

    def connect_viewport_3d(self, vp: TerrainViewport3D) -> None:
        vp.vmf_face_picked.connect(self.on_face_picked_3d)
        vp.set_vmf_face_pick_mode(self._opt.face_pick_mode != "off")
        be = self._workspace.scene_controller.vmf_backend
        if be is not None:
            vp.set_vmf_vis_helpers(be.overlay.vis_helper_volumes, visible=self._opt.show_vis_helpers_overlay)

    # ------------------------------------------------------------------ Dialog & Scene Sync

    def _ensure_dialog(self) -> VmfMaterialSwapDialog:
        if self._dialog is None:
            dlg = VmfMaterialSwapDialog(self._window)
            dlg.refresh_inventory_requested.connect(self.refresh_inventory_async)
            dlg.global_material_swap_requested.connect(self.on_global_material_swap)
            dlg.side_material_override_requested.connect(self.on_side_material_override)
            dlg.remove_material_override_requested.connect(self.on_remove_material_override)
            dlg.clear_material_overrides_requested.connect(self.on_clear_material_overrides)
            dlg.face_pick_mode_changed.connect(self.on_face_pick_mode_changed)
            dlg.focus_position_requested.connect(self._focus_position)
            dlg.recompute_lightmap_plan_requested.connect(self.on_recompute_lightmap_plan)
            dlg.apply_lightmap_plan_requested.connect(self.on_apply_lightmap_plan)
            dlg.clear_lightmap_overrides_requested.connect(self.on_clear_lightmap_overrides)
            dlg.generate_vis_helpers_requested.connect(self.on_generate_vis_helpers)
            dlg.add_custom_vis_helper_requested.connect(self.on_add_custom_vis_helper)
            dlg.remove_vis_helper_requested.connect(self.on_remove_vis_helper)
            dlg.clear_vis_helpers_requested.connect(self.on_clear_vis_helpers)
            dlg.vis_overlay_toggled.connect(self.on_vis_overlay_toggled)
            dlg.plan_auto_cubemaps_requested.connect(self.on_plan_auto_cubemaps)
            dlg.clear_auto_cubemaps_requested.connect(self.on_clear_auto_cubemaps)
            self._dialog = dlg
        return self._dialog

    def open_dialog(self, tab_index: int = 0) -> None:
        if not self._workspace.session.is_vmf_overlay_mode:
            return
        dlg = self._ensure_dialog()
        dlg.open_tab(tab_index)
        self.sync_scene_and_overlays(refresh_dialog=True)
        dlg.show()
        dlg.raise_()
        if self._opt.last_inventory is None:
            self.refresh_inventory_async()

    def sync_scene_and_overlays(self, *, refresh_dialog: bool = True) -> None:
        be = self._workspace.scene_controller.vmf_backend
        if be is None:
            self._last_synced_backend_id = None
            self._last_synced_mat_rev = -1
            self._opt.clear_transient_state()
            self._set_3d_face_pick_active(False)
            self._map_editor.set_vmf_vis_helpers((), visible=False)
            vp3d = self._get_viewport_3d()
            if vp3d is not None:
                vp3d.set_vmf_vis_helpers((), visible=False)
            if self._dialog is not None and refresh_dialog:
                self._dialog.set_inventory(None)
                self._dialog.set_lightmap_plan(None)
                self._dialog.set_vis_state((), overlay_visible=False)
            return

        vis_vols = be.overlay.vis_helper_volumes
        vis_show = self._opt.show_vis_helpers_overlay
        self._map_editor.set_vmf_vis_helpers(vis_vols, visible=vis_show)
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.set_vmf_vis_helpers(vis_vols, visible=vis_show)

        # Trigger off-main-thread preview batch rebuild whenever Undo/Redo/Edit changes material_revision
        if self._last_synced_backend_id != id(be):
            self._last_synced_backend_id = id(be)
            self._last_synced_mat_rev = be.material_revision
            self._set_3d_face_pick_active(False)
            if self._dialog is not None and refresh_dialog:
                self._dialog.set_inventory(None)
        elif be.material_revision != self._last_synced_mat_rev:
            self._last_synced_mat_rev = be.material_revision
            if self._workspace.session.vmf_preview_package is None and vp3d is not None:
                vp3d.set_vmf_preview_package(None)
            self.refresh_preview_materials_async()

        if self._dialog is not None and refresh_dialog:
            b = be.surface.bounds
            self._dialog.set_active_material_overrides(be.overlay.face_material_overrides)
            self._dialog.set_vis_state(
                vis_vols,
                scene_bounds=((b.min_x, b.min_y, b.min_z), (b.max_x, b.max_y, b.max_z)),
                overlay_visible=vis_show,
            )
            plan = self._opt.plan_displacement_lightmap_optimization(
                playable_scale=int(self._dialog.lm_playable_combo.currentText()),
                cliff_scale=int(self._dialog.lm_cliff_combo.currentText()),
                outer_scale=int(self._dialog.lm_outer_combo.currentText()),
                max_lightmap_dim=int(self._dialog.lm_max_dim_spin.value()),
            )
            self._dialog.set_lightmap_plan(plan, be.overlay.face_lightmap_overrides)

    # ------------------------------------------------------------------ Async Worker Pipeline

    def _start_bg_worker(
        self,
        snapshot: VmfMaterialInventorySnapshot | VmfPreviewMaterialRefreshSnapshot | VmfAutoCubemapPlanSnapshot,
        *,
        status_message: str,
    ) -> None:
        if self._thread is not None:
            prev, prev_worker = self._thread, self._worker
            self.cancel_active_bg()
            self._thread = None
            self._worker = None
            self._cancel_event = None
            stop_vmf_io_thread(prev, prev_worker, disconnect_finished=True)

        thread, worker = start_vmf_io_thread(
            snapshot,
            on_succeeded=self._on_bg_succeeded,
            on_failed=self._on_bg_failed,
            on_finished=self._on_bg_finished,
        )
        self._cancel_event = snapshot.cancel_event
        self._worker = worker
        self._thread = thread
        self._window.statusBar().showMessage(status_message)

    @Slot(object)
    def _on_bg_succeeded(self, outcome: VmfIoWorkerOutcome) -> None:
        if self._is_closing() or outcome.snapshot.job_id != self._job_id:
            return
        be = self._workspace.scene_controller.vmf_backend
        if be is None or id(be) != outcome.snapshot.expected_backend_id:
            return

        if isinstance(outcome.snapshot, VmfMaterialInventorySnapshot):
            inv: VmfMaterialInventory = outcome.result  # type: ignore[assignment]
            self._opt.set_last_inventory(inv)
            if self._dialog is not None:
                self._dialog.set_inventory(inv)
                self._dialog.set_active_material_overrides(be.overlay.face_material_overrides)
            self._window.statusBar().showMessage(f"VMF Material Inventory: {inv.format_summary()}")
            return

        if isinstance(outcome.snapshot, VmfPreviewMaterialRefreshSnapshot):
            res = outcome.result
            pkg = getattr(res, "preview_package", None)
            err = getattr(res, "error_message", None)
            self._workspace.session.bind_vmf_preview(be, pkg, err)
            self._map_editor.set_vmf_preview_package(pkg)
            vp3d = self._get_viewport_3d()
            if vp3d is not None:
                vp3d.set_vmf_preview_package(pkg)
            self._sync_views(False)
            if pkg is not None:
                self._window.statusBar().showMessage("Updated live 2D/3D VMF material preview.")
            return

        if isinstance(outcome.snapshot, VmfAutoCubemapPlanSnapshot):
            plan: VmfAutoCubemapPlan = outcome.result  # type: ignore[assignment]
            created = self._opt.apply_auto_cubemap_plan(
                plan,
                replace_previous_auto=outcome.snapshot.replace_previous_auto,
            )
            if self._dialog is not None:
                self._dialog.set_cubemap_status(plan.format_summary(), busy=False)
            if created:
                self._sync_views(True)
                self._window.statusBar().showMessage(
                    f"Placed {len(created)} Auto-env_cubemap probe(s) (Ctrl+Z to undo)."
                )
            else:
                self._window.statusBar().showMessage(f"{plan.format_summary()} — no new probes placed.")

    @Slot(object)
    def _on_bg_failed(self, failure: VmfIoWorkerFailure) -> None:
        if self._is_closing() or failure.snapshot.job_id != self._job_id:
            return
        if isinstance(failure.snapshot, VmfMaterialInventorySnapshot):
            if self._dialog is not None:
                self._dialog.set_loading_inventory(False, f"Inventory failed: {failure.message}")
        elif isinstance(failure.snapshot, VmfAutoCubemapPlanSnapshot):
            if self._dialog is not None:
                self._dialog.set_cubemap_status(f"Planning failed: {failure.message}", busy=False)
        self._window.statusBar().showMessage(f"VMF optimization task failed: {failure.message}")
        if self._window.isVisible():
            QMessageBox.warning(self._window, "VMF Optimization Error", failure.message)

    @Slot()
    def _on_bg_finished(self) -> None:
        sender = self.sender()
        thread = sender if isinstance(sender, QThread) else self._thread
        if thread is self._thread:
            self._worker = None
            self._thread = None
            self._cancel_event = None
        finalize_vmf_io_thread(thread)

    # ------------------------------------------------------------------ 5a: Materials & 3D Face Eyedropper

    def refresh_inventory_async(self) -> bool:
        if self._is_closing() or not self._workspace.session.is_vmf_overlay_mode:
            return False
        if self._dialog is not None:
            self._dialog.set_loading_inventory(True)
        self._job_id += 1
        snap = self._opt.capture_material_inventory_snapshot(job_id=self._job_id, cancel_event=Event())
        self._start_bg_worker(snap, status_message="Scanning VMF materials & MaterialCatalog…")
        return True

    def refresh_preview_materials_async(self) -> bool:
        if self._is_closing() or not self._workspace.session.is_vmf_overlay_mode:
            return False
        self._job_id += 1
        snap = self._opt.capture_preview_material_refresh_snapshot(job_id=self._job_id, cancel_event=Event())
        self._start_bg_worker(snap, status_message="Refreshing 2D/3D VMF preview materials…")
        return True

    def _set_3d_face_pick_active(self, active: bool) -> None:
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.set_vmf_face_pick_mode(bool(active))

    def _on_inline_face_pick_toggled(self, active: bool) -> None:
        self.on_face_pick_mode_changed("eyedropper" if active else "off")

    def on_face_pick_mode_changed(self, mode: str) -> None:
        self._opt.set_face_pick_mode(mode)  # type: ignore[arg-type]
        self._set_3d_face_pick_active(mode != "off")
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            dst = self._dialog.dst_mat_combo.currentText().strip() if (mode == "paint" and self._dialog is not None) else None
            vp3d.canvas._brush_face_paint_material = dst or None
        self._inspector.world_style_tab.set_face_pick_active(mode != "off")
        if mode == "eyedropper":
            self._window.statusBar().showMessage("3D Face Eyedropper active — click any brush/displacement in 3D.")
        elif mode == "paint":
            self._window.statusBar().showMessage("3D Face Paint active — click faces in 3D to apply replacement material.")
        else:
            self._window.statusBar().showMessage("Exited 3D face pick mode.")

    def on_face_picked_3d(self, side_id: int, x: float, y: float, z: float, surface_kind: str) -> None:
        info = self._opt.pick_face(side_id, (x, y, z), surface_kind=surface_kind)
        if info is None:
            return
        if self._dialog is not None:
            self._dialog.set_picked_face(info)
        uv_ov = self._opt.get_side_uv_override(info.side_id)
        self._inspector.world_style_tab.set_picked_face_uv(info, uv_ov)
        if self._opt.face_pick_mode == "paint" and self._dialog is not None:
            dst = self._dialog.dst_mat_combo.currentText().strip()
            if dst:
                self.on_side_material_override(info.side_id, dst, info.base_material)
                return
        self._window.statusBar().showMessage(
            f"Picked Side #{info.side_id} ({info.surface_kind}): {info.base_material}"
        )

    def on_side_uv_override(
        self,
        side_id: int,
        base_material: str,
        u_shift: float,
        v_shift: float,
        u_scale: float,
        v_scale: float,
        rotation_deg: float,
        record_history: bool,
    ) -> None:
        if self._opt.apply_side_uv_override(
            side_id,
            base_material,
            u_shift=u_shift,
            v_shift=v_shift,
            u_scale=u_scale,
            v_scale=v_scale,
            rotation_deg=rotation_deg,
            record_history=record_history,
        ):
            self._sync_views(record_history)
            if record_history:
                self._window.statusBar().showMessage(
                    f"Updated Side #{side_id} UV (shift {u_shift:+.0f}/{v_shift:+.0f}, scale {u_scale:.2f}/{v_scale:.2f}, rot {rotation_deg:.1f}°) — Ctrl+Z to undo."
                )

    def on_side_uv_reset(self, side_id: int, base_material: str) -> None:
        if self._opt.apply_side_uv_override(
            side_id,
            base_material,
            u_shift=None,
            v_shift=None,
            u_scale=None,
            v_scale=None,
            rotation_deg=None,
            record_history=True,
        ):
            info = self._opt.last_picked_face
            if info is not None and info.side_id == side_id:
                self._inspector.world_style_tab.set_picked_face_uv(info, None)
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Reset UV override on Side #{side_id} (Ctrl+Z to undo).")

    def on_global_material_swap(self, src: str, dst: str) -> None:
        if self._opt.apply_global_material_swap(src, dst):
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Replaced '{src}' → '{dst}' globally (Ctrl+Z to undo).")

    def on_side_material_override(self, side_id: int, dst: str, src: str) -> None:
        if self._opt.apply_side_material_override(side_id, dst, source_material=src):
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Replaced Side #{side_id} → '{dst}' (Ctrl+Z to undo).")

    def on_remove_material_override(self, scope: str, src: str, side_id: int) -> None:
        sid = side_id if side_id >= 0 else None
        if self._opt.remove_material_override(scope=scope, source_material=src, side_id=sid):  # type: ignore[arg-type]
            self._sync_views(True)
            self._window.statusBar().showMessage("Removed material override (Ctrl+Z to undo).")

    def on_clear_material_overrides(self) -> None:
        if self._opt.clear_material_overrides():
            self._sync_views(True)
            self._window.statusBar().showMessage("Reset all VMF material overrides (Ctrl+Z to undo).")

    # ------------------------------------------------------------------ 5b: Displacement Lightmaps

    def on_recompute_lightmap_plan(self, playable: int, cliff: int, outer: int, max_dim: int) -> None:
        plan = self._opt.plan_displacement_lightmap_optimization(
            playable_scale=playable, cliff_scale=cliff, outer_scale=outer, max_lightmap_dim=max_dim,
        )
        be = self._workspace.scene_controller.vmf_backend
        if self._dialog is not None and be is not None:
            self._dialog.set_lightmap_plan(plan, be.overlay.face_lightmap_overrides)
        if plan is not None:
            self._window.statusBar().showMessage(f"Lightmap analysis: {plan.format_summary()}")

    def on_apply_lightmap_plan(self, plan: object, vbsp_only: bool) -> None:
        if not isinstance(plan, VmfLightmapOptimizationPlan):
            return
        cnt = self._opt.apply_displacement_lightmap_optimization(plan, vbsp_violations_only=vbsp_only)
        self._sync_views(True)
        self._window.statusBar().showMessage(
            f"Applied displacement lightmapscale overrides to {cnt} face(s) (Ctrl+Z to undo)."
        )

    def on_clear_lightmap_overrides(self) -> None:
        if self._opt.clear_lightmap_overrides():
            self._sync_views(True)
            self._window.statusBar().showMessage("Reset displacement lightmapscale overrides (Ctrl+Z to undo).")

    # ------------------------------------------------------------------ 5c: VIS Helpers & Auto-Cubemaps

    def on_generate_vis_helpers(self, opts: object) -> None:
        if not isinstance(opts, dict):
            return
        plan = self._opt.plan_vis_helpers(**opts)
        if plan is None:
            return
        cnt = self._opt.apply_vis_helper_plan(plan, replace_existing=True)
        self._sync_views(True)
        if self._dialog is not None:
            self._dialog.set_status(f"VIS Helpers generated: {plan.format_summary()}")
        self._window.statusBar().showMessage(f"Generated {cnt} VIS helper volume(s): {plan.format_summary()}")

    def on_add_custom_vis_helper(self, kind: str, bmin: object, bmax: object, label: str) -> None:
        if not isinstance(bmin, tuple) or not isinstance(bmax, tuple):
            return
        vol = self._opt.add_custom_vis_helper(kind, bmin, bmax, label=label)  # type: ignore[arg-type]
        if vol is not None:
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Added {vol.kind} '{vol.volume_id}' (Ctrl+Z to undo).")

    def on_remove_vis_helper(self, volume_id: str) -> None:
        if self._opt.remove_vis_helpers((volume_id,)):
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Removed VIS helper '{volume_id}' (Ctrl+Z to undo).")

    def on_clear_vis_helpers(self) -> None:
        if self._opt.clear_vis_helpers():
            self._sync_views(True)
            self._window.statusBar().showMessage("Cleared all VMF VIS helper volumes (Ctrl+Z to undo).")

    def on_vis_overlay_toggled(self, visible: bool) -> None:
        self._opt.set_show_vis_helpers_overlay(visible)
        self.sync_scene_and_overlays(refresh_dialog=False)

    def on_plan_auto_cubemaps(self, opts: object) -> bool:
        if self._is_closing() or not self._workspace.session.is_vmf_overlay_mode or not isinstance(opts, dict):
            return False
        if self._dialog is not None:
            self._dialog.set_cubemap_status("Planning Auto-env_cubemaps via BVH…", busy=True)
        self._job_id += 1
        snap = self._opt.capture_auto_cubemap_plan_snapshot(job_id=self._job_id, cancel_event=Event(), **opts)
        self._start_bg_worker(snap, status_message="Planning VMF Auto-env_cubemaps…")
        return True

    def on_clear_auto_cubemaps(self) -> None:
        removed = self._opt.clear_auto_cubemaps()
        if removed > 0:
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Removed {removed} auto-placed env_cubemap(s) (Ctrl+Z to undo).")


__all__ = ["VmfOptimizationPresenter"]
