"""Studio UI handlers for Etappe 4a Mapire Exclusive Tools (Weather, Auto-Foundation, Blockout Bridge).

Zero ``source.*`` or ``tools.*`` imports. All disk I/O and StudioMDL compilation run off the Qt
main thread via :class:`ui.blockout_io_worker.BlockoutIoRunner`. Every scene mutation commits in
exactly **1 atomic Undo step** in both Procedural and VMF-Overlay modes.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping
from weakref import WeakKeyDictionary

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from core.blockout_vis_sealer import (
    BlockoutSealerError,
    DEFAULT_VIS_SEALER_INSET_HU,
    build_replace_blockout_with_model_vmf,
)
from core.brush_auto_foundation import apply_brush_auto_foundation_vmf
from core.convex_brush import ConvexBrush
from core.convex_brush_commands import (
    ReplaceBlockoutWithModel,
    ReplaceConvexBrushes,
    SnapTerrainToBrushes,
)
from core.mprefab_scaling import validate_mprefab_scale
from core.weather_volumes import (
    DEFAULT_WEATHER_CELL_SIZE_HU,
    OutdoorWeatherConfig,
    clear_outdoor_weather_collections,
    generate_outdoor_weather_for_procedural,
    generate_outdoor_weather_for_vmf,
)

from .blockout_io_worker import BlockoutIoRunner, BlockoutModelLoadOutcome
from .blockout_service import BlockoutGlbExportResult
from .brush_entity_studio_ops import selected_brush_ids_for_window

if TYPE_CHECKING:
    from .main_window import MainWindow

_RUNNERS: WeakKeyDictionary[Any, BlockoutIoRunner] = WeakKeyDictionary()


def _runner_for_window(window: MainWindow) -> BlockoutIoRunner:
    runner = _RUNNERS.get(window)
    if runner is not None:
        return runner
    runner = BlockoutIoRunner(parent=window, mprefab_service=window._mprefab_service)
    runner.export_succeeded.connect(lambda res, w=window: _on_blockout_export_succeeded(w, res))
    runner.export_failed.connect(lambda err, w=window: _on_blockout_export_failed(w, err))
    runner.model_load_completed.connect(lambda out, w=window: _on_blockout_model_loaded(w, out))
    window.destroyed.connect(runner.shutdown)
    _RUNNERS[window] = runner
    return runner


def _invalidate_3d_brushes(window: MainWindow) -> None:
    vp = getattr(window, "_viewport_3d", None)
    if vp is not None:
        vp.canvas._brush_renderer.invalidate()
        vp.canvas.update()


def _active_weather_config(window: MainWindow, config_dict: Mapping[str, Any] | None) -> OutdoorWeatherConfig:
    raw: Mapping[str, Any]
    if config_dict is not None:
        raw = config_dict
    elif window.session.is_vmf_overlay_mode:
        drawer = getattr(getattr(window.vmf_inspector_panel, "world_style_tab", None), "weather_drawer", None)
        raw = drawer.current_config_dict() if drawer is not None else {}
    else:
        drawer = getattr(getattr(window, "procedural_world_style_tab", None), "weather_drawer", None)
        raw = drawer.current_config_dict() if drawer is not None else {}
    return OutdoorWeatherConfig(
        preciptype=str(raw.get("preciptype") or "snow"),
        density=int(raw.get("density", 60)),
        ceiling_z_hu=float(raw["ceiling_z_hu"]) if raw.get("ceiling_z_hu") is not None else None,
        cell_size_hu=int(raw.get("cell_size_hu", DEFAULT_WEATHER_CELL_SIZE_HU)),
    ).normalized()


def generate_outdoor_weather_studio(
    window: MainWindow,
    config_dict: Mapping[str, Any] | None = None,
) -> bool:
    """Generate or idempotently refresh roof-aware ``func_precipitation`` in **1 Undo step**."""
    cfg = _active_weather_config(window, config_dict)
    if window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None:
        be = window.scene_controller.vmf_backend
        try:
            res = generate_outdoor_weather_for_vmf(be, cfg)
        except ValueError as exc:
            window.statusBar().showMessage(f"Outdoor Weather failed: {exc}", 5000)
            return False
        nxt = be.overlay.with_brushes_and_entities(res.next_brushes, res.next_brush_entities)
        be.apply_overlay(nxt, record_history=True)
        window.scene_controller.notify_vmf_overlay_mutated()
        window._vmf_presenter.sync_views(refresh_panel=True)
        window._refresh()
        _invalidate_3d_brushes(window)
        sync_exclusive_weather_drawers(window)
        window.statusBar().showMessage(
            f"Outdoor Weather ({res.preciptype}): {res.solid_count} solid(s) in 1 func_precipitation "
            f"(roofed={res.roofed_cells}, peaks skipped={res.skipped_peak_cells}, cap={res.ceiling_z_hu:.0f} HU · Ctrl+Z to undo).",
            5500,
        )
        return True

    ctrl = window.project_controller
    tr = ctrl.terrain_result
    if tr is None:
        window.statusBar().showMessage("Generate terrain first before creating Outdoor Weather volumes.", 4500)
        return False
    try:
        res = generate_outdoor_weather_for_procedural(ctrl.state, tr, cfg)
    except ValueError as exc:
        window.statusBar().showMessage(f"Outdoor Weather failed: {exc}", 5000)
        return False
    ctrl.execute(ReplaceConvexBrushes(res.next_brushes, res.next_brush_entities))
    window._refresh()
    _invalidate_3d_brushes(window)
    sync_exclusive_weather_drawers(window)
    window.statusBar().showMessage(
        f"Outdoor Weather ({res.preciptype}): {res.solid_count} solid(s) in 1 func_precipitation "
        f"(roofed={res.roofed_cells}, peaks skipped={res.skipped_peak_cells}, cap={res.ceiling_z_hu:.0f} HU · Ctrl+Z to undo).",
        5500,
    )
    return True


def clear_outdoor_weather_studio(window: MainWindow) -> bool:
    """Remove Mapire-generated ``func_precipitation`` volumes in **1 Undo step**."""
    if window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None:
        be = window.scene_controller.vmf_backend
        nb, ne, rem_brushes = clear_outdoor_weather_collections(
            be.overlay.convex_brushes, be.overlay.brush_entities
        )
        rem_ents = max(0, len(be.overlay.brush_entities) - len(ne))
        if rem_ents == 0 and rem_brushes == 0:
            window.statusBar().showMessage("No Mapire-generated Outdoor Weather volumes to clear.", 3500)
            return False
        be.apply_overlay(be.overlay.with_brushes_and_entities(nb, ne), record_history=True)
        window.scene_controller.notify_vmf_overlay_mutated()
        window._vmf_presenter.sync_views(refresh_panel=True)
        window._refresh()
        _invalidate_3d_brushes(window)
        sync_exclusive_weather_drawers(window)
        window.statusBar().showMessage(
            f"Cleared Outdoor Weather ({rem_brushes} solid(s) removed · Ctrl+Z to undo).", 4000
        )
        return True

    ctrl = window.project_controller
    nb, ne, rem_brushes = clear_outdoor_weather_collections(
        ctrl.state.convex_brushes, ctrl.state.brush_entities
    )
    rem_ents = max(0, len(ctrl.state.brush_entities) - len(ne))
    if rem_ents == 0 and rem_brushes == 0:
        window.statusBar().showMessage("No Mapire-generated Outdoor Weather volumes to clear.", 3500)
        return False
    ctrl.execute(ReplaceConvexBrushes(nb, ne))
    window._refresh()
    _invalidate_3d_brushes(window)
    sync_exclusive_weather_drawers(window)
    window.statusBar().showMessage(
        f"Cleared Outdoor Weather ({rem_brushes} solid(s) removed · Ctrl+Z to undo).", 4000
    )
    return True


def snap_terrain_foundation_studio(window: MainWindow, *, brush_ids: list[str] | None = None) -> bool:
    """Conform terrain / displacements seamlessly underneath selected ``ConvexBrush`` solids (1 Undo)."""
    bids = list(brush_ids) if brush_ids is not None else list(selected_brush_ids_for_window(window))
    if not bids:
        window.statusBar().showMessage("Select 1 or more ConvexBrushes first to snap Terrain Auto-Foundation.", 4500)
        return False

    if window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None:
        be = window.scene_controller.vmf_backend
        if not be.displacement_engine.has_displacements:
            window.statusBar().showMessage("This VMF scene contains no displacements for Auto-Foundation.", 4500)
            return False
        try:
            res = apply_brush_auto_foundation_vmf(be, bids)
        except ValueError as exc:
            window.statusBar().showMessage(f"Auto-Foundation failed: {exc}", 5000)
            return False
        window.scene_controller.notify_vmf_overlay_mutated()
        window._vmf_presenter.sync_views(refresh_panel=True)
        window._refresh()
        _invalidate_3d_brushes(window)
        window.statusBar().showMessage(
            f"Auto-Foundation applied to {len(bids)} brush(es): {res.modified_vertices} disp verts conformed, "
            f"{res.clamped_poke_through_fixes} ramp-guard clamps, {res.regrounded_count} prop(s) re-grounded (Ctrl+Z to undo).",
            5500,
        )
        return True

    ctrl = window.project_controller
    if ctrl.terrain_result is None:
        window.statusBar().showMessage("Generate terrain first before applying Auto-Foundation.", 4500)
        return False
    try:
        ctrl.execute(SnapTerrainToBrushes(tuple(bids)))
    except Exception as exc:
        window.statusBar().showMessage(f"Auto-Foundation failed: {exc}", 5000)
        return False
    window._refresh()
    _invalidate_3d_brushes(window)
    window.statusBar().showMessage(
        f"Auto-Foundation conformed procedural terrain under {len(bids)} brush(es) (Ctrl+Z to undo).", 5000
    )
    return True


def _selected_brushes_for_export(window: MainWindow) -> list[ConvexBrush]:
    bids = list(selected_brush_ids_for_window(window))
    if not bids:
        return []
    if window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None:
        pool = window.scene_controller.vmf_backend.overlay.convex_brushes
    else:
        pool = window.project_controller.state.convex_brushes
    by_id = {b.brush_id: b for b in pool}
    return [by_id[k] for k in bids if k in by_id]


def export_selected_blockout_glb_studio(window: MainWindow) -> bool:
    """Prompt output path and export selected ``ConvexBrush`` blockout to ``.glb`` on a ``QThread``."""
    selected = _selected_brushes_for_export(window)
    if not selected:
        window.statusBar().showMessage("Select 1 or more ConvexBrushes first to export a Blender blockout .glb.", 4500)
        return False
    base_dir = window.session.project_dir or Path.home()
    default_name = f"{selected[0].brush_id}_blockout.glb"
    chosen, _flt = QFileDialog.getSaveFileName(
        window,
        "Export Blockout to Blender (.glb)",
        str(Path(base_dir) / default_name),
        "glTF 2.0 Binary (*.glb)",
    )
    if not chosen:
        return False
    window.statusBar().showMessage(f"Exporting {len(selected)} blockout brush(es) to {Path(chosen).name}…", 4000)
    _runner_for_window(window).start_export(selected, Path(chosen))
    return True


def _on_blockout_export_succeeded(window: MainWindow, res: BlockoutGlbExportResult) -> None:
    ax, ay, az = res.anchor_hu
    window.statusBar().showMessage(
        f"Exported Blender blockout {res.output_path.name} ({res.triangle_count} tris, "
        f"{res.collision_hull_count} UCX hulls, anchor=({ax:.0f}, {ay:.0f}, {az:.0f}) HU).",
        6000,
    )


def _on_blockout_export_failed(window: MainWindow, err: str) -> None:
    window.statusBar().showMessage(f"Blockout .glb export failed: {err}", 6000)
    QMessageBox.warning(window, "Blockout .glb Export Failed", err)


class _ReplaceBlockoutDialog(QDialog):
    """Compact dialog selecting replacement ``.glb``/``.mprefab`` & Auto-VIS-Sealer mode."""

    def __init__(self, parent: QDialog | Any, *, start_dir: Path, brush_count: int) -> None:
        super().__init__(parent)
        self._start_dir = start_dir
        self.setWindowTitle(f"Replace {brush_count} Blockout Brush(es) with Model + VIS-Sealer")
        self.setMinimumWidth(460)

        root = QVBoxLayout(self)
        form = QFormLayout()

        path_row = QHBoxLayout()
        self.path_edit = QLineEdit(self)
        self.path_edit.setPlaceholderText("Select .glb or .mprefab model…")
        browse_btn = QPushButton("Browse…", self)
        browse_btn.clicked.connect(self._browse)
        path_row.addWidget(self.path_edit, 1)
        path_row.addWidget(browse_btn, 0)
        form.addRow("Model (.glb / .mprefab):", path_row)

        self.mode_combo = QComboBox(self)
        self.mode_combo.addItem("Worldspawn VIS-Sealer (16 HU toolsnodraw · Default)", "worldspawn_vis_nodraw")
        self.mode_combo.addItem("Playerclip Core (toolsplayerclip)", "playerclip_core")
        self.mode_combo.addItem("Remove Blockout Brushes", "remove_blockout")
        form.addRow("Auto-VIS-Sealer:", self.mode_combo)

        self.inset_spin = QDoubleSpinBox(self)
        self.inset_spin.setRange(0.0, 128.0)
        self.inset_spin.setSingleStep(4.0)
        self.inset_spin.setDecimals(0)
        self.inset_spin.setValue(DEFAULT_VIS_SEALER_INSET_HU)
        self.inset_spin.setSuffix(" HU")
        form.addRow("Sealer Inset:", self.inset_spin)

        self.scale_spin = QDoubleSpinBox(self)
        self.scale_spin.setRange(0.25, 4.0)
        self.scale_spin.setSingleStep(0.05)
        self.scale_spin.setDecimals(2)
        self.scale_spin.setValue(1.0)
        form.addRow("Model Scale:", self.scale_spin)

        self.yaw_spin = QDoubleSpinBox(self)
        self.yaw_spin.setRange(-360.0, 360.0)
        self.yaw_spin.setSingleStep(15.0)
        self.yaw_spin.setDecimals(1)
        self.yaw_spin.setValue(0.0)
        self.yaw_spin.setSuffix("°")
        form.addRow("Yaw:", self.yaw_spin)

        root.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _browse(self) -> None:
        chosen, _flt = QFileDialog.getOpenFileName(
            self,
            "Select Replacement .glb or .mprefab",
            str(self._start_dir),
            "3D Models (*.glb *.mprefab);;glTF Binary (*.glb);;Mapire Prefab (*.mprefab)",
        )
        if chosen:
            self.path_edit.setText(chosen)


def replace_selected_blockout_with_model_studio(window: MainWindow) -> bool:
    """Prompt replacement ``.glb``/``.mprefab`` + VIS-sealer mode and commit off-thread -> 1 Undo."""
    bids = list(selected_brush_ids_for_window(window))
    if not bids:
        window.statusBar().showMessage(
            "Select 1 or more ConvexBrushes first to replace with a .glb/.mprefab + VIS-Sealer.", 4500
        )
        return False

    start_dir = window.session.project_dir or Path.home()
    dlg = _ReplaceBlockoutDialog(window, start_dir=Path(start_dir), brush_count=len(bids))
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return False
    raw_path = dlg.path_edit.text().strip()
    if not raw_path:
        window.statusBar().showMessage("No .glb or .mprefab path selected.", 4000)
        return False
    try:
        scale = validate_mprefab_scale(dlg.scale_spin.value(), strict_grid=True)
    except ValueError as exc:
        QMessageBox.warning(window, "Invalid Scale", str(exc))
        return False

    injected = getattr(getattr(window, "_mprefab_window_bridge", None), "glb_runner", None)
    window.statusBar().showMessage(f"Preparing {Path(raw_path).name} for blockout replacement…", 5000)
    _runner_for_window(window).start_model_load(
        Path(raw_path),
        bids,
        sealer_mode=str(dlg.mode_combo.currentData() or "worldspawn_vis_nodraw"),
        inset_hu=float(dlg.inset_spin.value()),
        scale=scale,
        yaw_degrees=float(dlg.yaw_spin.value()),
        game_dir=window.session.game_dir,
        imported_defs=window.project_controller.state.mprefab_definitions,
        compile_runner=getattr(injected, "_compile_runner", None),
    )
    return True


def _on_blockout_model_loaded(window: MainWindow, outcome: BlockoutModelLoadOutcome) -> None:
    if not outcome.ok or outcome.definition is None:
        window.statusBar().showMessage(f"Replace Blockout failed: {outcome.error}", 6000)
        QMessageBox.warning(window, "Replace Blockout Failed", outcome.error)
        return

    job = outcome.job
    defn = outcome.definition
    try:
        if window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None:
            be = window.scene_controller.vmf_backend
            nxt_doc, res = build_replace_blockout_with_model_vmf(
                be.overlay,
                job.brush_ids,
                defn,
                sealer_mode=job.sealer_mode,  # type: ignore[arg-type]
                inset_hu=job.inset_hu,
                scale=job.scale,
                yaw_degrees=job.yaw_degrees,
            )
            be.apply_overlay(nxt_doc, record_history=True)
            window.scene_controller.notify_vmf_overlay_mutated()
            window._vmf_presenter.sync_views(refresh_panel=True)
        else:
            ctrl = window.project_controller
            ctrl.execute(
                ReplaceBlockoutWithModel(
                    brush_ids=job.brush_ids,
                    definition=defn,
                    sealer_mode=job.sealer_mode,
                    inset_hu=job.inset_hu,
                    scale=job.scale,
                    yaw_degrees=job.yaw_degrees,
                    terrain_result=ctrl.terrain_result,
                )
            )
            res = None
    except (BlockoutSealerError, ValueError) as exc:
        window.statusBar().showMessage(f"Replace Blockout failed: {exc}", 6000)
        QMessageBox.warning(window, "Replace Blockout Failed", str(exc))
        return

    prefetcher = getattr(window, "_mprefab_prefetcher", None)
    if prefetcher is not None:
        vp = getattr(window, "_viewport_3d", None)
        prefetcher.prefetch_definition(defn, force_reload=False, canvas=vp.canvas if vp is not None else None)
    window._refresh()
    _invalidate_3d_brushes(window)
    sealer_txt = f", {len(res.sealer_brush_ids)} VIS sealer(s)" if res is not None else ""
    window.statusBar().showMessage(
        f"Replaced {len(job.brush_ids)} blockout brush(es) with '{defn.asset_id}' ({job.sealer_mode}{sealer_txt} · Ctrl+Z to undo).",
        6000,
    )


def wire_exclusive_studio_signals(window: MainWindow) -> None:
    """Connect Procedural & VMF Outdoor Weather drawer signals to Studio handlers."""
    proc_drawer = getattr(getattr(window, "procedural_world_style_tab", None), "weather_drawer", None)
    if proc_drawer is not None:
        proc_drawer.generate_weather_requested.connect(lambda cfg: generate_outdoor_weather_studio(window, cfg))
        proc_drawer.clear_weather_requested.connect(lambda: clear_outdoor_weather_studio(window))
    vmf_tab = getattr(getattr(window, "vmf_inspector_panel", None), "world_style_tab", None)
    vmf_drawer = getattr(vmf_tab, "weather_drawer", None) if vmf_tab is not None else None
    if vmf_drawer is not None:
        vmf_drawer.generate_weather_requested.connect(lambda cfg: generate_outdoor_weather_studio(window, cfg))
        vmf_drawer.clear_weather_requested.connect(lambda: clear_outdoor_weather_studio(window))


def sync_exclusive_weather_drawers(window: MainWindow) -> None:
    """Refresh Outdoor Weather drawer status badges without altering sidebar geometry."""
    proc_drawer = getattr(getattr(window, "procedural_world_style_tab", None), "weather_drawer", None)
    if proc_drawer is not None:
        st = window.project_controller.state
        proc_drawer.sync_from_brush_entities(
            st.brush_entities,
            st.convex_brushes,
            enabled=window.project_controller.terrain_result is not None,
        )
    vmf_tab = getattr(getattr(window, "vmf_inspector_panel", None), "world_style_tab", None)
    vmf_drawer = getattr(vmf_tab, "weather_drawer", None) if vmf_tab is not None else None
    if vmf_drawer is not None:
        be = window.scene_controller.vmf_backend if window.session.is_vmf_overlay_mode else None
        if be is not None:
            vmf_drawer.sync_from_brush_entities(be.overlay.brush_entities, be.overlay.convex_brushes, enabled=True)
        else:
            vmf_drawer.sync_from_brush_entities((), (), enabled=False)


__all__ = [
    "clear_outdoor_weather_studio",
    "export_selected_blockout_glb_studio",
    "generate_outdoor_weather_studio",
    "replace_selected_blockout_with_model_studio",
    "snap_terrain_foundation_studio",
    "sync_exclusive_weather_drawers",
    "wire_exclusive_studio_signals",
]
