"""Extracted VMF-mode ``.mprefab`` presenter handlers for :class:`ui.vmf_selection_presenter.VmfSelectionPresenter`.

Pure structural extraction relieving ``ui/vmf_selection_presenter.py`` line-count headroom
with zero behavioral changes and zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from core.scene import VmfSelectionRef
from core.stock_prop_scaling import StockPropScaleError

from .stock_prop_scale_worker import prewarm_vmf_stock_prop_scales
from .vmf_mprefab_bridge import prefetch_vmf_mprefabs

if TYPE_CHECKING:
    from .vmf_selection_presenter import VmfSelectionPresenter


def mprefab_definitions_map(presenter: VmfSelectionPresenter) -> dict[str, object]:
    state = presenter._workspace.project_controller.draft_state
    return {d.asset_id: d for d in state.mprefab_definitions}


def prefetch_vmf_mprefabs_for_window(presenter: VmfSelectionPresenter) -> None:
    prefetcher = getattr(presenter._window, "_mprefab_prefetcher", None)
    be = presenter._workspace.scene_controller.vmf_backend
    if prefetcher is None or be is None:
        return
    vp = presenter._get_viewport_3d()
    prefetch_vmf_mprefabs(
        prefetcher,
        be,
        presenter._workspace.project_controller.draft_state.mprefab_definitions,
        canvas=vp.canvas if vp is not None else None,
    )


def active_vmf_mprefab_placement_scale(presenter: VmfSelectionPresenter) -> float:
    vp = presenter._get_viewport_3d()
    if vp is not None and hasattr(vp, "_mprefab_3d"):
        return float(getattr(vp._mprefab_3d.placement, "scale", 1.0))
    return float(getattr(presenter._map_editor._mprefab_placement, "scale", 1.0))


def on_vmf_strip_mprefab_scale_changed(presenter: VmfSelectionPresenter, scale: float) -> None:
    presenter._map_editor._mprefab_placement.scale = float(scale)
    presenter._map_editor.tool_options_bar.mprefab_placement_chip.set_scale(scale, emit=False)
    vp = presenter._get_viewport_3d()
    if vp is not None and hasattr(vp, "_mprefab_3d"):
        vp._mprefab_3d.placement.scale = float(scale)
        vp.tool_options_bar.mprefab_placement_chip.set_scale(scale, emit=False)
        vp._refresh_tool_overlay()
    presenter._map_editor.update()


def prewarm_scaled_vmf_mprefabs(presenter: VmfSelectionPresenter, instances: object) -> None:
    prefetcher = getattr(presenter._window, "_mprefab_prefetcher", None)
    if prefetcher is None or not hasattr(prefetcher, "prewarm_scaled_mprefab"):
        return
    gdir = presenter._workspace.session.game_dir
    for inst in instances:  # type: ignore[union-attr]
        if getattr(inst, "bundle_path", "") and abs(float(getattr(inst, "scale", 1.0)) - 1.0) >= 1e-6:
            prefetcher.prewarm_scaled_mprefab(inst.bundle_path, float(inst.scale), game_dir=gdir)


def selected_vmf_mprefab_ids(presenter: VmfSelectionPresenter) -> tuple[str, ...]:
    sel = presenter._workspace.vmf_editing.selection
    ids = [r.item_id for r in sel.active_selection_refs() if r.kind == "mprefab"]
    if not ids and sel.active_selection_ref is not None and sel.active_selection_ref.kind == "mprefab":
        ids.append(sel.active_selection_ref.item_id)
    return tuple(dict.fromkeys(ids))


def on_mprefab_scale_previewed(presenter: VmfSelectionPresenter, scale: float) -> None:
    ids = selected_vmf_mprefab_ids(presenter)
    if ids and presenter._workspace.vmf_editing.selection.preview_mprefab_scale(ids, scale):
        presenter._sync_views(False)


def on_mprefab_scale_committed(presenter: VmfSelectionPresenter, scale: float) -> None:
    ids = selected_vmf_mprefab_ids(presenter)
    if not ids:
        return
    updated = presenter._workspace.vmf_editing.selection.commit_mprefab_scale_preview(ids, scale)
    if updated:
        prewarm_scaled_vmf_mprefabs(presenter, updated)
        presenter._sync_unified_ref_panels(VmfSelectionRef("mprefab", updated[0].instance_id))
        presenter._sync_views(True)
        presenter._window.statusBar().showMessage(
            f"Scaled {len(updated)} VMF .mprefab(s) to {updated[0].scale:.2f}× (Ctrl+Z to undo)."
        )


def on_mprefab_scale_cancelled(presenter: VmfSelectionPresenter) -> None:
    if presenter._workspace.vmf_editing.selection.cancel_mprefab_scale_preview():
        presenter._sync_unified_ref_panels(presenter._workspace.vmf_editing.selection.active_selection_ref)
        presenter._sync_views(True)


def selected_vmf_scalable_prop_ids(presenter: VmfSelectionPresenter) -> tuple[str, ...]:
    be = presenter._workspace.scene_controller.vmf_backend
    if be is None:
        return ()
    sel_ids = presenter._workspace.scene_controller.selected_object_ids
    out: list[str] = []
    for oid in sel_ids:
        obj = be.objects.get(oid)
        if obj is not None and not obj.locked and obj.classname.strip().lower() == "prop_static":
            out.append(oid)
    return tuple(dict.fromkeys(out))


def on_vmf_prop_scale_previewed(presenter: VmfSelectionPresenter, scale: float) -> None:
    ids = selected_vmf_scalable_prop_ids(presenter)
    if not ids:
        return
    try:
        res = presenter._workspace.vmf_editing.selection.preview_prop_scale(ids, scale)
    except StockPropScaleError as exc:
        presenter._window.statusBar().showMessage(str(exc))
        return
    if res is not None and res.changed_count > 0:
        presenter._sync_views(False)


def on_vmf_prop_scale_committed(presenter: VmfSelectionPresenter, scale: float) -> None:
    ids = selected_vmf_scalable_prop_ids(presenter)
    if not ids:
        return
    try:
        updated = presenter._workspace.vmf_editing.selection.commit_prop_scale_preview(ids, scale)
    except StockPropScaleError as exc:
        presenter._workspace.vmf_editing.selection.cancel_prop_scale_preview()
        presenter._sync_views(True)
        presenter._window.statusBar().showMessage(str(exc))
        return
    if updated:
        be = presenter._workspace.scene_controller.vmf_backend
        src_vmf = be.base_data.source_vmf_path if be is not None else None
        prewarm_vmf_stock_prop_scales(presenter._window, updated, source_vmf_path=src_vmf)
        presenter._sync_views(True)
        presenter._window.statusBar().showMessage(
            f"Scaled {len(updated)} prop_static entit{'y' if len(updated) == 1 else 'ies'} to {updated[0].scale:.2f}× (Ctrl+Z to undo)."
        )


def on_vmf_prop_scale_cancelled(presenter: VmfSelectionPresenter) -> None:
    if presenter._workspace.vmf_editing.selection.cancel_prop_scale_preview():
        presenter._sync_views(True)


def on_mprefab_place_2d(
    presenter: VmfSelectionPresenter,
    asset_id: str,
    x: float,
    y: float,
    yaw_deg: float,
    z_offset_hu: float,
) -> None:
    def_map = mprefab_definitions_map(presenter)
    defn = def_map.get(asset_id)
    if defn is None:
        return
    placed = presenter._workspace.vmf_editing.selection.place_mprefab(
        defn,  # type: ignore[arg-type]
        (float(x), float(y), 0.0),
        yaw_degrees=float(yaw_deg),
        z_offset_hu=float(z_offset_hu),
        scale=active_vmf_mprefab_placement_scale(presenter),
        ground_snap=True,
        definitions_by_id=def_map,  # type: ignore[arg-type]
    )
    if not placed:
        return
    presenter._sync_unified_ref_panels(VmfSelectionRef("mprefab", placed[0].instance_id))
    prefetch_vmf_mprefabs_for_window(presenter)
    prewarm_scaled_vmf_mprefabs(presenter, placed)
    presenter._sync_views(True)
    extra = f" + {len(placed) - 1} mirrored" if len(placed) > 1 else ""
    presenter._window.statusBar().showMessage(
        f"Placed Blender .mprefab '{asset_id}'{extra} in VMF scene (Ctrl+Z to undo)."
    )


def on_mprefab_place_3d(
    presenter: VmfSelectionPresenter,
    asset_id: str,
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
    z_offset_hu: float,
) -> None:
    def_map = mprefab_definitions_map(presenter)
    defn = def_map.get(asset_id)
    if defn is None:
        return
    placed = presenter._workspace.vmf_editing.selection.place_mprefab(
        defn,  # type: ignore[arg-type]
        (float(x), float(y), float(z)),
        yaw_degrees=float(yaw_deg),
        z_offset_hu=float(z_offset_hu),
        scale=active_vmf_mprefab_placement_scale(presenter),
        ground_snap=False,
        definitions_by_id=def_map,  # type: ignore[arg-type]
    )
    if not placed:
        return
    presenter._sync_unified_ref_panels(VmfSelectionRef("mprefab", placed[0].instance_id))
    prefetch_vmf_mprefabs_for_window(presenter)
    prewarm_scaled_vmf_mprefabs(presenter, placed)
    presenter._sync_views(True)
    extra = f" + {len(placed) - 1} mirrored" if len(placed) > 1 else ""
    presenter._window.statusBar().showMessage(
        f"Placed Blender .mprefab '{asset_id}'{extra} on 3D mesh (Ctrl+Z to undo)."
    )


def on_mprefab_rotate(presenter: VmfSelectionPresenter, instance_id: str, delta_yaw_deg: float) -> None:
    updated = presenter._workspace.vmf_editing.selection.rotate_mprefab(instance_id, delta_yaw_deg)
    if updated is not None:
        presenter._sync_views(True)
        presenter._window.statusBar().showMessage(
            f"Rotated VMF .mprefab '{updated.asset_id}' to {updated.angles[1]:.0f}° (Ctrl+Z to undo)."
        )


def on_mprefab_definition_reloaded(presenter: VmfSelectionPresenter, definition: object) -> None:
    count = presenter._workspace.vmf_editing.selection.refresh_mprefabs_for_definition(definition)  # type: ignore[arg-type]
    prefetch_vmf_mprefabs_for_window(presenter)
    if count > 0:
        presenter._sync_views(True)
        presenter._window.statusBar().showMessage(
            f"Hot-reloaded {count} placed VMF .mprefab instance{'s' if count != 1 else ''}."
        )


def on_carve_mprefab_cliff_pocket(presenter: VmfSelectionPresenter, instance_id: str | None = None) -> int:
    updated_verts = presenter._workspace.vmf_editing.selection.carve_mprefab_cliff_pocket(instance_id)
    if updated_verts > 0:
        presenter._sync_views(True)
        presenter._window.statusBar().showMessage(
            f"Carved cliff pocket & flattened Z=0 pad on VMF displacements ({updated_verts} verts · Ctrl+Z to undo)."
        )
    else:
        presenter._window.statusBar().showMessage(
            "No VMF displacement vertices affected by cliff pocket (ensure .mprefab sits on VMF displacements)."
        )
    return updated_verts


__all__ = [
    "active_vmf_mprefab_placement_scale",
    "mprefab_definitions_map",
    "on_carve_mprefab_cliff_pocket",
    "on_mprefab_definition_reloaded",
    "on_mprefab_place_2d",
    "on_mprefab_place_3d",
    "on_mprefab_rotate",
    "on_mprefab_scale_cancelled",
    "on_mprefab_scale_committed",
    "on_mprefab_scale_previewed",
    "on_vmf_prop_scale_cancelled",
    "on_vmf_prop_scale_committed",
    "on_vmf_prop_scale_previewed",
    "on_vmf_strip_mprefab_scale_changed",
    "prefetch_vmf_mprefabs_for_window",
    "prewarm_scaled_vmf_mprefabs",
    "selected_vmf_mprefab_ids",
    "selected_vmf_scalable_prop_ids",
]
