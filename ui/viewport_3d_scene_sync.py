"""3D viewport VMF ``SceneBackend`` domain-selective synchronization (Wave 2.2).

Replaces untyped overlay-key tuples and blanket GPU dirty invalidations with a
typed :class:`SceneOverlaySyncKey` so 3D viewports rebuild ONLY the layers whose
domains actually changed (zero shadow-map, grass, skybox-bounds, or prop-overlay
churn on unrelated KV, light, or selection edits).

Zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from core.scene import SceneBackend, VmfSelectionRef

from .mesh_3d import ColoredMesh, HorizonTerrainMesh, SkyboxBoundsMesh, WaterMesh, build_skybox_bounds_mesh
from .mprefab_service import MPREFAB_GL_SCOPE
from .vmf_leak_overlay_3d import apply_vmf_atmosphere_to_canvas
from .vmf_live_lights_3d import sync_vmf_live_lights_3d
from .vmf_mprefab_bridge import build_vmf_mprefab_placed_render_3d


@dataclass(frozen=True)
class SceneOverlaySyncKey:
    """Typed per-domain synchronization signature for 3D VMF overlay layers."""

    backend_id: int
    props_3d_rev: int
    lights_visual_rev: int
    volumes_zones_routes_rev: int
    mprefabs_rev: int
    world_atmosphere_rev: int
    entities_metadata_rev: int
    visgroup_rev: int
    selected_object_id: str | None
    selected_object_ids: tuple[str, ...]
    selected_mprefab_id: str | None
    selected_refs: tuple[VmfSelectionRef, ...]
    inspection_layers: frozenset[str]
    overlay_revision: int


def build_scene_overlay_sync_key(
    backend: SceneBackend,
    *,
    selected_object_id: str | None,
    selected_object_ids: tuple[str, ...],
    selected_mprefab_id: str | None,
    inspection_layers: frozenset[str],
    selected_refs: tuple[VmfSelectionRef, ...] = (),
) -> SceneOverlaySyncKey:
    """Build a :class:`SceneOverlaySyncKey` from *backend*'s fine-grained domain revisions."""
    ov_rev = int(backend.objects.overlay_revision)
    vg_rev = int(getattr(backend, "visgroup_revision", 0))
    dom = getattr(backend, "overlay_domain_revisions", None)
    if dom is not None:
        return SceneOverlaySyncKey(
            backend_id=id(backend),
            props_3d_rev=int(dom.props_3d),
            lights_visual_rev=int(dom.lights_visual),
            volumes_zones_routes_rev=int(dom.volumes_zones_routes),
            mprefabs_rev=int(dom.mprefabs),
            world_atmosphere_rev=int(dom.world_atmosphere),
            entities_metadata_rev=int(dom.entities_metadata),
            visgroup_rev=vg_rev,
            selected_object_id=selected_object_id,
            selected_object_ids=tuple(selected_object_ids),
            selected_mprefab_id=selected_mprefab_id,
            selected_refs=tuple(selected_refs),
            inspection_layers=frozenset(inspection_layers),
            overlay_revision=ov_rev,
        )
    # Fallback for custom/mock SceneBackend implementations without domain revision counters.
    return SceneOverlaySyncKey(
        backend_id=id(backend),
        props_3d_rev=ov_rev,
        lights_visual_rev=ov_rev,
        volumes_zones_routes_rev=ov_rev,
        mprefabs_rev=ov_rev,
        world_atmosphere_rev=ov_rev,
        entities_metadata_rev=ov_rev,
        visgroup_rev=vg_rev,
        selected_object_id=selected_object_id,
        selected_object_ids=tuple(selected_object_ids),
        selected_mprefab_id=selected_mprefab_id,
        selected_refs=tuple(selected_refs),
        inspection_layers=frozenset(inspection_layers),
        overlay_revision=ov_rev,
    )


def sync_canvas_scene_backend_3d(
    canvas: Any,
    backend: SceneBackend | None,
    inspection_layers: frozenset[str] = frozenset(),
    *,
    reset_camera: bool = False,
    selected_object_id: str | None = None,
    selected_object_ids: tuple[str, ...] = (),
    selected_refs: tuple[VmfSelectionRef, ...] | None = None,
    preview_package: Any = None,
    build_preview_package_fn: Callable[[SceneBackend, Any], Any] | None = None,
    build_prop_overlay_fn: Callable[[SceneBackend, Any, Any], tuple[Any, Any, Any]] | None = None,
    force_disp_refresh: bool = False,
) -> None:
    """Upload a ``SceneBackend`` 3D scene once to GPU; overlay edits update ONLY changed domains."""
    canvas._scene_backend = backend
    canvas._deferred_gpu_grass_terrain = None
    norm_layers = frozenset(inspection_layers)
    canvas._scene_inspection_layers = norm_layers
    if selected_refs is not None:
        norm_refs = tuple(selected_refs)
        norm_sel_ids = tuple(r.item_id for r in norm_refs if r.kind == "entity")
        eff_primary_ent = norm_sel_ids[0] if norm_sel_ids else None
    else:
        norm_sel_ids = (
            tuple(selected_object_ids)
            if selected_object_ids
            else ((selected_object_id,) if selected_object_id else ())
        )
        eff_primary_ent = selected_object_id if selected_object_id is not None else (norm_sel_ids[0] if norm_sel_ids else None)
        norm_refs = tuple(VmfSelectionRef("entity", oid) for oid in norm_sel_ids)
    canvas._selected_vmf_refs = norm_refs
    canvas._selected_scene_object_id = eff_primary_ent
    canvas._selected_scene_object_ids = norm_sel_ids
    selected_object_id = eff_primary_ent
    if backend is None:
        canvas._scene_mesh_key = None
        canvas._scene_overlay_key = None
        canvas._scene_disp_revision = -1
        canvas._pending_vmf_disp_refresh = False
        canvas._vmf_has_textured_base = False
        canvas._vmf_model_library = None
        canvas._pending_vmf_batches = ()
        canvas._pending_vmf_batches_dirty = True
        canvas._pending_water_mesh = None
        canvas._pending_water_dirty = True
        canvas._prop_instances_by_model = canvas._prop_instance_cache.sync_slot("props", {})
        canvas._loaded_sky_key = None
        canvas._leak_overlay.clear()
        canvas._io_overlay.clear()
        canvas._vmf_vis_overlay.clear()
        canvas._vmf_cordon_overlay.clear()
        canvas._vmf_structures_overlay.clear()
        canvas._vmf_face_pick_active = False
        canvas._vmf_io_pick_active = False
        canvas._selected_vmf_refs = ()
        canvas._vmf_mirror_axis = None
        canvas._mprefab_3d.placed_mdl_groups = canvas._prop_instance_cache.sync_slot("mprefabs", {})
        canvas._mprefab_3d.active_ghosts = ()
        canvas._accent_lights.clear()
        canvas._collision_ghost_3d.clear()
        canvas._collision_ghost_3d.invalidate_cache()
        empty = ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
        for layer in ("scene_mesh", "scene_props", "scene_volumes", "scene_zones", "vmf_light_gizmo", "mprefabs"):
            canvas._pending_colored[layer] = empty
        canvas._mark_dirty_and_update()
        return

    b = backend.surface.bounds
    mesh_key = id(backend)
    disp_rev = int(getattr(backend, "displacement_revision", backend.surface.terrain_revision))
    base_rebuilt = canvas._scene_mesh_key != mesh_key
    disp_changed = (not base_rebuilt) and (bool(force_disp_refresh) or (canvas._scene_disp_revision != disp_rev))

    if base_rebuilt:
        # Clear procedural-mode GPU buffers ONCE when entering / switching VMF scenes.
        canvas._world_size_hu = (float(b.width_hu), float(b.height_hu))
        canvas._shadow_bounds = (
            (float(b.min_x), float(b.min_y), float(b.min_z)),
            (float(b.max_x), float(b.max_y), float(b.max_z)),
        )
        canvas._pending_grass_mesh = None
        canvas._pending_grass_dirty = True
        canvas._pending_horizon_mesh = HorizonTerrainMesh(np.zeros((0, 7), dtype=np.float32), 0)
        canvas._horizon_vert_count = 0
        canvas._pending_skybox_bounds_mesh = SkyboxBoundsMesh(np.zeros((0, 8), dtype=np.float32), 0)
        canvas._pending_skybox_bounds_dirty = True
        canvas._skybox_bounds_vert_count = 0
        canvas._shadow_map.mark_dirty()
        canvas._terrain_index_count = 0
        canvas._gpu_terrain_ready = False
        canvas._gameplay_instances_by_model = canvas._prop_instance_cache.sync_slot("gameplay", {})
        canvas._sky_tree_instances_by_model = canvas._prop_instance_cache.sync_slot("horizon", {})
        canvas._structure_prop_instances_by_model = canvas._prop_instance_cache.sync_slot("structures", {})

        # 1) Base geometry, materials, skybox, and water: compiled & uploaded ONCE per VMF load
        canvas._scene_mesh_key = mesh_key
        canvas._scene_disp_revision = disp_rev
        canvas._pending_vmf_disp_refresh = False
        pkg = preview_package
        if pkg is None and build_preview_package_fn is not None:
            try:
                pkg = build_preview_package_fn(backend, canvas._game_dir)
            except Exception:
                pkg = None

        if pkg is not None:
            canvas._vmf_has_textured_base = True
            apply_vmf_atmosphere_to_canvas(canvas, backend, pkg, apply_skybox=True)
            canvas._pending_vmf_batches = pkg.material_batches
            canvas._pending_vmf_batches_dirty = True
            canvas._pending_water_mesh = (
                WaterMesh(pkg.water.vertices, pkg.water.vertex_count, pkg.water.water_level_hu, pkg.water.tropical)
                if pkg.water is not None
                else None
            )
            canvas._pending_water_dirty = True
            canvas._vmf_model_library = pkg.model_library
            canvas._prop_instances_by_model = canvas._prop_instance_cache.sync_slot("props", pkg.prop_groups)
            canvas._pending_colored["scene_mesh"] = ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
            canvas._pending_colored["scene_props"] = canvas._scene_objects_to_colored(pkg.fallback_objects)
            if disp_rev > 0:
                canvas._pending_vmf_disp_refresh = True
        else:
            canvas._vmf_has_textured_base = False
            apply_vmf_atmosphere_to_canvas(canvas, backend, None, apply_skybox=False)
            canvas._vmf_model_library = None
            canvas._pending_vmf_batches = ()
            canvas._pending_vmf_batches_dirty = True
            canvas._pending_water_mesh = None
            canvas._pending_water_dirty = True
            canvas._prop_instances_by_model = canvas._prop_instance_cache.sync_slot("props", {})
            tmesh = backend.surface.triangle_mesh
            canvas._pending_colored["scene_mesh"] = canvas._triangle_mesh_to_colored(tmesh)
            canvas._pending_colored["scene_props"] = canvas._scene_props_to_colored(backend)

    # 1b) Fast in-place displacement VBO refresh (< 3 ms, zero VTF/skybox reload!)
    if disp_changed:
        canvas._scene_disp_revision = disp_rev
        canvas._world_size_hu = (float(b.width_hu), float(b.height_hu))
        canvas._shadow_bounds = (
            (float(b.min_x), float(b.min_y), float(b.min_z)),
            (float(b.max_x), float(b.max_y), float(b.max_z)),
        )
        if canvas._vmf_has_textured_base:
            canvas._pending_vmf_disp_refresh = True
        else:
            canvas._pending_colored["scene_mesh"] = canvas._triangle_mesh_to_colored(
                backend.surface.triangle_mesh
            )

    prev_raw = getattr(canvas, "_scene_overlay_key", None)
    prev_key = (
        prev_raw
        if (not base_rebuilt and isinstance(prev_raw, SceneOverlaySyncKey) and prev_raw.backend_id == id(backend))
        else None
    )
    selected_mp_id = next((r.item_id for r in norm_refs if r.kind == "mprefab"), None)
    cur_key = build_scene_overlay_sync_key(
        backend,
        selected_object_id=selected_object_id,
        selected_object_ids=norm_sel_ids,
        selected_mprefab_id=selected_mp_id,
        selected_refs=norm_refs,
        inspection_layers=norm_layers,
    )

    vg_changed = prev_key is None or prev_key.visgroup_rev != cur_key.visgroup_rev
    atm_changed = prev_key is None or prev_key.world_atmosphere_rev != cur_key.world_atmosphere_rev
    props_changed = prev_key is None or prev_key.props_3d_rev != cur_key.props_3d_rev or vg_changed
    mprefabs_changed = (
        prev_key is None
        or prev_key.mprefabs_rev != cur_key.mprefabs_rev
        or vg_changed
        or prev_key.selected_mprefab_id != cur_key.selected_mprefab_id
    )
    selection_changed = (
        prev_key is None
        or prev_key.selected_object_id != cur_key.selected_object_id
        or prev_key.selected_object_ids != cur_key.selected_object_ids
        or prev_key.selected_refs != cur_key.selected_refs
    )
    zones_changed = (
        base_rebuilt
        or prev_key is None
        or prev_key.volumes_zones_routes_rev != cur_key.volumes_zones_routes_rev
        or vg_changed
        or selection_changed
        or (bool(norm_sel_ids) and prev_key.entities_metadata_rev != cur_key.entities_metadata_rev)
    )
    lights_changed = (
        base_rebuilt
        or prev_key is None
        or prev_key.lights_visual_rev != cur_key.lights_visual_rev
        or vg_changed
        or selection_changed
    )
    volumes_changed = (
        base_rebuilt
        or prev_key is None
        or prev_key.volumes_zones_routes_rev != cur_key.volumes_zones_routes_rev
        or vg_changed
        or prev_key.inspection_layers != cur_key.inspection_layers
    )

    if not base_rebuilt and atm_changed:
        apply_vmf_atmosphere_to_canvas(canvas, backend, preview_package, apply_skybox=False)

    # 2) Domain-selective overlay deltas: rebuild ONLY layers whose domain revision advanced!
    if not base_rebuilt and props_changed:
        if canvas._vmf_has_textured_base:
            try:
                if build_prop_overlay_fn is None:
                    raise RuntimeError("Missing prop overlay builder")
                prop_groups, fallback_objs, _cnt = build_prop_overlay_fn(
                    backend, canvas._game_dir, canvas._vmf_model_library
                )
                canvas._prop_instances_by_model = canvas._prop_instance_cache.sync_slot("props", prop_groups)
                canvas._pending_colored["scene_props"] = canvas._scene_objects_to_colored(fallback_objs)
            except Exception:
                canvas._pending_colored["scene_props"] = canvas._scene_props_to_colored(backend)
        else:
            if getattr(canvas, "_scene_vg_revision", -1) != cur_key.visgroup_rev:
                canvas._pending_colored["scene_mesh"] = canvas._triangle_mesh_to_colored(backend.surface.triangle_mesh)
            canvas._pending_colored["scene_props"] = canvas._scene_props_to_colored(backend)
    canvas._scene_vg_revision = cur_key.visgroup_rev

    if zones_changed:
        canvas._pending_colored["scene_zones"] = canvas._scene_zones_and_selection_to_colored(
            backend, selected_object_id, norm_sel_ids
        )
    if base_rebuilt or mprefabs_changed:
        groups_mp, fb_mp = build_vmf_mprefab_placed_render_3d(
            backend,
            selected_id=selected_mp_id,
            has_cached_fn=lambda mp, sk: canvas.has_cached_prop_model(mp, sk, scope=MPREFAB_GL_SCOPE),
        )
        canvas._mprefab_3d.placed_mdl_groups = canvas._prop_instance_cache.sync_slot("mprefabs", groups_mp)
        canvas._mprefab_3d.fallback_mesh = fb_mp
        canvas._pending_colored["mprefabs"] = (
            fb_mp if fb_mp is not None else ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
        )
    if lights_changed:
        sync_vmf_live_lights_3d(canvas, backend, norm_sel_ids, update_canvas=False)
    if volumes_changed:
        canvas._pending_colored["scene_volumes"] = canvas._scene_volumes_to_colored(backend, norm_layers)

    # Mark shadow map dirty ONLY when shadow-casting geometry or sun lighting actually changed.
    if not base_rebuilt and (disp_changed or props_changed or mprefabs_changed or vg_changed or atm_changed):
        canvas._shadow_map.mark_dirty()

    canvas._scene_overlay_key = cur_key

    if base_rebuilt:
        sky_boxes = [(v.bounds_min, v.bounds_max) for v in backend.inspection_volumes() if v.category == "skybox"]
        if not sky_boxes:
            sky_boxes = [((b.min_x, b.min_y, b.min_z), (b.max_x, b.max_y, b.max_z))]
        canvas._pending_skybox_bounds_mesh = build_skybox_bounds_mesh(sky_boxes)
        canvas._pending_skybox_bounds_dirty = True
    if reset_camera:
        hf = backend.surface.primary_heightfield
        target_z = float(np.median(hf.values)) if hf.values.size > 0 else float(b.center_z)
        span_z = max(0.0, float(b.max_z - b.min_z))
        canvas.camera.set_target(b.center_x, b.center_y, target_z)
        canvas.camera.distance_hu = min(
            canvas.camera.MAX_DISTANCE_HU,
            max(2048.0, max(b.width_hu, b.height_hu, span_z * 1.6) * 0.90),
        )
        canvas.camera.pitch_deg = 38.0
        canvas.camera.yaw_deg = -45.0

    needs_redraw = (
        base_rebuilt
        or reset_camera
        or disp_changed
        or atm_changed
        or props_changed
        or mprefabs_changed
        or zones_changed
        or lights_changed
        or volumes_changed
    )
    if needs_redraw:
        canvas._mark_dirty_and_update()


def apply_vmf_selected_refs_3d(canvas: Any, refs: tuple[VmfSelectionRef, ...]) -> None:
    """Apply authoritative ``SceneController.selected_refs`` onto 3D *canvas*."""
    norm = tuple(refs)
    old_mp = next((r.item_id for r in getattr(canvas, "_selected_vmf_refs", ()) if r.kind == "mprefab"), None)
    canvas._selected_vmf_refs = norm
    ent_ids = tuple(r.item_id for r in norm if r.kind == "entity")
    canvas._selected_scene_object_ids = ent_ids
    canvas._selected_scene_object_id = ent_ids[0] if ent_ids else None
    new_mp = next((r.item_id for r in norm if r.kind == "mprefab"), None)
    if new_mp != old_mp and getattr(canvas, "_scene_backend", None) is not None:
        canvas.refresh_mprefab_render()
    brush_renderer = getattr(canvas, "_brush_renderer", None)
    if brush_renderer is not None:
        brush_renderer.invalidate()


__all__ = [
    "SceneOverlaySyncKey",
    "apply_vmf_selected_refs_3d",
    "build_scene_overlay_sync_key",
    "sync_canvas_scene_backend_3d",
]
