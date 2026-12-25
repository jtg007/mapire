"""Source-layer Pre-Compile Limit Auditor & Asset/Bounds Collector for VMF scenes (VMF 2b).

Runs off the Qt main thread (invoked via :class:`source.vmf_scene_io_service.VmfSceneIoService`):
- Parses the read-only base VMF under ``c_numeric_locale()`` for exact brush, brush-side,
  displacement, Power-4, ``sky_camera``, entity, and material inventories.
- Layers current non-destructive overlay edits (entity overrides, added entities, procedural
  zones, block volumes, routes, and ``world_overrides``).
- Resolves ``.mdl`` existence + bounding boxes via :class:`ModelBoundsResolver` and ``.vmt``
  material existence across map folder -> companion ``.bsp`` pakfile -> Empires/HL2 VPKs.
- Delegates all rule evaluation & prop optimization planning to pure
  :func:`core.scene.vmf_audit.evaluate_vmf_audit`.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from core.map_zones import decompose_polygon_to_convex_2d, map_zone_spec
from core.scene.vmf_atmosphere import resolve_vmf_atmosphere
from core.scene.vmf_materials import build_face_material_override_maps
from core.scene.vmf_structures import build_vmf_structure_geometry
from core.scene.vmf_audit import (
    SkyCameraFogSnapshot,
    VmfAuditInput,
    VmfAuditReport,
    evaluate_vmf_audit,
    normalize_asset_path,
)
from core.scene.vmf_backend import VmfOverlaySceneBackend

from ..game_paths import find_empires_game_dir
from .asset_bounds import ModelBoundsResolver, _discover_companion_bsp, _discover_map_asset_dirs
from .exporter import parse_vmf_file
from .vmf_preview_assets import _TieredAssetReader

# Hammer / VBSP built-in tool materials that never need loose custom VMT checks when game_dir is absent
_TOOLS_PREFIX = "tools/"
_STATELESS_TERRAIN_MAT_RE = re.compile(
    r"^terrain_generator/(?:skyboxfade_[0-9a-f]{6}|cloud_abyss_sea_l[0-3]_[0-9a-f]{6}|"
    r"canyon_mist_card_[0-9a-f]{6}|water_(?:skybox_)?(?:tropical|lake|ocean)_[0-9a-f]{6})$"
)
_VMT_DECAL_ONE_RE = re.compile(r'["\']?\$decal["\']?\s+["\']?1(?:\.0+)?["\']?', re.IGNORECASE)
_VMT_ENVMAP_RE = re.compile(r'["\']?\$envmap["\']?\s+["\']?[^\s"\'}]+', re.IGNORECASE)


def _strip_vmt_comments(vmt_text: str) -> str:
    return "\n".join(line.split("//", 1)[0] for line in vmt_text.splitlines())


def _overlay_vmt_missing_decal_flag(vmt_text: str) -> tuple[bool, bool]:
    """Return ``(missing_decal_1, has_envmap)`` for an ``info_overlay`` VMT."""
    body = _strip_vmt_comments(vmt_text)
    has_decal = bool(_VMT_DECAL_ONE_RE.search(body))
    has_envmap = bool(_VMT_ENVMAP_RE.search(body))
    return (not has_decal), has_envmap


def _safe_float_opt(raw: str | None) -> float | None:
    if raw is None or not str(raw).strip():
        return None
    try:
        return float(str(raw).strip())
    except ValueError:
        return None


def _entity_id_int(ent: object) -> int | None:
    try:
        return int(ent.id)  # type: ignore[attr-defined]
    except (TypeError, ValueError, AttributeError):
        return None


def _normalize_vmt_name(mat_name: str) -> str:
    norm = normalize_asset_path(mat_name)
    if norm.startswith("materials/"):
        norm = norm[len("materials/") :]
    if norm.endswith(".vmt"):
        norm = norm[:-4]
    return norm


def audit_vmf_scene(
    backend: VmfOverlaySceneBackend,
    *,
    game_dir: str | Path | None = None,
    bsp_path: str | Path | None = None,
    use_disk_cache: bool = True,
) -> VmfAuditReport:
    """Audit ``backend`` (read-only base VMF + active overlay) against Source/Empires limits."""

    base = backend.base_data
    overlay = backend.overlay
    vmf_path = Path(base.source_vmf_path) if base.source_vmf_path else None
    gd = Path(game_dir) if game_dir is not None else find_empires_game_dir()
    if gd is not None and not gd.is_dir():
        gd = None
    bsp_p = Path(bsp_path) if bsp_path is not None else (Path(base.bsp_path) if base.bsp_path else None)
    if bsp_p is None and vmf_path is not None:
        bsp_p = _discover_companion_bsp(vmf_path, gd)
    if bsp_p is not None and not bsp_p.is_file():
        bsp_p = None

    deleted_ids = overlay.deleted_hammer_ids()
    brushes = 0
    brush_sides = 0
    displacements = 0
    disp_powers: Counter[int] = Counter()
    all_entity_classnames: list[str] = []
    sky_cameras: list[SkyCameraFogSnapshot] = []
    referenced_materials: set[str] = set()

    global_mat_map, side_mat_map = build_face_material_override_maps(overlay.face_material_overrides)

    if vmf_path is not None and vmf_path.is_file():
        vmf = parse_vmf_file(vmf_path)
        for solid in vmf.brushes:
            brushes += 1
            brush_sides += len(solid.sides)
            for side in solid.sides:
                mat = _normalize_vmt_name(str(side.mat or ""))
                try:
                    sid_i = int(side.id)
                except (TypeError, ValueError):
                    sid_i = -1
                eff_mat = side_mat_map.get(sid_i) or global_mat_map.get(mat, mat)
                if eff_mat:
                    referenced_materials.add(eff_mat)
                if side.is_disp:
                    displacements += 1
                    disp_powers[int(side.disp_power)] += 1

        for ent in vmf.entities:
            hid = _entity_id_int(ent)
            if hid is not None and hid in deleted_ids:
                continue
            cls_name = str(ent.get("classname", "")).strip()
            all_entity_classnames.append(cls_name)
            for solid in ent.solids:
                brushes += 1
                brush_sides += len(solid.sides)
                for side in solid.sides:
                    mat = _normalize_vmt_name(str(side.mat or ""))
                    try:
                        sid_i = int(side.id)
                    except (TypeError, ValueError):
                        sid_i = -1
                    eff_mat = side_mat_map.get(sid_i) or global_mat_map.get(mat, mat)
                    if eff_mat:
                        referenced_materials.add(eff_mat)
                    if side.is_disp:
                        displacements += 1
                        disp_powers[int(side.disp_power)] += 1

            if cls_name.lower() == "sky_camera":
                scale = _safe_float_opt(str(ent.get("scale", "16"))) or 16.0
                fog_en = str(ent.get("fogenable", "0")).strip() not in ("", "0")
                sky_cameras.append(
                    SkyCameraFogSnapshot(
                        hammer_id=hid,
                        scale=scale,
                        fogenable=fog_en,
                        fogcolor=str(ent.get("fogcolor", "")).strip(),
                        fogstart=_safe_float_opt(str(ent.get("fogstart", ""))),
                        fogend=_safe_float_opt(str(ent.get("fogend", ""))),
                        fogmaxdensity=_safe_float_opt(str(ent.get("fogmaxdensity", ""))),
                    )
                )
    else:
        # Fallback when running against a synthetic in-memory VmfOverlaySceneBackend without a VMF file on disk
        st = base.stats
        brushes = int(st.world_brushes + st.detail_brushes)
        brush_sides = brushes * 6
        displacements = int(st.displacements)
        disp_powers.update(dict(st.displacement_powers))
        for obj in backend.objects.active_objects():
            if obj.origin_layer in ("base", "override"):
                all_entity_classnames.append(obj.classname)
        if base.mesh is not None:
            for m in base.mesh.material_names:
                norm_m = _normalize_vmt_name(m)
                if norm_m:
                    referenced_materials.add(norm_m)

    # Include non-destructive overlay additions in pre-compile counts & material inventory
    overlay_info_overlay_mats: set[str] = set()
    overlay_sky_cameras: list[SkyCameraFogSnapshot] = []
    for added in overlay.added_entities:
        all_entity_classnames.append(added.classname)
        cls_l = added.classname.strip().lower()
        kv_ci = {str(k).strip().lower(): str(v).strip() for k, v in added.keyvalues}
        if cls_l == "info_overlay":
            ov_mat = _normalize_vmt_name(kv_ci.get("material", ""))
            if ov_mat:
                referenced_materials.add(ov_mat)
                overlay_info_overlay_mats.add(ov_mat)
        elif cls_l == "sky_camera":
            overlay_sky_cameras.append(
                SkyCameraFogSnapshot(
                    hammer_id=None,
                    scale=_safe_float_opt(kv_ci.get("scale", "16")) or 16.0,
                    fogenable=kv_ci.get("fogenable", "0") not in ("", "0"),
                    fogcolor=kv_ci.get("fogcolor", ""),
                    fogstart=_safe_float_opt(kv_ci.get("fogstart", "")),
                    fogend=_safe_float_opt(kv_ci.get("fogend", "")),
                    fogmaxdensity=_safe_float_opt(kv_ci.get("fogmaxdensity", "")),
                )
            )
    if overlay_sky_cameras:
        # Mirror exporter.py: overlay sky_camera replaces base-VMF sky_camera cleanly.
        sky_cameras = list(overlay_sky_cameras)
    for cb in overlay.convex_brushes:
        brushes += 1
        brush_sides += cb.face_count
        if cb.target_class != "worldspawn":
            all_entity_classnames.append(cb.target_class)
        for face in cb.faces:
            cb_mat = _normalize_vmt_name(face.material)
            if cb_mat:
                referenced_materials.add(cb_mat)
    for proc_obj in backend.evaluated_procedural_objects():
        all_entity_classnames.append(proc_obj.classname)
    for bvol in overlay.block_volumes():
        spec = map_zone_spec(bvol.resolved_zone_kind)
        if bvol.points_xy and len(bvol.points_xy) >= 3:
            rings = decompose_polygon_to_convex_2d(bvol.points_xy)
            n_solids = max(1, len(rings))
            n_sides = sum(len(r) + 2 for r in rings) if rings else 6
        else:
            n_solids = 1
            n_sides = 6
        brushes += n_solids
        brush_sides += n_sides
        if not spec.is_world_clip and spec.classname:
            all_entity_classnames.append(spec.classname)
    for route in overlay.routes:
        if route.add_decal and len(route.points) >= 2:
            all_entity_classnames.append("info_overlay")
    for vh in overlay.vis_helper_volumes:
        brushes += 1
        brush_sides += 6
        if vh.kind == "func_viscluster":
            all_entity_classnames.append("func_viscluster")
    for st_item in overlay.structures():
        geom = build_vmf_structure_geometry(st_item)
        brushes += len(geom.prisms)
        brush_sides += len(geom.prisms) * 6
        all_entity_classnames.append("func_detail")
        if st_item.include_accent_props:
            for _anchor in geom.prop_anchors:
                all_entity_classnames.append("prop_static")
                all_entity_classnames.append("info_lighting")
    for _inst in overlay.prefab_instance_items():
        all_entity_classnames.append("func_instance")

    active_objects = backend.objects.active_objects()
    has_asset_sources = bool(gd is not None or bsp_p is not None or _discover_map_asset_dirs(vmf_path))

    bounds_by_model: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}
    missing_models: list[str] = []
    missing_materials: list[str] = []
    non_decal_overlay_materials: list[str] = []

    bounds_resolver = ModelBoundsResolver(
        vmf_path=vmf_path,
        bsp_path=bsp_p,
        game_dir=gd,
        use_disk_cache=use_disk_cache,
    )
    asset_reader = _TieredAssetReader(vmf_path, bsp_p, gd) if has_asset_sources else None
    try:
        unique_models = sorted(
            {
                normalize_asset_path(obj.model)
                for obj in active_objects
                if obj.model and not obj.model.startswith("*") and normalize_asset_path(obj.model).endswith(".mdl")
            }
        )
        for mdl in unique_models:
            res = bounds_resolver.resolve(mdl)
            if not res.is_fallback:
                bounds_by_model[mdl] = (res.bounds_min, res.bounds_max)
            elif has_asset_sources:
                missing_models.append(mdl)

        if asset_reader is not None:
            for mat in sorted(referenced_materials):
                if (
                    not mat
                    or mat.startswith(_TOOLS_PREFIX)
                    or mat in ("(default)", "nodraw")
                    or _STATELESS_TERRAIN_MAT_RE.match(mat)
                ):
                    continue
                raw_vmt = asset_reader.read(f"materials/{mat}.vmt")
                if raw_vmt is None:
                    missing_materials.append(mat)
                elif mat in overlay_info_overlay_mats:
                    missing_decal, has_envmap = _overlay_vmt_missing_decal_flag(
                        raw_vmt.decode("utf-8", errors="replace")
                    )
                    if missing_decal:
                        tag = f"{mat} ($envmap)" if has_envmap else mat
                        non_decal_overlay_materials.append(tag)
    finally:
        bounds_resolver.close()
        if asset_reader is not None:
            asset_reader.close()

    atmosphere = resolve_vmf_atmosphere(backend)
    return evaluate_vmf_audit(
        VmfAuditInput(
            scene_name=backend.scene_name,
            brushes=brushes,
            brush_sides=brush_sides,
            displacements=displacements,
            displacement_powers=tuple(sorted(disp_powers.items())),
            all_entity_classnames=tuple(all_entity_classnames),
            active_objects=active_objects,
            atmosphere=atmosphere,
            sky_cameras=tuple(sky_cameras),
            missing_models=tuple(missing_models),
            missing_materials=tuple(missing_materials),
            non_decal_overlay_materials=tuple(non_decal_overlay_materials),
            bounds_by_model=bounds_by_model,
            asset_check_available=has_asset_sources,
        )
    )


__all__ = ["audit_vmf_scene"]
