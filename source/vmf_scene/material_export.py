"""Source-layer VMF material inventory (``MaterialCatalog``) & non-destructive face export (VMF 5a/5b).

Runs off the Qt main thread when invoked through :class:`source.vmf_scene_io_service.VmfSceneIoService`:
- Inventories every brush and displacement face material in the read-only base VMF with exact
  face counts and ``OK`` / ``MISSING`` / ``MISSING VTF`` / ``Tool`` status via
  :class:`source.material_catalog.MaterialCatalog` plus companion ``.bsp`` pakfile & loose map folders.
- Applies ``face_material_overrides`` (global find-and-replace and per-``side_id``) and
  ``face_lightmap_overrides`` (adaptive displacement ``lightmapscale``) deterministically on VMF
  merge export under ``c_numeric_locale()``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from srctools import VMF, UVAxis

from core.scene.vmf_backend import VmfOverlaySceneBackend
from core.scene.vmf_lightmap_opt import FaceLightmapOverride
from core.scene.vmf_materials import (
    FaceMaterialOverride,
    MaterialCheckStatus,
    VmfMaterialInventory,
    VmfMaterialUsageEntry,
    apply_uv_override_to_axes,
    build_face_material_override_maps,
    normalize_vmf_material,
    summarize_mesh_material_samples,
)

from ..game_paths import find_empires_game_dir
from ..material_catalog import (
    MaterialCatalog,
    MaterialCatalogError,
    vmt_shader,
    vmt_texture_references,
)
from .asset_bounds import _discover_companion_bsp, _discover_map_asset_dirs
from .srctools_adapter import iter_vmf_solids
from .vmf_preview_assets import _TieredAssetReader

_TOOLS_PREFIX = "tools/"


@dataclass(frozen=True)
class FaceMaterialExportSummary:
    """Counts returned after applying ``face_material_overrides`` to an exported ``srctools.VMF``."""

    global_faces_changed: int = 0
    side_faces_changed: int = 0
    skipped_orphaned_side_ids: tuple[int, ...] = ()

    @property
    def total_faces_changed(self) -> int:
        return self.global_faces_changed + self.side_faces_changed


@dataclass(frozen=True)
class FaceLightmapExportSummary:
    """Counts returned after applying ``face_lightmap_overrides`` to an exported ``srctools.VMF``."""

    sides_changed: int = 0
    skipped_orphaned_side_ids: tuple[int, ...] = ()


def _side_id_int(side: object) -> int | None:
    try:
        return int(side.id)  # type: ignore[attr-defined]
    except (TypeError, ValueError, AttributeError):
        return None


def _open_material_catalog(game_dir: Path | None) -> MaterialCatalog | None:
    if game_dir is None or not game_dir.is_dir():
        return None
    try:
        return MaterialCatalog(game_dir)
    except MaterialCatalogError:
        return None


def _check_material_status(
    mat_name: str,
    catalog: MaterialCatalog | None,
    reader: _TieredAssetReader | None,
) -> tuple[MaterialCheckStatus, str | None, tuple[str, ...]]:
    """Classify one material via companion BSP/loose map folders and :class:`MaterialCatalog`."""
    if not mat_name or mat_name.startswith(_TOOLS_PREFIX) or mat_name in ("(default)", "nodraw"):
        return ("tool", None, ())
    if catalog is None and reader is None:
        return ("unchecked", None, ())

    # 1) Check tiered reader first (map loose folder -> companion BSP pakfile -> Empires/HL2 VPKs)
    raw_vmt = reader.read(f"materials/{mat_name}.vmt") if reader is not None else None
    if raw_vmt is not None:
        text = raw_vmt.decode("latin-1", errors="replace")
        shader = vmt_shader(text)
        textures = vmt_texture_references(text)
        missing_tex: list[str] = []
        for tex in textures:
            tex_rel = f"materials/{tex}.vtf"
            exists = False
            if reader is not None and reader.read(tex_rel) is not None:
                exists = True
            elif catalog is not None and catalog.read_file(tex_rel) is not None:
                exists = True
            if not exists:
                missing_tex.append(tex)
        if missing_tex:
            return ("missing_textures", shader, tuple(missing_tex))
        return ("ok", shader, ())

    # 2) Direct MaterialCatalog fallback (covers VPK directories directly)
    if catalog is not None:
        chk = catalog.check(mat_name)
        if not chk.exists:
            return ("missing", None, ())
        if chk.missing_textures:
            return ("missing_textures", chk.shader, chk.missing_textures)
        return ("ok", chk.shader, ())

    return ("missing", None, ())


def collect_vmf_material_inventory(
    backend: VmfOverlaySceneBackend,
    *,
    game_dir: str | Path | None = None,
    bsp_path: str | Path | None = None,
    include_catalog_candidates: bool = True,
) -> VmfMaterialInventory:
    """Inventory all brush & displacement face materials in ``backend`` with ``MaterialCatalog`` status."""
    from .exporter import parse_vmf_file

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

    mesh_samples = summarize_mesh_material_samples(backend)
    brush_counts: Counter[str] = Counter()
    disp_counts: Counter[str] = Counter()
    sample_sids: dict[str, list[int]] = defaultdict(list)
    sample_pos: dict[str, tuple[float, float, float]] = {}
    side_base_mat: dict[int, str] = {}
    deleted_ent_ids = overlay.deleted_hammer_ids()

    if vmf_path is not None and vmf_path.is_file():
        vmf = parse_vmf_file(vmf_path)
        solids = list(vmf.brushes)
        for ent in vmf.entities:
            try:
                eid = int(ent.id)
            except (TypeError, ValueError):
                eid = -1
            if eid in deleted_ent_ids:
                continue
            solids.extend(ent.solids)

        for solid in solids:
            for side in solid.sides:
                mat = normalize_vmf_material(str(side.mat or ""))
                if not mat:
                    continue
                sid = _side_id_int(side)
                if getattr(side, "is_disp", False):
                    disp_counts[mat] += 1
                else:
                    brush_counts[mat] += 1
                if sid is not None:
                    side_base_mat[sid] = mat
                    if len(sample_sids[mat]) < 12:
                        sample_sids[mat].append(sid)
                if mat not in sample_pos and side.planes:
                    pts = [(float(v.x), float(v.y), float(v.z)) for v in side.planes]
                    if pts:
                        sample_pos[mat] = (
                            sum(p[0] for p in pts) / len(pts),
                            sum(p[1] for p in pts) / len(pts),
                            sum(p[2] for p in pts) / len(pts),
                        )
    else:
        for mname, (b_cnt, d_cnt, sids, pos) in mesh_samples.items():
            brush_counts[mname] = b_cnt
            disp_counts[mname] = d_cnt
            sample_sids[mname] = list(sids)
            for sid in sids:
                side_base_mat[sid] = mname
            if pos is not None:
                sample_pos[mname] = pos

    # Prefer mesh centroids where available (they reflect actual rendered/sculpted surfaces)
    for mname, (_b, _d, sids, pos) in mesh_samples.items():
        if pos is not None:
            sample_pos[mname] = pos
        if not sample_sids[mname] and sids:
            sample_sids[mname] = list(sids)

    global_map, side_map = build_face_material_override_maps(overlay.face_material_overrides)
    side_ov_counts_by_base: Counter[str] = Counter()
    for ov in overlay.face_material_overrides:
        if ov.scope == "side" and ov.side_id is not None:
            bmat = side_base_mat.get(ov.side_id) or ov.source_material
            if bmat:
                side_ov_counts_by_base[bmat] += 1

    has_sources = bool(gd is not None or bsp_p is not None or _discover_map_asset_dirs(vmf_path))
    catalog = _open_material_catalog(gd)
    reader = _TieredAssetReader(vmf_path, bsp_p, gd) if has_sources else None
    try:
        all_mats = sorted(set(brush_counts.keys()) | set(disp_counts.keys()))
        entries: list[VmfMaterialUsageEntry] = []
        total_faces = 0
        for mat in all_mats:
            bc = int(brush_counts.get(mat, 0))
            dc = int(disp_counts.get(mat, 0))
            fc = bc + dc
            total_faces += fc
            status, shader, missing_tex = _check_material_status(mat, catalog, reader)
            entries.append(
                VmfMaterialUsageEntry(
                    material=mat,
                    face_count=fc,
                    brush_face_count=bc,
                    displacement_face_count=dc,
                    status=status,
                    shader=shader,
                    missing_textures=missing_tex,
                    sample_side_ids=tuple(sorted(set(sample_sids.get(mat, ())))[:12]),
                    sample_position=sample_pos.get(mat),
                    overridden_to=global_map.get(mat),
                    side_override_count=int(side_ov_counts_by_base.get(mat, 0)),
                )
            )

        # Sort missing/broken materials first, then descending face count, then name
        status_rank = {"missing": 0, "missing_textures": 1, "ok": 2, "unchecked": 3, "tool": 4}
        entries.sort(key=lambda e: (status_rank.get(e.status, 9), -e.face_count, e.material))

        catalog_candidates: list[str] = []
        if include_catalog_candidates:
            seen_cand: set[str] = set()
            for e in entries:
                if e.status == "ok" and not e.material.startswith(_TOOLS_PREFIX):
                    seen_cand.add(e.material)
            if catalog is not None:
                try:
                    for item in catalog.list_usable_materials(include_decals=True, complete_only=True):
                        seen_cand.add(item.name)
                except Exception:
                    pass
            catalog_candidates = sorted(seen_cand)
    finally:
        if reader is not None:
            reader.close()

    return VmfMaterialInventory(
        scene_name=backend.scene_name,
        entries=tuple(entries),
        total_faces=total_faces,
        available_catalog_materials=tuple(catalog_candidates),
        catalog_available=has_sources,
    )


def apply_face_material_overrides_to_vmf(
    vmf: VMF,
    overrides: Sequence[FaceMaterialOverride],
) -> FaceMaterialExportSummary:
    """Apply global and per-``side_id`` material & face-UV overrides deterministically onto *vmf*."""
    if not overrides:
        return FaceMaterialExportSummary()
    global_map, side_map = build_face_material_override_maps(overrides)
    side_ov_map = {int(ov.side_id): ov for ov in overrides if ov.scope == "side" and ov.side_id is not None}
    if not global_map and not side_ov_map:
        return FaceMaterialExportSummary()

    global_changed = 0
    side_changed = 0
    seen_side_ids: set[int] = set()

    for solid in iter_vmf_solids(vmf):
        for side in solid.sides:
            sid = _side_id_int(side)
            if sid is not None:
                seen_side_ids.add(sid)
            orig_norm = normalize_vmf_material(str(side.mat or ""))
            if sid is not None and sid in side_ov_map:
                ov = side_ov_map[sid]
                changed_this = False
                if orig_norm != ov.target_material:
                    side.mat = ov.target_material
                    changed_this = True
                if ov.has_uv_override and getattr(side, "uaxis", None) is not None and getattr(side, "vaxis", None) is not None:
                    ua = side.uaxis
                    va = side.vaxis
                    nu, nu_off, nu_sc, nv, nv_off, nv_sc, rot_deg = apply_uv_override_to_axes(
                        (float(ua.x), float(ua.y), float(ua.z)),
                        float(ua.offset),
                        float(ua.scale),
                        (float(va.x), float(va.y), float(va.z)),
                        float(va.offset),
                        float(va.scale),
                        ov,
                    )
                    side.uaxis = UVAxis(nu[0], nu[1], nu[2], nu_off, nu_sc)
                    side.vaxis = UVAxis(nv[0], nv[1], nv[2], nv_off, nv_sc)
                    if hasattr(side, "ham_rot"):
                        side.ham_rot = float(rot_deg)
                    changed_this = True
                if changed_this:
                    side_changed += 1
                continue
            if orig_norm and orig_norm in global_map:
                target = global_map[orig_norm]
                if orig_norm != target:
                    side.mat = target
                    global_changed += 1

    orphans = tuple(sorted(sid for sid in side_ov_map.keys() if sid not in seen_side_ids))
    return FaceMaterialExportSummary(
        global_faces_changed=global_changed,
        side_faces_changed=side_changed,
        skipped_orphaned_side_ids=orphans,
    )


def apply_face_lightmap_overrides_to_vmf(
    vmf: VMF,
    overrides: Sequence[FaceLightmapOverride],
) -> FaceLightmapExportSummary:
    """Apply non-destructive displacement ``lightmapscale`` overrides onto *vmf* by ``side_id``."""
    if not overrides:
        return FaceLightmapExportSummary()
    by_sid = {int(ov.side_id): int(ov.lightmapscale) for ov in overrides}
    sides_changed = 0
    seen_sids: set[int] = set()

    for solid in iter_vmf_solids(vmf):
        for side in solid.sides:
            sid = _side_id_int(side)
            if sid is None or sid not in by_sid:
                continue
            seen_sids.add(sid)
            target_lm = by_sid[sid]
            cur_lm = int(getattr(side, "lightmap", 16) or 16)
            if cur_lm != target_lm:
                side.lightmap = target_lm
                sides_changed += 1

    orphans = tuple(sorted(sid for sid in by_sid.keys() if sid not in seen_sids))
    return FaceLightmapExportSummary(
        sides_changed=sides_changed,
        skipped_orphaned_side_ids=orphans,
    )


__all__ = [
    "FaceLightmapExportSummary",
    "FaceMaterialExportSummary",
    "apply_face_lightmap_overrides_to_vmf",
    "apply_face_material_overrides_to_vmf",
    "collect_vmf_material_inventory",
]
