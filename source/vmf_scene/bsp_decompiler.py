"""High-accuracy pure-Python Source Engine BSP → VMF decompiler.

Converts compiled Source BSP files (versions 19, 20, 21 — HL2 / SDK 2013 / Empires /
TF2 / CS:S / Portal) into clean, deterministic Hammer ``.vmf`` files ready to open in
Mapire's non-destructive VMF overlay mode (or Hammer / VBSP).
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import time

import numpy as np
from srctools import Output, Vec
from srctools.bsp import BSP, BSP_LUMPS, BModel, Brush, Face, TexInfo
from srctools.const import BSPContents, SurfFlags
from srctools.vmf import Entity, Side, Solid, VMF

from core.atomic_io import atomic_write_text

from ._locale import c_numeric_locale
from .bsp_geometry import (
    BspFaceSpatialIndex,
    ReconstructedBrush,
    aabbs_overlap,
    build_extruded_polygon_solid,
    collect_bmodel_brushes,
    group_touching_brushes,
    reconstruct_brush,
    texinfo_to_vmf_axes,
)
from .bsp_lumps import (
    BspMaterialResolver,
    HammerIdPool,
    build_displacement_solid,
    emit_cubemaps,
    emit_overlays,
    emit_static_props,
    extract_custom_bsp_pakfile_assets,
    parse_bsp_areaportals,
    parse_bsp_dispinfos,
    parse_bsp_occluders,
    parse_origin_vec,
)

# True CBaseTrigger-derived classes whose C++ Spawn() hides TOOLS/TOOLSTRIGGER via EF_NODRAW.
_TRIGGER_LIKE_CLASSES = frozenset(
    {
        "func_buyzone",
        "func_capturezone",
        "func_nobuild",
        "func_respawnroom",
        "game_zone_player",
    }
)

# Invisible brush volume entities (Empires restrict/cap zones, clip/smoke volumes, trigger_proximity)
# whose C++ entities do NOT hide TOOLS/TOOLSTRIGGER faces — they MUST keep TOOLS/TOOLSNODRAW or
# TOOLS/TOOLSINVISIBLE so VBSP emits 0 rendered faces (otherwise they render as giant solid orange blocks).
_NODRAW_VOLUME_CLASSES = frozenset(
    {
        "emp_cap_point",
        "emp_comm_restrict",
        "emp_eng_restrict",
        "emp_imp_restrict",
        "emp_infantry_restrict",
        "emp_mine_restrict",
        "emp_nf_restrict",
        "emp_no_build",
        "emp_vehicle_repair_brush",
        "emp_vehicle_restrict",
        "emp_vehicle_spawn_brush",
        "func_clip_vphysics",
        "func_smokevolume",
        "trigger_proximity",
    }
)

# Legacy mod-prefixed tool paths (e.g. COMMON/TOOLS/TOOLSNODRAW in older Empires BSPs) that do not
# exist in stock VPKs and cause VBSP missing-material warnings if left unnormalized.
_CANONICAL_TOOL_BY_BASENAME: dict[str, str] = {
    "toolsnodraw": "TOOLS/TOOLSNODRAW",
    "toolsinvisible": "TOOLS/TOOLSINVISIBLE",
    "toolsoccluder": "TOOLS/TOOLSOCCLUDER",
    "toolsareaportal": "TOOLS/TOOLSAREAPORTAL",
}

_NON_DETAIL_TOOL_BASENAMES = frozenset(
    {
        "toolsskybox",
        "toolsskybox2d",
        "toolsclip",
        "toolsplayerclip",
        "toolsnpcclip",
        "toolsblockbullets",
        "toolsinvisible",
        "toolsinvisibleladder",
        "toolshint",
        "toolsskip",
        "toolsareaportal",
        "toolsoccluder",
        "toolsblocklight",
        "toolsblocklos",
        "toolstrigger",
    }
)

_WORLDSPAWN_STRIP_KEYS = frozenset({"world_mins", "world_maxs"})


@dataclass(frozen=True)
class BspDecompileOptions:
    """Configuration toggles for Source BSP → VMF decompilation."""

    fix_cubemap_textures: bool = True
    restore_tool_materials: bool = True
    separate_func_detail: bool = True
    merge_touching_func_detail: bool = True
    include_displacements: bool = True
    include_static_props: bool = True
    include_overlays: bool = True
    include_cubemaps: bool = True
    include_areaportals_and_occluders: bool = True
    extract_pakfile_assets: bool = True


@dataclass(frozen=True)
class BspDecompileStats:
    """Summary counts emitted by :func:`decompile_bsp_to_vmf`."""

    bsp_version: int = 20
    map_revision: int = 0
    world_brushes: int = 0
    detail_brushes: int = 0
    detail_entities: int = 0
    entity_brushes: int = 0
    displacements: int = 0
    entities: int = 0
    static_props: int = 0
    overlays: int = 0
    cubemaps: int = 0
    areaportals: int = 0
    occluders: int = 0
    cubemap_materials_fixed: int = 0
    tool_materials_restored: int = 0
    pakfile_assets_extracted: int = 0
    elapsed_ms: float = 0.0


@dataclass(frozen=True)
class BspDecompileResult:
    """Immutable outcome of converting a compiled ``.bsp`` into a Hammer ``.vmf``."""

    source_bsp_path: Path
    output_vmf_path: Path
    stats: BspDecompileStats
    warnings: tuple[str, ...] = ()
    extracted_assets_dir: Path | None = None


def default_decompiled_vmf_path(
    bsp_path: str | Path,
    *,
    target_dir: str | Path | None = None,
) -> Path:
    """Return the canonical deterministic ``<map>_decompiled.vmf`` path for *bsp_path*."""
    src = Path(bsp_path)
    out_dir = Path(target_dir) if target_dir is not None else src.parent
    return out_dir / f"{src.stem}_decompiled.vmf"


def _mat_basename(mat: str) -> str:
    norm = mat.strip().replace("\\", "/").lower()
    return norm.rsplit("/", 1)[-1] if norm else ""


def _is_nodraw_material(mat: str | None) -> bool:
    return (not mat) or (_mat_basename(mat) == "toolsnodraw")


def _assign_solid_ids(solid: Solid, id_pool: HammerIdPool) -> None:
    solid.id = id_pool.alloc()
    for side in solid.sides:
        side.id = id_pool.alloc()


def _infer_tool_material_from_contents(contents: BSPContents, owner_classname: str) -> str | None:
    cls_l = owner_classname.strip().lower()
    if cls_l in _NODRAW_VOLUME_CLASSES:
        return None
    if cls_l.startswith("trigger_") or cls_l in _TRIGGER_LIKE_CLASSES:
        return "TOOLS/TOOLSTRIGGER"
    if BSPContents.AREAPORTAL in contents:
        return "TOOLS/TOOLSAREAPORTAL"
    if BSPContents.SOLID not in contents:
        if BSPContents.LADDER in contents:
            return "TOOLS/TOOLSINVISIBLELADDER"
        has_pclip = BSPContents.PLAYER_CLIP in contents
        has_nclip = BSPContents.NPC_CLIP in contents
        if has_pclip and has_nclip:
            return "TOOLS/TOOLSCLIP"
        if has_pclip:
            return "TOOLS/TOOLSPLAYERCLIP"
        if has_nclip:
            return "TOOLS/TOOLSNPCCLIP"
    return None


def _surf_flag_tool_fallback(flags: SurfFlags, *, owner_classname: str = "") -> str | None:
    if SurfFlags.HINT in flags:
        return "TOOLS/TOOLSHINT"
    if SurfFlags.SKIP in flags:
        return "TOOLS/TOOLSSKIP"
    if SurfFlags.SKYBOX_2D in flags:
        return "TOOLS/TOOLSSKYBOX2D"
    if SurfFlags.SKYBOX_3D in flags:
        return "TOOLS/TOOLSSKYBOX"
    cls_l = owner_classname.strip().lower()
    if SurfFlags.TRIGGER in flags and cls_l not in ("worldspawn", "func_detail") and cls_l not in _NODRAW_VOLUME_CLASSES:
        return "TOOLS/TOOLSTRIGGER"
    return None


def _is_worldspawn_detail_brush(brush: Brush, side_materials: list[str]) -> bool:
    c = brush.contents
    if BSPContents.DETAIL not in c:
        return False
    if (
        BSPContents.PLAYER_CLIP in c
        or BSPContents.NPC_CLIP in c
        or BSPContents.WATER in c
        or BSPContents.SLIME in c
        or BSPContents.AREAPORTAL in c
        or BSPContents.LADDER in c
    ):
        return False
    non_nodraw = [m for m in side_materials if not _is_nodraw_material(m)]
    if not non_nodraw:
        return False
    return not all(_mat_basename(m) in _NON_DETAIL_TOOL_BASENAMES for m in non_nodraw)


def _is_occluder_brush(brush: Brush) -> bool:
    return any(
        (not side.is_bevel_plane) and side.texinfo is not None and _mat_basename(side.texinfo.mat) == "toolsoccluder"
        for side in brush.sides
    )


def _build_vmf_solid_from_brush(
    vmf: VMF,
    rec: ReconstructedBrush,
    *,
    owner_classname: str,
    origin_offset: tuple[float, float, float],
    mat_resolver: BspMaterialResolver,
    face_index: BspFaceSpatialIndex,
    id_pool: HammerIdPool,
    face_id_to_vmf_side: dict[int, int],
    restore_tool_materials: bool,
    force_material: str | None = None,
) -> tuple[Solid, list[str], int]:
    """Convert one :class:`ReconstructedBrush` into a ``srctools.vmf.Solid``."""
    inferred_tool = _infer_tool_material_from_contents(rec.brush.contents, owner_classname)
    raw_mats: list[str] = []
    matched_per_face: list[list[tuple[int, Face]]] = []
    effective_texinfos: list[TexInfo | None] = []
    smoothing_per_face: list[int] = []

    for f_rec in rec.faces:
        ti = f_rec.brush_side.texinfo
        matches = [] if inferred_tool is not None else face_index.match_brush_face(f_rec, origin_offset=origin_offset)
        matched_per_face.append(matches)
        sm_group = next((int(bf.smoothing_groups) for _, bf in matches if bf.smoothing_groups), 0)
        smoothing_per_face.append(sm_group)

        eff_ti = ti
        mat = mat_resolver.resolve(ti.mat) if ti is not None else "TOOLS/TOOLSNODRAW"
        if ti is None and matches:
            for _fidx, bface in matches:
                if bface.texinfo is not None:
                    cand_mat = mat_resolver.resolve(bface.texinfo.mat)
                    if not _is_nodraw_material(cand_mat):
                        eff_ti = bface.texinfo
                        mat = cand_mat
                        break
        elif _is_nodraw_material(mat) and ti is not None:
            flag_mat = _surf_flag_tool_fallback(ti.flags, owner_classname=owner_classname)
            if flag_mat is not None:
                mat = flag_mat

        effective_texinfos.append(eff_ti)
        base_l = _mat_basename(mat)
        if base_l == "toolsoccluder" or (
            mat.replace("\\", "/").lower().startswith("common/tools/") and base_l in _CANONICAL_TOOL_BY_BASENAME
        ):
            mat = _CANONICAL_TOOL_BY_BASENAME[base_l]
        raw_mats.append(mat)

    restored_tools = 0
    if force_material is not None:
        final_mats = [force_material for _ in raw_mats]
    elif restore_tool_materials and inferred_tool is not None and all(_is_nodraw_material(m) for m in raw_mats):
        final_mats = [inferred_tool for _ in raw_mats]
        restored_tools = 1
    else:
        final_mats = raw_mats

    sides: list[Side] = []
    for idx, f_rec in enumerate(rec.faces):
        uaxis, vaxis, lm_scale = texinfo_to_vmf_axes(effective_texinfos[idx], f_rec.normal_out, origin_offset=origin_offset)
        side_id = id_pool.alloc()
        side = Side(
            vmf,
            [Vec(p[0], p[1], p[2]) for p in f_rec.plane_triplet_cw],
            des_id=side_id,
            lightmap=lm_scale,
            smoothing=smoothing_per_face[idx],
            mat=final_mats[idx],
            uaxis=uaxis,
            vaxis=vaxis,
        )
        side.id = side_id
        sides.append(side)
        for bsp_fidx, _bface in matched_per_face[idx]:
            face_id_to_vmf_side.setdefault(bsp_fidx, side_id)

    solid = Solid(vmf, id=id_pool.alloc(), sides=sides)
    return solid, final_mats, restored_tools


def _build_extruded_bmodel_solids(
    vmf: VMF,
    bmodel: BModel,
    *,
    origin_offset: tuple[float, float, float],
    mat_resolver: BspMaterialResolver,
    id_pool: HammerIdPool,
    face_id_to_vmf_side: dict[int, int],
    bsp_face_to_index: dict[int, int],
) -> list[Solid]:
    offset = np.asarray(origin_offset, dtype=np.float64)
    solids: list[Solid] = []
    for face in bmodel.faces:
        if len(face.edges) < 3 or getattr(face, "_dispinfo_ind", -1) >= 0:
            continue
        pts = np.array([[float(e.a.x), float(e.a.y), float(e.a.z)] for e in face.edges], dtype=np.float64) + offset
        pn = face.plane.normal
        n_out = np.array([float(pn.x), float(pn.y), float(pn.z)], dtype=np.float64)
        mat = mat_resolver.resolve(face.texinfo.mat) if face.texinfo is not None else "TOOLS/TOOLSNODRAW"
        uaxis, vaxis, lm_scale = texinfo_to_vmf_axes(face.texinfo, n_out, origin_offset=origin_offset)
        built = build_extruded_polygon_solid(
            vmf,
            pts,
            n_out,
            front_material=mat,
            back_material="TOOLS/TOOLSNODRAW",
            uaxis=uaxis,
            vaxis=vaxis,
            lightmap=lm_scale,
            smoothing=int(face.smoothing_groups or 0),
        )
        if built is None:
            continue
        solid, front_side = built
        _assign_solid_ids(solid, id_pool)
        solids.append(solid)
        fidx = bsp_face_to_index.get(id(face))
        if fidx is not None:
            face_id_to_vmf_side.setdefault(fidx, int(front_side.id))
    return solids


def _copy_entity_to_vmf(
    vmf: VMF,
    src_ent: Entity,
    id_pool: HammerIdPool,
    *,
    strip_keys: frozenset[str] = frozenset(),
    force_comma_sep: bool = True,
) -> Entity:
    raw_hid = str(src_ent.get("hammerid", "")).strip()
    desired_id = int(raw_hid) if raw_hid.isdigit() else None
    ent = vmf.create_ent(classname=str(src_ent.get("classname", "info_null")))
    ent.id = id_pool.reserve(desired_id)
    for k, v in src_ent.items():
        kl = k.lower()
        if kl in ("classname", "hammerid") or kl in strip_keys:
            continue
        ent[k] = str(v)
    for out in src_ent.outputs:
        ent.add_out(
            Output(
                out=out.output,
                targ=out.target,
                inp=out.input,
                param=out.params,
                delay=out.delay,
                times=out.times,
                inst_out=out.inst_out,
                inst_in=out.inst_in,
                comma_sep=True if force_comma_sep else bool(out.comma_sep),
            )
        )
    return ent


def decompile_bsp_to_vmf(
    bsp_path: str | Path,
    output_vmf_path: str | Path | None = None,
    *,
    options: BspDecompileOptions | None = None,
) -> BspDecompileResult:
    """Decompile a compiled Source ``.bsp`` into a high-accuracy Hammer ``.vmf`` file.

    Never modifies the input ``.bsp``. Writes ``output_vmf_path`` atomically in UTF-8
    under ``c_numeric_locale()``.
    """
    t0 = time.perf_counter()
    opts = options if options is not None else BspDecompileOptions()
    src_path = Path(bsp_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"BSP file not found: {src_path}")

    out_path = Path(output_vmf_path) if output_vmf_path is not None else default_decompiled_vmf_path(src_path)
    if out_path.resolve() == src_path.resolve():
        raise ValueError("Output VMF path must not overwrite the source BSP file.")

    warnings: list[str] = []
    with c_numeric_locale():
        bsp = BSP(src_path)
        bsp_ver = int(bsp.version.value) if hasattr(bsp.version, "value") else int(bsp.version)
        # Source 2006/2007/SDK 2013 (BSP v<=20, including Empires) parse comma-separated entity I/O;
        # ESC (\x1b) delimiters were introduced in Portal 2/CS:GO (BSP v21+).
        force_comma_sep = bsp_ver <= 20
        vmf = VMF(map_version=int(bsp.map_revision or 0), preserve_ids=True)
        mat_resolver = BspMaterialResolver(bsp, fix_cubemap_textures=opts.fix_cubemap_textures)

        reserved_ids: set[int] = {1}
        for src_ent in bsp.ents.entities:
            raw_hid = str(src_ent.get("hammerid", "")).strip()
            if raw_hid.isdigit() and int(raw_hid) > 1:
                reserved_ids.add(int(raw_hid))
        id_pool = HammerIdPool(reserved_ids)

        ws_src = bsp.ents.spawn
        vmf.spawn.id = 1
        for k, v in ws_src.items():
            kl = k.lower()
            if kl in ("classname", "hammerid") or kl in _WORLDSPAWN_STRIP_KEYS:
                continue
            vmf.spawn[k] = str(v)
        vmf.spawn["mapversion"] = str(int(bsp.map_revision or 0))

        face_index = BspFaceSpatialIndex(bsp.faces)
        bsp_face_to_index: dict[int, int] = {id(f): i for i, f in enumerate(bsp.faces)}
        face_id_to_vmf_side: dict[int, int] = {}

        assigned_brush_ids: set[int] = set()
        ws_bmodel = bsp.bmodels.get(ws_src)
        ws_raw_brushes = collect_bmodel_brushes(ws_bmodel.node) if ws_bmodel is not None else []
        for b in ws_raw_brushes:
            assigned_brush_ids.add(id(b))

        bmodel_brushes_by_ent: dict[int, list[Brush]] = {}
        for src_ent, bm in bsp.bmodels.items():
            if src_ent is ws_src:
                continue
            brs = collect_bmodel_brushes(bm.node)
            bmodel_brushes_by_ent[id(src_ent)] = brs
            for b in brs:
                assigned_brush_ids.add(id(b))

        # Unassigned brushes (not referenced by any BSP visleaf in Model 0 or entity bmodels)
        # include compiler-stripped func_viscluster volumes (often TOOLS/TOOLSTRIGGER across open
        # skies and bases), CSG-pruned local-space entity sub-brushes, func_areaportal, and
        # func_occluder brushes. Only areaportal and occluder brushes are recovered here; dumping
        # other unassigned brushes into worldspawn would create solid orange TRIGGER walls/ceilings
        # and ghost brushes at (0, 0, 0).
        unassigned_areaportal: list[ReconstructedBrush] = []
        unassigned_occluder: list[ReconstructedBrush] = []
        for br in bsp.brushes:
            if id(br) in assigned_brush_ids:
                continue
            if BSPContents.AREAPORTAL in br.contents:
                rec = reconstruct_brush(br)
                if rec is not None:
                    unassigned_areaportal.append(rec)
            elif _is_occluder_brush(br):
                rec = reconstruct_brush(br)
                if rec is not None:
                    unassigned_occluder.append(rec)

        world_brush_count = 0
        detail_brushes_rec: list[ReconstructedBrush] = []
        detail_brush_count = 0
        detail_entity_count = 0
        tool_restored_count = 0
        skipped_brushes = 0

        for br in ws_raw_brushes:
            rec = reconstruct_brush(br)
            if rec is None:
                skipped_brushes += 1
                continue
            prelim_mats = [
                mat_resolver.resolve(fr.brush_side.texinfo.mat) if fr.brush_side.texinfo is not None else "TOOLS/TOOLSNODRAW"
                for fr in rec.faces
            ]
            if opts.separate_func_detail and _is_worldspawn_detail_brush(br, prelim_mats):
                detail_brushes_rec.append(rec)
                continue
            solid, _mats, restored = _build_vmf_solid_from_brush(
                vmf,
                rec,
                owner_classname="worldspawn",
                origin_offset=(0.0, 0.0, 0.0),
                mat_resolver=mat_resolver,
                face_index=face_index,
                id_pool=id_pool,
                face_id_to_vmf_side=face_id_to_vmf_side,
                restore_tool_materials=opts.restore_tool_materials,
            )
            tool_restored_count += restored
            vmf.add_brush(solid)
            world_brush_count += 1

        if detail_brushes_rec:
            groups = (
                group_touching_brushes(detail_brushes_rec)
                if opts.merge_touching_func_detail
                else [[r] for r in detail_brushes_rec]
            )
            for grp in groups:
                fd_ent = vmf.create_ent(classname="func_detail")
                fd_ent.id = id_pool.alloc()
                for rec in grp:
                    solid, _mats, restored = _build_vmf_solid_from_brush(
                        vmf,
                        rec,
                        owner_classname="func_detail",
                        origin_offset=(0.0, 0.0, 0.0),
                        mat_resolver=mat_resolver,
                        face_index=face_index,
                        id_pool=id_pool,
                        face_id_to_vmf_side=face_id_to_vmf_side,
                        restore_tool_materials=opts.restore_tool_materials,
                    )
                    tool_restored_count += restored
                    fd_ent.solids.append(solid)
                    detail_brush_count += 1
                detail_entity_count += 1

        disp_count = 0
        if opts.include_displacements:
            dispinfos = parse_bsp_dispinfos(bsp)
            disp_verts_raw = bsp.get_lump(BSP_LUMPS.DISP_VERTS)
            disp_tris_raw = bsp.get_lump(BSP_LUMPS.DISP_TRIS)
            disp_multi_raw = bsp.get_lump(BSP_LUMPS.DISP_MULTIBLEND)
            multi_cursor = 0
            n_faces = len(bsp.faces)
            for disp in dispinfos:
                has_mb = bool(disp_multi_raw) and bool(disp.min_tess & 0x40000000)
                mb_off = multi_cursor if has_mb else -1
                if has_mb:
                    multi_cursor += disp.size * disp.size
                if not (0 <= disp.map_face < n_faces):
                    continue
                face = bsp.faces[disp.map_face]
                mat = mat_resolver.resolve(face.texinfo.mat) if face.texinfo is not None else "TOOLS/TOOLSNODRAW"
                built = build_displacement_solid(
                    vmf,
                    disp,
                    face,
                    disp_verts_raw,
                    disp_tris_raw,
                    material_name=mat,
                    multiblend_raw=disp_multi_raw,
                    multiblend_offset=mb_off,
                )
                if built is None:
                    continue
                solid, top_side = built
                _assign_solid_ids(solid, id_pool)
                vmf.add_brush(solid)
                face_id_to_vmf_side[disp.map_face] = int(top_side.id)
                disp_count += 1

        ap_geoms = parse_bsp_areaportals(bsp) if opts.include_areaportals_and_occluders else {}
        occ_geoms = parse_bsp_occluders(bsp) if opts.include_areaportals_and_occluders else {}
        used_ap_brushes: set[int] = set()
        used_occ_brushes: set[int] = set()
        entity_brush_count = 0
        areaportal_count = 0
        occluder_count = 0

        for src_ent in bsp.ents.entities:
            cls_l = str(src_ent.get("classname", "")).strip().lower()
            if cls_l == "worldspawn":
                continue

            if cls_l in ("func_areaportal", "func_areaportalwindow"):
                if not opts.include_areaportals_and_occluders:
                    continue
                ent = _copy_entity_to_vmf(
                    vmf,
                    src_ent,
                    id_pool,
                    strip_keys=frozenset({"portalnumber", "portalversion", "model"}),
                    force_comma_sep=force_comma_sep,
                )
                raw_pnum = str(src_ent.get("portalnumber", "")).strip()
                pnum = int(raw_pnum) if raw_pnum.lstrip("-").isdigit() else -1
                ap_g = ap_geoms.get(pnum)
                attached = False
                if ap_g is not None:
                    for b_idx, rec in enumerate(unassigned_areaportal):
                        if b_idx in used_ap_brushes or not aabbs_overlap(ap_g.bmin, ap_g.bmax, rec.bmin, rec.bmax, pad=4.0):
                            continue
                        solid, _mats, restored = _build_vmf_solid_from_brush(
                            vmf,
                            rec,
                            owner_classname=cls_l,
                            origin_offset=(0.0, 0.0, 0.0),
                            mat_resolver=mat_resolver,
                            face_index=face_index,
                            id_pool=id_pool,
                            face_id_to_vmf_side=face_id_to_vmf_side,
                            restore_tool_materials=True,
                            force_material="TOOLS/TOOLSAREAPORTAL",
                        )
                        tool_restored_count += restored
                        ent.solids.append(solid)
                        used_ap_brushes.add(b_idx)
                        entity_brush_count += 1
                        attached = True
                    if not attached:
                        for poly, norm in zip(ap_g.polygons[:1], ap_g.plane_normals[:1]):
                            built = build_extruded_polygon_solid(
                                vmf, poly, norm, front_material="TOOLS/TOOLSAREAPORTAL", back_material="TOOLS/TOOLSAREAPORTAL"
                            )
                            if built is not None:
                                solid, _ = built
                                _assign_solid_ids(solid, id_pool)
                                ent.solids.append(solid)
                                entity_brush_count += 1
                                attached = True
                if attached:
                    areaportal_count += 1
                else:
                    vmf.remove_ent(ent)
                continue

            if cls_l == "func_occluder":
                if not opts.include_areaportals_and_occluders:
                    continue
                ent = _copy_entity_to_vmf(
                    vmf,
                    src_ent,
                    id_pool,
                    strip_keys=frozenset({"occludernumber", "model"}),
                    force_comma_sep=force_comma_sep,
                )
                raw_onum = str(src_ent.get("occludernumber", "")).strip()
                onum = int(raw_onum) if raw_onum.lstrip("-").isdigit() else -1
                occ_g = occ_geoms.get(onum)
                attached = False
                if occ_g is not None:
                    for b_idx, rec in enumerate(unassigned_occluder):
                        if b_idx in used_occ_brushes or not aabbs_overlap(occ_g.bmin, occ_g.bmax, rec.bmin, rec.bmax, pad=4.0):
                            continue
                        solid, _mats, restored = _build_vmf_solid_from_brush(
                            vmf,
                            rec,
                            owner_classname=cls_l,
                            origin_offset=(0.0, 0.0, 0.0),
                            mat_resolver=mat_resolver,
                            face_index=face_index,
                            id_pool=id_pool,
                            face_id_to_vmf_side=face_id_to_vmf_side,
                            restore_tool_materials=opts.restore_tool_materials,
                        )
                        tool_restored_count += restored
                        ent.solids.append(solid)
                        used_occ_brushes.add(b_idx)
                        entity_brush_count += 1
                        attached = True
                    if not attached:
                        for poly, norm in occ_g.polygons:
                            built = build_extruded_polygon_solid(
                                vmf, poly, norm, front_material="TOOLS/TOOLSOCCLUDER", back_material="TOOLS/TOOLSNODRAW"
                            )
                            if built is not None:
                                solid, _ = built
                                _assign_solid_ids(solid, id_pool)
                                ent.solids.append(solid)
                                entity_brush_count += 1
                                attached = True
                if attached:
                    occluder_count += 1
                else:
                    vmf.remove_ent(ent)
                continue

            bm = bsp.bmodels.get(src_ent)
            ent = _copy_entity_to_vmf(
                vmf,
                src_ent,
                id_pool,
                strip_keys=frozenset({"model"}) if bm is not None else frozenset(),
                force_comma_sep=force_comma_sep,
            )
            if bm is not None:
                e_ox, e_oy, e_oz = parse_origin_vec(str(src_ent.get("origin", "")))
                offset = (e_ox + float(bm.origin.x), e_oy + float(bm.origin.y), e_oz + float(bm.origin.z))
                ent_brushes = bmodel_brushes_by_ent.get(id(src_ent), [])
                if ent_brushes:
                    for br in ent_brushes:
                        rec = reconstruct_brush(br, origin_offset=offset)
                        if rec is None:
                            skipped_brushes += 1
                            continue
                        solid, _mats, restored = _build_vmf_solid_from_brush(
                            vmf,
                            rec,
                            owner_classname=cls_l,
                            origin_offset=offset,
                            mat_resolver=mat_resolver,
                            face_index=face_index,
                            id_pool=id_pool,
                            face_id_to_vmf_side=face_id_to_vmf_side,
                            restore_tool_materials=opts.restore_tool_materials,
                        )
                        tool_restored_count += restored
                        ent.solids.append(solid)
                        entity_brush_count += 1
                elif bm.faces:
                    extruded = _build_extruded_bmodel_solids(
                        vmf,
                        bm,
                        origin_offset=offset,
                        mat_resolver=mat_resolver,
                        id_pool=id_pool,
                        face_id_to_vmf_side=face_id_to_vmf_side,
                        bsp_face_to_index=bsp_face_to_index,
                    )
                    ent.solids.extend(extruded)
                    entity_brush_count += len(extruded)

        static_prop_count = emit_static_props(vmf, bsp.props, id_pool) if opts.include_static_props else 0
        overlay_count = (
            emit_overlays(
                vmf,
                bsp.overlays,
                mat_resolver=mat_resolver,
                face_id_to_vmf_side=face_id_to_vmf_side,
                id_pool=id_pool,
            )
            if opts.include_overlays
            else 0
        )
        cubemap_count = emit_cubemaps(vmf, bsp, id_pool) if opts.include_cubemaps else 0

        if skipped_brushes > 0:
            warnings.append(f"Skipped {skipped_brushes} degenerate BSP brush(es) with < 4 valid planes.")

        buf = io.StringIO()
        vmf.export(buf, inc_version=False)
        vmf_text = buf.getvalue()

    atomic_write_text(out_path, vmf_text, encoding="utf-8")

    extracted_dir: Path | None = None
    extracted_count = 0
    if opts.extract_pakfile_assets:
        extracted_dir = out_path.parent / f"{out_path.stem}_assets"
        extracted_count = extract_custom_bsp_pakfile_assets(bsp, extracted_dir)
        if extracted_count == 0:
            extracted_dir = None

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    stats = BspDecompileStats(
        bsp_version=bsp_ver,
        map_revision=int(bsp.map_revision or 0),
        world_brushes=world_brush_count,
        detail_brushes=detail_brush_count,
        detail_entities=detail_entity_count,
        entity_brushes=entity_brush_count,
        displacements=disp_count,
        entities=len(vmf.entities),
        static_props=static_prop_count,
        overlays=overlay_count,
        cubemaps=cubemap_count,
        areaportals=areaportal_count,
        occluders=occluder_count,
        cubemap_materials_fixed=mat_resolver.fixed_count,
        tool_materials_restored=tool_restored_count,
        pakfile_assets_extracted=extracted_count,
        elapsed_ms=elapsed_ms,
    )
    return BspDecompileResult(
        source_bsp_path=src_path.resolve(),
        output_vmf_path=out_path.resolve(),
        stats=stats,
        warnings=tuple(warnings),
        extracted_assets_dir=extracted_dir.resolve() if extracted_dir is not None else None,
    )


__all__ = [
    "BspDecompileOptions",
    "BspDecompileResult",
    "BspDecompileStats",
    "decompile_bsp_to_vmf",
    "default_decompiled_vmf_path",
    "extract_custom_bsp_pakfile_assets",
]
