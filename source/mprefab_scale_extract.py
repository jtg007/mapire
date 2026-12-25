"""Read-only ``.mprefab`` geometry extraction, native-accelerated scaling, f64 convexity guard & SMD/QC writers.

Part of Etappe 2 — Stage A (``docs/glb_import_and_true_scaling_spec.md``):
- Strictly read-only on source ``.mdl``/``.vvd``/``.dx90.vtx``/``.phy`` payloads — **NEVER patches ``.phy`` in place**.
- Scales visual & collision meshes via :func:`core.mesh_geometry.transform_mesh_scale_normals` and validates
  strict convexity, closedness, non-zero volume, winding, and VPhysics hull limits via
  :func:`core.mesh_geometry.audit_convex_collision_hulls` before ``studiomdl.exe`` is ever invoked.
- Emits deterministic Source 2013 ASCII ``.smd`` and ``.qc`` files with ``$cdmaterials`` reusing the
  source bundle's textures (zero texture duplication).

Strictly Qt-/UI-/tools-free (``source/`` layer, < 1,000 lines).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import struct

import numpy as np

from core.mesh_geometry import (
    DEFAULT_MAX_CONVEX_HULLS,
    CollisionHullAuditReport,
    audit_convex_collision_hulls,
    transform_mesh_scale_normals,
)
from core.mprefab_scaling import validate_mprefab_scale

from .mdl_read import (
    MDLError,
    _parse_mdl_metadata,
    _parse_vtx_lod0_indices,
    _parse_vvd_lod0,
    _read_cstr,
)
from .mprefab_bundle import list_mprefab_game_files, load_mprefab_bundle
from .phy_read import PhyParseError, parse_phy_raw_hulls

_IVP_METERS_TO_HU: float = 1.0 / 0.0254
# Valve Source SDK 2013 studiohdr_t.flags (public/studio.h):
# 0x04 = STUDIOHDR_FLAGS_FORCE_OPAQUE ($opaque), 0x08 = STUDIOHDR_FLAGS_TRANSLUCENT_TWOPASS ($mostlyopaque),
# 0x10 = STUDIOHDR_FLAGS_STATIC_PROP ($staticprop).
_MDL_FLAG_FORCE_OPAQUE: int = 0x00000004
_MDL_FLAG_TRANSLUCENT_TWOPASS: int = 0x00000008
_SURFACEPROP_RE = re.compile(r'"surfaceprop"\s+"([^"]+)"', re.IGNORECASE)


class MprefabScaleBakeError(ValueError):
    """Raised when scaling, convexity auditing, or ``studiomdl.exe`` baking fails."""


@dataclass(frozen=True)
class ExtractedVisualGeometry:
    """Read-only LOD0 visual geometry & material metadata extracted from a ``.mprefab``."""

    vertices_f32: np.ndarray  # (V, 3) float32 in Source Z-up HU
    normals_f32: np.ndarray  # (V, 3) float32
    uvs_f32: np.ndarray  # (V, 2) float32 (VVD convention: top-down V)
    submeshes: tuple[tuple[str, np.ndarray], ...]  # (material_name, indices (T, 3) int32)
    cd_materials: tuple[str, ...]
    skin_families: tuple[tuple[str, ...], ...]
    mdl_flags: int = 0
    surfaceprop: str = "default"


@dataclass(frozen=True)
class ExtractedCollisionGeometry:
    """Read-only convex collision hulls extracted from a ``.mprefab``'s ``.phy`` (zero patching)."""

    vertices_f64: np.ndarray  # (V, 3) float64 in Source Z-up HU
    indices_i32: np.ndarray  # (T, 3) int32
    hull_tri_offsets: tuple[int, ...]  # length = hull_count + 1
    surfaceprop: str = "default"
    concave: bool = False

    @property
    def hull_count(self) -> int:
        return max(0, len(self.hull_tri_offsets) - 1)


@dataclass(frozen=True)
class ScaledMprefabGeometry:
    """Scaled visual & convexity-audited collision meshes ready for ``.smd``/``.qc`` generation."""

    scale: float
    visual_vertices_f32: np.ndarray
    visual_normals_f32: np.ndarray
    visual_uvs_f32: np.ndarray
    visual_submeshes: tuple[tuple[str, np.ndarray], ...]
    cd_materials: tuple[str, ...]
    skin_families: tuple[tuple[str, ...], ...]
    surfaceprop: str
    is_opaque: bool
    collision_vertices_f32: np.ndarray | None
    collision_indices_i32: np.ndarray | None
    collision_hull_offsets: tuple[int, ...]
    collision_audit: CollisionHullAuditReport | None
    collision_concave: bool
    is_mostly_opaque: bool = False


def _parse_mdl_header_extras(mdl: bytes, tex_names: list[str]) -> tuple[int, str, tuple[tuple[str, ...], ...]]:
    """Extract MDL flags, surfaceprop string, and all skin family material rows from a v44–v49 MDL."""

    flags = struct.unpack_from("<i", mdl, 152)[0] if len(mdl) >= 156 else 0
    surfaceprop = "default"
    if len(mdl) >= 312:
        sp_off = struct.unpack_from("<i", mdl, 308)[0]
        if 0 < sp_off < len(mdl):
            sp_text = _read_cstr(mdl, sp_off).strip()
            if sp_text:
                surfaceprop = sp_text

    num_skinref, num_skinfamilies, skin_index = struct.unpack_from("<3i", mdl, 220)
    families: list[tuple[str, ...]] = []
    if num_skinref > 0 and num_skinfamilies > 0 and skin_index >= 0:
        row_bytes = num_skinref * 2
        for fam_i in range(num_skinfamilies):
            row_off = skin_index + fam_i * row_bytes
            if row_off + row_bytes > len(mdl):
                break
            indices = struct.unpack_from(f"<{num_skinref}h", mdl, row_off)
            row_names = tuple(
                tex_names[idx] if 0 <= idx < len(tex_names) else (tex_names[0] if tex_names else "default")
                for idx in indices
            )
            families.append(row_names)
    return int(flags), surfaceprop, tuple(families)


def _split_material_dir_and_name(raw_name: str) -> tuple[str, str]:
    clean = str(raw_name or "").strip().replace("\\", "/").strip("/")
    if not clean:
        return "", "default"
    if "/" in clean:
        dir_part, base = clean.rsplit("/", 1)
        return dir_part.strip("/"), (base.strip() or "default")
    return "", clean


def extract_visual_geometry_from_bytes(
    mdl_bytes: bytes,
    vvd_bytes: bytes,
    vtx_bytes: bytes,
    *,
    label: str = "model",
    fallback_cd_materials: tuple[str, ...] = (),
    force_non_opaque: bool = False,
) -> ExtractedVisualGeometry:
    """Extract LOD0 visual mesh, normals, UVs, ``$cdmaterials`` & skin table read-only from raw bytes."""

    try:
        vvd_verts = _parse_vvd_lod0(vvd_bytes)
        tex_names, cd_dirs, skin_map, bodyparts = _parse_mdl_metadata(mdl_bytes, skin=0)
        mesh_indices = _parse_vtx_lod0_indices(vtx_bytes, bodyparts, vvd_verts.shape[0])
    except MDLError as exc:
        raise MprefabScaleBakeError(f"Failed to read visual geometry from {label}: {exc}") from exc

    if not mesh_indices:
        raise MprefabScaleBakeError(f"No LOD0 triangles found in {label}")

    flags, surfaceprop, raw_families = _parse_mdl_header_extras(mdl_bytes, tex_names)
    if force_non_opaque:
        flags &= ~_MDL_FLAG_FORCE_OPAQUE

    extra_cds: list[str] = []
    seen_cd_low: set[str] = set()
    for d in cd_dirs:
        norm_d = str(d or "").strip().replace("\\", "/").strip("/")
        if norm_d and norm_d.lower() not in seen_cd_low:
            seen_cd_low.add(norm_d.lower())
            extra_cds.append(norm_d)

    def _norm_mat(raw_mat: str) -> str:
        dir_part, base_name = _split_material_dir_and_name(raw_mat)
        if dir_part and dir_part.lower() not in seen_cd_low:
            seen_cd_low.add(dir_part.lower())
            extra_cds.append(dir_part)
        return base_name

    grouped: dict[str, list[np.ndarray]] = {}
    mat_order: list[str] = []
    for mat_idx, flat_idx in mesh_indices:
        tex_i = skin_map[mat_idx] if 0 <= mat_idx < len(skin_map) else mat_idx
        mat_name = tex_names[tex_i] if 0 <= tex_i < len(tex_names) else (tex_names[0] if tex_names else "default")
        mat_clean = _norm_mat(mat_name)
        tris = np.ascontiguousarray(flat_idx.reshape(-1, 3), dtype=np.int32)
        if tris.shape[0] == 0:
            continue
        if mat_clean not in grouped:
            grouped[mat_clean] = []
            mat_order.append(mat_clean)
        grouped[mat_clean].append(tris)

    if not mat_order:
        raise MprefabScaleBakeError(f"Visual geometry in {label} had zero valid triangles")

    norm_families = tuple(tuple(_norm_mat(m) for m in fam) for fam in raw_families)
    submeshes = tuple((name, np.ascontiguousarray(np.vstack(grouped[name]), dtype=np.int32)) for name in mat_order)
    resolved_cds = tuple(extra_cds) or tuple(d for d in fallback_cd_materials if d)
    if not resolved_cds:
        resolved_cds = ("",)
    return ExtractedVisualGeometry(
        vertices_f32=np.ascontiguousarray(vvd_verts[:, 0:3], dtype=np.float32),
        normals_f32=np.ascontiguousarray(vvd_verts[:, 3:6], dtype=np.float32),
        uvs_f32=np.ascontiguousarray(vvd_verts[:, 6:8], dtype=np.float32),
        submeshes=submeshes,
        cd_materials=resolved_cds,
        skin_families=norm_families,
        mdl_flags=flags,
        surfaceprop=surfaceprop,
    )


def extract_mprefab_visual_geometry(
    bundle_path: str | Path,
    *,
    model_path: str | None = None,
) -> ExtractedVisualGeometry:
    """Extract LOD0 visual mesh, normals, UVs, materials, and skins read-only from a ``.mprefab``."""

    loaded = load_mprefab_bundle(bundle_path)
    game_files = list_mprefab_game_files(loaded.bundle_path)
    rel_mdl = (model_path or loaded.definition.model_path).replace("\\", "/").lstrip("/").lower()
    if not rel_mdl.endswith(".mdl"):
        raise MprefabScaleBakeError(f"Invalid model_path in {loaded.bundle_path}: {rel_mdl!r}")
    stem = rel_mdl[:-4]

    mdl_bytes = game_files.get(rel_mdl)
    vvd_bytes = game_files.get(stem + ".vvd")
    vtx_bytes = (
        game_files.get(stem + ".dx90.vtx")
        or game_files.get(stem + ".dx80.vtx")
        or game_files.get(stem + ".vtx")
    )
    if mdl_bytes is None or vvd_bytes is None or vtx_bytes is None:
        raise MprefabScaleBakeError(
            f".mprefab {loaded.bundle_path.name} is missing compiled model binaries (.mdl/.vvd/.dx90.vtx)"
        )
    return extract_visual_geometry_from_bytes(
        mdl_bytes,
        vvd_bytes,
        vtx_bytes,
        label=loaded.bundle_path.name,
        fallback_cd_materials=("models/mapire_custom",),
    )


def parse_phy_convex_hulls(phy_bytes: bytes) -> ExtractedCollisionGeometry | None:
    """Read-only extraction of IVP convex collision hulls from a Source ``.phy`` payload.

    Strictly read-only: NEVER mutates or patches ``.phy`` bytes in place.
    Converts IVP meters ``(x, y, z)`` into Source Z-up HU ``(x / 0.0254, z / 0.0254, -y / 0.0254)``.
    """

    try:
        raw = parse_phy_raw_hulls(phy_bytes)
    except PhyParseError as exc:
        raise MprefabScaleBakeError(str(exc)) from exc
    if raw is None:
        return None
    return ExtractedCollisionGeometry(
        vertices_f64=raw.vertices_f64,
        indices_i32=raw.indices_i32,
        hull_tri_offsets=raw.hull_tri_offsets,
        surfaceprop=raw.surfaceprop,
        concave=raw.concave,
    )


def extract_mprefab_collision_geometry(
    bundle_path: str | Path,
    *,
    model_path: str | None = None,
) -> ExtractedCollisionGeometry | None:
    """Extract convex collision hulls read-only from a ``.mprefab`` bundle's ``.phy``, or ``None``."""

    loaded = load_mprefab_bundle(bundle_path)
    game_files = list_mprefab_game_files(loaded.bundle_path)
    rel_mdl = (model_path or loaded.definition.model_path).replace("\\", "/").lstrip("/").lower()
    if not rel_mdl.endswith(".mdl"):
        return None
    phy_bytes = game_files.get(rel_mdl[:-4] + ".phy")
    if phy_bytes is None:
        return None
    return parse_phy_convex_hulls(phy_bytes)


def scale_and_audit_mprefab_geometry(
    visual: ExtractedVisualGeometry,
    collision: ExtractedCollisionGeometry | None,
    scale: float,
    *,
    max_hulls: int = DEFAULT_MAX_CONVEX_HULLS,
) -> ScaledMprefabGeometry:
    """Scale visual + collision geometry via :mod:`core.mesh_geometry` and enforce the f64 convexity guard."""

    q_scale = validate_mprefab_scale(scale)
    scale_xyz = (q_scale, q_scale, q_scale)

    all_vis_tris = (
        np.ascontiguousarray(np.vstack([tris for _, tris in visual.submeshes]), dtype=np.int32)
        if visual.submeshes
        else None
    )
    scaled_vis = transform_mesh_scale_normals(
        visual.vertices_f32,
        scale_xyz,
        normals=visual.normals_f32,
        indices=all_vis_tris,
    )
    assert scaled_vis.normals is not None

    col_verts_f32: np.ndarray | None = None
    col_indices_i32: np.ndarray | None = None
    col_offsets: tuple[int, ...] = (0,)
    col_audit: CollisionHullAuditReport | None = None
    col_concave = False
    surfaceprop = visual.surfaceprop

    if collision is not None and collision.hull_count > 0:
        scaled_col = transform_mesh_scale_normals(
            collision.vertices_f64.astype(np.float32),
            scale_xyz,
            indices=collision.indices_i32,
        )
        col_verts_f32 = scaled_col.vertices
        audit_verts_f64 = collision.vertices_f64 * q_scale
        col_audit = audit_convex_collision_hulls(
            audit_verts_f64,
            scaled_col.indices if scaled_col.indices is not None else collision.indices_i32,
            collision.hull_tri_offsets,
            max_hulls=int(max_hulls),
        )
        if col_audit.exceeds_hull_limit:
            raise MprefabScaleBakeError(
                f"Scaled collision mesh has {col_audit.hull_count} convex hulls, "
                f"exceeding Source VPhysics limit ({col_audit.max_hulls})"
            )
        if not col_audit.valid_for_vphysics:
            bad_details: list[str] = []
            for h in col_audit.hulls:
                if not h.is_convex:
                    reasons: list[str] = []
                    if h.is_zero_volume:
                        reasons.append("zero-volume/degenerate")
                    if not h.is_closed:
                        reasons.append(f"open-mesh({h.open_boundary_edges} boundary edges)")
                    if h.has_mixed_winding:
                        reasons.append("mixed-winding")
                    if h.max_concavity_hu > 1e-3:
                        reasons.append(f"concave({h.max_concavity_hu:.3f} HU)")
                    bad_details.append(f"hull[{h.hull_index}]: {', '.join(reasons) or 'invalid'}")
            raise MprefabScaleBakeError(
                "Convexity guard rejected scaled collision mesh before StudioMDL: "
                + "; ".join(bad_details[:6])
            )
        col_indices_i32 = col_audit.repaired_indices
        col_offsets = collision.hull_tri_offsets
        col_concave = bool(collision.concave or col_audit.hull_count > 1)
        if collision.surfaceprop and collision.surfaceprop != "default":
            surfaceprop = collision.surfaceprop

    is_mostly_opaque = bool(visual.mdl_flags & _MDL_FLAG_TRANSLUCENT_TWOPASS)
    is_opaque = bool(visual.mdl_flags & _MDL_FLAG_FORCE_OPAQUE) and not is_mostly_opaque
    return ScaledMprefabGeometry(
        scale=q_scale,
        visual_vertices_f32=scaled_vis.vertices,
        visual_normals_f32=scaled_vis.normals,
        visual_uvs_f32=visual.uvs_f32,
        visual_submeshes=visual.submeshes,
        cd_materials=visual.cd_materials,
        skin_families=visual.skin_families,
        surfaceprop=surfaceprop or "default",
        is_opaque=is_opaque,
        collision_vertices_f32=col_verts_f32,
        collision_indices_i32=col_indices_i32,
        collision_hull_offsets=col_offsets,
        collision_audit=col_audit,
        collision_concave=col_concave,
        is_mostly_opaque=is_mostly_opaque,
    )


def _fmt_f(val: float) -> str:
    if abs(val) < 1e-7:
        return "0.000000"
    return f"{float(val):.6f}"


def write_visual_smd(out_path: Path, geom: ScaledMprefabGeometry) -> None:
    """Write deterministic Source StudioMDL ASCII reference ``.smd`` (with VVD->SMD UV V-flip)."""

    verts = geom.visual_vertices_f32
    norms = geom.visual_normals_f32
    uvs = geom.visual_uvs_f32
    lines: list[str] = [
        "version 1",
        "nodes",
        '0 "root" -1',
        "end",
        "skeleton",
        "time 0",
        "0 0.000000 0.000000 0.000000 0.000000 0.000000 0.000000",
        "end",
        "triangles",
    ]
    for mat_name, tris in geom.visual_submeshes:
        safe_mat = mat_name.strip() or "default"
        for t_idx in range(tris.shape[0]):
            lines.append(safe_mat)
            for corner in range(3):
                vi = int(tris[t_idx, corner])
                vx, vy, vz = float(verts[vi, 0]), float(verts[vi, 1]), float(verts[vi, 2])
                nx, ny, nz = float(norms[vi, 0]), float(norms[vi, 1]), float(norms[vi, 2])
                u = float(uvs[vi, 0])
                v = 1.0 - float(uvs[vi, 1])
                lines.append(
                    f"0 {_fmt_f(vx)} {_fmt_f(vy)} {_fmt_f(vz)} "
                    f"{_fmt_f(nx)} {_fmt_f(ny)} {_fmt_f(nz)} {_fmt_f(u)} {_fmt_f(v)}"
                )
    lines.append("end")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="ascii")


def write_collision_smd(out_path: Path, geom: ScaledMprefabGeometry) -> None:
    """Write deterministic collision ``.smd`` with per-hull smooth vertex normals for ``$concave``."""

    assert geom.collision_vertices_f32 is not None and geom.collision_indices_i32 is not None
    verts = geom.collision_vertices_f32
    tris = geom.collision_indices_i32
    offsets = geom.collision_hull_offsets
    hull_count = max(0, len(offsets) - 1)
    phys_mat = geom.visual_submeshes[0][0] if geom.visual_submeshes else "phys"

    lines: list[str] = [
        "version 1",
        "nodes",
        '0 "root" -1',
        "end",
        "skeleton",
        "time 0",
        "0 0.000000 0.000000 0.000000 0.000000 0.000000 0.000000",
        "end",
        "triangles",
    ]
    for h_idx in range(hull_count):
        t0, t1 = int(offsets[h_idx]), int(offsets[h_idx + 1])
        if t1 <= t0:
            continue
        hull_tris = tris[t0:t1]
        smooth_n: dict[int, list[float]] = {}
        for row in hull_tris:
            i0, i1, i2 = int(row[0]), int(row[1]), int(row[2])
            v0, v1, v2 = verts[i0], verts[i1], verts[i2]
            e1 = v1.astype(np.float64) - v0.astype(np.float64)
            e2 = v2.astype(np.float64) - v0.astype(np.float64)
            cx = float(e1[1] * e2[2] - e1[2] * e2[1])
            cy = float(e1[2] * e2[0] - e1[0] * e2[2])
            cz = float(e1[0] * e2[1] - e1[1] * e2[0])
            for vi in (i0, i1, i2):
                acc = smooth_n.get(vi)
                if acc is None:
                    smooth_n[vi] = [cx, cy, cz]
                else:
                    acc[0] += cx
                    acc[1] += cy
                    acc[2] += cz

        unit_n: dict[int, tuple[float, float, float]] = {}
        for vi, (ax, ay, az) in smooth_n.items():
            mag = math.sqrt(ax * ax + ay * ay + az * az)
            unit_n[vi] = (ax / mag, ay / mag, az / mag) if mag > 1e-12 else (0.0, 0.0, 1.0)

        for row in hull_tris:
            lines.append(phys_mat)
            for vi in (int(row[0]), int(row[1]), int(row[2])):
                vx, vy, vz = float(verts[vi, 0]), float(verts[vi, 1]), float(verts[vi, 2])
                nx, ny, nz = unit_n[vi]
                lines.append(
                    f"0 {_fmt_f(vx)} {_fmt_f(vy)} {_fmt_f(vz)} "
                    f"{_fmt_f(nx)} {_fmt_f(ny)} {_fmt_f(nz)} 0.000000 0.000000"
                )
    lines.append("end")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="ascii")


def write_scaled_qc_file(
    out_path: Path,
    *,
    qc_modelname: str,
    ref_smd_name: str,
    phys_smd_name: str | None,
    geom: ScaledMprefabGeometry,
) -> None:
    """Write deterministic Source 2013 ``.qc`` pointing ``$cdmaterials`` at original bundle textures."""

    lines: list[str] = [
        f'$modelname "{qc_modelname}"',
        "$origin 0 0 0 -90",
        "$staticprop",
        f'$surfaceprop "{geom.surfaceprop}"',
    ]
    if geom.is_mostly_opaque:
        lines.append("$mostlyopaque")
    elif geom.is_opaque:
        lines.append("$opaque")
    seen_cd: set[str] = set()
    wrote_cd = False
    for cd in geom.cd_materials:
        clean_cd = cd.replace("\\", "/").strip("/")
        if clean_cd and clean_cd.lower() not in seen_cd:
            seen_cd.add(clean_cd.lower())
            lines.append(f'$cdmaterials "{clean_cd}/"')
            wrote_cd = True
    if not wrote_cd:
        lines.append('$cdmaterials ""')
    lines.append(f'$body "Body" "{ref_smd_name}"')
    lines.append(f'$sequence "idle" "{ref_smd_name}" fps 1')

    if len(geom.skin_families) > 1:
        used_mats_low = {name.strip().lower() for name, _ in geom.visual_submeshes}
        base_row = geom.skin_families[0]
        active_cols: list[int] = []
        seen_base_mat: set[str] = set()
        for col_i, base_mat in enumerate(base_row):
            low_m = base_mat.strip().lower()
            if low_m not in used_mats_low or low_m in seen_base_mat:
                continue
            col_vals = [fam[col_i].strip() if col_i < len(fam) else base_mat for fam in geom.skin_families]
            if len({v.lower() for v in col_vals}) > 1:
                active_cols.append(col_i)
                seen_base_mat.add(low_m)
        if active_cols:
            lines.append('$texturegroup "skinfamilies"')
            lines.append("{")
            for fam in geom.skin_families:
                quoted = " ".join(f'"{fam[col_i]}"' for col_i in active_cols if col_i < len(fam))
                lines.append(f"    {{ {quoted} }}")
            lines.append("}")

    if phys_smd_name is not None and geom.collision_audit is not None:
        lines.append(f'$collisionmodel "{phys_smd_name}"')
        lines.append("{")
        lines.append("    $automass")
        if geom.collision_concave:
            lines.append("    $concave")
            lines.append(f"    $maxconvexpieces {max(geom.collision_audit.hull_count, 1)}")
        lines.append("}")

    lines.append("")
    out_path.write_text("\n".join(lines), encoding="ascii")


__all__ = [
    "ExtractedCollisionGeometry",
    "ExtractedVisualGeometry",
    "MprefabScaleBakeError",
    "ScaledMprefabGeometry",
    "extract_mprefab_collision_geometry",
    "extract_mprefab_visual_geometry",
    "extract_visual_geometry_from_bytes",
    "parse_phy_convex_hulls",
    "scale_and_audit_mprefab_geometry",
    "write_collision_smd",
    "write_scaled_qc_file",
    "write_visual_smd",
]
