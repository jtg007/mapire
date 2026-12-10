"""Source BSP auxiliary lump parsers & VMF entity/displacement/pakfile builders.

Handles binary Source BSP lumps beyond basic brushes:
- ``LUMP_DISPINFO`` / ``LUMP_DISP_VERTS`` / ``LUMP_DISP_TRIS`` / ``LUMP_DISP_MULTIBLEND``
  → exact 6-sided Hammer displacement solids.
- ``LUMP_AREAPORTALS`` + ``LUMP_CLIPPORTALVERTS`` → ``AreaportalGeometry``.
- ``LUMP_OCCLUSION`` (v1 & v2) → ``OccluderGeometry``.
- ``LUMP_PAKFILE`` cubemap-patch VMT resolution & optional safe custom asset extraction.
- ``LUMP_GAME_LUMP`` (``sprp`` static props) → ``prop_static`` (+ ``info_lighting``).
- ``LUMP_OVERLAYS`` / ``OVERLAY_FADES`` / ``OVERLAY_SYSTEM_LEVELS`` → ``info_overlay``.
- ``LUMP_CUBEMAPS`` → ``env_cubemap``.
"""

from __future__ import annotations

from array import array
from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import re
import struct
import zipfile

import numpy as np
from srctools import Vec
from srctools.bsp import BSP, BSP_LUMPS, Face, Overlay, StaticProp, StaticPropFlags
from srctools.vmf import DispFlag, Entity, Side, Solid, TriangleTag, VMF, Vec4

from core.atomic_io import atomic_write_bytes

from .bsp_geometry import (
    best_plane_triplet_cw,
    clean_float,
    default_uv_axes_for_normal,
    newell_normal,
    texinfo_to_vmf_axes,
)

try:
    from srctools.vmf import _DISP_FLAG_TO_COLL as _SRCTOOLS_DISP_FLAG_TO_COLL
except ImportError:  # pragma: no cover - defensive fallback
    _SRCTOOLS_DISP_FLAG_TO_COLL = None

_DISPINFO_RECORD_BYTES = 176
_DISPVERT_RECORD_BYTES = 20
_DISPTRI_RECORD_BYTES = 2
_DISPMULTIBLEND_RECORD_BYTES = 64
_AREAPORTAL_RECORD_BYTES = 12

_DISPTRI_TAG_WALKABLE = 0x02
_DISPTRI_TAG_BUILDABLE = 0x04
_DEFAULT_DISP_BACK_DEPTH_HU = 16.0

_CUBEMAP_SUFFIX_RE = re.compile(
    r"^maps/[^/]+/(.+?)(?:_-?\d+_-?\d+_-?\d+|_depth_\d+|_wvt_patch)$",
    re.IGNORECASE,
)
_PATCH_HEADER_RE = re.compile(r'^\s*"?patch"?\s*\{', re.IGNORECASE)
_PATCH_INCLUDE_RE = re.compile(r'"?include"?\s+"([^"]+)"', re.IGNORECASE)
_PATCH_ENVMAP_RE = re.compile(r'"?\$(?:envmap|bottommaterial|waterdepth)"?', re.IGNORECASE)
_CUBEMAP_VTF_RE = re.compile(r"^materials/maps/[^/]+/c-?\d+_-?\d+_-?\d+(?:\.hdr)?\.vtf$", re.IGNORECASE)
_CUSTOM_ASSET_ROOTS = frozenset({"materials", "models", "sound", "particles", "resource", "scripts"})
_WINDOWS_FORBIDDEN_CHARS = frozenset('<>:"|?*')
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "con", "prn", "aux", "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)


def _is_safe_cross_platform_path_part(part: str) -> bool:
    """Reject path components that are unsafe or illegal on Windows or POSIX filesystems."""
    if not part or part in (".", ".."):
        return False
    if part[-1] in (" ", "."):
        return False
    if any((ord(ch) < 32) or (ch in _WINDOWS_FORBIDDEN_CHARS) or (ch in ("/", "\\")) for ch in part):
        return False
    stem = part.split(".", 1)[0].lower()
    if stem in _WINDOWS_RESERVED_NAMES:
        return False
    return True


@dataclass(frozen=True)
class BspDispInfoRecord:
    """Parsed 176-byte ``dDispInfo_t`` record from ``LUMP_DISPINFO``."""

    index: int
    start_pos: tuple[float, float, float]
    disp_vert_start: int
    disp_tri_start: int
    power: int
    min_tess: int
    smoothing_angle: float
    contents: int
    map_face: int
    lightmap_alpha_start: int
    lightmap_sample_pos_start: int
    allowed_verts: tuple[int, ...]

    @property
    def size(self) -> int:
        return (1 << self.power) + 1

    @property
    def vmf_collision_flags(self) -> int:
        """Extract VMF ``dispinfo.flags`` (collision disable bits) from ``minTess``."""
        if self.min_tess < 0:
            return int(self.min_tess) & 0x0E
        return 0


@dataclass(frozen=True)
class AreaportalGeometry:
    """Parsed ``LUMP_AREAPORTALS`` polygon(s) grouped by ``portalKey``."""

    portal_key: int
    polygons: tuple[np.ndarray, ...]
    plane_normals: tuple[np.ndarray, ...]
    bmin: tuple[float, float, float]
    bmax: tuple[float, float, float]


@dataclass(frozen=True)
class OccluderGeometry:
    """Parsed ``LUMP_OCCLUSION`` entry corresponding to one ``func_occluder``."""

    occluder_index: int
    flags: int
    bmin: tuple[float, float, float]
    bmax: tuple[float, float, float]
    polygons: tuple[tuple[np.ndarray, np.ndarray], ...]


class HammerIdPool:
    """Deterministic global Hammer ID allocator preventing collisions across ents/solids/sides."""

    def __init__(self, reserved: set[int] | None = None) -> None:
        # Reserved IDs are held back from ``alloc()`` so world solids/sides never steal an
        # original entity's ``hammerid`` before ``reserve()`` claims it.
        self._reserved: set[int] = {int(v) for v in reserved if int(v) > 1} if reserved else set()
        self._claimed: set[int] = {1}
        self._next: int = 2

    def reserve(self, candidate: int | None) -> int:
        if candidate is not None and candidate > 1 and candidate not in self._claimed:
            self._reserved.discard(candidate)
            self._claimed.add(candidate)
            return candidate
        return self.alloc()

    def alloc(self) -> int:
        while self._next in self._claimed or self._next in self._reserved:
            self._next += 1
        val = self._next
        self._claimed.add(val)
        self._next += 1
        return val


def fmt_num(val: float) -> str:
    if not math.isfinite(val) or abs(val) < 1e-6:
        return "0"
    rounded = round(float(val), 4)
    if abs(rounded - round(rounded)) < 1e-6:
        return str(int(round(rounded)))
    return f"{rounded:.4f}".rstrip("0").rstrip(".")


def fmt_vec(v: Vec | tuple[float, float, float]) -> str:
    if isinstance(v, tuple):
        return f"{fmt_num(v[0])} {fmt_num(v[1])} {fmt_num(v[2])}"
    return f"{fmt_num(float(v.x))} {fmt_num(float(v.y))} {fmt_num(float(v.z))}"


def parse_origin_vec(raw: str) -> tuple[float, float, float]:
    parts = raw.strip().split()
    if len(parts) < 3:
        return (0.0, 0.0, 0.0)
    try:
        vals = (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError:
        return (0.0, 0.0, 0.0)
    return vals if all(math.isfinite(x) for x in vals) else (0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Cubemap Material Patch Resolver & Custom Pakfile Extraction
# ---------------------------------------------------------------------------


def build_pakfile_patch_map(bsp: BSP) -> dict[str, str]:
    """Scan ``bsp.pakfile`` for VBSP cubemap-patched VMTs and map lowercase mat → original mat."""
    mapping: dict[str, str] = {}
    try:
        pak = bsp.pakfile
    except (OSError, ValueError, zipfile.BadZipFile, KeyError):
        return mapping
    if pak is None:
        return mapping

    for entry_name in pak.namelist():
        norm = entry_name.replace("\\", "/").lstrip("/")
        low = norm.lower()
        if not low.startswith("materials/") or not low.endswith(".vmt"):
            continue
        mat_rel = norm[len("materials/") : -len(".vmt")]
        mat_low = mat_rel.lower()
        if not (mat_low.startswith("maps/") or _CUBEMAP_SUFFIX_RE.match(mat_low)):
            continue
        try:
            raw_bytes = pak.read(entry_name)
        except (OSError, KeyError, zipfile.BadZipFile):
            continue
        if len(raw_bytes) > 16384:
            continue
        stripped = re.sub(r"//[^\n]*", "", raw_bytes.decode("utf-8", errors="replace"))
        if not _PATCH_HEADER_RE.match(stripped) or not _PATCH_ENVMAP_RE.search(stripped):
            continue
        m_inc = _PATCH_INCLUDE_RE.search(stripped)
        if not m_inc:
            continue
        inc = m_inc.group(1).strip().replace("\\", "/").lstrip("/")
        if inc.lower().startswith("materials/"):
            inc = inc[len("materials/") :]
        if inc.lower().endswith(".vmt"):
            inc = inc[:-4]
        if inc:
            mapping[mat_low] = inc
    return mapping


class BspMaterialResolver:
    """Resolves BSP material names back to clean original Hammer materials."""

    def __init__(self, bsp: BSP, *, fix_cubemap_textures: bool) -> None:
        self._fix_cubemap = bool(fix_cubemap_textures)
        self._pak_patch_map: dict[str, str] = build_pakfile_patch_map(bsp) if self._fix_cubemap else {}
        self.fixed_count: int = 0
        self._counted_keys: set[str] = set()

    def resolve(self, raw_mat: str | None) -> str:
        if not raw_mat:
            return "TOOLS/TOOLSNODRAW"
        clean = raw_mat.strip().replace("\\", "/").lstrip("/")
        if not clean:
            return "TOOLS/TOOLSNODRAW"
        if not self._fix_cubemap:
            return clean
        low = clean.lower()
        patched = self._pak_patch_map.get(low)
        if patched:
            if low not in self._counted_keys:
                self._counted_keys.add(low)
                self.fixed_count += 1
            return patched
        m = _CUBEMAP_SUFFIX_RE.match(clean)
        if m:
            if low not in self._counted_keys:
                self._counted_keys.add(low)
                self.fixed_count += 1
            return m.group(1)
        return clean


def extract_custom_bsp_pakfile_assets(
    bsp_or_path: BSP | str | Path,
    output_dir: str | Path,
    *,
    skip_cubemap_patches: bool = True,
) -> int:
    """Safely extract genuine custom assets from a BSP pakfile (skipping auto cubemaps/patches)."""
    bsp = bsp_or_path if isinstance(bsp_or_path, BSP) else BSP(Path(bsp_or_path))
    try:
        pak = bsp.pakfile
    except (OSError, ValueError, zipfile.BadZipFile, KeyError):
        return 0
    if pak is None:
        return 0

    patch_map = build_pakfile_patch_map(bsp) if skip_cubemap_patches else {}
    out_root = Path(output_dir).resolve()
    extracted = 0

    for entry_name in sorted(pak.namelist()):
        if entry_name.endswith("/"):
            continue
        norm = entry_name.replace("\\", "/").lstrip("/")
        if not norm or norm.startswith("/"):
            continue
        parts = tuple(p for p in norm.split("/") if p)
        if not parts or parts[0].lower() not in _CUSTOM_ASSET_ROOTS:
            continue
        if not all(_is_safe_cross_platform_path_part(p) for p in parts):
            continue
        low = norm.lower()
        if skip_cubemap_patches:
            if _CUBEMAP_VTF_RE.match(low) or low.endswith("cubemapdefault.vtf") or low.endswith("cubemapdefault.hdr.vtf"):
                continue
            if low.startswith("materials/") and low.endswith(".vmt"):
                mat_low = low[len("materials/") : -len(".vmt")]
                if mat_low in patch_map or _CUBEMAP_SUFFIX_RE.match(mat_low):
                    continue
        dest = (out_root / Path(*parts)).resolve()
        try:
            dest.relative_to(out_root)
        except ValueError:
            continue
        try:
            payload = pak.read(entry_name)
        except (OSError, KeyError, zipfile.BadZipFile):
            continue
        atomic_write_bytes(dest, payload)
        extracted += 1
    return extracted


# ---------------------------------------------------------------------------
# Displacements, Areaportals & Occluders
# ---------------------------------------------------------------------------


def parse_bsp_dispinfos(bsp: BSP) -> list[BspDispInfoRecord]:
    """Parse all 176-byte ``dDispInfo_t`` records from ``LUMP_DISPINFO``."""
    raw = bsp.get_lump(BSP_LUMPS.DISPINFO)
    if not raw or len(raw) < _DISPINFO_RECORD_BYTES:
        return []
    count = len(raw) // _DISPINFO_RECORD_BYTES
    records: list[BspDispInfoRecord] = []
    for idx in range(count):
        off = idx * _DISPINFO_RECORD_BYTES
        (
            sx,
            sy,
            sz,
            dv_start,
            dt_start,
            power,
            min_tess,
            smooth_ang,
            contents,
            map_face,
            lm_alpha_start,
            lm_sample_start,
        ) = struct.unpack_from("<3fiiiifiHxxii", raw, off)
        allowed = struct.unpack_from("<10i", raw, off + 136)
        if power not in (2, 3, 4):
            continue
        records.append(
            BspDispInfoRecord(
                index=idx,
                start_pos=(float(sx), float(sy), float(sz)),
                disp_vert_start=int(dv_start),
                disp_tri_start=int(dt_start),
                power=int(power),
                min_tess=int(min_tess),
                smoothing_angle=float(smooth_ang),
                contents=int(contents),
                map_face=int(map_face),
                lightmap_alpha_start=int(lm_alpha_start),
                lightmap_sample_pos_start=int(lm_sample_start),
                allowed_verts=tuple(int(v) for v in allowed),
            )
        )
    return records


def _disp_flag_from_vmf_bits(flag_bits: int) -> DispFlag:
    bits = int(flag_bits) & 0x0F
    if _SRCTOOLS_DISP_FLAG_TO_COLL is not None and 0 <= bits < len(_SRCTOOLS_DISP_FLAG_TO_COLL):
        return _SRCTOOLS_DISP_FLAG_TO_COLL[bits]
    coll = DispFlag.COLL_ALL
    if bits & 0x02:
        coll &= ~DispFlag.COLL_PHYSICS
    if bits & 0x04:
        coll &= ~DispFlag.COLL_PLAYER_NPC
    if bits & 0x08:
        coll &= ~DispFlag.COLL_BULLET
    return coll


def _bsp_tri_tag_to_vmf(raw_tag: int) -> TriangleTag:
    if raw_tag & _DISPTRI_TAG_BUILDABLE:
        return TriangleTag.BUILDABLE
    if raw_tag & _DISPTRI_TAG_WALKABLE:
        return TriangleTag.WALKABLE
    return TriangleTag.STEEP


def build_displacement_solid(
    vmf: VMF,
    disp: BspDispInfoRecord,
    face: Face,
    disp_verts_raw: bytes,
    disp_tris_raw: bytes,
    *,
    material_name: str,
    multiblend_raw: bytes = b"",
    multiblend_offset: int = -1,
    back_depth_hu: float = _DEFAULT_DISP_BACK_DEPTH_HU,
) -> tuple[Solid, Side] | None:
    """Reconstruct a valid 6-sided Hammer brush solid carrying the exact BSP displacement."""
    if len(face.edges) != 4:
        return None
    pts = np.array([[float(e.a.x), float(e.a.y), float(e.a.z)] for e in face.edges], dtype=np.float64)
    if not np.all(np.isfinite(pts)):
        return None

    pn = face.plane.normal
    n_out = np.array([float(pn.x), float(pn.y), float(pn.z)], dtype=np.float64)
    n_len = float(np.linalg.norm(n_out))
    if not math.isfinite(n_len) or n_len < 1e-7:
        return None
    n_out /= n_len
    if float(np.dot(newell_normal(pts), n_out)) > 0.0:
        pts = pts[::-1].copy()

    size = disp.size
    vert_count = size * size
    if disp.disp_vert_start < 0 or (disp.disp_vert_start + vert_count) * _DISPVERT_RECORD_BYTES > len(disp_verts_raw):
        return None

    sp = np.asarray(disp.start_pos, dtype=np.float64)
    corner_dists = np.linalg.norm(pts - sp[None, :], axis=1)
    best_corner_idx = int(np.argmin(corner_dists))
    sp_out = pts[best_corner_idx] if float(corner_dists[best_corner_idx]) <= 0.1 else sp

    uaxis, vaxis, lm_scale = texinfo_to_vmf_axes(face.texinfo, n_out)
    top_triplet = best_plane_triplet_cw(pts, n_out, float(np.dot(n_out, pts[0])))
    top_side = Side(
        vmf,
        [Vec(p[0], p[1], p[2]) for p in top_triplet],
        lightmap=lm_scale,
        smoothing=int(face.smoothing_groups or 0),
        mat=material_name,
        uaxis=uaxis,
        vaxis=vaxis,
        disp_power=disp.power,  # type: ignore[arg-type]
    )
    top_side.disp_pos = Vec(clean_float(sp_out[0]), clean_float(sp_out[1]), clean_float(sp_out[2]))
    top_side.disp_elevation = 0.0
    top_side.disp_flags = _disp_flag_from_vmf_bits(disp.vmf_collision_flags)
    top_side.disp_allowed_vert = array("i", disp.allowed_verts)

    has_mb = (
        multiblend_offset >= 0
        and len(multiblend_raw) >= (multiblend_offset + vert_count) * _DISPMULTIBLEND_RECORD_BYTES
    )
    for y in range(size):
        for x in range(size):
            v_idx = y * size + x
            nx, ny, nz, dist_v, alpha_v = struct.unpack_from(
                "<5f",
                disp_verts_raw,
                (disp.disp_vert_start + v_idx) * _DISPVERT_RECORD_BYTES,
            )
            dv = top_side[x, y]
            dv.normal = Vec(clean_float(nx), clean_float(ny), clean_float(nz))
            dv.distance = clean_float(dist_v)
            dv.offset = Vec(0.0, 0.0, 0.0)
            dv.offset_norm = Vec(0.0, 0.0, 1.0)
            dv.alpha = clean_float(max(0.0, min(255.0, alpha_v)))
            if has_mb:
                mb_vals = struct.unpack_from(
                    "<16f",
                    multiblend_raw,
                    (multiblend_offset + v_idx) * _DISPMULTIBLEND_RECORD_BYTES,
                )
                dv.multi_blend = Vec4(mb_vals[0], mb_vals[1], mb_vals[2], mb_vals[3])
                dv.multi_alpha = Vec4(mb_vals[4], mb_vals[5], mb_vals[6], mb_vals[7])

    n_quad = size - 1
    tri_total = n_quad * n_quad * 2
    if disp.disp_tri_start >= 0 and (disp.disp_tri_start + tri_total) * _DISPTRI_RECORD_BYTES <= len(disp_tris_raw):
        for y in range(n_quad):
            for x in range(n_quad):
                t_base = (disp.disp_tri_start + (y * n_quad + x) * 2) * _DISPTRI_RECORD_BYTES
                tag_a, tag_b = struct.unpack_from("<HH", disp_tris_raw, t_base)
                dv = top_side[x, y]
                dv.triangle_a = _bsp_tri_tag_to_vmf(tag_a)
                dv.triangle_b = _bsp_tri_tag_to_vmf(tag_b)

    sides: list[Side] = [top_side]
    back_pts = pts - (n_out * float(back_depth_hu))[None, :]
    for i in range(4):
        va, vb, vc = pts[i], pts[(i + 1) % 4], back_pts[i]
        wall_n = np.cross(n_out, vb - va)
        wlen = float(np.linalg.norm(wall_n))
        if wlen < 1e-7:
            return None
        wall_n /= wlen
        u_w, v_w = default_uv_axes_for_normal(wall_n)
        sides.append(
            Side(
                vmf,
                [
                    Vec(clean_float(va[0]), clean_float(va[1]), clean_float(va[2])),
                    Vec(clean_float(vc[0]), clean_float(vc[1]), clean_float(vc[2])),
                    Vec(clean_float(vb[0]), clean_float(vb[1]), clean_float(vb[2])),
                ],
                mat="TOOLS/TOOLSNODRAW",
                uaxis=u_w,
                vaxis=v_w,
            )
        )

    u_b, v_b = default_uv_axes_for_normal(-n_out)
    sides.append(
        Side(
            vmf,
            [
                Vec(clean_float(back_pts[0][0]), clean_float(back_pts[0][1]), clean_float(back_pts[0][2])),
                Vec(clean_float(back_pts[3][0]), clean_float(back_pts[3][1]), clean_float(back_pts[3][2])),
                Vec(clean_float(back_pts[2][0]), clean_float(back_pts[2][1]), clean_float(back_pts[2][2])),
            ],
            mat="TOOLS/TOOLSNODRAW",
            uaxis=u_b,
            vaxis=v_b,
        )
    )
    return Solid(vmf, sides=sides), top_side


def parse_bsp_areaportals(bsp: BSP) -> dict[int, AreaportalGeometry]:
    """Parse ``LUMP_AREAPORTALS`` + ``LUMP_CLIPPORTALVERTS`` keyed by ``portalKey``."""
    ap_raw = bsp.get_lump(BSP_LUMPS.AREAPORTALS)
    cpv_raw = bsp.get_lump(BSP_LUMPS.CLIPPORTALVERTS)
    if not ap_raw or len(ap_raw) < _AREAPORTAL_RECORD_BYTES or not cpv_raw:
        return {}

    n_verts = len(cpv_raw) // 12
    cpv = np.frombuffer(cpv_raw[: n_verts * 12], dtype="<f4").reshape((n_verts, 3)).astype(np.float64)
    grouped_polys: dict[int, list[np.ndarray]] = defaultdict(list)
    grouped_norms: dict[int, list[np.ndarray]] = defaultdict(list)
    planes = bsp.planes

    for off in range(0, len(ap_raw) - _AREAPORTAL_RECORD_BYTES + 1, _AREAPORTAL_RECORD_BYTES):
        pkey, _other_area, first_v, num_v, plane_num = struct.unpack_from("<HHHHi", ap_raw, off)
        if pkey == 0 or num_v < 3 or first_v + num_v > n_verts:
            continue
        poly = cpv[first_v : first_v + num_v].copy()
        if not np.all(np.isfinite(poly)):
            continue
        if 0 <= plane_num < len(planes):
            pn = planes[plane_num].normal
            n_out = np.array([float(pn.x), float(pn.y), float(pn.z)], dtype=np.float64)
        else:
            n_out = -newell_normal(poly)
        nlen = float(np.linalg.norm(n_out))
        if nlen < 1e-7:
            continue
        grouped_polys[int(pkey)].append(poly)
        grouped_norms[int(pkey)].append(n_out / nlen)

    out: dict[int, AreaportalGeometry] = {}
    for pkey, polys in grouped_polys.items():
        stacked = np.vstack(polys)
        bmin_v = stacked.min(axis=0)
        bmax_v = stacked.max(axis=0)
        out[pkey] = AreaportalGeometry(
            portal_key=pkey,
            polygons=tuple(polys),
            plane_normals=tuple(grouped_norms[pkey]),
            bmin=(float(bmin_v[0]), float(bmin_v[1]), float(bmin_v[2])),
            bmax=(float(bmax_v[0]), float(bmax_v[1]), float(bmax_v[2])),
        )
    return out


def parse_bsp_occluders(bsp: BSP) -> dict[int, OccluderGeometry]:
    """Parse ``LUMP_OCCLUSION`` (v1 & v2) keyed by ``occludernumber`` (0-based index)."""
    occ_raw = bsp.get_lump(BSP_LUMPS.OCCLUSION)
    if not occ_raw or len(occ_raw) < 12:
        return {}

    lump_ver = int(bsp.lumps[BSP_LUMPS.OCCLUSION].version)
    data_rec_size = 40 if lump_ver >= 2 else 36
    try:
        (occ_count,) = struct.unpack_from("<i", occ_raw, 0)
        if occ_count <= 0 or 4 + occ_count * data_rec_size + 4 > len(occ_raw):
            return {}
        off = 4
        occ_headers = []
        for _ in range(occ_count):
            if lump_ver >= 2:
                flags, first_poly, poly_count, mx, my, mz, Mx, My, Mz, _area = struct.unpack_from("<iii6fi", occ_raw, off)
            else:
                flags, first_poly, poly_count, mx, my, mz, Mx, My, Mz = struct.unpack_from("<iii6f", occ_raw, off)
            off += data_rec_size
            occ_headers.append((flags, first_poly, poly_count))

        (poly_data_count,) = struct.unpack_from("<i", occ_raw, off)
        off += 4
        if poly_data_count < 0 or off + poly_data_count * 12 + 4 > len(occ_raw):
            return {}
        poly_headers = [struct.unpack_from("<iii", occ_raw, off + i * 12) for i in range(poly_data_count)]
        off += poly_data_count * 12

        (vert_ind_count,) = struct.unpack_from("<i", occ_raw, off)
        off += 4
        if vert_ind_count < 0 or off + vert_ind_count * 4 > len(occ_raw):
            return {}
        vert_inds = struct.unpack_from(f"<{vert_ind_count}i", occ_raw, off)
    except struct.error:
        return {}

    verts = bsp.vertexes
    planes = bsp.planes
    out: dict[int, OccluderGeometry] = {}
    for idx, (flags, first_poly, poly_count) in enumerate(occ_headers):
        if poly_count <= 0:
            continue
        polys: list[tuple[np.ndarray, np.ndarray]] = []
        for p_idx in range(first_poly, min(first_poly + poly_count, len(poly_headers))):
            first_vi, v_count, plane_num = poly_headers[p_idx]
            if v_count < 3 or first_vi < 0 or first_vi + v_count > len(vert_inds):
                continue
            pts_list = []
            valid = True
            for vi in vert_inds[first_vi : first_vi + v_count]:
                if 0 <= vi < len(verts):
                    v = verts[vi]
                    pts_list.append((float(v.x), float(v.y), float(v.z)))
                else:
                    valid = False
                    break
            if not valid or len(pts_list) < 3:
                continue
            arr = np.asarray(pts_list, dtype=np.float64)
            if 0 <= plane_num < len(planes):
                pn = planes[plane_num].normal
                n_out = np.array([float(pn.x), float(pn.y), float(pn.z)], dtype=np.float64)
            else:
                n_out = -newell_normal(arr)
            nlen = float(np.linalg.norm(n_out))
            if nlen > 1e-7:
                polys.append((arr, n_out / nlen))
        if polys:
            stacked = np.vstack([p for p, _ in polys])
            rmin, rmax = stacked.min(axis=0), stacked.max(axis=0)
            out[idx] = OccluderGeometry(
                occluder_index=idx,
                flags=int(flags),
                bmin=(float(rmin[0]), float(rmin[1]), float(rmin[2])),
                bmax=(float(rmax[0]), float(rmax[1]), float(rmax[2])),
                polygons=tuple(polys),
            )
    return out


# ---------------------------------------------------------------------------
# Static Props, Overlays & Cubemaps
# ---------------------------------------------------------------------------


def emit_static_props(vmf: VMF, props: list[StaticProp], id_pool: HammerIdPool) -> int:
    """Reconstruct ``prop_static`` entities (plus deduplicated ``info_lighting`` targets)."""
    lighting_cache: dict[tuple[float, float, float], str] = {}
    count = 0
    for sp in props:
        model = str(sp.model or "").strip()
        if not model:
            continue
        ent = vmf.create_ent(classname="prop_static")
        ent.id = id_pool.alloc()
        ent["model"] = model
        ent["origin"] = fmt_vec(sp.origin)
        ent["angles"] = f"{fmt_num(float(sp.angles.pitch))} {fmt_num(float(sp.angles.yaw))} {fmt_num(float(sp.angles.roll))}"
        ent["skin"] = str(int(sp.skin))
        ent["solid"] = str(int(sp.solidity))

        flags = sp.flags
        does_fade = StaticPropFlags.DOES_FADE in flags
        min_fade, max_fade = float(sp.min_fade), float(sp.max_fade)
        if not does_fade and min_fade == 0.0 and max_fade == 0.0:
            ent["fademindist"] = "-1"
            ent["fademaxdist"] = "0"
        else:
            ent["fademindist"] = fmt_num(min_fade)
            ent["fademaxdist"] = fmt_num(max_fade)
        ent["fadescale"] = fmt_num(float(sp.fade_scale))

        ent["rendercolor"] = f"{int(round(sp.tint.x))} {int(round(sp.tint.y))} {int(round(sp.tint.z))}"
        if int(sp.renderfx) != 255:
            ent["renderamt"] = str(int(sp.renderfx))

        sx, sy, sz = float(sp.scaling.x), float(sp.scaling.y), float(sp.scaling.z)
        if abs(sx - 1.0) > 1e-4 or abs(sy - 1.0) > 1e-4 or abs(sz - 1.0) > 1e-4:
            if abs(sx - sy) < 1e-4 and abs(sx - sz) < 1e-4:
                ent["uniformscale"] = fmt_num(sx)
            else:
                ent["modelscale"] = f"{fmt_num(sx)} {fmt_num(sy)} {fmt_num(sz)}"

        ent["disableshadows"] = "1" if (StaticPropFlags.NO_SHADOW in flags) else "0"
        ent["disableselfshadowing"] = "1" if (StaticPropFlags.NO_SELF_SHADOWING in flags) else "0"
        ent["disablevertexlighting"] = "1" if (StaticPropFlags.NO_PER_VERTEX_LIGHTING in flags) else "0"
        ent["ignorenormals"] = "1" if (StaticPropFlags.IGNORE_NORMALS in flags) else "0"
        ent["screenspacefade"] = "1" if (StaticPropFlags.SCREEN_SPACE_FADE in flags) else "0"
        if StaticPropFlags.NO_FLASHLIGHT in flags:
            ent["disableflashlight"] = "1"
        if sp.disable_on_xbox:
            ent["disableX360"] = "1"
        for k, val in (
            ("mindxlevel", sp.min_dx_level),
            ("maxdxlevel", sp.max_dx_level),
            ("mincpulevel", sp.min_cpu_level),
            ("maxcpulevel", sp.max_cpu_level),
            ("mingpulevel", sp.min_gpu_level),
            ("maxgpulevel", sp.max_gpu_level),
        ):
            if val:
                ent[k] = str(int(val))

        if StaticPropFlags.HAS_LIGHTING_ORIGIN in flags:
            lkey = (round(float(sp.lighting.x), 2), round(float(sp.lighting.y), 2), round(float(sp.lighting.z), 2))
            lname = lighting_cache.get(lkey)
            if lname is None:
                lname = f"mapire_lighting_{len(lighting_cache) + 1}"
                lighting_cache[lkey] = lname
                l_ent = vmf.create_ent(classname="info_lighting")
                l_ent.id = id_pool.alloc()
                l_ent["targetname"] = lname
                l_ent["origin"] = fmt_vec(lkey)
            ent["lightingorigin"] = lname
        count += 1
    return count


def emit_overlays(
    vmf: VMF,
    overlays: list[Overlay],
    *,
    mat_resolver: BspMaterialResolver,
    face_id_to_vmf_side: dict[int, int],
    id_pool: HammerIdPool,
) -> int:
    """Reconstruct ``info_overlay`` entities with exact basis vectors, UVs, and side IDs."""
    count = 0
    for ov in overlays:
        mat = mat_resolver.resolve(ov.texture.mat if ov.texture is not None else "")
        if (not mat or mat.lower() in ("/frontbuffer", "frontbuffer")) and not ov.faces:
            continue
        side_ids: list[int] = []
        seen_sides: set[int] = set()
        for fidx in ov.faces:
            sid = face_id_to_vmf_side.get(int(fidx))
            if sid is not None and sid not in seen_sides:
                seen_sides.add(sid)
                side_ids.append(sid)

        basis_v = ov.basis_v
        ent = vmf.create_ent(classname="info_overlay")
        ent.id = id_pool.alloc()
        ent["origin"] = fmt_vec(ov.origin)
        ent["angles"] = "0 0 0"
        ent["material"] = mat
        ent["sides"] = " ".join(str(s) for s in side_ids)
        ent["BasisOrigin"] = fmt_vec(ov.origin)
        ent["BasisNormal"] = fmt_vec(ov.normal)
        ent["BasisU"] = fmt_vec((float(ov.basis_u.x), float(ov.basis_u.y), float(ov.basis_u.z)))
        ent["BasisV"] = fmt_vec((float(basis_v.x), float(basis_v.y), float(basis_v.z)))
        ent["uv0"] = f"{fmt_num(float(ov.uv1.x))} {fmt_num(float(ov.uv1.y))} 0"
        ent["uv1"] = f"{fmt_num(float(ov.uv2.x))} {fmt_num(float(ov.uv2.y))} 0"
        ent["uv2"] = f"{fmt_num(float(ov.uv3.x))} {fmt_num(float(ov.uv3.y))} 0"
        ent["uv3"] = f"{fmt_num(float(ov.uv4.x))} {fmt_num(float(ov.uv4.y))} 0"
        ent["StartU"] = fmt_num(float(ov.u_min))
        ent["EndU"] = fmt_num(float(ov.u_max))
        ent["StartV"] = fmt_num(float(ov.v_min))
        ent["EndV"] = fmt_num(float(ov.v_max))
        ent["RenderOrder"] = str(int(ov.render_order))
        ent["fademindist"] = fmt_num(float(ov.fade_min))
        ent["fademaxdist"] = fmt_num(float(ov.fade_max))
        for k, val in (
            ("mincpulevel", ov.min_cpu),
            ("maxcpulevel", ov.max_cpu),
            ("mingpulevel", ov.min_gpu),
            ("maxgpulevel", ov.max_gpu),
        ):
            if val:
                ent[k] = str(int(val))
        count += 1
    return count


def emit_cubemaps(vmf: VMF, bsp: BSP, id_pool: HammerIdPool) -> int:
    """Reconstruct ``env_cubemap`` entities from ``LUMP_CUBEMAPS`` without duplicates."""
    existing_origins: set[tuple[int, int, int]] = set()
    for ent in vmf.entities:
        if str(ent.get("classname", "")).strip().lower() == "env_cubemap":
            ox, oy, oz = parse_origin_vec(str(ent.get("origin", "")))
            existing_origins.add((int(round(ox)), int(round(oy)), int(round(oz))))

    count = 0
    for cm in bsp.cubemaps:
        key = (int(round(float(cm.origin.x))), int(round(float(cm.origin.y))), int(round(float(cm.origin.z))))
        if key in existing_origins:
            continue
        existing_origins.add(key)
        ent = vmf.create_ent(classname="env_cubemap")
        ent.id = id_pool.alloc()
        ent["origin"] = f"{key[0]} {key[1]} {key[2]}"
        ent["cubemapsize"] = str(int(cm.size))
        count += 1
    return count


__all__ = [
    "AreaportalGeometry",
    "BspDispInfoRecord",
    "BspMaterialResolver",
    "HammerIdPool",
    "OccluderGeometry",
    "build_displacement_solid",
    "build_pakfile_patch_map",
    "emit_cubemaps",
    "emit_overlays",
    "emit_static_props",
    "extract_custom_bsp_pakfile_assets",
    "fmt_num",
    "fmt_vec",
    "parse_bsp_areaportals",
    "parse_bsp_dispinfos",
    "parse_bsp_occluders",
    "parse_origin_vec",
]
