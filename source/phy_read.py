"""Read-only Source IVP ``.phy`` convex collision hull reader (Source layer).

Decodes VPhysics IVP compact surface ledgetrees directly into engine-neutral
:class:`core.mprefab_collision.MprefabCollisionHull` records and raw NumPy arrays
without ever mutating binary ``.phy`` files.

Strictly Qt-/UI-/tools-free (``source/`` layer, < 200 lines).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import struct

import numpy as np

from core.mprefab_collision import MprefabCollisionHull

_IVP_METERS_TO_HU: float = 1.0 / 0.0254
_SURFACEPROP_RE = re.compile(r'"surfaceprop"\s+"([^"]+)"', re.IGNORECASE)


class PhyParseError(ValueError):
    """Raised when a Source ``.phy`` binary payload is truncated or malformed."""


@dataclass(frozen=True)
class RawPhyHulls:
    """Raw decoded IVP convex hull vertex/triangle buffers in Source Z-up HU."""

    vertices_f64: np.ndarray  # (V, 3) float64
    indices_i32: np.ndarray  # (T, 3) int32
    hull_tri_offsets: tuple[int, ...]
    surfaceprop: str = "default"
    concave: bool = False

    @property
    def hull_count(self) -> int:
        return max(0, len(self.hull_tri_offsets) - 1)


def parse_phy_raw_hulls(phy_bytes: bytes) -> RawPhyHulls | None:
    """Read-only decode of IVP convex collision hulls from a Source ``.phy`` payload.

    Converts IVP meters ``(x, y, z)`` into Source Z-up HU
    ``(x / 0.0254, z / 0.0254, -y / 0.0254)``.
    """

    if len(phy_bytes) < 16:
        raise PhyParseError("Truncated .phy header")
    hdr_size, _hdr_id, solid_count, _checksum = struct.unpack_from("<4i", phy_bytes, 0)
    if hdr_size < 16 or hdr_size > len(phy_bytes):
        raise PhyParseError(f"Invalid .phy header size: {hdr_size}")
    if solid_count <= 0:
        return None

    pos = hdr_size
    all_verts: list[tuple[float, float, float]] = []
    all_tris: list[tuple[int, int, int]] = []
    hull_offsets: list[int] = [0]
    v_base = 0
    total_ledges = 0

    for _s_idx in range(solid_count):
        if pos + 36 > len(phy_bytes):
            raise PhyParseError("Truncated .phy compact surface header")
        solid_size = struct.unpack_from("<i", phy_bytes, pos)[0]
        solid_end = pos + 4 + solid_size
        if solid_size < 80 or solid_end > len(phy_bytes):
            raise PhyParseError(f"Invalid .phy solid size: {solid_size}")
        vphy_magic = phy_bytes[pos + 4 : pos + 8]
        cs_off = pos + 32
        ivps_magic = phy_bytes[cs_off + 44 : cs_off + 48]
        if vphy_magic != b"VPHY" or ivps_magic != b"IVPS":
            raise PhyParseError(f"Unsupported .phy surface magic: {vphy_magic!r}/{ivps_magic!r}")
        lt_root_rel = struct.unpack_from("<i", phy_bytes, cs_off + 32)[0]
        root_off = cs_off + lt_root_rel

        ledges: list[int] = []
        visited_nodes: set[int] = set()
        stack: list[int] = [root_off]
        while stack:
            node_off = stack.pop()
            if node_off in visited_nodes:
                raise PhyParseError("Cycle detected in .phy ledgetree")
            if node_off < cs_off or node_off + 28 > solid_end:
                raise PhyParseError(f"Out-of-bounds .phy ledgetree node offset: {node_off}")
            visited_nodes.add(node_off)
            off_right, off_compact_ledge = struct.unpack_from("<ii", phy_bytes, node_off)
            if off_right == 0:
                ledges.append(node_off + off_compact_ledge)
            else:
                stack.append(node_off + off_right)
                stack.append(node_off + 28)

        for l_off in ledges:
            if l_off < cs_off or l_off + 16 > solid_end:
                raise PhyParseError(f"Out-of-bounds .phy compact ledge offset: {l_off}")
            c_pt_off, _client_data, _bits, n_tris, _pad = struct.unpack_from("<iiIHH", phy_bytes, l_off)
            if n_tris <= 0:
                continue
            pts_base = l_off + c_pt_off
            tri_base = l_off + 16
            if tri_base + n_tris * 16 > solid_end:
                raise PhyParseError("Truncated .phy triangle table")

            raw_tris: list[tuple[int, int, int]] = []
            used_verts: set[int] = set()
            for ti in range(n_tris):
                toff = tri_base + ti * 16
                v0 = struct.unpack_from("<H", phy_bytes, toff + 4)[0]
                v1 = struct.unpack_from("<H", phy_bytes, toff + 8)[0]
                v2 = struct.unpack_from("<H", phy_bytes, toff + 12)[0]
                raw_tris.append((v0, v1, v2))
                used_verts.add(v0)
                used_verts.add(v1)
                used_verts.add(v2)

            ordered_used = sorted(used_verts)
            remap = {old_i: local_i for local_i, old_i in enumerate(ordered_used)}
            for vi in ordered_used:
                v_off = pts_base + vi * 16
                if v_off < cs_off or v_off + 12 > solid_end:
                    raise PhyParseError("Out-of-bounds .phy vertex offset")
                ix, iy, iz = struct.unpack_from("<3f", phy_bytes, v_off)
                all_verts.append((ix * _IVP_METERS_TO_HU, iz * _IVP_METERS_TO_HU, -iy * _IVP_METERS_TO_HU))

            for a, b, c in raw_tris:
                all_tris.append((v_base + remap[a], v_base + remap[b], v_base + remap[c]))
            hull_offsets.append(len(all_tris))
            v_base += len(ordered_used)
            total_ledges += 1

        pos = solid_end

    if total_ledges == 0 or not all_tris:
        return None

    text_section = phy_bytes[pos:].decode("latin-1", errors="replace")
    sp_match = _SURFACEPROP_RE.search(text_section)
    surfaceprop = sp_match.group(1).strip() if sp_match else "default"

    return RawPhyHulls(
        vertices_f64=np.ascontiguousarray(all_verts, dtype=np.float64),
        indices_i32=np.ascontiguousarray(all_tris, dtype=np.int32),
        hull_tri_offsets=tuple(hull_offsets),
        surfaceprop=surfaceprop or "default",
        concave=total_ledges > 1 or solid_count > 1,
    )


def extract_core_collision_hulls_from_phy(phy_bytes: bytes) -> tuple[MprefabCollisionHull, ...]:
    """Decode ``phy_bytes`` into pure-core :class:`MprefabCollisionHull` records (empty tuple on error)."""

    try:
        raw = parse_phy_raw_hulls(phy_bytes)
    except PhyParseError:
        return ()
    if raw is None or raw.hull_count <= 0:
        return ()

    hulls: list[MprefabCollisionHull] = []
    verts_arr = raw.vertices_f64
    tris_arr = raw.indices_i32
    for hi in range(raw.hull_count):
        t0 = raw.hull_tri_offsets[hi]
        t1 = raw.hull_tri_offsets[hi + 1]
        if t1 <= t0:
            continue
        sub_tris = tris_arr[t0:t1]
        used = np.unique(sub_tris.ravel())
        remap = {int(old_idx): new_idx for new_idx, old_idx in enumerate(used.tolist())}
        local_verts = [
            (float(verts_arr[i, 0]), float(verts_arr[i, 1]), float(verts_arr[i, 2]))
            for i in used.tolist()
        ]
        local_tris = [
            (remap[int(a)], remap[int(b)], remap[int(c)])
            for a, b, c in sub_tris.tolist()
        ]
        hull = MprefabCollisionHull.from_vertices_and_triangles(local_verts, local_tris)
        if hull is not None:
            hulls.append(hull)
    return tuple(hulls)


__all__ = [
    "PhyParseError",
    "RawPhyHulls",
    "extract_core_collision_hulls_from_phy",
    "parse_phy_raw_hulls",
]
