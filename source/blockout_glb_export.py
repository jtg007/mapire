"""Stdlib + NumPy glTF 2.0 binary (``.glb``) reference exporter for ``ConvexBrush`` blockouts (Etappe 4a.3).

Zero third-party packages (uses only ``struct``, ``json``, ``numpy``, :mod:`core`,
and :mod:`source.glb_read`). Strictly Qt-/UI-/tools-free (``source/`` layer, < 1,000 lines).

Key guarantees:
- Exact mathematical inverse of :mod:`source.glb_read` / :func:`core.mesh_geometry.transform_mesh_scale_normals`:
  Source Z-up Hammer Units relative to deterministic floor-center ``anchor_hu`` ->
  glTF 2.0 Y-up meters ``(dx/S, dz/S, -dy/S)`` with outward normals ``(nx, nz, -ny)``
  and normalized UVs.
- Named sub-nodes per ``(brush, material)`` for clean Blender inspection/over-modeling,
  plus optional watertight ``UCX_<brush_id>`` convex collision sub-nodes so roundtripped
  openings (e.g. punched hangar gates) remain 100 % open & drivable upon Stage-2B
  ``.glb -> .mprefab`` re-import!
- Embeds ``mapire_blockout_v1`` metadata inside glTF ``asset.extras`` (and optional
  ``*.blockout.json`` sidecar manifest) storing exact ``anchor_hu``, ``source_brush_ids``,
  world bounds, and ``hu_per_meter`` scale factor.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import struct
from typing import Any, Mapping, Sequence

import numpy as np

from core.atomic_io import atomic_write_bytes, atomic_write_text
from core.blockout_vis_sealer import compute_blockout_bounds_and_anchor_hu
from core.collision_validation import DEFAULT_GLB_SCALE_PRESET, resolve_glb_hu_per_meter
from core.convex_brush import ConvexBrush
from core.convex_brush_uv import material_basename

from .glb_read import parse_glb_container

BLOCKOUT_METADATA_SCHEMA: str = "mapire_blockout_v1"
_GLB_MAGIC: int = 0x46546C67  # b"glTF"
_GLB_VERSION: int = 2
_CHUNK_JSON: int = 0x4E4F534A  # b"JSON"
_CHUNK_BIN: int = 0x004E4942  # b"BIN\x00"
_UV_TEXEL_TILE: float = 512.0
_SLUG_RE = re.compile(r"[^a-z0-9_]+")


class BlockoutGlbExportError(ValueError):
    """Raised when ``ConvexBrush`` blockout export to ``.glb`` fails validation."""


@dataclass(frozen=True)
class BlockoutGlbExportResult:
    """Verified outcome of one ``ConvexBrush`` -> ``.glb`` reference export."""

    output_path: Path
    sidecar_path: Path | None
    sha256: str
    byte_size: int
    anchor_hu: tuple[float, float, float]
    bounds_min_hu: tuple[float, float, float]
    bounds_max_hu: tuple[float, float, float]
    source_brush_ids: tuple[str, ...]
    scale_mode: str
    hu_per_meter: float
    visual_node_count: int
    collision_hull_count: int
    triangle_count: int
    vertex_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path),
            "sidecar_path": str(self.sidecar_path) if self.sidecar_path else None,
            "sha256": self.sha256,
            "byte_size": int(self.byte_size),
            "anchor_hu": [round(v, 4) for v in self.anchor_hu],
            "bounds_min_hu": [round(v, 4) for v in self.bounds_min_hu],
            "bounds_max_hu": [round(v, 4) for v in self.bounds_max_hu],
            "source_brush_ids": list(self.source_brush_ids),
            "scale_mode": self.scale_mode,
            "hu_per_meter": round(float(self.hu_per_meter), 6),
            "visual_node_count": int(self.visual_node_count),
            "collision_hull_count": int(self.collision_hull_count),
            "triangle_count": int(self.triangle_count),
            "vertex_count": int(self.vertex_count),
        }


def _slugify(raw: str) -> str:
    slug = _SLUG_RE.sub("_", str(raw or "").strip().lower()).strip("_")
    return slug or "material"


def _material_pbr_color(material_name: str) -> list[float]:
    """Subtle deterministic PBR base color per Source material for readable Blender blockouts."""
    low = str(material_name or "").lower()
    if "nodraw" in low:
        return [0.85, 0.72, 0.22, 1.0]
    if "playerclip" in low:
        return [0.85, 0.35, 0.75, 1.0]
    if "clip" in low:
        return [0.85, 0.25, 0.25, 1.0]
    if "metal" in low or "steel" in low:
        return [0.50, 0.56, 0.62, 1.0]
    if "brick" in low:
        return [0.68, 0.38, 0.30, 1.0]
    if "wood" in low:
        return [0.58, 0.44, 0.30, 1.0]
    if "concrete" in low or "stone" in low or "rock" in low:
        return [0.62, 0.63, 0.61, 1.0]
    # Deterministic gentle tint from material hash.
    digest = hashlib.sha256(low.encode("utf-8")).digest()
    r = 0.42 + (digest[0] / 255.0) * 0.32
    g = 0.42 + (digest[1] / 255.0) * 0.32
    b = 0.42 + (digest[2] / 255.0) * 0.32
    return [round(r, 4), round(g, 4), round(b, 4), 1.0]


def _source_points_to_gltf_f32(
    pts_src_f64: np.ndarray,
    anchor_hu: tuple[float, float, float],
    hu_per_meter: float,
) -> np.ndarray:
    """Exact inverse of ``core.mesh_geometry`` glTF->Source conversion (Z-up HU -> Y-up m)."""
    inv_s = 1.0 / float(hu_per_meter)
    dx = pts_src_f64[:, 0] - float(anchor_hu[0])
    dy = pts_src_f64[:, 1] - float(anchor_hu[1])
    dz = pts_src_f64[:, 2] - float(anchor_hu[2])
    out = np.empty((pts_src_f64.shape[0], 3), dtype=np.float32)
    out[:, 0] = (dx * inv_s).astype(np.float32)
    out[:, 1] = (dz * inv_s).astype(np.float32)
    out[:, 2] = (-dy * inv_s).astype(np.float32)
    return np.ascontiguousarray(out, dtype=np.float32)


def _source_normals_to_gltf_f32(norms_src_f64: np.ndarray) -> np.ndarray:
    out = np.empty((norms_src_f64.shape[0], 3), dtype=np.float64)
    out[:, 0] = norms_src_f64[:, 0]
    out[:, 1] = norms_src_f64[:, 2]
    out[:, 2] = -norms_src_f64[:, 1]
    lens = np.linalg.norm(out, axis=1, keepdims=True)
    out = np.where(lens > 1e-12, out / np.maximum(lens, 1e-12), np.array([[0.0, 1.0, 0.0]]))
    return np.ascontiguousarray(out, dtype=np.float32)


def _build_welded_hull_mesh_for_brush(
    brush: ConvexBrush,
    anchor_hu: tuple[float, float, float],
    hu_per_meter: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly watertight welded ``(pos_gltf_f32, norm_gltf_f32, idx_u32)`` for ``UCX_*``."""
    geom = brush.geometry()
    vert_map: dict[tuple[int, int, int], int] = {}
    verts_src: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []

    def _intern(pt: np.ndarray) -> int:
        key = (int(round(float(pt[0]) * 1e3)), int(round(float(pt[1]) * 1e3)), int(round(float(pt[2]) * 1e3)))
        idx = vert_map.get(key)
        if idx is None:
            idx = len(verts_src)
            vert_map[key] = idx
            verts_src.append((float(pt[0]), float(pt[1]), float(pt[2])))
        return idx

    for face in geom.faces:
        if face.vertices.shape[0] < 3:
            continue
        ring = [_intern(face.vertices[k]) for k in range(face.vertices.shape[0])]
        i0 = ring[0]
        for k in range(1, len(ring) - 1):
            a, b = ring[k], ring[k + 1]
            if i0 != a and a != b and b != i0:
                tris.append((i0, a, b))

    v_src = np.asarray(verts_src, dtype=np.float64)
    idx_arr = np.asarray(tris, dtype=np.uint32)
    pos_gltf = _source_points_to_gltf_f32(v_src, anchor_hu, hu_per_meter)
    # Smooth outward vertex normals for valid glTF primitive completeness.
    acc = np.zeros_like(v_src, dtype=np.float64)
    if idx_arr.shape[0] > 0:
        v0 = v_src[idx_arr[:, 0]]
        fn = np.cross(v_src[idx_arr[:, 1]] - v0, v_src[idx_arr[:, 2]] - v0)
        np.add.at(acc, idx_arr[:, 0], fn)
        np.add.at(acc, idx_arr[:, 1], fn)
        np.add.at(acc, idx_arr[:, 2], fn)
    norm_gltf = _source_normals_to_gltf_f32(acc)
    return pos_gltf, norm_gltf, np.ascontiguousarray(idx_arr.reshape(-1), dtype=np.uint32)


class _GlbBinBuilder:
    """Minimal 4-byte-aligned glTF 2.0 BIN buffer & accessor builder (stdlib + NumPy only)."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.buffer_views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []

    def _align4(self) -> None:
        rem = len(self.buf) % 4
        if rem:
            self.buf.extend(b"\x00" * (4 - rem))

    def add_vec3_f32(self, arr: np.ndarray, *, with_minmax: bool = False) -> int:
        data = np.ascontiguousarray(arr, dtype="<f4").reshape(-1, 3)
        self._align4()
        offset = len(self.buf)
        raw = data.tobytes()
        self.buf.extend(raw)
        bv_idx = len(self.buffer_views)
        self.buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": 34962})
        acc: dict[str, Any] = {
            "bufferView": bv_idx, "componentType": 5126, "count": int(data.shape[0]), "type": "VEC3",
        }
        if with_minmax and data.shape[0] > 0:
            acc["min"] = [float(v) for v in np.min(data, axis=0).tolist()]
            acc["max"] = [float(v) for v in np.max(data, axis=0).tolist()]
        acc_idx = len(self.accessors)
        self.accessors.append(acc)
        return acc_idx

    def add_vec2_f32(self, arr: np.ndarray) -> int:
        data = np.ascontiguousarray(arr, dtype="<f4").reshape(-1, 2)
        self._align4()
        offset = len(self.buf)
        raw = data.tobytes()
        self.buf.extend(raw)
        bv_idx = len(self.buffer_views)
        self.buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": 34962})
        acc_idx = len(self.accessors)
        self.accessors.append({
            "bufferView": bv_idx, "componentType": 5126, "count": int(data.shape[0]), "type": "VEC2",
        })
        return acc_idx

    def add_scalar_u32(self, arr: np.ndarray) -> int:
        data = np.ascontiguousarray(arr, dtype="<u4").reshape(-1)
        self._align4()
        offset = len(self.buf)
        raw = data.tobytes()
        self.buf.extend(raw)
        bv_idx = len(self.buffer_views)
        self.buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": 34963})
        acc_idx = len(self.accessors)
        self.accessors.append({
            "bufferView": bv_idx, "componentType": 5125, "count": int(data.shape[0]), "type": "SCALAR",
        })
        return acc_idx


def build_blockout_glb_bytes(
    brushes: Sequence[ConvexBrush],
    *,
    scale_preset: str | float | int = DEFAULT_GLB_SCALE_PRESET,
    include_collision_hulls: bool = True,
    anchor_override_hu: tuple[float, float, float] | None = None,
) -> tuple[bytes, dict[str, Any], int, int, int, int]:
    """Serialize ``1..N`` :class:`ConvexBrush` solids into standard glTF 2.0 binary ``.glb`` bytes.

    Returns ``(glb_bytes, blockout_metadata, visual_nodes, collision_hulls, tri_count, vert_count)``.
    """
    if not brushes:
        raise BlockoutGlbExportError("At least one ConvexBrush is required to export a blockout .glb.")
    ordered = tuple(brushes)
    scale_mode, hu_per_meter = resolve_glb_hu_per_meter(scale_preset)
    bmin, bmax, auto_anchor = compute_blockout_bounds_and_anchor_hu(ordered)
    anchor = (
        (round(float(anchor_override_hu[0]), 4), round(float(anchor_override_hu[1]), 4), round(float(anchor_override_hu[2]), 4))
        if anchor_override_hu is not None
        else auto_anchor
    )

    builder = _GlbBinBuilder()
    materials: list[dict[str, Any]] = []
    mat_index_by_key: dict[str, int] = {}

    def _get_mat_idx(mat_name: str) -> int:
        key = str(mat_name or "default").strip().lower() or "default"
        existing = mat_index_by_key.get(key)
        if existing is not None:
            return existing
        idx = len(materials)
        mat_index_by_key[key] = idx
        materials.append({
            "name": _slugify(material_basename(key)),
            "pbrMetallicRoughness": {
                "baseColorFactor": _material_pbr_color(key),
                "metallicFactor": 0.1 if ("metal" in key or "steel" in key) else 0.0,
                "roughnessFactor": 0.78,
            },
            "extras": {"source_material": key},
        })
        return idx

    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    root_children: list[int] = []
    visual_node_count = 0
    collision_hull_count = 0
    total_tris = 0
    total_verts = 0

    for br in ordered:
        geom = br.geometry()
        by_mat: dict[str, list[Any]] = {}
        non_nodraw_faces = [f for f in geom.faces if material_basename(f.material) != "toolsnodraw"]
        faces_to_emit = non_nodraw_faces if non_nodraw_faces else list(geom.faces)
        for face in faces_to_emit:
            if face.vertices.shape[0] < 3:
                continue
            by_mat.setdefault(face.material, []).append(face)

        for mat_name in sorted(by_mat.keys()):
            mat_faces = by_mat[mat_name]
            v_chunks: list[np.ndarray] = []
            n_chunks: list[np.ndarray] = []
            uv_chunks: list[np.ndarray] = []
            i_chunks: list[np.ndarray] = []
            v_base = 0
            for face in mat_faces:
                k = int(face.vertices.shape[0])
                v_chunks.append(face.vertices.astype(np.float64))
                n_chunks.append(np.tile(np.asarray(face.normal, dtype=np.float64), (k, 1)))
                uv_chunks.append((face.uvs.astype(np.float64) / _UV_TEXEL_TILE).astype(np.float32))
                tris = np.array([[v_base, v_base + t, v_base + t + 1] for t in range(1, k - 1)], dtype=np.uint32)
                i_chunks.append(tris)
                v_base += k
            if not i_chunks:
                continue
            pos_gltf = _source_points_to_gltf_f32(np.vstack(v_chunks), anchor, hu_per_meter)
            norm_gltf = _source_normals_to_gltf_f32(np.vstack(n_chunks))
            uv_gltf = np.ascontiguousarray(np.vstack(uv_chunks), dtype=np.float32)
            idx_flat = np.ascontiguousarray(np.vstack(i_chunks).reshape(-1), dtype=np.uint32)

            pos_acc = builder.add_vec3_f32(pos_gltf, with_minmax=True)
            norm_acc = builder.add_vec3_f32(norm_gltf, with_minmax=False)
            uv_acc = builder.add_vec2_f32(uv_gltf)
            idx_acc = builder.add_scalar_u32(idx_flat)
            mat_idx = _get_mat_idx(mat_name)

            mat_slug = _slugify(material_basename(mat_name))
            node_name = f"blockout_{_slugify(br.brush_id)}" if len(by_mat) == 1 else f"blockout_{_slugify(br.brush_id)}_{mat_slug}"
            mesh_idx = len(meshes)
            meshes.append({
                "name": node_name,
                "primitives": [{
                    "attributes": {"POSITION": pos_acc, "NORMAL": norm_acc, "TEXCOORD_0": uv_acc},
                    "indices": idx_acc,
                    "material": mat_idx,
                    "mode": 4,
                }],
            })
            node_idx = len(nodes)
            nodes.append({"name": node_name, "mesh": mesh_idx, "extras": {"brush_id": br.brush_id, "source_material": mat_name}})
            root_children.append(node_idx)
            visual_node_count += 1
            total_verts += int(pos_gltf.shape[0])
            total_tris += int(idx_flat.shape[0] // 3)

        if include_collision_hulls and collision_hull_count < 32:
            c_pos, c_norm, c_idx = _build_welded_hull_mesh_for_brush(br, anchor, hu_per_meter)
            if c_pos.shape[0] >= 4 and c_idx.shape[0] >= 12:
                pos_acc = builder.add_vec3_f32(c_pos, with_minmax=True)
                norm_acc = builder.add_vec3_f32(c_norm, with_minmax=False)
                idx_acc = builder.add_scalar_u32(c_idx)
                ucx_name = f"UCX_{_slugify(br.brush_id)}"
                mesh_idx = len(meshes)
                meshes.append({
                    "name": ucx_name,
                    "primitives": [{
                        "attributes": {"POSITION": pos_acc, "NORMAL": norm_acc},
                        "indices": idx_acc,
                        "mode": 4,
                    }],
                })
                node_idx = len(nodes)
                nodes.append({"name": ucx_name, "mesh": mesh_idx, "extras": {"brush_id": br.brush_id, "role": "collision"}})
                root_children.append(node_idx)
                collision_hull_count += 1

    if visual_node_count == 0:
        raise BlockoutGlbExportError("Selected brushes produced zero exportable triangles.")

    blockout_meta: dict[str, Any] = {
        "schema": BLOCKOUT_METADATA_SCHEMA,
        "anchor_hu": [round(v, 4) for v in anchor],
        "source_brush_ids": [b.brush_id for b in ordered],
        "bounds_min_hu": [round(v, 4) for v in bmin],
        "bounds_max_hu": [round(v, 4) for v in bmax],
        "scale_mode": scale_mode,
        "hu_per_meter": round(float(hu_per_meter), 6),
        "coordinate_system": "gltf_yup_meters_from_source_zup_hu",
        "include_collision_hulls": bool(include_collision_hulls),
    }

    builder._align4()
    bin_bytes = bytes(builder.buf)
    gltf_doc: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": f"Mapire Blockout Exporter ({BLOCKOUT_METADATA_SCHEMA})",
            "extras": {BLOCKOUT_METADATA_SCHEMA: blockout_meta},
        },
        "scene": 0,
        "scenes": [{"name": "MapireBlockout", "nodes": root_children}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": builder.accessors,
        "bufferViews": builder.buffer_views,
        "buffers": [{"byteLength": len(bin_bytes)}],
    }

    json_raw = json.dumps(gltf_doc, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    json_pad = (4 - (len(json_raw) % 4)) % 4
    json_chunk = json_raw + (b" " * json_pad)

    total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_bytes)
    header = struct.pack("<III", _GLB_MAGIC, _GLB_VERSION, total_len)
    c_json = struct.pack("<II", len(json_chunk), _CHUNK_JSON) + json_chunk
    c_bin = struct.pack("<II", len(bin_bytes), _CHUNK_BIN) + bin_bytes
    return header + c_json + c_bin, blockout_meta, visual_node_count, collision_hull_count, total_tris, total_verts


def export_blockout_brushes_to_glb(
    brushes: Sequence[ConvexBrush],
    output_path: str | Path,
    *,
    scale_preset: str | float | int = DEFAULT_GLB_SCALE_PRESET,
    include_collision_hulls: bool = True,
    write_sidecar: bool = True,
    anchor_override_hu: tuple[float, float, float] | None = None,
) -> BlockoutGlbExportResult:
    """Export ``1..N`` :class:`ConvexBrush` solids atomically to a glTF 2.0 ``.glb`` (+ optional sidecar)."""
    out_p = Path(output_path).resolve()
    if out_p.suffix.lower() != ".glb":
        out_p = out_p.with_suffix(".glb")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    glb_bytes, meta, vis_nodes, col_hulls, n_tris, n_verts = build_blockout_glb_bytes(
        brushes,
        scale_preset=scale_preset,
        include_collision_hulls=include_collision_hulls,
        anchor_override_hu=anchor_override_hu,
    )
    atomic_write_bytes(out_p, glb_bytes)
    sha256 = hashlib.sha256(glb_bytes).hexdigest()

    sidecar_p: Path | None = None
    if write_sidecar:
        sidecar_p = out_p.with_suffix(".blockout.json")
        sidecar_payload = {**meta, "glb_file": out_p.name, "glb_sha256": sha256}
        atomic_write_text(sidecar_p, json.dumps(sidecar_payload, indent=2, ensure_ascii=False) + "\n")

    return BlockoutGlbExportResult(
        output_path=out_p,
        sidecar_path=sidecar_p,
        sha256=sha256,
        byte_size=len(glb_bytes),
        anchor_hu=(float(meta["anchor_hu"][0]), float(meta["anchor_hu"][1]), float(meta["anchor_hu"][2])),
        bounds_min_hu=(float(meta["bounds_min_hu"][0]), float(meta["bounds_min_hu"][1]), float(meta["bounds_min_hu"][2])),
        bounds_max_hu=(float(meta["bounds_max_hu"][0]), float(meta["bounds_max_hu"][1]), float(meta["bounds_max_hu"][2])),
        source_brush_ids=tuple(str(x) for x in meta["source_brush_ids"]),
        scale_mode=str(meta["scale_mode"]),
        hu_per_meter=float(meta["hu_per_meter"]),
        visual_node_count=vis_nodes,
        collision_hull_count=col_hulls,
        triangle_count=n_tris,
        vertex_count=n_verts,
    )


def read_blockout_glb_metadata(glb_source: str | Path | bytes) -> dict[str, Any] | None:
    """Read embedded ``mapire_blockout_v1`` metadata from a ``.glb`` file or byte payload, if present."""
    if isinstance(glb_source, (bytes, bytearray, memoryview)):
        raw = bytes(glb_source)
    else:
        p = Path(glb_source)
        if not p.is_file():
            return None
        raw = p.read_bytes()
    gltf, _bin = parse_glb_container(raw)
    asset = gltf.get("asset")
    if not isinstance(asset, Mapping):
        return None
    extras = asset.get("extras")
    if not isinstance(extras, Mapping):
        return None
    blockout = extras.get(BLOCKOUT_METADATA_SCHEMA)
    return dict(blockout) if isinstance(blockout, Mapping) else None


__all__ = [
    "BLOCKOUT_METADATA_SCHEMA",
    "BlockoutGlbExportError",
    "BlockoutGlbExportResult",
    "build_blockout_glb_bytes",
    "export_blockout_brushes_to_glb",
    "read_blockout_glb_metadata",
]
