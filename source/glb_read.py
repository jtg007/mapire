"""Pure-stdlib/NumPy/Pillow glTF 2.0 binary (``.glb``) container reader & scene-graph resolver.

Zero new third-party pip dependencies (uses only ``struct``, ``json``, ``base64``, ``numpy``,
``Pillow``, :mod:`core.mesh_geometry`, and :mod:`core.collision_validation`).
Strictly Qt-/UI-/tools-free (``source/`` layer, < 1,000 lines).

Key guarantees (``docs/glb_import_and_true_scaling_spec.md``, Schutz 3 & 4):
- Strict 12-byte header & chunk-bounds validation (Magic ``glTF``, version 2, JSON + BIN).
- Rejects all external file/network URIs and path traversal (``..`` / absolute / ``file://``).
- Full scene-graph traversal with ``float64`` TRS / column-major 4x4 matrix composition,
  negative-determinant triangle-winding flip, and exact Inverse-Transpose normal transforms.
- Coordinates & units converted deterministically from glTF (Y-up, right-handed, meters) to
  Source Engine (Z-up, Hammer Units) via :func:`core.mesh_geometry.transform_mesh_scale_normals`
  (native Rust + pure-Python parity).
- Separates visual meshes from explicit ``UCX_*``/``COL_*`` collision hulls, ``VIS_*`` blockers,
  and ``CLIP_*``/``ZONE_*`` volumes.
- Produces :class:`source.mdl_read.ParsedModel` directly for 100% native 3D preview without
  requiring ``studiomdl.exe``.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import re
import struct
from typing import Any, Literal, Mapping

import numpy as np
from PIL import Image, UnidentifiedImageError

from core.collision_validation import (
    DEFAULT_GLB_SCALE_PRESET,
    ExplicitCollisionHullInput,
    classify_glb_node_role,
    resolve_glb_hu_per_meter,
)
from core.mesh_geometry import transform_mesh_scale_normals
from core.mprefab import MprefabVisBlocker, MprefabZone

from .mdl_read import ModelMaterial, ModelSubmesh, ParsedModel

_GLB_MAGIC: int = 0x46546C67  # b"glTF"
_GLB_VERSION: int = 2
_CHUNK_JSON: int = 0x4E4F534A  # b"JSON"
_CHUNK_BIN: int = 0x004E4942  # b"BIN\x00"

_COMPONENT_DTYPE: dict[int, tuple[np.dtype[Any], int]] = {
    5120: (np.dtype("<i1"), 1),
    5121: (np.dtype("<u1"), 1),
    5122: (np.dtype("<i2"), 2),
    5123: (np.dtype("<u2"), 2),
    5125: (np.dtype("<u4"), 4),
    5126: (np.dtype("<f4"), 4),
}
_TYPE_NUM_COMPONENTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}
_MAT_SLUG_RE = re.compile(r"[^a-z0-9_]+")
_MAX_IMAGE_PIXELS: int = 16 * 1024 * 1024  # 4096x4096 decompression-bomb cap


class GlbParseError(ValueError):
    """Raised when a ``.glb`` binary container, accessor, URI, or embedded image is invalid."""

    def __init__(self, message: str, *, code: str = "GLB_PARSE_ERROR") -> None:
        super().__init__(message)
        self.code = str(code)


@dataclass(frozen=True)
class GlbMaterialData:
    """Decoded glTF 2.0 PBR Metallic-Roughness material & embedded textures."""

    index: int
    name: str
    slug: str
    base_color_factor: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    base_color_rgba: np.ndarray | None = None  # uint8 (H, W, 4)
    metallic_factor: float = 0.0
    roughness_factor: float = 0.8
    metallic_roughness_rgb: np.ndarray | None = None  # uint8 (H, W, 3) (G=roughness, B=metallic)
    normal_rgb: np.ndarray | None = None  # uint8 (H, W, 3) OpenGL +Y
    normal_scale: float = 1.0
    occlusion_r: np.ndarray | None = None  # uint8 (H, W) R=AO
    occlusion_strength: float = 1.0
    emissive_factor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    emissive_rgb: np.ndarray | None = None  # uint8 (H, W, 3)
    alpha_mode: Literal["OPAQUE", "MASK", "BLEND"] = "OPAQUE"
    alpha_cutoff: float = 0.5
    double_sided: bool = False


@dataclass(frozen=True)
class GlbVisualSubmesh:
    """Visual mesh primitive(s) merged per material in Source Z-up HU coordinates."""

    material_slug: str
    material_index: int
    vertices_f32: np.ndarray  # (V, 3) float32 Source Z-up HU
    normals_f32: np.ndarray  # (V, 3) float32 unit outward normals
    uvs_f32: np.ndarray  # (V, 2) float32 top-down V (glTF / Source VVD convention)
    indices_i32: np.ndarray  # (T, 3) int32
    tangents_f32: np.ndarray | None = None  # (V, 4) float32 if present


@dataclass(frozen=True)
class ParsedGlbScene:
    """Complete parsed ``.glb`` scene in Source Z-up Hammer Units ready for preview or compilation."""

    source_path: Path | None
    source_sha256: str
    scale_mode: str
    hu_per_meter: float
    visual_submeshes: tuple[GlbVisualSubmesh, ...]
    materials: tuple[GlbMaterialData, ...]
    collision_hulls: tuple[ExplicitCollisionHullInput, ...]
    vis_blockers: tuple[MprefabVisBlocker, ...]
    zones: tuple[MprefabZone, ...]
    bounds_min_hu: tuple[float, float, float]
    bounds_max_hu: tuple[float, float, float]
    triangle_count: int
    vertex_count: int

    def merged_visual_mesh_f64(self) -> tuple[np.ndarray, np.ndarray]:
        """Return all visual submeshes merged into ``(vertices_f64, indices_i32)``."""

        v_chunks: list[np.ndarray] = []
        i_chunks: list[np.ndarray] = []
        v_base = 0
        for sub in self.visual_submeshes:
            v_chunks.append(sub.vertices_f32.astype(np.float64))
            i_chunks.append(sub.indices_i32 + v_base)
            v_base += int(sub.vertices_f32.shape[0])
        if not v_chunks:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
        return (
            np.ascontiguousarray(np.vstack(v_chunks), dtype=np.float64),
            np.ascontiguousarray(np.vstack(i_chunks), dtype=np.int32),
        )


def flip_uv_v_for_smd(uvs_f32: np.ndarray) -> np.ndarray:
    """Convert glTF / Source VVD top-down ``(u, v)`` into StudioMDL ASCII ``.smd`` ``(u, 1.0 - v)``."""

    arr = np.ascontiguousarray(uvs_f32, dtype=np.float32).copy()
    if arr.ndim == 2 and arr.shape[1] >= 2:
        arr[:, 1] = np.float32(1.0) - arr[:, 1]
    return arr


# ------------------------------------------------------------------ Binary Container & URI Guard


def _decode_data_uri(uri: str) -> bytes:
    if not uri.startswith("data:"):
        raise GlbParseError(
            f"External URI {uri!r} is forbidden in .glb imports (embed all buffers/textures inside the .glb).",
            code="GLB_EXTERNAL_URI_FORBIDDEN",
        )
    comma = uri.find(",")
    if comma < 0:
        raise GlbParseError("Malformed data: URI in .glb", code="GLB_INVALID_DATA_URI")
    header = uri[5:comma].lower()
    payload = uri[comma + 1 :]
    if ";base64" not in header:
        raise GlbParseError("Only base64-encoded data: URIs are supported in .glb", code="GLB_INVALID_DATA_URI")
    try:
        return base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise GlbParseError(f"Corrupt base64 data: URI in .glb: {exc}", code="GLB_INVALID_DATA_URI") from exc


def parse_glb_container(raw_bytes: bytes) -> tuple[dict[str, Any], bytes]:
    """Validate a glTF 2.0 binary ``.glb`` header/chunks and return ``(gltf_json, bin_bytes)``."""

    data = bytes(raw_bytes)
    if len(data) < 20:
        raise GlbParseError("File is too small to be a valid glTF 2.0 .glb container (< 20 bytes).")
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    if magic != _GLB_MAGIC:
        raise GlbParseError(f"Invalid .glb magic header: expected b'glTF', got {data[:4]!r}.")
    if version != _GLB_VERSION:
        raise GlbParseError(f"Unsupported .glb version {version}; only glTF 2.0 is supported.")
    if total_len < 20 or total_len > len(data):
        raise GlbParseError(f"Invalid .glb declared length {total_len} (actual file size: {len(data)} bytes).")

    offset = 12
    gltf_json: dict[str, Any] | None = None
    bin_chunk: bytes = b""
    chunk_index = 0

    while offset < total_len:
        if offset + 8 > total_len:
            raise GlbParseError(f"Truncated .glb chunk header at byte offset {offset}.")
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        if chunk_len > total_len - offset:
            raise GlbParseError(
                f"Chunk {chunk_index} declares {chunk_len} bytes exceeding .glb length {total_len}."
            )
        chunk_bytes = data[offset : offset + chunk_len]
        offset += chunk_len

        if chunk_index == 0:
            if chunk_type != _CHUNK_JSON:
                raise GlbParseError("First .glb chunk must be JSON (0x4E4F534A).")
            try:
                parsed = json.loads(chunk_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise GlbParseError(f"Malformed JSON chunk in .glb: {exc}") from exc
            if not isinstance(parsed, dict):
                raise GlbParseError(".glb JSON root must be a JSON object.")
            gltf_json = parsed
        elif chunk_type == _CHUNK_BIN and not bin_chunk:
            bin_chunk = chunk_bytes
        chunk_index += 1

    if gltf_json is None:
        raise GlbParseError("Missing JSON chunk in .glb container.")

    asset = gltf_json.get("asset")
    if isinstance(asset, Mapping):
        ver_str = str(asset.get("version") or "2.0").strip()
        if not ver_str.startswith("2."):
            raise GlbParseError(f"Unsupported glTF asset version {ver_str!r}; expected 2.x.")

    return gltf_json, bin_chunk


def _reject_external_uris(gltf: Mapping[str, Any]) -> None:
    """Reject any external buffer or image URI (path traversal, file://, http://, relative paths)."""

    for section in ("buffers", "images"):
        for idx, item in enumerate(gltf.get(section) or ()):
            if not isinstance(item, Mapping):
                continue
            raw_uri = item.get("uri")
            if raw_uri is not None and str(raw_uri).strip() != "":
                uri = str(raw_uri).strip()
                if not uri.startswith("data:"):
                    raise GlbParseError(
                        f"External URI in {section}[{idx}] ({uri!r}) is forbidden; embed all assets inside the .glb.",
                        code="GLB_EXTERNAL_URI_FORBIDDEN",
                    )


def _resolve_buffers(gltf: Mapping[str, Any], bin_chunk: bytes) -> list[bytes]:
    _reject_external_uris(gltf)
    buffers_meta = gltf.get("buffers") or []
    if not isinstance(buffers_meta, list):
        raise GlbParseError("glTF 'buffers' must be a list.")
    out: list[bytes] = []
    for idx, buf in enumerate(buffers_meta):
        if not isinstance(buf, Mapping):
            raise GlbParseError(f"glTF buffer[{idx}] must be an object.")
        uri = buf.get("uri")
        declared_len = int(buf.get("byteLength", 0))
        if uri is None or str(uri).strip() == "":
            if idx != 0:
                raise GlbParseError(f"glTF buffer[{idx}] missing URI and is not the embedded BIN chunk.")
            payload = bin_chunk
        else:
            payload = _decode_data_uri(str(uri).strip())
        if declared_len < 0 or declared_len > len(payload):
            raise GlbParseError(
                f"glTF buffer[{idx}] byteLength {declared_len} exceeds available buffer size {len(payload)}."
            )
        out.append(payload)
    return out


def _slice_buffer_view(
    gltf: Mapping[str, Any],
    buffers: list[bytes],
    bv_index: int,
) -> tuple[memoryview, int]:
    bvs = gltf.get("bufferViews") or []
    if not isinstance(bvs, list) or not (0 <= bv_index < len(bvs)):
        raise GlbParseError(f"Out-of-bounds bufferView index {bv_index}.")
    bv = bvs[bv_index]
    buf_idx = int(bv.get("buffer", -1))
    if not (0 <= buf_idx < len(buffers)):
        raise GlbParseError(f"bufferView[{bv_index}] references invalid buffer {buf_idx}.")
    buf = buffers[buf_idx]
    b_off = int(bv.get("byteOffset", 0))
    b_len = int(bv.get("byteLength", -1))
    b_stride = int(bv.get("byteStride", 0) or 0)
    if b_off < 0 or b_len < 0 or b_off + b_len > len(buf):
        raise GlbParseError(
            f"bufferView[{bv_index}] slice [{b_off}:{b_off + b_len}] exceeds buffer[{buf_idx}] ({len(buf)} bytes)."
        )
    return memoryview(buf)[b_off : b_off + b_len], b_stride


def _decode_raw_elements(
    view: memoryview,
    *,
    byte_offset: int,
    byte_stride: int,
    count: int,
    dtype: np.dtype[Any],
    elem_bytes: int,
    num_comp: int,
) -> np.ndarray:
    row_bytes = elem_bytes * num_comp
    stride = byte_stride if byte_stride > 0 else row_bytes
    if stride < row_bytes:
        raise GlbParseError(f"Invalid bufferView byteStride {stride} < element size {row_bytes}.")
    if count == 0:
        return np.zeros((0, num_comp) if num_comp > 1 else (0,), dtype=dtype)
    needed = byte_offset + (count - 1) * stride + row_bytes
    if byte_offset < 0 or needed > len(view):
        raise GlbParseError(f"Accessor slice [{byte_offset}:{needed}] exceeds bufferView ({len(view)} bytes).")
    if stride == row_bytes:
        arr = np.frombuffer(view, dtype=dtype, count=count * num_comp, offset=byte_offset).copy()
        return arr.reshape(count, num_comp) if num_comp > 1 else arr
    raw_u8 = np.frombuffer(view, dtype=np.uint8, count=needed - byte_offset, offset=byte_offset)
    strided = np.lib.stride_tricks.as_strided(raw_u8, shape=(count, row_bytes), strides=(stride, 1))
    packed = np.ascontiguousarray(strided).view(dtype)
    return packed.reshape(count, num_comp) if num_comp > 1 else packed.reshape(count)


def _normalize_int_accessor(arr: np.ndarray, comp_type: int) -> np.ndarray:
    if comp_type == 5121:  # u8
        return arr.astype(np.float32) / np.float32(255.0)
    if comp_type == 5123:  # u16
        return arr.astype(np.float32) / np.float32(65535.0)
    if comp_type == 5120:  # i8
        return np.maximum(arr.astype(np.float32) / np.float32(127.0), np.float32(-1.0))
    if comp_type == 5122:  # i16
        return np.maximum(arr.astype(np.float32) / np.float32(32767.0), np.float32(-1.0))
    return arr.astype(np.float32)


def _read_accessor(gltf: Mapping[str, Any], buffers: list[bytes], acc_index: int) -> np.ndarray:
    accs = gltf.get("accessors") or []
    if not isinstance(accs, list) or not (0 <= acc_index < len(accs)):
        raise GlbParseError(f"Out-of-bounds accessor index {acc_index}.")
    acc = accs[acc_index]
    comp_type = int(acc.get("componentType", 0))
    acc_type = str(acc.get("type") or "")
    count = int(acc.get("count", -1))
    if comp_type not in _COMPONENT_DTYPE:
        raise GlbParseError(f"Unsupported accessor componentType {comp_type}.")
    if acc_type not in _TYPE_NUM_COMPONENTS:
        raise GlbParseError(f"Unsupported accessor type {acc_type!r}.")
    if count < 0:
        raise GlbParseError(f"Invalid negative accessor count {count}.")
    dtype, elem_bytes = _COMPONENT_DTYPE[comp_type]
    num_comp = _TYPE_NUM_COMPONENTS[acc_type]

    if "bufferView" in acc and acc["bufferView"] is not None:
        view, bv_stride = _slice_buffer_view(gltf, buffers, int(acc["bufferView"]))
        arr = _decode_raw_elements(
            view, byte_offset=int(acc.get("byteOffset", 0)), byte_stride=bv_stride,
            count=count, dtype=dtype, elem_bytes=elem_bytes, num_comp=num_comp,
        )
    else:
        arr = np.zeros((count, num_comp) if num_comp > 1 else (count,), dtype=dtype)

    sparse = acc.get("sparse")
    if isinstance(sparse, Mapping) and int(sparse.get("count", 0)) > 0:
        sp_count = int(sparse["count"])
        sp_idx_m, sp_val_m = sparse.get("indices") or {}, sparse.get("values") or {}
        idx_ct = int(sp_idx_m.get("componentType", 5123))
        if idx_ct not in (5121, 5123, 5125):
            raise GlbParseError(f"Invalid sparse index componentType {idx_ct}.")
        idx_dt, idx_eb = _COMPONENT_DTYPE[idx_ct]
        idx_view, idx_st = _slice_buffer_view(gltf, buffers, int(sp_idx_m["bufferView"]))
        sp_indices = _decode_raw_elements(
            idx_view, byte_offset=int(sp_idx_m.get("byteOffset", 0)), byte_stride=idx_st,
            count=sp_count, dtype=idx_dt, elem_bytes=idx_eb, num_comp=1,
        ).astype(np.int64)
        if np.any(sp_indices < 0) or np.any(sp_indices >= count):
            raise GlbParseError("Sparse accessor index out of bounds.")
        val_view, val_st = _slice_buffer_view(gltf, buffers, int(sp_val_m["bufferView"]))
        sp_values = _decode_raw_elements(
            val_view, byte_offset=int(sp_val_m.get("byteOffset", 0)), byte_stride=val_st,
            count=sp_count, dtype=dtype, elem_bytes=elem_bytes, num_comp=num_comp,
        )
        arr[sp_indices] = sp_values

    if bool(acc.get("normalized", False)) and comp_type != 5126:
        return _normalize_int_accessor(arr, comp_type)
    return arr


# ------------------------------------------------------------------ Embedded Images & PBR Materials


def _decode_embedded_image(
    gltf: Mapping[str, Any],
    buffers: list[bytes],
    img_index: int,
    cache: dict[int, np.ndarray],
) -> np.ndarray | None:
    if img_index in cache:
        return cache[img_index]
    images = gltf.get("images") or []
    if not isinstance(images, list) or not (0 <= img_index < len(images)):
        raise GlbParseError(f"Out-of-bounds image index {img_index}.")
    img_meta = images[img_index]
    uri = img_meta.get("uri")
    if uri is not None and str(uri).strip() != "":
        raw_img = _decode_data_uri(str(uri).strip())
    elif "bufferView" in img_meta and img_meta["bufferView"] is not None:
        view, _stride = _slice_buffer_view(gltf, buffers, int(img_meta["bufferView"]))
        raw_img = bytes(view)
    else:
        return None

    try:
        with Image.open(io.BytesIO(raw_img)) as pil_img:
            w, h = pil_img.size
            if w < 1 or h < 1 or (w * h) > _MAX_IMAGE_PIXELS:
                raise GlbParseError(f"Embedded image[{img_index}] dimensions {w}x{h} exceed safety cap.")
            rgba = np.ascontiguousarray(np.asarray(pil_img.convert("RGBA"), dtype=np.uint8))
    except GlbParseError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise GlbParseError(f"Failed to decode embedded image[{img_index}]: {exc}") from exc
    cache[img_index] = rgba
    return rgba


def _resolve_texture_rgba(
    gltf: Mapping[str, Any],
    buffers: list[bytes],
    tex_info: Any,
    img_cache: dict[int, np.ndarray],
) -> np.ndarray | None:
    if not isinstance(tex_info, Mapping) or "index" not in tex_info:
        return None
    tex_idx = int(tex_info["index"])
    textures = gltf.get("textures") or []
    if not isinstance(textures, list) or not (0 <= tex_idx < len(textures)):
        raise GlbParseError(f"Out-of-bounds texture index {tex_idx}.")
    tex = textures[tex_idx]
    src_idx = tex.get("source")
    if src_idx is None:
        ext = tex.get("extensions") if isinstance(tex.get("extensions"), Mapping) else {}
        webp_ext = ext.get("EXT_texture_webp") if isinstance(ext.get("EXT_texture_webp"), Mapping) else {}
        src_idx = webp_ext.get("source")
    if src_idx is None:
        return None
    return _decode_embedded_image(gltf, buffers, int(src_idx), img_cache)


def _unique_material_slug(raw_name: str, index: int, used: set[str]) -> str:
    stem = _MAT_SLUG_RE.sub("_", str(raw_name or "").strip().lower()).strip("_")
    stem = re.sub(r"_+", "_", stem)[:32] or f"mat_{index:02d}"
    if stem[0].isdigit():
        stem = f"m_{stem}"
    cand = stem
    n = 2
    while cand in used:
        cand = f"{stem[:28]}_{n}"
        n += 1
    used.add(cand)
    return cand


def _parse_materials(gltf: Mapping[str, Any], buffers: list[bytes]) -> list[GlbMaterialData]:
    raw_mats = gltf.get("materials") or []
    img_cache: dict[int, np.ndarray] = {}
    used_slugs: set[str] = set()
    out: list[GlbMaterialData] = []
    for idx, m in enumerate(raw_mats):
        if not isinstance(m, Mapping):
            continue
        name = str(m.get("name") or f"material_{idx:02d}")
        slug = _unique_material_slug(name, idx, used_slugs)
        pbr = m.get("pbrMetallicRoughness") if isinstance(m.get("pbrMetallicRoughness"), Mapping) else None
        if pbr is not None:
            bcf = pbr.get("baseColorFactor") or (1.0, 1.0, 1.0, 1.0)
            base_rgba = _resolve_texture_rgba(gltf, buffers, pbr.get("baseColorTexture"), img_cache)
            mr_rgba = _resolve_texture_rgba(gltf, buffers, pbr.get("metallicRoughnessTexture"), img_cache)
            metallic = float(pbr.get("metallicFactor", 1.0))
            roughness = float(pbr.get("roughnessFactor", 1.0))
        else:
            bcf = (1.0, 1.0, 1.0, 1.0)
            base_rgba = None
            mr_rgba = None
            metallic = 0.0
            roughness = 0.8

        norm_info = m.get("normalTexture")
        norm_rgba = _resolve_texture_rgba(gltf, buffers, norm_info, img_cache)
        norm_scale = float(norm_info.get("scale", 1.0)) if isinstance(norm_info, Mapping) else 1.0

        occ_info = m.get("occlusionTexture")
        occ_rgba = _resolve_texture_rgba(gltf, buffers, occ_info, img_cache)
        occ_strength = float(occ_info.get("strength", 1.0)) if isinstance(occ_info, Mapping) else 1.0

        em_rgba = _resolve_texture_rgba(gltf, buffers, m.get("emissiveTexture"), img_cache)
        emf = m.get("emissiveFactor") or (0.0, 0.0, 0.0)

        alpha_raw = str(m.get("alphaMode") or "OPAQUE").strip().upper()
        alpha_mode: Literal["OPAQUE", "MASK", "BLEND"] = (
            alpha_raw if alpha_raw in ("OPAQUE", "MASK", "BLEND") else "OPAQUE"  # type: ignore[assignment]
        )
        out.append(
            GlbMaterialData(
                index=idx,
                name=name,
                slug=slug,
                base_color_factor=(float(bcf[0]), float(bcf[1]), float(bcf[2]), float(bcf[3]) if len(bcf) > 3 else 1.0),
                base_color_rgba=base_rgba,
                metallic_factor=max(0.0, min(1.0, metallic)),
                roughness_factor=max(0.0, min(1.0, roughness)),
                metallic_roughness_rgb=np.ascontiguousarray(mr_rgba[..., :3]) if mr_rgba is not None else None,
                normal_rgb=np.ascontiguousarray(norm_rgba[..., :3]) if norm_rgba is not None else None,
                normal_scale=norm_scale,
                occlusion_r=np.ascontiguousarray(occ_rgba[..., 0]) if occ_rgba is not None else None,
                occlusion_strength=max(0.0, min(1.0, occ_strength)),
                emissive_factor=(float(emf[0]), float(emf[1]), float(emf[2])),
                emissive_rgb=np.ascontiguousarray(em_rgba[..., :3]) if em_rgba is not None else None,
                alpha_mode=alpha_mode,
                alpha_cutoff=max(0.0, min(1.0, float(m.get("alphaCutoff", 0.5)))),
                double_sided=bool(m.get("doubleSided", False)),
            )
        )
    return out


# ------------------------------------------------------------------ Scene Graph & Geometry Transforms


def _node_local_matrix_f64(node: Mapping[str, Any]) -> np.ndarray:
    if "matrix" in node and node["matrix"] is not None:
        raw = node["matrix"]
        if len(raw) != 16:
            raise GlbParseError("glTF node 'matrix' must have exactly 16 numbers.")
        # glTF matrices are column-major -> transpose to row-major for standard M @ p multiplication.
        return np.array(raw, dtype=np.float64).reshape(4, 4).T

    t = np.eye(4, dtype=np.float64)
    if "translation" in node and node["translation"] is not None:
        tx, ty, tz = (float(v) for v in node["translation"])
        t[0, 3], t[1, 3], t[2, 3] = tx, ty, tz

    r = np.eye(4, dtype=np.float64)
    if "rotation" in node and node["rotation"] is not None:
        qx, qy, qz, qw = (float(v) for v in node["rotation"])
        qn = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if qn > 1e-12:
            qx, qy, qz, qw = qx / qn, qy / qn, qz / qn, qw / qn
            r[0, 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
            r[0, 1] = 2.0 * (qx * qy - qz * qw)
            r[0, 2] = 2.0 * (qx * qz + qy * qw)
            r[1, 0] = 2.0 * (qx * qy + qz * qw)
            r[1, 1] = 1.0 - 2.0 * (qx * qx + qz * qz)
            r[1, 2] = 2.0 * (qy * qz - qx * qw)
            r[2, 0] = 2.0 * (qx * qz - qy * qw)
            r[2, 1] = 2.0 * (qy * qz + qx * qw)
            r[2, 2] = 1.0 - 2.0 * (qx * qx + qy * qy)

    s = np.eye(4, dtype=np.float64)
    if "scale" in node and node["scale"] is not None:
        sx, sy, sz = (float(v) for v in node["scale"])
        s[0, 0], s[1, 1], s[2, 2] = sx, sy, sz

    return t @ r @ s


def _triangulate_primitive_indices(raw_idx: np.ndarray | None, vert_count: int, mode: int) -> np.ndarray:
    if raw_idx is None:
        seq = np.arange(vert_count, dtype=np.int32)
    else:
        seq = np.ascontiguousarray(raw_idx.reshape(-1), dtype=np.int32)
    if mode == 4:  # TRIANGLES
        n_tris = seq.shape[0] // 3
        return np.ascontiguousarray(seq[: n_tris * 3].reshape(n_tris, 3), dtype=np.int32)
    if mode == 5:  # TRIANGLE_STRIP
        if seq.shape[0] < 3:
            return np.zeros((0, 3), dtype=np.int32)
        tris: list[tuple[int, int, int]] = []
        for i in range(seq.shape[0] - 2):
            a, b, c = int(seq[i]), int(seq[i + 1]), int(seq[i + 2])
            if a == b or b == c or c == a:
                continue
            tris.append((a, b, c) if (i % 2 == 0) else (a, c, b))
        return np.array(tris, dtype=np.int32) if tris else np.zeros((0, 3), dtype=np.int32)
    if mode == 6:  # TRIANGLE_FAN
        if seq.shape[0] < 3:
            return np.zeros((0, 3), dtype=np.int32)
        v0 = int(seq[0])
        tris = [(v0, int(seq[i]), int(seq[i + 1])) for i in range(1, seq.shape[0] - 1)]
        return np.array(tris, dtype=np.int32)
    return np.zeros((0, 3), dtype=np.int32)


def _compute_vertex_normals_f32(verts_f64: np.ndarray, tris_i32: np.ndarray) -> np.ndarray:
    n_v = verts_f64.shape[0]
    acc = np.zeros((n_v, 3), dtype=np.float64)
    if tris_i32.shape[0] > 0:
        v0 = verts_f64[tris_i32[:, 0]]
        v1 = verts_f64[tris_i32[:, 1]]
        v2 = verts_f64[tris_i32[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        np.add.at(acc, tris_i32[:, 0], fn)
        np.add.at(acc, tris_i32[:, 1], fn)
        np.add.at(acc, tris_i32[:, 2], fn)
    lens = np.linalg.norm(acc, axis=1)
    good = np.isfinite(lens) & (lens > 1e-12)
    out = np.zeros((n_v, 3), dtype=np.float32)
    out[:, 1] = 1.0  # glTF +Y fallback before Z-up rotation
    if np.any(good):
        out[good] = (acc[good] / lens[good, None]).astype(np.float32)
    return out


def _transform_primitive_to_source(
    pos_local: np.ndarray,
    norm_local: np.ndarray | None,
    uv_local: np.ndarray | None,
    tan_local: np.ndarray | None,
    tris_i32: np.ndarray,
    world_mat: np.ndarray,
    hu_per_meter: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Apply node world matrix in glTF space, then convert glTF Y-up m -> Source Z-up HU via core.mesh_geometry."""

    lin = world_mat[:3, :3]
    trans = world_mat[:3, 3]
    det = float(np.linalg.det(lin))
    pos_gltf = pos_local.astype(np.float64) @ lin.T + trans[None, :]
    tris = tris_i32[:, [0, 2, 1]].copy() if det < 0.0 else tris_i32.copy()

    if norm_local is not None:
        try:
            inv_t = np.linalg.inv(lin).T
            n_gltf = norm_local.astype(np.float64) @ inv_t.T
        except np.linalg.LinAlgError:
            n_gltf = _compute_vertex_normals_f32(pos_gltf, tris).astype(np.float64)
        n_f32 = np.ascontiguousarray(n_gltf, dtype=np.float32)
    else:
        n_f32 = _compute_vertex_normals_f32(pos_gltf, tris)

    scaled = transform_mesh_scale_normals(
        pos_gltf.astype(np.float32),
        (1.0, 1.0, 1.0),
        normals=n_f32,
        indices=tris,
        gltf_to_source_hu=float(hu_per_meter),
    )
    assert scaled.normals is not None and scaled.indices is not None

    if uv_local is not None and uv_local.shape[0] == pos_local.shape[0]:
        uvs_f32 = np.ascontiguousarray(uv_local[:, :2], dtype=np.float32)
    else:
        uvs_f32 = np.zeros((pos_local.shape[0], 2), dtype=np.float32)

    out_tan: np.ndarray | None = None
    if tan_local is not None and tan_local.shape[0] == pos_local.shape[0] and tan_local.shape[1] >= 4:
        t_gltf = tan_local[:, :3].astype(np.float64) @ lin.T
        t_src = np.empty_like(t_gltf)
        t_src[:, 0] = t_gltf[:, 0]
        t_src[:, 1] = -t_gltf[:, 2]
        t_src[:, 2] = t_gltf[:, 1]
        t_len = np.linalg.norm(t_src, axis=1)
        good_t = np.isfinite(t_len) & (t_len > 1e-12)
        t_norm = np.zeros_like(t_src, dtype=np.float32)
        t_norm[:, 0] = 1.0
        if np.any(good_t):
            t_norm[good_t] = (t_src[good_t] / t_len[good_t, None]).astype(np.float32)
        w_sign = np.float32(-1.0 if det < 0.0 else 1.0)
        out_tan = np.ascontiguousarray(
            np.concatenate([t_norm, (tan_local[:, 3:4].astype(np.float32) * w_sign)], axis=1),
            dtype=np.float32,
        )

    return scaled.vertices, scaled.normals, uvs_f32, scaled.indices, out_tan


def _collect_root_nodes(gltf: Mapping[str, Any]) -> list[int]:
    nodes = gltf.get("nodes") or []
    scenes = gltf.get("scenes") or []
    if scenes:
        scene_idx = int(gltf.get("scene", 0))
        if 0 <= scene_idx < len(scenes):
            return [int(i) for i in (scenes[scene_idx].get("nodes") or ())]
    if not nodes:
        return []
    children_all: set[int] = set()
    for n in nodes:
        if isinstance(n, Mapping):
            for c in n.get("children") or ():
                children_all.add(int(c))
    return [i for i in range(len(nodes)) if i not in children_all]


def load_glb_scene(
    glb_source: str | Path | bytes,
    *,
    scale_preset: str | float | int = DEFAULT_GLB_SCALE_PRESET,
) -> ParsedGlbScene:
    """Parse a glTF 2.0 ``.glb`` file or byte payload into Source Z-up Hammer Units."""

    source_path: Path | None = None
    if isinstance(glb_source, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(glb_source)
    else:
        source_path = Path(glb_source).resolve()
        if not source_path.is_file():
            raise GlbParseError(f".glb file not found: {source_path}", code="GLB_FILE_NOT_FOUND")
        raw_bytes = source_path.read_bytes()

    source_sha = hashlib.sha256(raw_bytes).hexdigest()
    scale_mode, hu_per_meter = resolve_glb_hu_per_meter(scale_preset)
    gltf, bin_chunk = parse_glb_container(raw_bytes)
    buffers = _resolve_buffers(gltf, bin_chunk)
    materials = _parse_materials(gltf, buffers)
    if not materials:
        materials = [GlbMaterialData(index=0, name="default", slug="default")]

    nodes = gltf.get("nodes") or []
    meshes = gltf.get("meshes") or []
    roots = _collect_root_nodes(gltf)

    vis_buckets: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]]] = {}
    collision_hulls: list[ExplicitCollisionHullInput] = []
    vis_blockers: list[MprefabVisBlocker] = []
    zones: list[MprefabZone] = []

    def _visit(node_idx: int, parent_mat: np.ndarray, stack: set[int]) -> None:
        if not (0 <= node_idx < len(nodes)):
            raise GlbParseError(f"Out-of-bounds glTF node index {node_idx}.")
        if node_idx in stack:
            raise GlbParseError(f"Cycle detected in glTF scene graph at node {node_idx}.")
        stack.add(node_idx)
        try:
            node = nodes[node_idx]
            world_mat = parent_mat @ _node_local_matrix_f64(node)
            mesh_idx = node.get("mesh")
            if mesh_idx is not None:
                m_i = int(mesh_idx)
                if not (0 <= m_i < len(meshes)):
                    raise GlbParseError(f"Node {node_idx} references invalid mesh index {m_i}.")
                mesh = meshes[m_i]
                node_name = str(node.get("name") or "").strip()
                mesh_name = str(mesh.get("name") or "").strip()
                role, sub_kind = classify_glb_node_role(node_name)
                eff_name = node_name or mesh_name or f"node_{node_idx}"
                if role == "visual" and mesh_name:
                    m_role, m_sub = classify_glb_node_role(mesh_name)
                    if m_role != "visual":
                        role, sub_kind, eff_name = m_role, m_sub, mesh_name

                prims = mesh.get("primitives") or []
                col_v_parts: list[np.ndarray] = []
                col_i_parts: list[np.ndarray] = []
                col_v_base = 0
                vol_pts: list[np.ndarray] = []

                for prim in prims:
                    if not isinstance(prim, Mapping):
                        continue
                    attrs = prim.get("attributes") or {}
                    if "POSITION" not in attrs:
                        continue
                    pos_raw = _read_accessor(gltf, buffers, int(attrs["POSITION"]))
                    if pos_raw.ndim != 2 or pos_raw.shape[1] != 3 or pos_raw.shape[0] == 0:
                        continue
                    if not np.all(np.isfinite(pos_raw)):
                        raise GlbParseError(f"Mesh '{eff_name}' contains non-finite vertex positions.")
                    mode = int(prim.get("mode", 4))
                    raw_idx = (
                        _read_accessor(gltf, buffers, int(prim["indices"]))
                        if ("indices" in prim and prim["indices"] is not None)
                        else None
                    )
                    tris = _triangulate_primitive_indices(raw_idx, int(pos_raw.shape[0]), mode)
                    if tris.shape[0] == 0:
                        continue
                    if int(tris.max()) >= int(pos_raw.shape[0]) or int(tris.min()) < 0:
                        raise GlbParseError(f"Mesh '{eff_name}' contains out-of-bounds vertex indices.")

                    n_raw = _read_accessor(gltf, buffers, int(attrs["NORMAL"])) if "NORMAL" in attrs else None
                    uv_raw = _read_accessor(gltf, buffers, int(attrs["TEXCOORD_0"])) if "TEXCOORD_0" in attrs else None
                    tan_raw = _read_accessor(gltf, buffers, int(attrs["TANGENT"])) if "TANGENT" in attrs else None

                    v_src, n_src, uv_src, t_src, tan_src = _transform_primitive_to_source(
                        pos_raw, n_raw, uv_raw, tan_raw, tris, world_mat, hu_per_meter
                    )

                    if role == "collision":
                        col_v_parts.append(v_src.astype(np.float64))
                        col_i_parts.append(t_src + col_v_base)
                        col_v_base += int(v_src.shape[0])
                    elif role in ("vis_blocker", "zone"):
                        vol_pts.append(v_src.astype(np.float64))
                    else:
                        mat_i = int(prim.get("material", 0)) if prim.get("material") is not None else 0
                        if not (0 <= mat_i < len(materials)):
                            mat_i = 0
                        vis_buckets.setdefault(mat_i, []).append((v_src, n_src, uv_src, t_src, tan_src))

                if role == "collision" and col_v_parts:
                    collision_hulls.append(
                        ExplicitCollisionHullInput(
                            node_name=eff_name,
                            vertices_f64=np.ascontiguousarray(np.vstack(col_v_parts), dtype=np.float64),
                            indices_i32=np.ascontiguousarray(np.vstack(col_i_parts), dtype=np.int32),
                        )
                    )
                elif role == "vis_blocker" and vol_pts:
                    pts = np.vstack(vol_pts)
                    mn, mx = pts.min(axis=0), pts.max(axis=0)
                    vis_blockers.append(
                        MprefabVisBlocker(eff_name, (float(mn[0]), float(mn[1]), float(mn[2])), (float(mx[0]), float(mx[1]), float(mx[2])))
                    )
                elif role == "zone" and vol_pts:
                    pts = np.vstack(vol_pts)
                    mn, mx = pts.min(axis=0), pts.max(axis=0)
                    uniq_pts = tuple((float(p[0]), float(p[1]), float(p[2])) for p in np.unique(np.round(pts, 4), axis=0)[:64])
                    zones.append(
                        MprefabZone(eff_name, sub_kind, (float(mn[0]), float(mn[1]), float(mn[2])), (float(mx[0]), float(mx[1]), float(mx[2])), uniq_pts)
                    )

            for child_idx in node.get("children") or ():
                _visit(int(child_idx), world_mat, stack)
        finally:
            stack.discard(node_idx)

    identity = np.eye(4, dtype=np.float64)
    for root_idx in roots:
        _visit(root_idx, identity, set())

    if not vis_buckets:
        raise GlbParseError("No visible triangle geometry found in .glb scene.", code="GLB_EMPTY_SCENE")

    visual_submeshes: list[GlbVisualSubmesh] = []
    used_materials: list[GlbMaterialData] = []
    all_mins: list[np.ndarray] = []
    all_maxs: list[np.ndarray] = []
    total_tris = 0
    total_verts = 0

    for new_mat_i, orig_mat_i in enumerate(sorted(vis_buckets)):
        chunks = vis_buckets[orig_mat_i]
        v_list, n_list, uv_list, i_list, tan_list = [], [], [], [], []
        v_base = 0
        all_have_tan = all(c[4] is not None for c in chunks)
        for v_c, n_c, uv_c, i_c, tan_c in chunks:
            v_list.append(v_c)
            n_list.append(n_c)
            uv_list.append(uv_c)
            i_list.append(i_c + v_base)
            if all_have_tan and tan_c is not None:
                tan_list.append(tan_c)
            v_base += int(v_c.shape[0])
        m_v = np.ascontiguousarray(np.vstack(v_list), dtype=np.float32)
        m_n = np.ascontiguousarray(np.vstack(n_list), dtype=np.float32)
        m_uv = np.ascontiguousarray(np.vstack(uv_list), dtype=np.float32)
        m_i = np.ascontiguousarray(np.vstack(i_list), dtype=np.int32)
        m_tan = np.ascontiguousarray(np.vstack(tan_list), dtype=np.float32) if (all_have_tan and tan_list) else None
        mat = materials[orig_mat_i]
        used_materials.append(mat)
        visual_submeshes.append(
            GlbVisualSubmesh(
                material_slug=mat.slug,
                material_index=new_mat_i,
                vertices_f32=m_v,
                normals_f32=m_n,
                uvs_f32=m_uv,
                indices_i32=m_i,
                tangents_f32=m_tan,
            )
        )
        all_mins.append(m_v.min(axis=0))
        all_maxs.append(m_v.max(axis=0))
        total_tris += int(m_i.shape[0])
        total_verts += int(m_v.shape[0])

    gmin = np.min(np.vstack(all_mins), axis=0)
    gmax = np.max(np.vstack(all_maxs), axis=0)
    return ParsedGlbScene(
        source_path=source_path,
        source_sha256=source_sha,
        scale_mode=scale_mode,
        hu_per_meter=hu_per_meter,
        visual_submeshes=tuple(visual_submeshes),
        materials=tuple(used_materials),
        collision_hulls=tuple(collision_hulls),
        vis_blockers=tuple(vis_blockers),
        zones=tuple(zones),
        bounds_min_hu=(float(gmin[0]), float(gmin[1]), float(gmin[2])),
        bounds_max_hu=(float(gmax[0]), float(gmax[1]), float(gmax[2])),
        triangle_count=total_tris,
        vertex_count=total_verts,
    )


def glb_scene_to_parsed_model(
    scene: ParsedGlbScene,
    *,
    model_path: str = "",
    max_texture_px: int = 512,
) -> ParsedModel:
    """Convert a :class:`ParsedGlbScene` directly into :class:`source.mdl_read.ParsedModel` (0 StudioMDL)."""

    submeshes: list[ModelSubmesh] = []
    cap = max(32, int(max_texture_px))
    for sub in scene.visual_submeshes:
        mat = scene.materials[sub.material_index]
        rgba = mat.base_color_rgba
        if rgba is not None and (rgba.shape[0] > cap or rgba.shape[1] > cap):
            with Image.fromarray(rgba, mode="RGBA") as im:
                im.thumbnail((cap, cap), Image.Resampling.LANCZOS)
                rgba = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
        elif rgba is None:
            r, g, b, a = (int(round(max(0.0, min(1.0, c)) * 255.0)) for c in mat.base_color_factor)
            rgba = np.full((4, 4, 4), (r, g, b, a), dtype=np.uint8)
        interleaved = np.ascontiguousarray(
            np.concatenate([sub.vertices_f32, sub.normals_f32, sub.uvs_f32], axis=1),
            dtype=np.float32,
        )
        mmat = ModelMaterial(
            name=mat.slug,
            rgba=rgba,
            alpha_test=(mat.alpha_mode == "MASK"),
            translucent=(mat.alpha_mode == "BLEND"),
            no_cull=bool(mat.double_sided),
            tint_rgb=(
                float(mat.base_color_factor[0]),
                float(mat.base_color_factor[1]),
                float(mat.base_color_factor[2]),
            ),
        )
        submeshes.append(
            ModelSubmesh(
                vertices=interleaved,
                indices=np.ascontiguousarray(sub.indices_i32.reshape(-1), dtype=np.uint32),
                material_name=mat.slug,
                material=mmat,
            )
        )
    return ParsedModel(
        model_path=model_path or (scene.source_path.name if scene.source_path else "preview.glb"),
        submeshes=tuple(submeshes),
        bounds_min=scene.bounds_min_hu,
        bounds_max=scene.bounds_max_hu,
    )


__all__ = [
    "GlbMaterialData",
    "GlbParseError",
    "GlbVisualSubmesh",
    "ParsedGlbScene",
    "flip_uv_v_for_smd",
    "glb_scene_to_parsed_model",
    "load_glb_scene",
    "parse_glb_container",
]
