"""Pure-Python/NumPy Source Engine StudioMDL (.mdl/.vvd/.dx90.vtx) mesh & material reader (D-158).

Reads static-prop LOD0 geometry and its VMT/VTF textures directly from an Empires game
directory (loose files + ``models_dir.vpk`` / ``models_legacy_dir.vpk`` + ``MaterialCatalog``)
without any third-party dependency or Qt import.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import re
import struct
import threading

import numpy as np

from .material_catalog import MaterialCatalog, read_vpk_directory
from .vtf_read import VTFError, read_vtf_mip

_MDL_ID = b"IDST"
_VVD_ID = b"IDSV"
_VTX_VERSION = 7
_VERTEX_STRIDE_BYTES = 48
_VTX_STRIP_IS_TRILIST = 0x01
_VTX_STRIP_IS_TRISTRIP = 0x02

_VMT_KV_RE = re.compile(r'^\s*"?(\$[A-Za-z0-9_]+)"?\s+"?([^"\r\n]+?)"?\s*$')


class MDLError(ValueError):
    """Raised when a Source model or its companion files cannot be parsed."""


@dataclass(frozen=True)
class ModelMaterial:
    """Decoded material texture and render flags for one model submesh."""

    name: str
    rgba: np.ndarray | None  # uint8 (h, w, 4), or None if texture unavailable
    alpha_test: bool = False
    translucent: bool = False
    no_cull: bool = False
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    unlit: bool = False
    additive: bool = False
    vertex_alpha: bool = False
    alpha_scale: float = 1.0


@dataclass(frozen=True)
class ModelSubmesh:
    """Indexed triangle submesh for one material on a StudioMDL model."""

    # Interleaved float32 (N, 8): x, y, z, nx, ny, nz, u, v in Source Z-up HU.
    vertices: np.ndarray
    indices: np.ndarray  # uint32 (M,)
    material_name: str
    material: ModelMaterial


@dataclass(frozen=True)
class ParsedModel:
    """LOD0 static geometry and bounding box of a Source ``.mdl`` asset."""

    model_path: str
    submeshes: tuple[ModelSubmesh, ...]
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]


def _read_cstr(data: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(data):
        return ""
    end = data.find(b"\0", offset)
    if end < 0:
        end = len(data)
    return data[offset:end].decode("latin-1", errors="replace")


def _parse_vvd_lod0(vvd: bytes) -> np.ndarray:
    """Return LOD0 vertices as float32 ``(N, 8)`` ``(x, y, z, nx, ny, nz, u, v)``."""

    if len(vvd) < 64 or vvd[:4] != _VVD_ID:
        raise MDLError("invalid VVD header")
    version = struct.unpack_from("<i", vvd, 4)[0]
    if version != 4:
        raise MDLError(f"unsupported VVD version {version}")
    num_lods = struct.unpack_from("<i", vvd, 12)[0]
    lod_verts = struct.unpack_from("<8i", vvd, 16)
    num_fixups, fixup_start, vert_start = struct.unpack_from("<3i", vvd, 48)
    total_lod0 = int(lod_verts[0]) if num_lods > 0 else 0
    if total_lod0 <= 0:
        raise MDLError("VVD has zero LOD0 vertices")

    if num_fixups > 0:
        chunks: list[np.ndarray] = []
        for i in range(num_fixups):
            f_lod, src_id, count = struct.unpack_from("<3i", vvd, fixup_start + i * 12)
            if f_lod >= 0 and count > 0:
                byte_off = vert_start + src_id * _VERTEX_STRIDE_BYTES
                byte_end = byte_off + count * _VERTEX_STRIDE_BYTES
                if byte_end > len(vvd):
                    raise MDLError("truncated VVD fixup slice")
                raw = np.frombuffer(vvd, dtype=np.uint8, count=count * _VERTEX_STRIDE_BYTES, offset=byte_off)
                chunks.append(raw.reshape(count, _VERTEX_STRIDE_BYTES))
        if not chunks:
            raise MDLError("VVD fixup table produced zero vertices")
        raw_verts = np.vstack(chunks)
    else:
        byte_end = vert_start + total_lod0 * _VERTEX_STRIDE_BYTES
        if byte_end > len(vvd):
            raise MDLError("truncated VVD vertex buffer")
        raw_verts = np.frombuffer(
            vvd, dtype=np.uint8, count=total_lod0 * _VERTEX_STRIDE_BYTES, offset=vert_start
        ).reshape(total_lod0, _VERTEX_STRIDE_BYTES)

    # mstudiovertex_t: 16 bytes bone weights/indices, followed by 8 float32 (pos3, nrm3, uv2).
    floats = np.ascontiguousarray(raw_verts[:, 16:48]).view(np.float32).reshape(-1, 8)
    return floats.copy()


def _parse_mdl_metadata(
    mdl: bytes,
    *,
    skin: int = 0,
) -> tuple[list[str], list[str], list[int], list[list[tuple[int, int, int]]]]:
    """Return ``(tex_names, cd_dirs, skin_map, bodyparts)`` from a v44/v48 MDL.

    ``bodyparts[bp_idx]`` is a list of ``(model_vertex_base, mesh_mat_idx, mesh_vertex_offset)``
    per mesh in model 0 of that bodypart (the default static-prop bodygroup).
    """

    if len(mdl) < 240 or mdl[:4] != _MDL_ID:
        raise MDLError("invalid MDL header")
    version = struct.unpack_from("<i", mdl, 4)[0]
    if version not in (44, 45, 46, 47, 48, 49):
        raise MDLError(f"unsupported MDL version {version}")

    (
        num_textures,
        tex_index,
        num_cdtextures,
        cdtex_index,
        num_skinref,
        num_skinfamilies,
        skin_index,
        num_bodyparts,
        bodypart_index,
    ) = struct.unpack_from("<9i", mdl, 204)

    tex_names: list[str] = []
    for i in range(max(0, num_textures)):
        entry_off = tex_index + i * 64
        if entry_off + 4 > len(mdl):
            break
        name_rel = struct.unpack_from("<i", mdl, entry_off)[0]
        tex_names.append(_read_cstr(mdl, entry_off + name_rel).replace("\\", "/").strip("/"))

    cd_dirs: list[str] = []
    for i in range(max(0, num_cdtextures)):
        off_pos = cdtex_index + i * 4
        if off_pos + 4 > len(mdl):
            break
        str_off = struct.unpack_from("<i", mdl, off_pos)[0]
        cd_dirs.append(_read_cstr(mdl, str_off).replace("\\", "/").strip("/"))

    skin_map: list[int] = list(range(len(tex_names)))
    if num_skinref > 0 and num_skinfamilies > 0 and skin_index >= 0:
        fam_idx = max(0, min(int(skin), num_skinfamilies - 1))
        row_bytes = num_skinref * 2
        row_off = skin_index + fam_idx * row_bytes
        if row_off + row_bytes <= len(mdl):
            skin_map = list(struct.unpack_from(f"<{num_skinref}h", mdl, row_off))

    bodyparts: list[list[tuple[int, int, int]]] = []
    for bp_i in range(max(0, num_bodyparts)):
        bp_off = bodypart_index + bp_i * 16
        if bp_off + 16 > len(mdl):
            break
        _bp_name, num_models, _base, model_rel = struct.unpack_from("<4i", mdl, bp_off)
        meshes_meta: list[tuple[int, int, int]] = []
        if num_models > 0:
            # Bodygroup 0 (model 0) is what static props render by default.
            m_off = bp_off + model_rel
            if m_off + 148 <= len(mdl):
                num_meshes, mesh_rel, _num_verts, vert_byte_off = struct.unpack_from("<4i", mdl, m_off + 72)
                model_vert_base = vert_byte_off // _VERTEX_STRIDE_BYTES
                for mesh_i in range(max(0, num_meshes)):
                    mesh_off = m_off + mesh_rel + mesh_i * 116
                    if mesh_off + 16 > len(mdl):
                        break
                    mat_idx, _m_rel, _mesh_nverts, mesh_vert_off = struct.unpack_from("<4i", mdl, mesh_off)
                    meshes_meta.append((model_vert_base, mat_idx, mesh_vert_off))
        bodyparts.append(meshes_meta)
    return tex_names, cd_dirs, skin_map, bodyparts


def _parse_vtx_lod0_indices(
    vtx: bytes,
    bodyparts_meta: list[list[tuple[int, int, int]]],
    vvd_vert_count: int,
) -> list[tuple[int, np.ndarray]]:
    """Extract ``(material_index, triangle_indices_into_vvd)`` for every LOD0 mesh."""

    if len(vtx) < 36:
        raise MDLError("truncated VTX header")
    version = struct.unpack_from("<i", vtx, 0)[0]
    if version != _VTX_VERSION:
        raise MDLError(f"unsupported VTX version {version}")
    num_bodyparts, bp_table_off = struct.unpack_from("<2i", vtx, 28)

    result: list[tuple[int, np.ndarray]] = []
    for bp_i in range(min(num_bodyparts, len(bodyparts_meta))):
        bp_off = bp_table_off + bp_i * 8
        if bp_off + 8 > len(vtx):
            break
        num_models, model_rel = struct.unpack_from("<2i", vtx, bp_off)
        if num_models <= 0 or not bodyparts_meta[bp_i]:
            continue
        m_off = bp_off + model_rel
        if m_off + 8 > len(vtx):
            continue
        num_lods, lod_rel = struct.unpack_from("<2i", vtx, m_off)
        if num_lods <= 0:
            continue
        lod0_off = m_off + lod_rel
        if lod0_off + 12 > len(vtx):
            continue
        num_meshes, mesh_rel, _switch_pt = struct.unpack_from("<iif", vtx, lod0_off)
        meshes_meta = bodyparts_meta[bp_i]

        for mesh_i in range(min(num_meshes, len(meshes_meta))):
            model_vert_base, mat_idx, mesh_vert_off = meshes_meta[mesh_i]
            mesh_off = lod0_off + mesh_rel + mesh_i * 9
            if mesh_off + 9 > len(vtx):
                break
            num_sg, sg_rel, _m_flags = struct.unpack_from("<iiB", vtx, mesh_off)
            tri_chunks: list[np.ndarray] = []

            for sg_i in range(max(0, num_sg)):
                sg_off = mesh_off + sg_rel + sg_i * 25
                if sg_off + 25 > len(vtx):
                    break
                n_verts, v_rel, n_indices, i_rel, n_strips, s_rel, _sg_flags = struct.unpack_from(
                    "<6iB", vtx, sg_off
                )
                if n_verts <= 0 or n_indices <= 0:
                    continue
                v_base = sg_off + v_rel
                i_base = sg_off + i_rel
                if v_base + n_verts * 9 > len(vtx) or i_base + n_indices * 2 > len(vtx):
                    continue

                # Vertex_t is 9 bytes; origMeshVertID is uint16 at byte offset 4.
                v_raw = np.frombuffer(vtx, dtype=np.uint8, count=n_verts * 9, offset=v_base).reshape(n_verts, 9)
                orig_ids = np.ascontiguousarray(v_raw[:, 4:6]).view(np.uint16).ravel().astype(np.int64)
                global_ids = orig_ids + int(model_vert_base + mesh_vert_off)

                sg_indices = np.frombuffer(vtx, dtype=np.uint16, count=n_indices, offset=i_base).astype(np.int64)

                if n_strips > 0 and s_rel != 0:
                    s_base = sg_off + s_rel
                    for st_i in range(n_strips):
                        st_off = s_base + st_i * 27
                        if st_off + 27 > len(vtx):
                            break
                        st_nidx, st_ioff, _st_nv, _st_voff, _st_nb, st_flags = struct.unpack_from(
                            "<4ihB", vtx, st_off
                        )
                        if st_nidx < 3 or st_ioff < 0 or st_ioff + st_nidx > n_indices:
                            continue
                        local_idx = sg_indices[st_ioff : st_ioff + st_nidx]
                        if (st_flags & _VTX_STRIP_IS_TRISTRIP) and not (st_flags & _VTX_STRIP_IS_TRILIST):
                            # Convert triangle strip to triangle list (preserving winding).
                            t_count = st_nidx - 2
                            t_a = local_idx[0:t_count]
                            t_b = local_idx[1 : t_count + 1]
                            t_c = local_idx[2 : t_count + 2]
                            odd = (np.arange(t_count) & 1) == 1
                            b_fix = np.where(odd, t_c, t_b)
                            c_fix = np.where(odd, t_b, t_c)
                            tris = np.stack([t_a, b_fix, c_fix], axis=-1).ravel()
                        else:
                            usable = (st_nidx // 3) * 3
                            tris = local_idx[:usable]
                        valid_local = tris[tris < n_verts]
                        usable = (valid_local.size // 3) * 3
                        if usable >= 3:
                            mapped = global_ids[valid_local[:usable]]
                            tri_chunks.append(mapped)
                else:
                    usable = (n_indices // 3) * 3
                    tris = sg_indices[:usable]
                    if np.all(tris < n_verts):
                        tri_chunks.append(global_ids[tris])

            if tri_chunks:
                all_idx = np.concatenate(tri_chunks)
                # Drop any degenerate or out-of-range triangles safely.
                tris_3 = all_idx.reshape(-1, 3)
                in_bounds = np.all((tris_3 >= 0) & (tris_3 < vvd_vert_count), axis=1)
                non_deg = (tris_3[:, 0] != tris_3[:, 1]) & (tris_3[:, 1] != tris_3[:, 2]) & (tris_3[:, 0] != tris_3[:, 2])
                kept = tris_3[in_bounds & non_deg]
                if kept.size > 0:
                    result.append((mat_idx, kept.ravel().astype(np.uint32)))
    return result


def _is_unlit_vmt(vmt_text: str) -> bool:
    for line in vmt_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        return stripped.split()[0].strip('"').lower() == "unlitgeneric"
    return False


def _parse_model_vmt(vmt_text: str) -> tuple[str | None, bool, bool, bool, tuple[float, float, float]]:
    """Parse ``($basetexture, alpha_test, translucent, no_cull, tint_rgb)`` from a model VMT."""

    params: dict[str, str] = {}
    for line in vmt_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        match = _VMT_KV_RE.match(stripped)
        if match:
            params.setdefault(match.group(1).lower(), match.group(2).strip())

    base = params.get("$basetexture")
    if base:
        base = base.replace("\\", "/").strip("/").lower()

    def _truthy(key: str) -> bool:
        val = params.get(key, "").strip().strip('"')
        return val in ("1", "true", "yes")

    alpha_test = _truthy("$alphatest")
    translucent = _truthy("$translucent")
    no_cull = _truthy("$nocull") or alpha_test or translucent

    tint = (1.0, 1.0, 1.0)
    color_raw = params.get("$color") or params.get("$color2")
    if color_raw:
        nums = re.findall(r"[-+]?\d*\.?\d+", color_raw)
        if len(nums) >= 3:
            vals = [float(nums[0]), float(nums[1]), float(nums[2])]
            if max(vals) > 1.5:
                vals = [v / 255.0 for v in vals]
            tint = (
                max(0.0, min(1.0, vals[0])),
                max(0.0, min(1.0, vals[1])),
                max(0.0, min(1.0, vals[2])),
            )
    return base, alpha_test, translucent, no_cull, tint


def _parse_model_vmt_transparency(vmt_text: str) -> tuple[bool, bool, float]:
    """Parse ``(additive, vertex_alpha, alpha_scale)`` from a Source model VMT."""
    params: dict[str, str] = {}
    for line in vmt_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        match = _VMT_KV_RE.match(stripped)
        if match:
            params[match.group(1).lower()] = match.group(2).strip()

    def _truthy(key: str) -> bool:
        return params.get(key, "").strip().strip('"').lower() in ("1", "true", "yes")

    additive = _truthy("$additive")
    vertex_alpha = _truthy("$vertexalpha")
    alpha_scale = 1.0
    raw_alpha = params.get("$alpha", "").strip().strip('"')
    if raw_alpha:
        try:
            alpha_scale = max(0.0, min(1.0, float(raw_alpha)))
        except ValueError:
            alpha_scale = 1.0
    return additive, vertex_alpha, alpha_scale


class GameModelLibrary:
    """Read-only, thread-safe cached loader for Empires + HL2 StudioMDL assets & their textures."""

    def __init__(self, game_dir: str | Path, *, max_texture_px: int = 512):
        self.game_dir = Path(game_dir).resolve()
        self.max_texture_px = max(64, int(max_texture_px))
        self._catalog = MaterialCatalog(self.game_dir)
        self._model_vpks = []
        self._material_vpks = []
        for name in ("models_dir.vpk", "models_legacy_dir.vpk"):
            vpk_path = self.game_dir / name
            if vpk_path.is_file():
                self._model_vpks.append(read_vpk_directory(vpk_path))
        # Also mount sibling Half-Life 2 VPKs (many Empires maps use HL2 rocks, trees, ladders, props).
        hl2_dir = self.game_dir.parent / "hl2"
        if hl2_dir.is_dir():
            hl2_misc = hl2_dir / "hl2_misc_dir.vpk"
            if hl2_misc.is_file():
                vpk = read_vpk_directory(hl2_misc)
                self._model_vpks.append(vpk)
                self._material_vpks.append(vpk)
            hl2_tex = hl2_dir / "hl2_textures_dir.vpk"
            if hl2_tex.is_file():
                self._material_vpks.append(read_vpk_directory(hl2_tex))
        self._models: dict[tuple[str, int], ParsedModel | None] = {}
        self._materials: dict[str, ModelMaterial] = {}
        self._lock = threading.Lock()

    def _read_model_file(self, relative: str) -> bytes | None:
        key = relative.replace("\\", "/").lstrip("/").lower()
        for base_dir in (self.game_dir, self.game_dir / "download"):
            loose = base_dir / key
            if loose.is_file():
                return loose.read_bytes()
        for vpk in self._model_vpks:
            if key in vpk.entries:
                return vpk.read(key)
        return None

    def _read_material_file(self, relative: str) -> bytes | None:
        key = relative.replace("\\", "/").lstrip("/").lower()
        raw = self._catalog.read_file(key)
        if raw is not None:
            return raw
        dl = self.game_dir / "download" / key
        if dl.is_file():
            return dl.read_bytes()
        for vpk in self._material_vpks:
            if key in vpk.entries:
                return vpk.read(key)
        return None

    def _resolve_material(
        self,
        tex_name: str,
        cd_dirs: list[str],
        *,
        extra_reader: Callable[[str], bytes | None] | None = None,
    ) -> ModelMaterial:
        candidates: list[str] = []
        clean_tex = tex_name.replace("\\", "/").strip("/").lower()
        for cd in cd_dirs:
            clean_cd = cd.replace("\\", "/").strip("/").lower()
            candidates.append(f"{clean_cd}/{clean_tex}" if clean_cd else clean_tex)
        if clean_tex and clean_tex not in candidates:
            candidates.append(clean_tex)

        cache_key = candidates[0] if candidates else clean_tex
        if extra_reader is None:
            with self._lock:
                cached = self._materials.get(cache_key)
                if cached is not None:
                    return cached

        def _read_mat(rel: str) -> bytes | None:
            if extra_reader is not None:
                raw_extra = extra_reader(rel)
                if raw_extra is not None:
                    return raw_extra
            return self._read_material_file(rel)

        mat_name = cache_key
        vmt_bytes: bytes | None = None
        for cand in candidates:
            raw = _read_mat(f"materials/{cand}.vmt")
            if raw is not None:
                mat_name = cand
                vmt_bytes = raw
                break

        rgba: np.ndarray | None = None
        alpha_test = False
        translucent = False
        no_cull = False
        tint = (1.0, 1.0, 1.0)
        unlit = False
        additive = False
        vertex_alpha = False
        alpha_scale = 1.0
        if vmt_bytes is not None:
            vmt_str = vmt_bytes.decode("latin-1", errors="replace")
            base, alpha_test, translucent, no_cull, tint = _parse_model_vmt(vmt_str)
            additive, vertex_alpha, alpha_scale = _parse_model_vmt_transparency(vmt_str)
            no_cull = no_cull or additive or vertex_alpha
            unlit = _is_unlit_vmt(vmt_str)
            if base:
                vtf_bytes = _read_mat(f"materials/{base}.vtf")
                if vtf_bytes is not None:
                    try:
                        rgba = np.ascontiguousarray(read_vtf_mip(vtf_bytes, max_size=self.max_texture_px))
                    except VTFError:
                        rgba = None

        material = ModelMaterial(
            name=mat_name,
            rgba=rgba,
            alpha_test=alpha_test,
            translucent=translucent,
            no_cull=no_cull,
            tint_rgb=tint,
            unlit=unlit,
            additive=additive,
            vertex_alpha=vertex_alpha,
            alpha_scale=alpha_scale,
        )
        if extra_reader is None:
            with self._lock:
                self._materials[cache_key] = material
        return material

    def _build_parsed_model(
        self,
        key: str,
        mdl_bytes: bytes,
        vvd_bytes: bytes,
        vtx_bytes: bytes,
        *,
        skin: int = 0,
        extra_reader: Callable[[str], bytes | None] | None = None,
    ) -> ParsedModel | None:
        try:
            verts_all = _parse_vvd_lod0(vvd_bytes)
            tex_names, cd_dirs, skin_map, bodyparts = _parse_mdl_metadata(mdl_bytes, skin=skin)
            mesh_indices = _parse_vtx_lod0_indices(vtx_bytes, bodyparts, int(verts_all.shape[0]))
        except MDLError:
            return None

        if not mesh_indices:
            return None

        # Merge meshes sharing the same resolved material into compact indexed submeshes.
        grouped: dict[int, list[np.ndarray]] = {}
        for mat_idx, idx_arr in mesh_indices:
            resolved_tex_idx = skin_map[mat_idx] if 0 <= mat_idx < len(skin_map) else mat_idx
            grouped.setdefault(int(resolved_tex_idx), []).append(idx_arr)

        submeshes: list[ModelSubmesh] = []
        all_mins: list[np.ndarray] = []
        all_maxs: list[np.ndarray] = []
        for tex_idx, idx_list in grouped.items():
            combined = np.concatenate(idx_list)
            # Compact vertex buffer per submesh so GPU uploads stay minimal.
            unique_v, inverse = np.unique(combined, return_inverse=True)
            sub_verts = np.ascontiguousarray(verts_all[unique_v].astype(np.float32))
            sub_idx = np.ascontiguousarray(inverse.astype(np.uint32))
            if sub_verts.shape[0] == 0 or sub_idx.size < 3:
                continue
            tex_name = tex_names[tex_idx] if 0 <= tex_idx < len(tex_names) else ""
            mat = self._resolve_material(tex_name, cd_dirs, extra_reader=extra_reader)
            submeshes.append(
                ModelSubmesh(
                    vertices=sub_verts,
                    indices=sub_idx,
                    material_name=mat.name,
                    material=mat,
                )
            )
            all_mins.append(sub_verts[:, :3].min(axis=0))
            all_maxs.append(sub_verts[:, :3].max(axis=0))

        if not submeshes:
            return None
        bmin = np.min(np.vstack(all_mins), axis=0)
        bmax = np.max(np.vstack(all_maxs), axis=0)
        return ParsedModel(
            model_path=key,
            submeshes=tuple(submeshes),
            bounds_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
            bounds_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        )

    def load_model(self, model_path: str, *, skin: int = 0) -> ParsedModel | None:
        """Load and cache LOD0 geometry + textures for ``model_path`` (e.g. ``models/.../foo.mdl``)."""

        key = model_path.replace("\\", "/").lstrip("/").lower()
        skin_i = max(0, int(skin))
        cache_key = (key, skin_i)
        with self._lock:
            if cache_key in self._models:
                return self._models[cache_key]

        stem = key[:-4] if key.endswith(".mdl") else key
        mdl_bytes = self._read_model_file(stem + ".mdl")
        vvd_bytes = self._read_model_file(stem + ".vvd")
        vtx_bytes = self._read_model_file(stem + ".dx90.vtx") or self._read_model_file(stem + ".dx80.vtx")
        if mdl_bytes is None or vvd_bytes is None or vtx_bytes is None:
            parsed_ext = None
            if "alpine_" in key:
                try:
                    from .alpine_env_pack import load_alpine_mprefab_parsed_model

                    parsed_ext = load_alpine_mprefab_parsed_model(
                        key, skin=skin_i, max_texture_px=self.max_texture_px
                    )
                except Exception:
                    parsed_ext = None
            with self._lock:
                self._models[cache_key] = parsed_ext
            return parsed_ext

        parsed = self._build_parsed_model(key, mdl_bytes, vvd_bytes, vtx_bytes, skin=skin_i)
        with self._lock:
            self._models[cache_key] = parsed
        return parsed


class ScopedModelLibrary:
    """Per-VMF StudioMDL overlay that checks map folders / BSP pakfile before ``GameModelLibrary``."""

    def __init__(
        self,
        base: GameModelLibrary | None,
        extra_reader: Callable[[str], bytes | None] | None,
        *,
        scope_id: str = "",
        max_texture_px: int = 512,
    ) -> None:
        self.base = base
        self._extra_reader = extra_reader
        self.scope_id = scope_id
        self.max_texture_px = max(64, int(max_texture_px))
        self._models: dict[tuple[str, int], ParsedModel | None] = {}
        self._materials: dict[str, ModelMaterial] = {}
        self._lock = threading.Lock()

    def _read_extra(self, rel: str) -> bytes | None:
        if self._extra_reader is None:
            return None
        return self._extra_reader(rel.replace("\\", "/").lstrip("/").lower())

    def _resolve_material_standalone(self, tex_name: str, cd_dirs: list[str]) -> ModelMaterial:
        candidates: list[str] = []
        clean_tex = tex_name.replace("\\", "/").strip("/").lower()
        for cd in cd_dirs:
            clean_cd = cd.replace("\\", "/").strip("/").lower()
            candidates.append(f"{clean_cd}/{clean_tex}" if clean_cd else clean_tex)
        if clean_tex and clean_tex not in candidates:
            candidates.append(clean_tex)
        cache_key = candidates[0] if candidates else clean_tex
        with self._lock:
            cached = self._materials.get(cache_key)
            if cached is not None:
                return cached
        mat_name = cache_key
        vmt_bytes: bytes | None = None
        for cand in candidates:
            raw = self._read_extra(f"materials/{cand}.vmt")
            if raw is not None:
                mat_name = cand
                vmt_bytes = raw
                break
        rgba: np.ndarray | None = None
        alpha_test = False
        translucent = False
        no_cull = False
        tint = (1.0, 1.0, 1.0)
        unlit = False
        additive = False
        vertex_alpha = False
        alpha_scale = 1.0
        if vmt_bytes is not None:
            vmt_str = vmt_bytes.decode("latin-1", errors="replace")
            base_tex, alpha_test, translucent, no_cull, tint = _parse_model_vmt(vmt_str)
            additive, vertex_alpha, alpha_scale = _parse_model_vmt_transparency(vmt_str)
            no_cull = no_cull or additive or vertex_alpha
            unlit = _is_unlit_vmt(vmt_str)
            if base_tex:
                vtf_bytes = self._read_extra(f"materials/{base_tex}.vtf")
                if vtf_bytes is not None:
                    try:
                        rgba = np.ascontiguousarray(read_vtf_mip(vtf_bytes, max_size=self.max_texture_px))
                    except VTFError:
                        rgba = None
        mat = ModelMaterial(
            name=mat_name,
            rgba=rgba,
            alpha_test=alpha_test,
            translucent=translucent,
            no_cull=no_cull,
            tint_rgb=tint,
            unlit=unlit,
            additive=additive,
            vertex_alpha=vertex_alpha,
            alpha_scale=alpha_scale,
        )
        with self._lock:
            self._materials[cache_key] = mat
        return mat

    def load_model(self, model_path: str, *, skin: int = 0) -> ParsedModel | None:
        key = model_path.replace("\\", "/").lstrip("/").lower()
        skin_i = max(0, int(skin))
        cache_key = (key, skin_i)
        with self._lock:
            if cache_key in self._models:
                return self._models[cache_key]

        # Tier 1/2: custom map folder or companion .bsp pakfile
        stem = key[:-4] if key.endswith(".mdl") else key
        mdl_extra = self._read_extra(stem + ".mdl")
        if mdl_extra is not None:
            vvd_extra = self._read_extra(stem + ".vvd")
            vtx_extra = self._read_extra(stem + ".dx90.vtx") or self._read_extra(stem + ".dx80.vtx")
            if vvd_extra is not None and vtx_extra is not None:
                if self.base is not None:
                    parsed = self.base._build_parsed_model(
                        key, mdl_extra, vvd_extra, vtx_extra, skin=skin_i, extra_reader=self._read_extra
                    )
                else:
                    parsed = self._build_standalone(key, mdl_extra, vvd_extra, vtx_extra, skin=skin_i)
                with self._lock:
                    self._models[cache_key] = parsed
                return parsed

        # Tier 3: cached Empires + HL2 GameModelLibrary
        parsed = self.base.load_model(key, skin=skin_i) if self.base is not None else None
        with self._lock:
            self._models[cache_key] = parsed
        return parsed

    def _build_standalone(
        self, key: str, mdl_bytes: bytes, vvd_bytes: bytes, vtx_bytes: bytes, *, skin: int = 0
    ) -> ParsedModel | None:
        try:
            verts_all = _parse_vvd_lod0(vvd_bytes)
            tex_names, cd_dirs, skin_map, bodyparts = _parse_mdl_metadata(mdl_bytes, skin=skin)
            mesh_indices = _parse_vtx_lod0_indices(vtx_bytes, bodyparts, int(verts_all.shape[0]))
        except MDLError:
            return None
        if not mesh_indices:
            return None
        grouped: dict[int, list[np.ndarray]] = {}
        for mat_idx, idx_arr in mesh_indices:
            resolved_tex_idx = skin_map[mat_idx] if 0 <= mat_idx < len(skin_map) else mat_idx
            grouped.setdefault(int(resolved_tex_idx), []).append(idx_arr)
        submeshes: list[ModelSubmesh] = []
        all_mins: list[np.ndarray] = []
        all_maxs: list[np.ndarray] = []
        for tex_idx, idx_list in grouped.items():
            combined = np.concatenate(idx_list)
            unique_v, inverse = np.unique(combined, return_inverse=True)
            sub_verts = np.ascontiguousarray(verts_all[unique_v].astype(np.float32))
            sub_idx = np.ascontiguousarray(inverse.astype(np.uint32))
            if sub_verts.shape[0] == 0 or sub_idx.size < 3:
                continue
            tex_name = tex_names[tex_idx] if 0 <= tex_idx < len(tex_names) else ""
            mat = self._resolve_material_standalone(tex_name, cd_dirs)
            submeshes.append(ModelSubmesh(vertices=sub_verts, indices=sub_idx, material_name=mat.name, material=mat))
            all_mins.append(sub_verts[:, :3].min(axis=0))
            all_maxs.append(sub_verts[:, :3].max(axis=0))
        if not submeshes:
            return None
        bmin = np.min(np.vstack(all_mins), axis=0)
        bmax = np.max(np.vstack(all_maxs), axis=0)
        return ParsedModel(
            model_path=key,
            submeshes=tuple(submeshes),
            bounds_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
            bounds_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        )


_MODEL_LIB_CACHE: dict[tuple[str, int], GameModelLibrary] = {}
_MODEL_LIB_LOCK = threading.Lock()


def game_model_library(game_dir: str | Path, *, max_texture_px: int = 512) -> GameModelLibrary:
    """Return one cached :class:`GameModelLibrary` per resolved game directory."""

    key = (str(Path(game_dir).resolve()), int(max_texture_px))
    with _MODEL_LIB_LOCK:
        lib = _MODEL_LIB_CACHE.get(key)
        if lib is None:
            lib = GameModelLibrary(key[0], max_texture_px=key[1])
            _MODEL_LIB_CACHE[key] = lib
        return lib


__all__ = [
    "GameModelLibrary",
    "MDLError",
    "ModelMaterial",
    "ModelSubmesh",
    "ParsedModel",
    "ScopedModelLibrary",
    "game_model_library",
]
