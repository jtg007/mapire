"""Stateless QObject workers for asynchronous VPK StudioMDL, static-prop discovery, and material catalog I/O (Stage 7a).

Offloads heavy VPK directory parsing, StudioMDL mesh decoding, ``$staticprop`` header
scanning, VMT shader catalog listing, and VTF-to-PNG thumbnail pre-warming off the Qt
main thread for ``PropPickerDialog``, ``PropCategoriesDialog``, ``TexturesPanel``, and
``MaterialPickerDialog``.

Never touches ``EditorSession``, ``QWidget``, ``QPixmap``, ``QIcon``, or OpenGL objects.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np
import shiboken6
from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot

from core import HeightField, ProjectState
from core.props import PROP_KINDS
from source.material_catalog import MaterialCatalog, MaterialCatalogEntry, MaterialCatalogError
from source.material_thumbnails import MaterialThumbnailCache
from source.mdl_read import ParsedModel, game_model_library
from source.preview_assets import resolve_ecology_key
from source.prop_catalog import (
    AuditedPropEntry,
    compute_prop_grounding_transform,
    discover_vpk_static_props,
    effective_allowed_spawn_models,
    resolve_prop_model,
)

_PROP_FOOTPRINT_BY_KIND: dict[str, float] = {kind.kind_id: float(kind.footprint_radius_hu) for kind in PROP_KINDS}


@dataclass(frozen=True)
class InspectorPreviewSubmesh:
    """Indexed per-material StudioMDL submesh carrying real VTF RGBA texture for Z-buffer preview."""

    verts_xyz: np.ndarray                  # (V, 3) float32 centered positions (Source Z-up HU)
    verts_nrm: np.ndarray                  # (V, 3) float32 unit normals
    verts_uv: np.ndarray | None            # (V, 2) float32 UVs or None
    indices: np.ndarray                    # (T, 3) int32 triangle indices
    rgba: np.ndarray | None                # (H, W, 4) uint8 decoded VTF texture or None
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    double_sided: bool = False
    alpha_test: bool = False


@dataclass(frozen=True)
class InspectorPreviewMesh:
    """Pure-NumPy centered StudioMDL mesh with real VTF textures for inspector 3D preview."""

    tris: np.ndarray        # (T, 3, 3) float32 centered vertices (Source Z-up HU)
    tri_rgb: np.ndarray     # (T, 3) float32 base albedo RGB in [0, 1]
    tri_norm: np.ndarray    # (T, 3) float32 unit shading normals
    bounds_size: tuple[float, float, float]  # (dx, dy, dz) in HU
    radius: float
    base_z: float           # bottom Z relative to mesh center
    total_tris: int
    model_path: str
    skin: int = 0
    tri_no_cull: np.ndarray | None = None  # optional (T,) bool mask for double-sided materials
    submeshes: tuple[InspectorPreviewSubmesh, ...] = ()


def build_inspector_preview_mesh(
    parsed: ParsedModel,
    *,
    skin: int = 0,
    max_tris: int = 12000,
) -> InspectorPreviewMesh | None:
    """Convert a decoded ``ParsedModel`` into a textured Z-buffer preview mesh off the main thread."""

    if not parsed.submeshes:
        return None
    bmin = np.asarray(parsed.bounds_min, dtype=np.float32)
    bmax = np.asarray(parsed.bounds_max, dtype=np.float32)
    center = 0.5 * (bmin + bmax)
    extent = np.maximum(bmax - bmin, 1.0)
    radius = max(float(np.linalg.norm(extent)) * 0.5, 12.0)
    base_z = float(bmin[2] - center[2])

    tri_chunks: list[np.ndarray] = []
    rgb_chunks: list[np.ndarray] = []
    nrm_chunks: list[np.ndarray] = []
    nocull_chunks: list[np.ndarray] = []
    preview_subs: list[InspectorPreviewSubmesh] = []
    total_tris = 0

    for sub in parsed.submeshes:
        if sub.vertices.size == 0 or sub.indices.size < 3:
            continue
        idx = sub.indices[: (len(sub.indices) // 3) * 3].reshape(-1, 3).astype(np.int32, copy=False)
        if idx.shape[0] == 0:
            continue
        total_tris += int(idx.shape[0])
        pos = np.ascontiguousarray(sub.vertices[:, :3] - center, dtype=np.float32)
        tris = pos[idx]

        # Geometric face normal as robust baseline; blend with smooth vertex normals when valid.
        e1 = tris[:, 1, :] - tris[:, 0, :]
        e2 = tris[:, 2, :] - tris[:, 0, :]
        face_n = np.cross(e1, e2)
        face_len = np.linalg.norm(face_n, axis=1, keepdims=True)
        face_n = face_n / np.maximum(face_len, 1e-6)
        if sub.vertices.shape[1] >= 6:
            vn_raw = np.ascontiguousarray(sub.vertices[:, 3:6], dtype=np.float32)
            vn_raw_len = np.linalg.norm(vn_raw, axis=1, keepdims=True)
            verts_nrm = np.where(vn_raw_len > 1e-4, vn_raw / np.maximum(vn_raw_len, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))
            vn = verts_nrm[idx].mean(axis=1)
            vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
            valid_vn = (vn_len[:, 0] > 1e-4)
            normals = np.where(valid_vn[:, None], vn / np.maximum(vn_len, 1e-6), face_n)
        else:
            verts_nrm = np.zeros_like(pos)
            verts_nrm[:, 2] = 1.0
            normals = face_n

        verts_uv = (
            np.ascontiguousarray(sub.vertices[:, 6:8], dtype=np.float32)
            if sub.vertices.shape[1] >= 8
            else None
        )

        # Sample representative VTF texel color per triangle (fallback metadata & tests).
        tint = np.asarray(sub.material.tint_rgb, dtype=np.float32)
        rgba = sub.material.rgba
        if rgba is not None and rgba.ndim == 3 and rgba.shape[0] > 0 and rgba.shape[1] > 0 and rgba.shape[2] >= 4:
            opaque = rgba[..., 3] > 64
            if np.any(opaque):
                fallback_rgb = (rgba[opaque, :3].mean(axis=0).astype(np.float32) / 255.0) * tint
            else:
                fallback_rgb = (rgba[..., :3].mean(axis=0).astype(np.float32) / 255.0) * tint
            if verts_uv is not None:
                uv = verts_uv[idx].mean(axis=1)
                h_px, w_px = int(rgba.shape[0]), int(rgba.shape[1])
                ix = np.clip((np.mod(uv[:, 0], 1.0) * w_px).astype(np.int32), 0, w_px - 1)
                iy = np.clip((np.mod(uv[:, 1], 1.0) * h_px).astype(np.int32), 0, h_px - 1)
                sampled = rgba[iy, ix]
                tri_rgb = (sampled[:, :3].astype(np.float32) / 255.0) * tint[None, :]
                low_alpha = sampled[:, 3] < 48
                if np.any(low_alpha):
                    tri_rgb[low_alpha] = fallback_rgb
            else:
                tri_rgb = np.broadcast_to(fallback_rgb, (len(tris), 3)).copy()
        else:
            tri_rgb = np.broadcast_to(tint, (len(tris), 3)).copy()

        is_alpha = bool(sub.material.alpha_test or sub.material.translucent)
        is_double_sided = bool(sub.material.no_cull or is_alpha)
        preview_subs.append(
            InspectorPreviewSubmesh(
                verts_xyz=pos,
                verts_nrm=np.ascontiguousarray(verts_nrm, dtype=np.float32),
                verts_uv=verts_uv,
                indices=np.ascontiguousarray(idx, dtype=np.int32),
                rgba=np.ascontiguousarray(rgba, dtype=np.uint8) if rgba is not None else None,
                tint_rgb=(float(tint[0]), float(tint[1]), float(tint[2])),
                double_sided=is_double_sided,
                alpha_test=is_alpha,
            )
        )
        tri_chunks.append(tris)
        rgb_chunks.append(tri_rgb)
        nrm_chunks.append(normals)
        nocull_chunks.append(np.full(len(tris), is_double_sided, dtype=bool))

    if not tri_chunks:
        return None
    all_tris = np.concatenate(tri_chunks, axis=0)
    all_rgb = np.concatenate(rgb_chunks, axis=0)
    all_nrm = np.concatenate(nrm_chunks, axis=0)
    all_nc = np.concatenate(nocull_chunks, axis=0)
    cap = max(1000, int(max_tris))
    if len(all_tris) > cap:
        e1_all = all_tris[:, 1, :] - all_tris[:, 0, :]
        e2_all = all_tris[:, 2, :] - all_tris[:, 0, :]
        areas = np.linalg.norm(np.cross(e1_all, e2_all), axis=1)
        keep = np.argpartition(areas, -cap)[-cap:]
        keep.sort()
        all_tris = all_tris[keep]
        all_rgb = all_rgb[keep]
        all_nrm = all_nrm[keep]
        all_nc = all_nc[keep]

    return InspectorPreviewMesh(
        tris=np.ascontiguousarray(all_tris, dtype=np.float32),
        tri_rgb=np.ascontiguousarray(np.clip(all_rgb, 0.0, 1.0), dtype=np.float32),
        tri_norm=np.ascontiguousarray(all_nrm, dtype=np.float32),
        bounds_size=(float(extent[0]), float(extent[1]), float(extent[2])),
        radius=radius,
        base_z=base_z,
        total_tris=total_tris,
        model_path=str(parsed.model_path),
        skin=int(skin),
        tri_no_cull=np.ascontiguousarray(all_nc, dtype=bool),
        submeshes=tuple(preview_subs),
    )


@dataclass(frozen=True)
class VpkModelPreviewRequest:
    """Immutable request to decode one StudioMDL preview mesh from Empires VPKs."""

    job_id: int
    game_dir: Path | None
    model_path: str
    skin: int = 0
    max_texture_px: int = 256
    model_library: Any = field(default=None, compare=False, repr=False)
    build_inspector_mesh: bool = False
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)


@dataclass(frozen=True)
class VpkModelPreviewResult:
    """Immutable decoded StudioMDL preview payload."""

    request: VpkModelPreviewRequest
    parsed_model: ParsedModel | None
    inspector_mesh: InspectorPreviewMesh | None = None


class VpkModelPreviewWorker(QObject):
    """Decode one StudioMDL ``ParsedModel`` off the Qt main thread."""

    completed = Signal(object)
    finished = Signal()

    def __init__(self, request: VpkModelPreviewRequest) -> None:
        super().__init__()
        self._request = request

    @property
    def request(self) -> VpkModelPreviewRequest:
        return self._request

    def cancel(self) -> None:
        self._request.cancel_event.set()

    @Slot()
    def run(self) -> None:
        try:
            if self._request.cancel_event.is_set():
                return
            parsed: ParsedModel | None = None
            try:
                if self._request.model_library is not None and not self._request.cancel_event.is_set():
                    parsed = self._request.model_library.load_model(
                        self._request.model_path,
                        skin=self._request.skin,
                    )
                if parsed is None and self._request.game_dir is not None and not self._request.cancel_event.is_set():
                    lib = game_model_library(self._request.game_dir, max_texture_px=self._request.max_texture_px)
                    if not self._request.cancel_event.is_set():
                        parsed = lib.load_model(self._request.model_path, skin=self._request.skin)
            except Exception:
                parsed = None
            if self._request.cancel_event.is_set():
                return
            insp_mesh = (
                build_inspector_preview_mesh(parsed, skin=self._request.skin)
                if (parsed is not None and self._request.build_inspector_mesh)
                else None
            )
            if self._request.cancel_event.is_set():
                return
            self.completed.emit(VpkModelPreviewResult(self._request, parsed, insp_mesh))
        finally:
            self.finished.emit()


@dataclass(frozen=True)
class VpkStaticPropScanRequest:
    """Immutable request to discover verified ``$staticprop`` models across Empires VPKs."""

    job_id: int
    game_dir: Path
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)


@dataclass(frozen=True)
class VpkStaticPropScanResult:
    """Immutable result of an Empires VPK ``$staticprop`` scan."""

    request: VpkStaticPropScanRequest
    entries: tuple[AuditedPropEntry, ...]
    error_message: str | None = None


class VpkStaticPropScanWorker(QObject):
    """Scan Empires VPKs for ``$staticprop`` MDL assets off the Qt main thread."""

    completed = Signal(object)
    finished = Signal()

    def __init__(self, request: VpkStaticPropScanRequest) -> None:
        super().__init__()
        self._request = request

    @property
    def request(self) -> VpkStaticPropScanRequest:
        return self._request

    def cancel(self) -> None:
        self._request.cancel_event.set()

    @Slot()
    def run(self) -> None:
        try:
            if self._request.cancel_event.is_set():
                return
            entries: tuple[AuditedPropEntry, ...] = ()
            err: str | None = None
            try:
                entries = discover_vpk_static_props(self._request.game_dir)
            except Exception as exc:
                err = str(exc).strip() or exc.__class__.__name__
            if self._request.cancel_event.is_set():
                return
            self.completed.emit(VpkStaticPropScanResult(self._request, entries, err))
        finally:
            self.finished.emit()


@dataclass(frozen=True)
class MaterialCatalogLoadRequest:
    """Immutable request to open ``MaterialCatalog``, list usable shaders, and warm PNG thumbnails."""

    job_id: int
    game_dir: Path
    cache_root: Path | None = None
    warm_materials: tuple[str, ...] = ()
    include_entries: bool = True
    existing_catalog: MaterialCatalog | None = None
    existing_thumb_cache: MaterialThumbnailCache | None = None
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)


@dataclass(frozen=True)
class MaterialCatalogLoadResult:
    """Immutable VPK material catalog, thumbnail cache, usable entries, and warmed PNG paths."""

    request: MaterialCatalogLoadRequest
    catalog: MaterialCatalog | None
    thumb_cache: MaterialThumbnailCache | None
    entries: tuple[MaterialCatalogEntry, ...]
    warmed_thumbnails: tuple[tuple[str, Path], ...] = ()
    error_message: str | None = None


class MaterialCatalogWorker(QObject):
    """Load VPK ``MaterialCatalog`` and warm disk-cached PNG thumbnails off the Qt main thread."""

    completed = Signal(object)
    finished = Signal()

    def __init__(self, request: MaterialCatalogLoadRequest) -> None:
        super().__init__()
        self._request = request

    @property
    def request(self) -> MaterialCatalogLoadRequest:
        return self._request

    def cancel(self) -> None:
        self._request.cancel_event.set()

    @Slot()
    def run(self) -> None:
        try:
            if self._request.cancel_event.is_set():
                return
            catalog = self._request.existing_catalog
            thumb_cache = self._request.existing_thumb_cache
            entries: tuple[MaterialCatalogEntry, ...] = ()
            warmed: list[tuple[str, Path]] = []
            err: str | None = None
            try:
                if catalog is None:
                    catalog = MaterialCatalog(self._request.game_dir)
                if thumb_cache is None and catalog is not None:
                    thumb_cache = MaterialThumbnailCache(catalog, cache_root=self._request.cache_root)
                if self._request.cancel_event.is_set():
                    return
                if self._request.include_entries and catalog is not None:
                    entries = catalog.list_usable_materials()
                if thumb_cache is not None:
                    for mat_name in self._request.warm_materials:
                        if self._request.cancel_event.is_set():
                            return
                        png = thumb_cache.get_thumbnail_path(mat_name)
                        if png is not None and png.is_file():
                            warmed.append((mat_name, png))
            except (MaterialCatalogError, OSError, ValueError) as exc:
                err = str(exc).strip() or exc.__class__.__name__
            if self._request.cancel_event.is_set():
                return
            self.completed.emit(
                MaterialCatalogLoadResult(
                    request=self._request,
                    catalog=catalog,
                    thumb_cache=thumb_cache,
                    entries=entries,
                    warmed_thumbnails=tuple(warmed),
                    error_message=err,
                )
            )
        finally:
            self.finished.emit()


@dataclass(frozen=True)
class PropGhostModelSpec:
    """In-memory resolved StudioMDL target for a manual prop placement ghost (0 disk I/O)."""

    model_path: str
    skin: int
    entry_z_offset_hu: float
    footprint_radius_hu: float


@dataclass(frozen=True)
class PropGhostContext:
    """Resolved ghost metadata + grounding callback + GPU cache readiness (0 main-thread disk I/O)."""

    model_path: str
    skin: int
    footprint_radius_hu: float
    mesh_ready: bool
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None
    grounding_fn: Callable[[float, float, float], tuple[float, float, float, float]]


def _norm_mdl_path(model_path: str | None) -> str:
    return (model_path or "").strip().replace("\\", "/").lstrip("/").lower()


def resolve_prop_ghost_spec(
    state: ProjectState,
    kind_id: str,
    variant: int = 0,
    model_path: str | None = None,
    model_id: str | None = None,
) -> PropGhostModelSpec:
    """Resolve the exact StudioMDL path, skin, and catalog Z-offset matching VMF export (0 disk I/O)."""

    ecology = resolve_ecology_key(state)
    safe_kind = kind_id if kind_id in _PROP_FOOTPRINT_BY_KIND else "tree"
    eff_allowed = effective_allowed_spawn_models(
        state.allowed_spawn_models,
        kind_id=safe_kind,
        is_manual=True,
    )
    entry = resolve_prop_model(
        safe_kind,
        int(variant),
        ecology=ecology,
        model_path=model_path,
        model_id=model_id,
        category_models=state.prop_category_models,
        allowed_spawn_models=eff_allowed,
        catalog_version=state.prop_catalog_version,
    )
    return PropGhostModelSpec(
        model_path=_norm_mdl_path(entry.model),
        skin=max(0, int(entry.skin)),
        entry_z_offset_hu=float(entry.z_offset_hu),
        footprint_radius_hu=float(_PROP_FOOTPRINT_BY_KIND.get(kind_id, 140.0)),
    )


def resolve_prop_ghost_grounding(
    field: HeightField,
    kind_id: str,
    variant: int,
    yaw_degrees: float,
    z_offset_hu: float,
    entry_z_offset_hu: float,
    footprint_hu: float,
    x: float,
    y: float,
) -> tuple[float, float, float, float]:
    """Compute grounded ``(z, yaw, pitch, roll)`` matching ``source.preview_assets.resolve_prop_instances``."""

    step = 96.0
    half_w, half_h = field.world_width_hu * 0.5, field.world_height_hu * 0.5
    px = max(-half_w, min(half_w, float(x)))
    py = max(-half_h, min(half_h, float(y)))
    ground = float(field.sample_world(px, py))
    x0, x1 = max(-half_w, px - step), min(half_w, px + step)
    y0, y1 = max(-half_h, py - step), min(half_h, py + step)
    gx = (float(field.sample_world(x1, py)) - float(field.sample_world(x0, py))) / max(x1 - x0, 1.0)
    gy = (float(field.sample_world(px, y1)) - float(field.sample_world(px, y0))) / max(y1 - y0, 1.0)
    z, yaw, pitch, roll, _sink = compute_prop_grounding_transform(
        kind_id,
        int(variant),
        float(yaw_degrees),
        float(z_offset_hu),
        float(entry_z_offset_hu),
        ground,
        gx,
        gy,
        is_manual=True,
        footprint_hu=float(footprint_hu),
    )
    return float(z), float(yaw), float(pitch), float(roll)


class VpkGhostModelPrefetcher(QObject):
    """Cancellable background prefetcher for 3D StudioMDL placement ghosts (AP 11, 0 main-thread I/O).

    Wraps :class:`VpkModelPreviewWorker` with an in-memory decoded cache and latest-wins
    ``QThread`` coalescing so ``mouseMoveEvent`` and hover overlays never touch VPKs or disk.
    """

    model_ready = Signal(str, int, object)  # (norm_model_path, skin, ParsedModel | None)

    def __init__(self, parent: QObject | None = None, *, max_texture_px: int = 512) -> None:
        super().__init__(parent)
        self._max_texture_px = max(64, int(max_texture_px))
        self._job_id: int = 0
        self._closing: bool = False
        self._worker: VpkModelPreviewWorker | None = None
        self._thread: QThread | None = None
        self._inflight_key: tuple[str, str, int] | None = None
        self._pending_request: VpkModelPreviewRequest | None = None
        self._cache: dict[tuple[str, str, int], ParsedModel | None] = {}

    @staticmethod
    def _cache_key(game_dir: Path, model_path: str, skin: int) -> tuple[str, str, int]:
        return (str(Path(game_dir).resolve()), _norm_mdl_path(model_path), max(0, int(skin)))

    def cached_entry(
        self,
        game_dir: Path | None,
        model_path: str | None,
        skin: int = 0,
    ) -> tuple[bool, ParsedModel | None]:
        """Return ``(is_known, parsed_model)`` from RAM cache without touching disk."""

        if game_dir is None or not model_path:
            return False, None
        key = self._cache_key(game_dir, model_path, skin)
        if key in self._cache:
            return True, self._cache[key]
        return False, None

    def cached_bounds(
        self,
        game_dir: Path | None,
        model_path: str | None,
        skin: int = 0,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
        known, parsed = self.cached_entry(game_dir, model_path, skin)
        if known and parsed is not None:
            return parsed.bounds_min, parsed.bounds_max
        return None

    def request_prefetch(
        self,
        game_dir: Path | None,
        model_path: str | None,
        skin: int = 0,
    ) -> bool:
        """Schedule asynchronous StudioMDL decoding for ``(model_path, skin)`` if not yet cached.

        Returns ``True`` when a new background decode was started or queued, ``False`` otherwise.
        """

        if self._closing or game_dir is None or not model_path:
            return False
        norm = _norm_mdl_path(model_path)
        skin_i = max(0, int(skin))
        key = self._cache_key(game_dir, norm, skin_i)
        if key in self._cache or key == self._inflight_key:
            return False
        if self._pending_request is not None:
            pend_key = self._cache_key(
                self._pending_request.game_dir,
                self._pending_request.model_path,
                self._pending_request.skin,
            )
            if pend_key == key:
                return False
        self._job_id += 1
        req = VpkModelPreviewRequest(
            job_id=self._job_id,
            game_dir=Path(game_dir).resolve(),
            model_path=norm,
            skin=skin_i,
            max_texture_px=self._max_texture_px,
            cancel_event=Event(),
        )
        if self._thread is not None:
            if self._worker is not None:
                self._worker.cancel()
            self._pending_request = req
            return True
        self._start_worker(req)
        return True

    def prefetch_prop_ghost(
        self,
        state: ProjectState,
        game_dir: Path | None,
        canvas: Any,
        *,
        kind_id: str,
        variant: int,
        model_path: str | None = None,
    ) -> bool:
        """Resolve and asynchronously prefetch the StudioMDL mesh for a prop placement tool (0 main-thread I/O)."""

        if game_dir is None:
            return False
        spec = resolve_prop_ghost_spec(state, kind_id, variant, model_path=model_path)
        if canvas is not None and canvas.has_cached_prop_model(spec.model_path, spec.skin):
            return False
        known, cached_parsed = self.cached_entry(game_dir, spec.model_path, spec.skin)
        if known:
            if cached_parsed is not None and canvas is not None:
                canvas.stage_parsed_prop_model(spec.model_path, cached_parsed, skin=spec.skin)
            return False
        return self.request_prefetch(game_dir, spec.model_path, spec.skin)

    def prefetch_for_viewport(self, viewport: Any) -> bool:
        """Prefetch the active prop placement StudioMDL mesh when ``viewport`` is in Prop Place mode."""

        if getattr(viewport.current_tool, "name", None) != "PROP":
            return False
        bar = viewport.tool_options_bar
        if getattr(bar.prop_tool_mode, "name", None) != "PLACE":
            return False
        return self.prefetch_prop_ghost(
            viewport.controller.draft_state,
            viewport.canvas._game_dir,
            viewport.canvas,
            kind_id=bar.prop_kind_id,
            variant=bar.prop_variant,
            model_path=bar.prop_model_path,
        )

    def apply_ready_to_viewport(self, viewport: Any, model_path: str, skin: int, parsed: ParsedModel | None) -> None:
        """Stage a finished background StudioMDL model on the viewport canvas and refresh active ghosts."""

        viewport.canvas.stage_parsed_prop_model(model_path, parsed, skin=skin)
        if getattr(viewport.current_tool, "name", None) == "PROP" or viewport._drag_selection is not None:
            viewport._refresh_tool_overlay()

    def resolve_ghost_context(
        self,
        state: ProjectState,
        field: HeightField,
        game_dir: Path | None,
        canvas: Any,
        *,
        kind_id: str,
        variant: int,
        z_offset_hu: float,
        model_path: str | None = None,
    ) -> PropGhostContext:
        """Resolve ghost model, exact grounding callback, bounds, and GPU cache readiness (0 disk I/O)."""

        spec = resolve_prop_ghost_spec(state, kind_id, variant, model_path=model_path)
        mesh_ready = False
        bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
        if game_dir is not None and canvas is not None:
            mesh_ready = bool(canvas.has_cached_prop_model(spec.model_path, spec.skin))
            bounds = canvas.cached_prop_model_bounds(spec.model_path, spec.skin)
            if not mesh_ready:
                known, cached_parsed = self.cached_entry(game_dir, spec.model_path, spec.skin)
                if known and cached_parsed is not None:
                    canvas.stage_parsed_prop_model(spec.model_path, cached_parsed, skin=spec.skin)
                    mesh_ready = True
                    bounds = (cached_parsed.bounds_min, cached_parsed.bounds_max)
                elif bounds is None:
                    bounds = self.cached_bounds(game_dir, spec.model_path, spec.skin)

        def _ground(x: float, y: float, yaw_deg: float) -> tuple[float, float, float, float]:
            return resolve_prop_ghost_grounding(
                field,
                kind_id,
                variant,
                yaw_deg,
                z_offset_hu,
                spec.entry_z_offset_hu,
                spec.footprint_radius_hu,
                x,
                y,
            )

        return PropGhostContext(
            model_path=spec.model_path,
            skin=spec.skin,
            footprint_radius_hu=spec.footprint_radius_hu,
            mesh_ready=mesh_ready,
            bounds=bounds,
            grounding_fn=_ground,
        )

    def _start_worker(self, req: VpkModelPreviewRequest) -> None:
        worker = VpkModelPreviewWorker(req)
        thread = QThread(self)
        worker.moveToThread(thread)
        worker.completed.connect(self._on_completed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._worker = worker
        self._thread = thread
        self._inflight_key = self._cache_key(req.game_dir, req.model_path, req.skin)
        thread.start()

    @Slot(object)
    def _on_completed(self, result: VpkModelPreviewResult) -> None:
        if self._closing:
            return
        req = result.request
        key = self._cache_key(req.game_dir, req.model_path, req.skin)
        self._cache[key] = result.parsed_model
        self.model_ready.emit(req.model_path, req.skin, result.parsed_model)

    @Slot()
    def _on_finished(self) -> None:
        thread = self._thread
        self._worker = None
        self._thread = None
        self._inflight_key = None
        if thread is not None and isinstance(thread, QThread):
            thread.deleteLater()
        next_req = self._pending_request
        self._pending_request = None
        if not self._closing and next_req is not None:
            self._start_worker(next_req)

    def shutdown(self) -> None:
        """Cancel any active prefetch and wait cleanly for the worker thread to exit."""

        self._closing = True
        self._pending_request = None
        if self._worker is not None:
            self._worker.cancel()
        if self._thread is not None:
            thread = self._thread
            self._thread = None
            if shiboken6.isValid(thread):
                thread.quit()
                thread.wait(3000)
                thread.deleteLater()
        self._worker = None
        self._inflight_key = None


__all__ = [
    "InspectorPreviewMesh",
    "InspectorPreviewSubmesh",
    "MaterialCatalogLoadRequest",
    "MaterialCatalogLoadResult",
    "MaterialCatalogWorker",
    "PropGhostContext",
    "PropGhostModelSpec",
    "VpkGhostModelPrefetcher",
    "VpkModelPreviewRequest",
    "VpkModelPreviewResult",
    "VpkModelPreviewWorker",
    "VpkStaticPropScanRequest",
    "VpkStaticPropScanResult",
    "VpkStaticPropScanWorker",
    "build_inspector_preview_mesh",
    "resolve_prop_ghost_grounding",
    "resolve_prop_ghost_spec",
]
