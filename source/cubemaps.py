"""Deterministic ``env_cubemap`` placement & offline DX9 HDR fallback cubemap helpers.

Source Engine has no headless CLI tool for ``buildcubemaps`` — real scene reflections can only
be rendered inside a running DX9 Empires client (see :mod:`source.compiler.cubemap_builder`).
To guarantee that freshly compiled maps NEVER display purple-black checkerboards or blown-out
DX9 HDR glare before ``buildcubemaps`` is executed, this module pairs deterministic landmark
``env_cubemap`` placement with procedural sky/ground fallback cubemap VTFs built on
:mod:`source.water_cubemap`.

Phase 1.2 hook into ``source/empires_starter.py``::

    bundle = build_auto_cubemaps_bundle(
        project_state,
        field,
        ids=ids,
        map_name=project_state.map_name,
        fog_color=effective_fog_color,
        z_offset_hu=export_z_offset_hu,
        water_level_hu=terrain_result.water_level_hu,
        visgroup_id=_ENVIRONMENT_GROUP.id if include_world_hull else None,
    )
    entities.extend(bundle.entities)
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
import os
from pathlib import Path
import struct
import tempfile
from typing import Mapping, Sequence
import zipfile

import numpy as np

from core.layout import Route, RouteType
from core.project_state import ProjectState
from core.skybox_settings import parse_rgb
from core.terrain.heightfield import HeightField

from .compiler.fs_utils import atomic_replace, safe_unlink
from .compiler.pakfile import build_pakfile
from .map_config import sanitize_map_name
from .vmf.document import VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .water_cubemap import (
    build_cubemap_pakfile_entries,
    fallback_cubemap_texture_name,
    generate_fallback_cubemap_vtf_bytes,
)

DEFAULT_CUBEMAP_HEIGHT_OFFSET_HU: float = 96.0
DEFAULT_CUBEMAP_SIZE: int = 0  # Source default = 32x32
MIN_AUTO_CUBEMAPS: int = 6
MAX_AUTO_CUBEMAPS: int = 24
_BASE_MIN_DEDUP_HU: float = 128.0
_MAX_VALID_CUBEMAP_SIZE: int = 9  # Source FGD range 0..9 (Default..256x256)

_BSP_MAGIC = b"VBSP"
_BSP_HEADER_SIZE = 8 + 64 * 16 + 4
_LUMP_PAKFILE = 40
_LUMP_CUBEMAPS = 42
_ROUTE_TYPE_ORDER = {
    RouteType.MAIN: 0,
    RouteType.SIDE: 1,
}


@dataclass(frozen=True)
class CubemapPlacement:
    """One deterministic ``env_cubemap`` probe snapped to integer HU coordinates."""

    x: int
    y: int
    z: int
    category: str
    cubemap_size: int = DEFAULT_CUBEMAP_SIZE
    label: str = ""

    @property
    def origin(self) -> tuple[int, int, int]:
        return (self.x, self.y, self.z)

    @property
    def origin_str(self) -> str:
        return f"{self.x} {self.y} {self.z}"

    @property
    def sample_stem(self) -> str:
        """VBSP cubemap VTF stem ``c<x>_<y>_<z>`` matching ``LUMP_CUBEMAPS``."""

        return f"c{self.x}_{self.y}_{self.z}"


@dataclass(frozen=True)
class CubemapPlan:
    """Inspectable placement plan produced by :func:`plan_auto_cubemaps`."""

    placements: tuple[CubemapPlacement, ...]
    z_offset_hu: float = 0.0
    water_level_hu: float | None = None
    min_spacing_hu: float = 0.0
    enabled: bool = True

    @property
    def count(self) -> int:
        return len(self.placements)

    @property
    def origins(self) -> tuple[tuple[int, int, int], ...]:
        return tuple(item.origin for item in self.placements)


@dataclass(frozen=True)
class CubemapFallbackAssets:
    """Offline procedural fallback cubemap VTF and BSP pakfile entries for a plan."""

    map_name: str
    fog_color: str
    texture_name: str
    vtf_bytes: bytes
    pakfile_entries: Mapping[str, bytes]


@dataclass(frozen=True)
class AutoCubemapBundle:
    """Combined VMF ``env_cubemap`` entities and offline fallback assets for one map export."""

    plan: CubemapPlan
    entities: tuple[VMFEntity, ...]
    fallback: CubemapFallbackAssets | None = None


def _default_budget(width_hu: float, height_hu: float) -> tuple[int, float]:
    """Compute tidy ``(max_cubemaps, min_spacing_hu)`` scaling smoothly from 6 to 24."""

    diag = math.hypot(width_hu, height_hu)
    area_scale = math.sqrt(max(1.0, width_hu * height_hu)) / 16384.0
    target_max = max(MIN_AUTO_CUBEMAPS, min(MAX_AUTO_CUBEMAPS, int(round(6.0 + 12.0 * area_scale))))
    spacing = diag / max(1.0, math.sqrt(float(target_max)) * 2.2)
    spacing = max(512.0, min(2800.0, spacing))
    return target_max, spacing


def _sample_route_fraction(route: Route, fraction: float) -> tuple[float, float] | None:
    """Return the world ``(x, y)`` point at arc-length *fraction* in ``[0, 1]`` along *route*."""

    pts = route.points
    if not pts:
        return None
    if len(pts) == 1:
        return (float(pts[0].x), float(pts[0].y))
    seg_lengths = [
        math.hypot(float(b.x) - float(a.x), float(b.y) - float(a.y))
        for a, b in zip(pts, pts[1:])
    ]
    total = sum(seg_lengths)
    if total <= 1e-6:
        return (float(pts[0].x), float(pts[0].y))
    target = max(0.0, min(1.0, float(fraction))) * total
    accum = 0.0
    for a, b, length in zip(pts, pts[1:], seg_lengths):
        if accum + length >= target and length > 1e-6:
            local_t = (target - accum) / length
            return (
                float(a.x) + (float(b.x) - float(a.x)) * local_t,
                float(a.y) + (float(b.y) - float(a.y)) * local_t,
            )
        accum += length
    return (float(pts[-1].x), float(pts[-1].y))


def _water_candidates(
    heightfield: HeightField,
    water_level_hu: float,
    inset_x: float,
    inset_y: float,
) -> list[tuple[float, float, str]]:
    """Deterministically collect shoreline and open-water probe candidates."""

    values = np.asarray(heightfield.values, dtype=np.float64)
    rows, cols = values.shape
    half_w = heightfield.world_width_hu / 2.0
    half_h = heightfield.world_height_hu / 2.0
    xs_grid = np.linspace(-half_w, half_w, cols)
    ys_grid = np.linspace(-half_h, half_h, rows)
    wl = float(water_level_hu)

    candidates: list[tuple[float, float, str]] = []
    # Prefer shorelines first (high visual payoff where land meets water), then open water surfaces.
    shore_cells = np.argwhere((values >= wl - 32.0) & (values <= wl + 48.0))
    if shore_cells.size:
        step = max(1, len(shore_cells) // 24)
        for index, (r, c) in enumerate(shore_cells[::step]):
            x, y = float(xs_grid[int(c)]), float(ys_grid[int(r)])
            if abs(x) <= half_w - inset_x and abs(y) <= half_h - inset_y:
                candidates.append((x, y, f"water_shore_{index}"))

    deep_cells = np.argwhere(values < wl - 32.0)
    if deep_cells.size:
        step = max(1, len(deep_cells) // 16)
        for index, (r, c) in enumerate(deep_cells[::step]):
            x, y = float(xs_grid[int(c)]), float(ys_grid[int(r)])
            if abs(x) <= half_w - inset_x and abs(y) <= half_h - inset_y:
                candidates.append((x, y, f"water_surface_{index}"))

    return candidates


def plan_auto_cubemaps(
    state: ProjectState,
    heightfield: HeightField,
    *,
    z_offset_hu: float = 0.0,
    water_level_hu: float | None = None,
    height_offset_hu: float = DEFAULT_CUBEMAP_HEIGHT_OFFSET_HU,
    cubemap_size: int = DEFAULT_CUBEMAP_SIZE,
    min_spacing_hu: float | None = None,
    max_cubemaps: int | None = None,
    respect_state_flag: bool = True,
) -> CubemapPlan:
    """Plan deterministic ``env_cubemap`` placements across bases, water, corridors, junctions, and resources."""

    z_shift = float(z_offset_hu)
    h_offset = float(height_offset_hu)
    if not math.isfinite(z_shift):
        raise ValueError(f"z_offset_hu must be finite, got {z_offset_hu!r}")
    if not math.isfinite(h_offset) or h_offset < 0.0:
        raise ValueError(f"height_offset_hu must be finite and >= 0, got {height_offset_hu!r}")
    size_code = int(cubemap_size)
    if size_code < 0 or size_code > _MAX_VALID_CUBEMAP_SIZE:
        raise ValueError(f"cubemap_size must be between 0 and {_MAX_VALID_CUBEMAP_SIZE}, got {cubemap_size!r}")
    if water_level_hu is not None and not math.isfinite(float(water_level_hu)):
        raise ValueError(f"water_level_hu must be finite or None, got {water_level_hu!r}")

    default_max, default_spacing = _default_budget(heightfield.world_width_hu, heightfield.world_height_hu)
    budget = default_max if max_cubemaps is None else max(0, int(max_cubemaps))
    spacing = default_spacing if min_spacing_hu is None else max(0.0, float(min_spacing_hu))
    if not math.isfinite(spacing):
        raise ValueError(f"min_spacing_hu must be finite, got {min_spacing_hu!r}")

    if respect_state_flag and not state.auto_cubemaps_enabled:
        return CubemapPlan(
            placements=(),
            z_offset_hu=z_shift,
            water_level_hu=float(water_level_hu) if water_level_hu is not None else None,
            min_spacing_hu=spacing,
            enabled=False,
        )
    if budget == 0:
        return CubemapPlan(
            placements=(),
            z_offset_hu=z_shift,
            water_level_hu=float(water_level_hu) if water_level_hu is not None else None,
            min_spacing_hu=spacing,
            enabled=True,
        )

    half_w = heightfield.world_width_hu / 2.0
    half_h = heightfield.world_height_hu / 2.0
    inset = min(256.0, 0.08 * min(heightfield.world_width_hu, heightfield.world_height_hu))
    max_x = max(0.0, half_w - inset)
    max_y = max(0.0, half_h - inset)
    wl = float(water_level_hu) if water_level_hu is not None else None

    placed: list[CubemapPlacement] = []

    def _try_add(x: float, y: float, category: str, label: str, required_spacing: float) -> bool:
        if len(placed) >= budget:
            return False
        cx = max(-max_x, min(max_x, float(x)))
        cy = max(-max_y, min(max_y, float(y)))
        ix = int(round(cx))
        iy = int(round(cy))
        for existing in placed:
            if math.hypot(float(ix - existing.x), float(iy - existing.y)) < required_spacing:
                return False
        ground_z = float(heightfield.sample_world(float(ix), float(iy)))
        surface_z = max(ground_z, wl) if wl is not None else ground_z
        iz = int(round(surface_z + h_offset + z_shift))
        placed.append(
            CubemapPlacement(
                x=ix,
                y=iy,
                z=iz,
                category=category,
                cubemap_size=size_code,
                label=label,
            )
        )
        return True

    # 1. BE & NF bases (highest priority — always placed unless overlapping within 128 HU).
    if state.be_base is not None:
        _try_add(state.be_base.x, state.be_base.y, "base", "be_base", _BASE_MIN_DEDUP_HU)
    if state.nf_base is not None:
        _try_add(state.nf_base.x, state.nf_base.y, "base", "nf_base", _BASE_MIN_DEDUP_HU)

    # 2. Central corridor & primary route midpoints.
    if state.be_base is not None and state.nf_base is not None:
        mid_x = 0.5 * (float(state.be_base.x) + float(state.nf_base.x))
        mid_y = 0.5 * (float(state.be_base.y) + float(state.nf_base.y))
        _try_add(mid_x, mid_y, "corridor", "central_axis", spacing)

    sorted_routes = sorted(
        state.routes,
        key=lambda route: (_ROUTE_TYPE_ORDER.get(route.route_type, 9), route.route_id),
    )
    for route in sorted_routes:
        pt = _sample_route_fraction(route, 0.5)
        if pt is not None:
            _try_add(pt[0], pt[1], "corridor", f"corridor_{route.route_id}_mid", spacing)

    # 3. Water surfaces & shorelines (when water exists; capped so land landmarks still fit).
    if wl is not None:
        water_cap = max(2, budget // 3)
        water_added = 0
        for wx, wy, wlabel in _water_candidates(heightfield, wl, inset, inset):
            if water_added >= water_cap:
                break
            if _try_add(wx, wy, "water", wlabel, spacing):
                water_added += 1

    # 4. Major junctions (deterministic order by junction_id).
    for junction in sorted(state.junctions, key=lambda item: item.junction_id):
        _try_add(junction.x, junction.y, "junction", f"junction_{junction.junction_id}", spacing)

    # 5. Resource nodes (deterministic order by resource_id).
    for resource in sorted(state.resources, key=lambda item: item.resource_id):
        _try_add(resource.x, resource.y, "resource", f"resource_{resource.resource_id}", spacing)

    # 6. Secondary corridor waypoints (25% / 75% along routes) for wider maps.
    for fraction, suffix in ((0.25, "q1"), (0.75, "q3")):
        for route in sorted_routes:
            pt = _sample_route_fraction(route, fraction)
            if pt is not None:
                _try_add(pt[0], pt[1], "corridor", f"corridor_{route.route_id}_{suffix}", spacing)

    # 7. Balanced symmetric map-quadrant fill so even sparse maps achieve clean coverage.
    min_target = min(MIN_AUTO_CUBEMAPS, budget)
    if len(placed) < min_target:
        sx = max_x * 0.55
        sy = max_y * 0.55
        grid_candidates = (
            (0.0, 0.0, "center"),
            (-sx, -sy, "quad_sw"),
            (sx, sy, "quad_ne"),
            (-sx, sy, "quad_nw"),
            (sx, -sy, "quad_se"),
            (0.0, -sy, "axis_s"),
            (0.0, sy, "axis_n"),
            (-sx, 0.0, "axis_w"),
            (sx, 0.0, "axis_e"),
        )
        for factor in (1.0, 0.6):
            for gx, gy, glabel in grid_candidates:
                if len(placed) >= min_target:
                    break
                _try_add(gx, gy, "landmark", f"landmark_{glabel}", spacing * factor)

    return CubemapPlan(
        placements=tuple(placed),
        z_offset_hu=z_shift,
        water_level_hu=wl,
        min_spacing_hu=spacing,
        enabled=True,
    )


def build_cubemap_entities(
    plan: CubemapPlan,
    *,
    ids: DeterministicIdAllocator,
    visgroup_id: int | None = None,
) -> tuple[VMFEntity, ...]:
    """Materialize a :class:`CubemapPlan` into deterministic VMF ``env_cubemap`` entities."""

    entities: list[VMFEntity] = []
    for placement in plan.placements:
        entities.append(
            VMFEntity(
                entity_id=ids.allocate(),
                classname="env_cubemap",
                properties=(
                    ("origin", placement.origin_str),
                    ("cubemapsize", str(placement.cubemap_size)),
                ),
                visgroup_id=visgroup_id,
            )
        )
    return tuple(entities)


def build_cubemap_fallback_assets(
    plan: CubemapPlan,
    *,
    map_name: str,
    fog_color: str = "180 200 220",
    ground_color: str | None = None,
    include_hdr: bool = True,
    include_default: bool = True,
    size: int = 32,
    exposure_scale: float = 0.82,
) -> CubemapFallbackAssets:
    """Build procedural sky/ground fallback VTF + BSP pakfile entries matching *plan*."""

    clean_map = sanitize_map_name(map_name)
    r, g, b = parse_rgb(fog_color)
    ground_rgb = parse_rgb(ground_color) if ground_color is not None and str(ground_color).strip() else None
    texture_name = fallback_cubemap_texture_name(fog_color, ground_color=ground_color)
    vtf_bytes = generate_fallback_cubemap_vtf_bytes(
        r,
        g,
        b,
        ground_rgb=ground_rgb,
        size=size,
        exposure_scale=exposure_scale,
    )
    entries = build_cubemap_pakfile_entries(
        clean_map,
        plan.origins,
        fog_color=fog_color,
        ground_color=ground_color,
        include_hdr=include_hdr,
        include_default=include_default,
        size=size,
        exposure_scale=exposure_scale,
    )
    return CubemapFallbackAssets(
        map_name=clean_map,
        fog_color=fog_color,
        texture_name=texture_name,
        vtf_bytes=vtf_bytes,
        pakfile_entries=entries,
    )


def build_auto_cubemaps_bundle(
    state: ProjectState,
    heightfield: HeightField,
    *,
    ids: DeterministicIdAllocator,
    map_name: str = "",
    fog_color: str = "180 200 220",
    ground_color: str | None = None,
    z_offset_hu: float = 0.0,
    water_level_hu: float | None = None,
    height_offset_hu: float = DEFAULT_CUBEMAP_HEIGHT_OFFSET_HU,
    cubemap_size: int = DEFAULT_CUBEMAP_SIZE,
    min_spacing_hu: float | None = None,
    max_cubemaps: int | None = None,
    visgroup_id: int | None = None,
    include_hdr: bool = True,
    include_default: bool = True,
    respect_state_flag: bool = True,
) -> AutoCubemapBundle:
    """One-call helper pairing ``env_cubemap`` VMF entities with offline fallback cubemap assets."""

    plan = plan_auto_cubemaps(
        state,
        heightfield,
        z_offset_hu=z_offset_hu,
        water_level_hu=water_level_hu,
        height_offset_hu=height_offset_hu,
        cubemap_size=cubemap_size,
        min_spacing_hu=min_spacing_hu,
        max_cubemaps=max_cubemaps,
        respect_state_flag=respect_state_flag,
    )
    if not plan.enabled or not plan.placements:
        return AutoCubemapBundle(plan=plan, entities=(), fallback=None)

    entities = build_cubemap_entities(plan, ids=ids, visgroup_id=visgroup_id)
    effective_name = map_name or state.map_name or "mapire_map"
    fallback = build_cubemap_fallback_assets(
        plan,
        map_name=effective_name,
        fog_color=fog_color,
        ground_color=ground_color,
        include_hdr=include_hdr,
        include_default=include_default,
    )
    return AutoCubemapBundle(plan=plan, entities=entities, fallback=fallback)


def _read_bsp_lumps(data: bytes) -> list[tuple[int, int, int, int]]:
    if len(data) < _BSP_HEADER_SIZE or data[:4] != _BSP_MAGIC:
        raise ValueError("file is not a valid Source VBSP map")
    return [struct.unpack_from("<iiii", data, 8 + i * 16) for i in range(64)]


def read_bsp_cubemap_origins(bsp_path: Path | str) -> tuple[tuple[int, int, int], ...]:
    """Read integer ``(x, y, z)`` origins from ``LUMP_CUBEMAPS`` (lump 42) of a compiled BSP."""

    data = Path(bsp_path).read_bytes()
    lumps = _read_bsp_lumps(data)
    offset, length, _version, _fourcc = lumps[_LUMP_CUBEMAPS]
    if length <= 0:
        return ()
    if offset < 0 or offset + length > len(data):
        raise ValueError("LUMP_CUBEMAPS lies outside the BSP file")
    count = length // 16
    origins: list[tuple[int, int, int]] = []
    for index in range(count):
        ox, oy, oz, _size = struct.unpack_from("<3ii", data, offset + index * 16)
        origins.append((int(ox), int(oy), int(oz)))
    return tuple(origins)


def inspect_bsp_packed_cubemaps(
    bsp_path: Path | str,
    map_name: str | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(hdr_entries, ldr_entries)`` packed under ``materials/maps/<mapname>/`` in the BSP."""

    path = Path(bsp_path)
    data = path.read_bytes()
    lumps = _read_bsp_lumps(data)
    offset, length, _version, _fourcc = lumps[_LUMP_PAKFILE]
    if length <= 0:
        return (), ()
    if offset < 0 or offset + length > len(data):
        raise ValueError("LUMP_PAKFILE lies outside the BSP file")
    raw_pak = data[offset : offset + length]
    prefix = f"materials/maps/{sanitize_map_name(map_name or path.stem)}/"
    hdr: list[str] = []
    ldr: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw_pak)) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            norm = info.filename.replace("\\", "/").lstrip("/").lower()
            if not norm.startswith(prefix):
                continue
            leaf = norm[len(prefix) :]
            if "/" in leaf:
                continue
            if leaf.endswith(".hdr.vtf"):
                hdr.append(norm)
            elif leaf.endswith(".vtf"):
                ldr.append(norm)
    return tuple(sorted(hdr)), tuple(sorted(ldr))


def inject_fallback_cubemaps_into_bsp(
    bsp_path: Path | str,
    *,
    map_name: str | None = None,
    fog_color: str = "180 200 220",
    ground_color: str | None = None,
    fallback_origins: Sequence[tuple[int, int, int]] = (),
    include_hdr: bool = True,
    include_default: bool = True,
    overwrite_existing: bool = False,
    size: int = 32,
    exposure_scale: float = 0.82,
) -> tuple[str, ...]:
    """Seed missing procedural fallback cubemaps directly into a compiled BSP's ``LUMP_PAKFILE``.

    Existing cubemap entries in the pakfile (e.g. already baked via Empires ``buildcubemaps``)
    are preserved unless *overwrite_existing* is ``True``.  Returns sorted newly-written entry names.
    """

    path = Path(bsp_path)
    data = path.read_bytes()
    lumps = _read_bsp_lumps(data)

    # Combine VBSP LUMP_CUBEMAPS origins with any caller-supplied fallback origins.
    bsp_origins = read_bsp_cubemap_origins(path)
    combined_origins: list[tuple[int, int, int]] = list(bsp_origins)
    combined_origins.extend(fallback_origins)

    clean_map = sanitize_map_name(map_name or path.stem)
    desired = build_cubemap_pakfile_entries(
        clean_map,
        combined_origins,
        fog_color=fog_color,
        ground_color=ground_color,
        include_hdr=include_hdr,
        include_default=include_default,
        size=size,
        exposure_scale=exposure_scale,
    )

    pak_offset, pak_length, pak_version, pak_fourcc = lumps[_LUMP_PAKFILE]
    existing: dict[str, bytes] = {}
    if pak_length > 0:
        if pak_offset < 0 or pak_offset + pak_length > len(data):
            raise ValueError("LUMP_PAKFILE lies outside the BSP file")
        with zipfile.ZipFile(io.BytesIO(data[pak_offset : pak_offset + pak_length])) as archive:
            for info in archive.infolist():
                if not info.is_dir():
                    existing[info.filename.replace("\\", "/").lstrip("/").lower()] = archive.read(info)

    added: list[str] = []
    merged = dict(existing)
    for entry_name, payload in sorted(desired.items()):
        if not overwrite_existing and entry_name in existing:
            continue
        if existing.get(entry_name) != payload:
            merged[entry_name] = payload
            added.append(entry_name)

    if not added:
        return ()

    new_pak = build_pakfile(merged)
    if pak_length > 0 and pak_offset > _BSP_HEADER_SIZE and pak_offset + pak_length >= len(data) - 3:
        base = data[:pak_offset]
    else:
        base = data
    padding = (-len(base)) % 4
    new_offset = len(base) + padding
    header = bytearray(base[:_BSP_HEADER_SIZE])
    struct.pack_into("<iiii", header, 8 + _LUMP_PAKFILE * 16, new_offset, len(new_pak), pak_version, pak_fourcc)

    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".cube.tmp", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(header)
            stream.write(base[_BSP_HEADER_SIZE:])
            if padding:
                stream.write(b"\x00" * padding)
            stream.write(new_pak)
            stream.flush()
            os.fsync(stream.fileno())
        atomic_replace(temp_path, path)
    except BaseException:
        safe_unlink(temp_path, ignore_errors=True)
        raise
    return tuple(sorted(added))


def stage_fallback_cubemaps(
    output_root: Path | str,
    assets: CubemapFallbackAssets,
    *,
    overwrite_existing: bool = False,
) -> tuple[Path, ...]:
    """Atomically write fallback cubemap VTF files beneath ``<output_root>/materials/maps/<map>/``."""

    root = Path(output_root)
    written: list[Path] = []
    for rel_name, payload in sorted(assets.pakfile_entries.items()):
        target = root / Path(rel_name)
        if target.is_file() and (not overwrite_existing or target.read_bytes() == payload):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        temp_path = Path(temp_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            atomic_replace(temp_path, target)
        except BaseException:
            safe_unlink(temp_path, ignore_errors=True)
            raise
        written.append(target)
    return tuple(written)


__all__ = [
    "AutoCubemapBundle",
    "CubemapFallbackAssets",
    "CubemapPlan",
    "CubemapPlacement",
    "DEFAULT_CUBEMAP_HEIGHT_OFFSET_HU",
    "DEFAULT_CUBEMAP_SIZE",
    "MAX_AUTO_CUBEMAPS",
    "MIN_AUTO_CUBEMAPS",
    "build_auto_cubemaps_bundle",
    "build_cubemap_entities",
    "build_cubemap_fallback_assets",
    "build_cubemap_pakfile_entries",
    "inject_fallback_cubemaps_into_bsp",
    "inspect_bsp_packed_cubemaps",
    "plan_auto_cubemaps",
    "read_bsp_cubemap_origins",
    "stage_fallback_cubemaps",
]
