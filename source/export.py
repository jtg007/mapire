"""Pure ProjectState/HeightField to minimal deterministic VMF translation."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from core.project_state import ProjectState
from core.terrain.heightfield import HeightField
from core.terrain.results import TerrainResult
from core.validation import ensure_valid

from .displacement.builder import (
    DEFAULT_BASE_BRUSH_DEPTH_HU,
    adaptive_tile_lightmap_scale,
    build_terrain_solid,
    classify_terrain_tile_zone,
)
from .displacement.sampler import sample_dimension_for_power, sample_heightfield
from .errors import SourceExportError, VMFFileExportError
from .terrain_materials import resolve_nodetail_terrain_material
from .size_budget import (
    LIGHTMAP_SAFE_MAX_TILE_HU,
    MapSizeBudget,
    MapSizeBudgetProfile,
    calculate_aligned_map_size_budget,
    calculate_map_size_budget,
)
from .vmf.document import VMFDocument, VersionInfo, World
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import VMFWriter
from .vis_optimization import (
    DEFAULT_VIS_OPTIMIZATION_SETTINGS,
    VIS_GRID_SNAP_HU,
    VisOptimizationPlan,
    VisOptimizationSettings,
    VisOptimizationSummary,
    materialize_vis_optimization,
    plan_vis_optimization,
    summarize_vis_optimization,
)
from .world_hull import HULL_THICKNESS_HU, SOURCE_MAX_COORD_HU


# D-098: largest lightmap-safe tiles, so the core-grid-aligned export needs
# the fewest displacements and leaves the dispinfo budget to the mapper.
GUI_DEFAULT_BUDGET_PROFILE = MapSizeBudgetProfile(
    name="gui_default_power2_lightmap_max",
    tile_target_width_hu=LIGHTMAP_SAFE_MAX_TILE_HU,
    power=2,
)

# D-097: Empires grass/rock WorldVertexTransition blend.  Verified present
# with all referenced textures in the local Empires client VPKs by
# ``source.material_catalog``; alpha 0 shows grass, alpha 255 shows rock.
EMPIRES_TERRAIN_MATERIAL = "common/terrain/blend_grass01a_rock01a"
DEV_TERRAIN_MATERIAL = "dev/dev_measuregeneric01"
GUI_TERRAIN_MATERIAL = EMPIRES_TERRAIN_MATERIAL


@dataclass(frozen=True)
class SourceExportSettings:
    """Explicit, source-layer-only terrain tiling and test-material settings.

    Tile counts, brush depth, and material are deliberately supplied by the
    caller.  Phase 7 makes no statement about Source engine limits, automatic
    tile-size choice, or gameplay material selection.
    """

    power: int
    tiles_x: int
    tiles_y: int
    base_brush_depth_hu: float
    material: str
    # D-122: tiles touched by the ``path_mask`` use this blend instead of ``material``.
    path_material: str | None = None
    # Optional max terrain slope (degrees) for switching a tile to ``path_material`` so
    # steep canyon walls touching a base/road tile keep the rock blend instead of turning to dirt.
    path_max_slope_degrees: float | None = None
    # Optional underwater seabed or glacier-floor blend used for tiles in ``[seabed_min_z_hu, seabed_max_z_hu]``.
    seabed_material: str | None = None
    seabed_max_z_hu: float | None = None
    seabed_min_z_hu: float | None = None
    seabed_use_median: bool = False
    compensate_slope_texture: bool = True
    # Export-only vertical world shift (HU) to keep playable roads clear of world origin (0, 0, 0).
    # Defaults to 0.0 when constructed directly so low-level tests keep raw 0-offset geometry;
    # resolve_gui_export_settings() reads ProjectState.export_z_offset_hu (default +1024.0 HU).
    z_offset_hu: float = 0.0
    # Optional buried tools/toolsnodraw VIS blockers for regular terrain VMF export.
    enable_vis_blockers: bool = False
    vis_optimization_settings: VisOptimizationSettings | None = None

    def __post_init__(self) -> None:
        sample_dimension_for_power(self.power)
        for name, value in (("tiles_x", self.tiles_x), ("tiles_y", self.tiles_y)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise SourceExportError("invalid_tile_count", "must be a positive integer", f"settings.{name}")
        if isinstance(self.base_brush_depth_hu, bool):
            raise SourceExportError(
                "invalid_brush_depth",
                "must be a finite number > 0",
                "settings.base_brush_depth_hu",
            )
        try:
            depth = float(self.base_brush_depth_hu)
        except (TypeError, ValueError) as error:
            raise SourceExportError(
                "invalid_brush_depth",
                "must be a finite number > 0",
                "settings.base_brush_depth_hu",
            ) from error
        if not math.isfinite(depth) or depth <= 0.0:
            raise SourceExportError(
                "invalid_brush_depth",
                "must be a finite number > 0",
                "settings.base_brush_depth_hu",
            )
        if isinstance(self.z_offset_hu, bool):
            raise SourceExportError(
                "invalid_z_offset",
                f"must be a finite number in [{-SOURCE_MAX_COORD_HU:g}, {SOURCE_MAX_COORD_HU:g}] HU",
                "settings.z_offset_hu",
            )
        try:
            z_off = float(self.z_offset_hu)
        except (TypeError, ValueError) as error:
            raise SourceExportError(
                "invalid_z_offset",
                f"must be a finite number in [{-SOURCE_MAX_COORD_HU:g}, {SOURCE_MAX_COORD_HU:g}] HU",
                "settings.z_offset_hu",
            ) from error
        if not math.isfinite(z_off) or not (-SOURCE_MAX_COORD_HU <= z_off <= SOURCE_MAX_COORD_HU):
            raise SourceExportError(
                "invalid_z_offset",
                f"must be a finite number in [{-SOURCE_MAX_COORD_HU:g}, {SOURCE_MAX_COORD_HU:g}] HU",
                "settings.z_offset_hu",
            )
        if not isinstance(self.enable_vis_blockers, bool):
            raise SourceExportError("invalid_vis_setting", "must be a bool", "settings.enable_vis_blockers")
        if self.vis_optimization_settings is not None and not isinstance(
            self.vis_optimization_settings, VisOptimizationSettings
        ):
            raise SourceExportError(
                "invalid_vis_setting",
                "must be a VisOptimizationSettings or None",
                "settings.vis_optimization_settings",
            )
        for name, material in (("material", self.material), ("path_material", self.path_material)):
            if name == "path_material" and material is None:
                continue
            if not isinstance(material, str) or not material.strip() or any(c in material for c in '"\n\r'):
                raise SourceExportError("invalid_material", "must be a non-empty string", f"settings.{name}")


@dataclass(frozen=True)
class TerrainVMFExportResult:
    """Structured outcome of regular terrain VMF export including VIS blocker statistics."""

    document: VMFDocument
    z_offset_hu: float
    vis_optimization_plan: VisOptimizationPlan | None
    vis_optimization_summary: VisOptimizationSummary


def validate_z_offset_bounds(
    heightfield: HeightField,
    z_offset_hu: float,
    *,
    base_brush_depth_hu: float = 0.0,
    include_hull_margin: bool = False,
) -> tuple[float, float]:
    """Validate that shifted terrain (and optional world hull) stays strictly inside VBSP ±16352 HU."""

    if isinstance(z_offset_hu, bool):
        raise SourceExportError("invalid_z_offset", "z_offset_hu must be a finite number", "z_offset_hu")
    z_off = float(z_offset_hu)
    if not math.isfinite(z_off):
        raise SourceExportError("invalid_z_offset", "z_offset_hu must be a finite number", "z_offset_hu")
    min_disp_z = float(heightfield.values.min()) + z_off
    max_disp_z = float(heightfield.values.max()) + z_off
    depth = max(0.0, float(base_brush_depth_hu))
    low_z = min(min_disp_z, z_off - depth)
    high_z = max(max_disp_z, z_off)
    if low_z < -SOURCE_MAX_COORD_HU or high_z > SOURCE_MAX_COORD_HU:
        raise SourceExportError(
            "z_offset_out_of_bounds",
            (
                f"Shifted terrain Z [{low_z:.1f}, {high_z:.1f}] HU exceeds Source VBSP safe range "
                f"[{-SOURCE_MAX_COORD_HU:g}, {SOURCE_MAX_COORD_HU:g}] HU (z_offset_hu={z_off:g})"
            ),
            "z_offset_hu",
        )
    if include_hull_margin:
        min_hull_terrain = -SOURCE_MAX_COORD_HU + HULL_THICKNESS_HU + 64.0
        max_hull_terrain = SOURCE_MAX_COORD_HU - HULL_THICKNESS_HU - 128.0
        if low_z < min_hull_terrain or high_z > max_hull_terrain:
            raise SourceExportError(
                "z_offset_out_of_bounds",
                (
                    f"Shifted terrain Z [{low_z:.1f}, {high_z:.1f}] HU leaves insufficient hull clearance "
                    f"inside Source VBSP safe range ±{SOURCE_MAX_COORD_HU:g} HU (z_offset_hu={z_off:g})"
                ),
                "z_offset_hu",
            )
    return (low_z, high_z)


def gui_legacy_single_tile_settings(terrain: TerrainResult | HeightField) -> SourceExportSettings:
    """Explicit legacy profile reproducing the historical fixed 1x1 GUI export.

    This exists only so the previous terrain-loss behavior stays reproducible
    in regression tests.  Production GUI code must use
    :func:`resolve_gui_export_settings` instead; no map-size-based automatic
    fallback to this profile is performed anywhere.
    """

    heightfield = _heightfield_from(terrain)
    relief = float(heightfield.values.max() - heightfield.values.min())
    return SourceExportSettings(
        power=2,
        tiles_x=1,
        tiles_y=1,
        base_brush_depth_hu=max(1.0, relief + 1.0),
        material=GUI_TERRAIN_MATERIAL,
    )


def resolve_gui_export_settings(
    state: ProjectState,
    terrain: TerrainResult | HeightField,
    profile: MapSizeBudgetProfile | None = None,
) -> SourceExportSettings:
    """Derive terrain export tiling from the actual ProjectState dimensions.

    Power and tile counts come from :func:`calculate_aligned_map_size_budget`:
    the export grid contains every core raster node, tiles stay below the
    profile's maximum width (default: lightmap-safe 2000 HU), and the layout
    with the fewest vertices within the generator's displacement share wins.
    """

    active = profile if profile is not None else GUI_DEFAULT_BUDGET_PROFILE
    heightfield = _heightfield_from(terrain)
    budget = calculate_aligned_map_size_budget(state, active, core_grid_of(heightfield))
    return SourceExportSettings(
        power=budget.power,
        tiles_x=budget.tiles_x,
        tiles_y=budget.tiles_y,
        base_brush_depth_hu=float(getattr(state, "export_brush_depth_hu", DEFAULT_BASE_BRUSH_DEPTH_HU)),
        material=GUI_TERRAIN_MATERIAL,
        z_offset_hu=float(getattr(state, "export_z_offset_hu", 0.0)),
        enable_vis_blockers=bool(getattr(state, "enable_terrain_vis_blockers", True)),
    )


def gui_export_budget(
    state: ProjectState,
    profile: MapSizeBudgetProfile | None = None,
    terrain: TerrainResult | HeightField | None = None,
) -> MapSizeBudget:
    """Return the deterministic tile budget behind :func:`resolve_gui_export_settings`.

    Pass ``terrain`` to get the core-grid-aligned budget the export uses;
    without it the unaligned planning budget is returned.
    """

    active = profile if profile is not None else GUI_DEFAULT_BUDGET_PROFILE
    if terrain is None:
        return calculate_map_size_budget(state, active)
    return calculate_aligned_map_size_budget(state, active, core_grid_of(_heightfield_from(terrain)))


def core_grid_of(heightfield: HeightField) -> tuple[int, int]:
    """Return the (columns, rows) core raster a congruent export must contain."""

    return (int(heightfield.grid_width), int(heightfield.grid_height))


def _heightfield_from(terrain: TerrainResult | HeightField) -> HeightField:
    if isinstance(terrain, TerrainResult):
        return terrain.heightfield
    if isinstance(terrain, HeightField):
        return terrain
    raise SourceExportError(
        "invalid_terrain_input",
        "expected a TerrainResult or HeightField",
        "terrain",
    )


def _validate_world_dimensions(state: ProjectState, heightfield: HeightField) -> None:
    if not math.isclose(heightfield.world_width_hu, state.map_width_hu, rel_tol=0.0, abs_tol=1e-9):
        raise SourceExportError(
            "world_width_mismatch",
            "HeightField world width must equal ProjectState.map_width_hu",
            "terrain.world_width_hu",
        )
    if not math.isclose(heightfield.world_height_hu, state.map_height_hu, rel_tol=0.0, abs_tol=1e-9):
        raise SourceExportError(
            "world_height_mismatch",
            "HeightField world height must equal ProjectState.map_height_hu",
            "terrain.world_height_hu",
        )


def build_vmf_export(
    state: ProjectState,
    terrain: TerrainResult | HeightField,
    settings: SourceExportSettings,
    *,
    alpha_mask: HeightField | None = None,
    path_mask: HeightField | None = None,
    path_alpha_mask: HeightField | None = None,
) -> TerrainVMFExportResult:
    """Build one world-only VMF document from core truth plus VIS optimization metadata."""

    ensure_valid(state)
    if isinstance(terrain, TerrainResult):
        committed = state.terrain_result
        if committed is None or terrain != committed:
            raise SourceExportError(
                "stale_terrain_result",
                "supplied TerrainResult is not the committed project snapshot; regenerate and commit terrain first",
                "terrain",
            )
    heightfield = _heightfield_from(terrain)
    _validate_world_dimensions(state, heightfield)
    z_offset = float(settings.z_offset_hu)
    validate_z_offset_bounds(
        heightfield,
        z_offset,
        base_brush_depth_hu=settings.base_brush_depth_hu,
        include_hull_margin=False,
    )
    tiles = sample_heightfield(
        heightfield,
        tiles_x=settings.tiles_x,
        tiles_y=settings.tiles_y,
        power=settings.power,
        alpha_mask=alpha_mask,
    )
    path_tiles = (
        sample_heightfield(
            heightfield,
            tiles_x=settings.tiles_x,
            tiles_y=settings.tiles_y,
            power=settings.power,
            alpha_mask=path_alpha_mask,
        )
        if path_alpha_mask is not None
        else None
    )
    ids = DeterministicIdAllocator()
    world_id = ids.allocate()
    shared_slopes = _shared_tile_vertex_slopes(tiles)
    tile_mats = classify_terrain_tile_materials(tiles, settings, path_mask, shared_slopes=shared_slopes)
    mat_low = settings.material.lower()
    path_mat_low = (settings.path_material or "").lower()
    is_alpine_road_slate_pair = (
        path_tiles is not None
        and settings.path_material is not None
        and (
            (
                mat_low.endswith("blend_alpine_snow_slate_01")
                and path_mat_low.endswith("blend_alpine_snow_road_01")
            )
            or (
                mat_low.endswith("blend_alpine_snow_rock_seamless")
                and path_mat_low.endswith("blend_alpine_snow_road_seamless")
            )
        )
    )
    road_alpha_by_xy: dict[tuple[int, int], np.ndarray] | None = (
        {
            (int(pt.tile_x), int(pt.tile_y)): np.asarray(pt.alpha_0_255, dtype=np.uint8)
            for pt in path_tiles
            if pt.alpha_0_255 is not None
        }
        if is_alpine_road_slate_pair and path_tiles is not None
        else None
    )
    active_tiles = []
    for index, tile in enumerate(tiles):
        if (
            is_alpine_road_slate_pair
            and path_tiles is not None
            and tile.alpha_0_255 is not None
            and path_tiles[index].alpha_0_255 is not None
            and (settings.seabed_material is None or tile_mats[index] != settings.seabed_material)
        ):
            # Alpine snow/road and snow/slate blends share identical Layer 0 snow and tone/scale/phase-matched
            # Layer 1 slate/road + normal map. Merge cliff & road alpha symmetrically on BOTH tile materials so
            # every shared displacement tile edge has exact 0.0 alpha mismatch and zero rectangular cutoffs!
            merged = np.maximum(
                np.asarray(tile.alpha_0_255, dtype=tile.alpha_0_255.dtype),
                np.asarray(path_tiles[index].alpha_0_255, dtype=tile.alpha_0_255.dtype),
            )
            active_tiles.append(replace(tile, alpha_0_255=merged))
        elif path_tiles is not None and settings.path_material is not None and tile_mats[index] == settings.path_material:
            active_tiles.append(path_tiles[index])
        else:
            active_tiles.append(tile)
    if path_tiles is not None and settings.path_material is not None:
        active_tiles = _stitch_dual_blend_seams(
            active_tiles,
            tile_mats,
            path_material=settings.path_material,
            vertex_slopes_by_xy=shared_slopes,
            road_alpha_by_xy=road_alpha_by_xy,
        )
    water_level_hu = terrain.water_level_hu if isinstance(terrain, TerrainResult) else None
    field_min_z = float(heightfield.values.min())
    field_max_z = float(heightfield.values.max())
    solids_list = []
    for active_tile, mat in zip(active_tiles, tile_mats):
        tile_zone = classify_terrain_tile_zone(
            active_tile,
            tiles_x=settings.tiles_x,
            tiles_y=settings.tiles_y,
            state=state,
            field_min_z_hu=field_min_z,
            field_max_z_hu=field_max_z,
            water_level_hu=water_level_hu,
            path_mask=path_mask,
        )
        tile_lm_scale = adaptive_tile_lightmap_scale(tile_zone)
        effective_mat = resolve_nodetail_terrain_material(mat) if tile_zone == "outer_rim_mountain" else mat
        solids_list.append(
            build_terrain_solid(
                active_tile,
                ids=ids,
                material=effective_mat,
                base_brush_depth_hu=settings.base_brush_depth_hu,
                compensate_slope_texture=settings.compensate_slope_texture,
                z_offset_hu=z_offset,
                lightmapscale=tile_lm_scale,
            )
        )

    vis_plan: VisOptimizationPlan | None = None
    if settings.enable_vis_blockers:
        vis_cfg = (
            settings.vis_optimization_settings
            if settings.vis_optimization_settings is not None
            else replace(
                DEFAULT_VIS_OPTIMIZATION_SETTINGS,
                enabled=True,
                blocker_enabled=True,
                hint_plane_enabled=False,
                viscluster_enabled=False,
            )
        )
        compact_floor = math.floor(
            (min(float(heightfield.values.min()) + z_offset, z_offset - float(settings.base_brush_depth_hu)) - 64.0)
            / VIS_GRID_SNAP_HU
        ) * VIS_GRID_SNAP_HU
        vis_plan = plan_vis_optimization(
            solids_list,
            heightfield,
            settings=vis_cfg,
            z_offset_hu=z_offset,
            blocker_floor_z_hu=compact_floor,
        )
        if vis_plan.blockers:
            vis_res = materialize_vis_optimization(vis_plan, ids=ids)
            solids_list.extend(vis_res.blocker_solids)
    vis_summary = summarize_vis_optimization(vis_plan, enabled=bool(settings.enable_vis_blockers))
    document = VMFDocument(versioninfo=VersionInfo(), world=World(vmf_id=world_id, solids=tuple(solids_list)))
    return TerrainVMFExportResult(
        document=document,
        z_offset_hu=z_offset,
        vis_optimization_plan=vis_plan,
        vis_optimization_summary=vis_summary,
    )


def build_vmf_document(
    state: ProjectState,
    terrain: TerrainResult | HeightField,
    settings: SourceExportSettings,
    *,
    alpha_mask: HeightField | None = None,
    path_mask: HeightField | None = None,
    path_alpha_mask: HeightField | None = None,
) -> VMFDocument:
    """Build, without mutation, one world-only VMF document from core truth.

    A ``TerrainResult`` argument must be the state's committed snapshot: a
    retained result from before a terrain-relevant layout change is rejected
    with ``stale_terrain_result`` instead of being exported silently.  Regrow
    terrain through the generation workflow and commit it first; this function
    never regenerates as a side effect.  A raw ``HeightField`` remains an
    explicit caller-owned input without a freshness binding.

    ``alpha_mask`` is an optional 0..1 blend-weight field on the same world
    rectangle (for example a combined road mask); it is sampled at exactly
    the export sample coordinates.  ``None`` keeps the alpha-free output.
    ``path_mask`` only selects ``settings.path_material`` for the tiles it
    touches (D-122); the visible blend still comes from ``alpha_mask``.
    """

    return build_vmf_export(
        state,
        terrain,
        settings,
        alpha_mask=alpha_mask,
        path_mask=path_mask,
        path_alpha_mask=path_alpha_mask,
    ).document


def summarize_terrain_vis_blockers(
    state: ProjectState,
    terrain: TerrainResult | HeightField,
    settings: SourceExportSettings | None = None,
) -> VisOptimizationSummary:
    """Return UI-ready buried VIS blocker statistics for regular terrain VMF export."""

    active = settings if settings is not None else resolve_gui_export_settings(state, terrain)
    if not active.enable_vis_blockers:
        return summarize_vis_optimization(None, enabled=False)
    return build_vmf_export(state, terrain, active).vis_optimization_summary


def plan_preview_vis_optimization(
    state: ProjectState,
    terrain: TerrainResult,
    *,
    include_hint_plane: bool = True,
) -> VisOptimizationPlan:
    """Compute the exact export VIS blocker + horizontal hint plane plan in unshifted 3D preview Z.

    Matches :func:`source.empires_starter.build_empires_starter_document` and
    :func:`build_vmf_export` 1:1 (``Preview = Export``) at ``z_offset_hu = 0.0`` so the 3D
    viewport can visualize the exact buried ``toolsnodraw`` mountain cores and horizontal
    ``toolshint`` plane directly inside the live terrain mesh before compiling.
    """

    from core.structures import build_structure_geometry

    field = terrain.heightfield
    export_settings = replace(
        resolve_gui_export_settings(state, terrain),
        z_offset_hu=0.0,
        enable_vis_blockers=False,
    )
    doc = build_vmf_document(state, field, export_settings)
    struct_bounds: list[tuple[float, float, float, float, float]] = []
    struct_max_z: float | None = None
    for item in state.structures:
        geom = build_structure_geometry(item, field, water_level_hu=terrain.water_level_hu)
        struct_bounds.append(
            (geom.bounds_min[0], geom.bounds_max[0], geom.bounds_min[1], geom.bounds_max[1], geom.bounds_max[2])
        )
        struct_max_z = geom.bounds_max[2] if struct_max_z is None else max(struct_max_z, geom.bounds_max[2])
    vis_cfg = replace(
        DEFAULT_VIS_OPTIMIZATION_SETTINGS,
        enabled=True,
        blocker_enabled=True,
        hint_plane_enabled=bool(include_hint_plane),
        viscluster_enabled=False,
    )
    plan = plan_vis_optimization(
        doc.world.solids,
        field,
        settings=vis_cfg,
        water_level_hu=terrain.water_level_hu,
        structure_max_z_hu=struct_max_z,
        structure_bounds=tuple(struct_bounds),
        z_offset_hu=0.0,
    )
    if state.mprefab_instances and state.mprefab_definitions:
        from .mprefab_bundle import plan_mprefab_vis_blockers

        mp_vis = plan_mprefab_vis_blockers(
            state.mprefab_definitions, state.mprefab_instances, field, z_offset_hu=0.0
        )
        if mp_vis:
            plan = replace(plan, blockers=plan.blockers + mp_vis)
    return plan


def _tile_vertex_slopes(tile) -> np.ndarray:
    """Compute conservative per-vertex terrain slope (degrees) on one displacement tile.

    Takes the elementwise maximum of central-difference gradients and incident sub-quad edge
    slopes so narrow 1-cell cliff walls along tile edges are never underestimated.
    """

    heights = np.asarray(tile.absolute_z_hu, dtype=np.float64)
    dim = int(tile.sample_dimension)
    if dim <= 1:
        return np.zeros_like(heights, dtype=np.float64)
    dx = max((float(tile.max_x_hu) - float(tile.min_x_hu)) / float(dim - 1), 1e-6)
    dy = max((float(tile.max_y_hu) - float(tile.min_y_hu)) / float(dim - 1), 1e-6)
    gy, gx = np.gradient(heights, dy, dx)
    grad_slopes = np.degrees(np.arctan(np.hypot(gx, gy)))
    step_x = np.abs(np.diff(heights, axis=1)) / dx
    step_y = np.abs(np.diff(heights, axis=0)) / dy
    vx = np.zeros_like(heights, dtype=np.float64)
    vx[:, :-1] = np.maximum(vx[:, :-1], step_x)
    vx[:, 1:] = np.maximum(vx[:, 1:], step_x)
    vy = np.zeros_like(heights, dtype=np.float64)
    vy[:-1, :] = np.maximum(vy[:-1, :], step_y)
    vy[1:, :] = np.maximum(vy[1:, :], step_y)
    step_slopes = np.degrees(np.arctan(np.maximum(vx, vy)))
    return np.maximum(grad_slopes, step_slopes)


def _shared_tile_vertex_slopes(tiles: list | tuple) -> dict[tuple[int, int], np.ndarray]:
    """Propagate maximum vertex slope across every shared tile edge and corner."""

    own = {(int(t.tile_x), int(t.tile_y)): _tile_vertex_slopes(t) for t in tiles}
    max_at_xy: dict[tuple[float, float], float] = {}
    coords_by_xy: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for t in tiles:
        key = (int(t.tile_x), int(t.tile_y))
        dim = int(t.sample_dimension)
        xs = np.round(np.linspace(float(t.min_x_hu), float(t.max_x_hu), dim), 3)
        ys = np.round(np.linspace(float(t.min_y_hu), float(t.max_y_hu), dim), 3)
        coords_by_xy[key] = (xs, ys)
        arr = own[key]
        # Only boundary vertices can be shared across neighboring tiles.
        for r in range(dim):
            for c in (0, dim - 1) if 0 < r < dim - 1 else range(dim):
                pt = (float(xs[c]), float(ys[r]))
                val = float(arr[r, c])
                prev = max_at_xy.get(pt)
                if prev is None or val > prev:
                    max_at_xy[pt] = val
    shared: dict[tuple[int, int], np.ndarray] = {}
    for t in tiles:
        key = (int(t.tile_x), int(t.tile_y))
        arr = own[key].copy()
        dim = int(t.sample_dimension)
        xs, ys = coords_by_xy[key]
        for r in range(dim):
            for c in (0, dim - 1) if 0 < r < dim - 1 else range(dim):
                arr[r, c] = max_at_xy[(float(xs[c]), float(ys[r]))]
        shared[key] = arr
    return shared


def classify_terrain_tile_materials(
    tiles: list | tuple,
    settings: SourceExportSettings,
    path_mask: HeightField | None,
    *,
    shared_slopes: dict[tuple[int, int], np.ndarray] | None = None,
) -> list[str]:
    """Classify every displacement tile's material while protecting steep cliff walls and cliff-foot seams."""

    slopes_map = shared_slopes if shared_slopes is not None else _shared_tile_vertex_slopes(tiles)
    return [
        _tile_material(tile, settings, path_mask, vertex_slopes=slopes_map.get((int(tile.tile_x), int(tile.tile_y))))
        for tile in tiles
    ]


def _stitch_dual_blend_seams(
    active_tiles: list,
    tile_mats: list[str],
    *,
    path_material: str | None = None,
    steep_cliff_slope_degrees: float = 34.0,
    vertex_slopes_by_xy: dict[tuple[int, int], np.ndarray] | None = None,
    road_alpha_by_xy: dict[tuple[int, int], np.ndarray] | None = None,
) -> list:
    """Guarantee seamless alpha=0 grass transitions where flat/gentle tiles switch material without clobbering cliffs.

    When dual blends share an identical ``$basetexture`` at alpha=0 (e.g. grass on both
    ``blend_coast_rock_grass_seamless`` and ``blend_coast_sand_grass_seamless``), clamping
    flat/gentle boundary edges/corners of material transitions to alpha=0 makes every seam
    100% invisible.  Steep cliff vertices (``slope >= steep_cliff_slope_degrees`` with rock
    ``alpha >= 64``) on rock-blend tiles are preserved so canyon walls beside roads never get
    forced to green grass.
    """

    mat_by_xy = {(t.tile_x, t.tile_y): m for t, m in zip(active_tiles, tile_mats)}
    own_slopes_by_xy = {(int(t.tile_x), int(t.tile_y)): _tile_vertex_slopes(t) for t in active_tiles}
    slopes_by_xy = vertex_slopes_by_xy if vertex_slopes_by_xy is not None else _shared_tile_vertex_slopes(active_tiles)
    cliff_thresh = float(steep_cliff_slope_degrees)
    stitched = []
    for tile, mat in zip(active_tiles, tile_mats):
        if tile.alpha_0_255 is None:
            stitched.append(tile)
            continue
        tx, ty = int(tile.tile_x), int(tile.tile_y)
        diff_w = mat_by_xy.get((tx - 1, ty), mat) != mat
        diff_e = mat_by_xy.get((tx + 1, ty), mat) != mat
        diff_s = mat_by_xy.get((tx, ty - 1), mat) != mat
        diff_n = mat_by_xy.get((tx, ty + 1), mat) != mat
        diff_sw = mat_by_xy.get((tx - 1, ty - 1), mat) != mat
        diff_se = mat_by_xy.get((tx + 1, ty - 1), mat) != mat
        diff_nw = mat_by_xy.get((tx - 1, ty + 1), mat) != mat
        diff_ne = mat_by_xy.get((tx + 1, ty + 1), mat) != mat
        if not (diff_w or diff_e or diff_s or diff_n or diff_sw or diff_se or diff_nw or diff_ne):
            stitched.append(tile)
            continue
        arr = np.array(tile.alpha_0_255, dtype=tile.alpha_0_255.dtype, copy=True)
        boundary = np.zeros(arr.shape, dtype=bool)
        if diff_w:
            boundary[:, 0] = True
        if diff_e:
            boundary[:, -1] = True
        if diff_s:
            boundary[0, :] = True
        if diff_n:
            boundary[-1, :] = True
        if diff_sw:
            boundary[0, 0] = True
        if diff_se:
            boundary[0, -1] = True
        if diff_nw:
            boundary[-1, 0] = True
        if diff_ne:
            boundary[-1, -1] = True

        if road_alpha_by_xy is not None:
            # Alpine snow/road and snow/slate blends share both Layer 0 snow and tone/scale/phase-matched
            # Layer 1 slate/tarmac with symmetrically merged alpha across all tiles; keep boundary alphas
            # intact on BOTH sides so shared tile edges have 0.0 alpha mismatch and zero 90° cutoffs.
            stitched.append(replace(tile, alpha_0_255=arr))
            continue

        # Preserve steep rock cliff vertices on non-path (rock-blend) tiles so canyon walls
        # bordering a road/path tile never get forced to alpha=0 (stretched green grass).
        is_path_tile = path_material is not None and mat == path_material
        if is_path_tile:
            # Smoothly feather path-tile alpha away from any differing neighbor edge/corner
            # (d=0 -> 0.0, d=1 -> *0.35, d=2 -> *0.72 on power >= 3) so dual-blend tile
            # transitions never produce a ruler-straight cutoff line across roads or beaches.
            rows_n, cols_n = arr.shape
            dist = np.full((rows_n, cols_n), 99, dtype=np.int32)
            rr = np.arange(rows_n, dtype=np.int32)[:, None]
            cc = np.arange(cols_n, dtype=np.int32)[None, :]
            if diff_w:
                dist = np.minimum(dist, cc)
            if diff_e:
                dist = np.minimum(dist, (cols_n - 1) - cc)
            if diff_s:
                dist = np.minimum(dist, rr)
            if diff_n:
                dist = np.minimum(dist, (rows_n - 1) - rr)
            if diff_sw:
                dist = np.minimum(dist, np.maximum(rr, cc))
            if diff_se:
                dist = np.minimum(dist, np.maximum(rr, (cols_n - 1) - cc))
            if diff_nw:
                dist = np.minimum(dist, np.maximum((rows_n - 1) - rr, cc))
            if diff_ne:
                dist = np.minimum(dist, np.maximum((rows_n - 1) - rr, (cols_n - 1) - cc))
            scale = np.ones((rows_n, cols_n), dtype=np.float64)
            scale[dist == 0] = 0.0
            scale[dist == 1] = 0.35
            if min(rows_n, cols_n) >= 9:
                scale[dist == 2] = 0.72
            arr = np.rint(arr.astype(np.float64) * scale).astype(arr.dtype)
        else:
            # When path_material is explicitly known, guard any rock boundary vertex whose shared
            # or local slope is a steep cliff; in bare 2-arg calls, guard tiles whose own slope
            # at that vertex is a steep cliff so flat neighbor path tiles still stitch to 0.
            check_slopes = slopes_by_xy[(tx, ty)] if path_material is not None else own_slopes_by_xy[(tx, ty)]
            steep_rock = (check_slopes >= cliff_thresh) & (arr >= 64)
            boundary &= ~steep_rock
            arr[boundary] = 0
        stitched.append(replace(tile, alpha_0_255=arr))
    return stitched


def _tile_material(
    tile,
    settings: SourceExportSettings,
    path_mask: HeightField | None,
    *,
    vertex_slopes: np.ndarray | None = None,
) -> str:
    tile_z = np.asarray(tile.absolute_z_hu, dtype=np.float64)
    if settings.seabed_material is not None and settings.seabed_max_z_hu is not None and not settings.seabed_use_median:
        if float(tile_z.max()) <= float(settings.seabed_max_z_hu):
            return settings.seabed_material
    dim = int(tile.sample_dimension)
    peak = 0.0
    mean_path = 0.0
    if path_mask is not None and (settings.path_material is not None or settings.seabed_use_median):
        xs = np.linspace(tile.min_x_hu, tile.max_x_hu, dim)
        ys = np.linspace(tile.min_y_hu, tile.max_y_hu, dim)
        pvals = np.array(
            [[float(path_mask.sample_world(float(x), float(y))) for x in xs] for y in ys],
            dtype=np.float64,
        )
        if pvals.size:
            peak = float(pvals.max())
            mean_path = float(pvals.mean())
    if settings.seabed_material is not None and settings.seabed_max_z_hu is not None and settings.seabed_use_median:
        min_ok = settings.seabed_min_z_hu is None or float(tile_z.min()) >= float(settings.seabed_min_z_hu)
        if min_ok and float(np.median(tile_z)) <= float(settings.seabed_max_z_hu) and mean_path < 0.45:
            return settings.seabed_material
    if path_mask is None or settings.path_material is None:
        return settings.material
    if peak < 0.08:
        return settings.material
    if settings.path_max_slope_degrees is not None and dim > 1:
        slopes = vertex_slopes if vertex_slopes is not None else _tile_vertex_slopes(tile)
        # Never switch ANY tile containing real steep cliff walls (or sharing an edge/corner with
        # one) away from the rock blend, even when a road touches the flat portion of the tile.
        if float(slopes.max()) > float(settings.path_max_slope_degrees):
            return settings.material
    return settings.path_material


def export_vmf_text(
    state: ProjectState,
    terrain: TerrainResult | HeightField,
    settings: SourceExportSettings,
) -> str:
    """Translate immutable core data to canonical deterministic VMF text."""

    return VMFWriter().to_text(build_vmf_document(state, terrain, settings))


def write_vmf_file(document: VMFDocument, path: str | Path, *, overwrite: bool = False) -> Path:
    """Atomically write canonical VMF text, refusing existing targets by default."""

    target = Path(path)
    if target.exists() and not overwrite:
        raise VMFFileExportError("target_exists", "refusing to overwrite an existing file", str(target))
    parent = target.parent
    if not parent.exists() or not parent.is_dir():
        raise VMFFileExportError("missing_target_directory", "target directory does not exist", str(parent))
    rendered = VMFWriter().to_text(document)
    temporary_path: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=parent)
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(rendered)
            stream.flush()
            os.fsync(stream.fileno())
        from .compiler.fs_utils import atomic_replace, safe_unlink

        if target.exists() and not overwrite:
            raise VMFFileExportError("target_exists", "refusing to overwrite an existing file", str(target))
        atomic_replace(temporary_path, target)
        temporary_path = None
    except VMFFileExportError:
        raise
    except OSError as error:
        raise VMFFileExportError("write_failed", str(error), str(target)) from error
    finally:
        if temporary_path is not None:
            safe_unlink(temporary_path, ignore_errors=True)
    return target
