"""Serializable public settings consumed by the headless terrain core."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .layout import Point2D


class SculptKind(Enum):
    """Local heightfield sculpting operation (D-146)."""

    RAISE = "RAISE"
    LOWER = "LOWER"
    FLATTEN = "FLATTEN"
    SMOOTH = "SMOOTH"
    PLATEAU = "PLATEAU"
    RAMP = "RAMP"
    ROUGHEN = "ROUGHEN"
    CLIFF = "CLIFF"
    POCKET = "POCKET"


class SculptFalloff(str, Enum):
    """Radial brush falloff profile for local terrain sculpting strokes."""

    SOFT = "SOFT"
    LINEAR = "LINEAR"
    SHARP = "SHARP"


@dataclass(frozen=True)
class SculptStroke:
    """One deterministic brush stroke along ``points`` in world HU coordinates (D-146).

    - ``RAISE`` / ``LOWER``: ``strength`` is peak height change in HU (> 0).
    - ``FLATTEN``: ``strength`` is blend weight in ``(0, 1]`` toward
      ``target_height_hu`` (or the ground height at ``points[0]`` if ``None``).
    - ``SMOOTH``: ``strength`` is blend weight in ``(0, 1]`` toward local
      averaged terrain heights inside the brush radius.
    - ``PLATEAU``: creates a flat-topped plateau with a smooth outer ramp at
      ``target_height_hu`` (or ``ground(points[0]) + strength`` if ``None``).
    - ``RAMP``: grades a laterally level tank-drivable ramp connecting ``z(points[0])``
      to ``z(points[-1])`` (or ``target_height_hu``) with width ``radius_hu`` and C2 banks.
    - ``ROUGHEN``: applies deterministic D4-symmetric local fBm micro-relief with peak
      amplitude ``strength`` HU.
    - ``falloff`` controls the radial brush curve (``SOFT`` = legacy C1 bell,
      ``LINEAR`` = straight cone, ``SHARP`` = flat-topped core with crisp beveled rim).
    """

    kind: SculptKind
    points: tuple[Point2D, ...]
    radius_hu: float
    strength: float
    target_height_hu: float | None = None
    falloff: SculptFalloff = SculptFalloff.SOFT

    def __post_init__(self) -> None:
        if isinstance(self.points, (list, tuple)):
            object.__setattr__(self, "points", tuple(self.points))


@dataclass(frozen=True)
class WalkabilityBrushStroke:
    """One deterministic free-paint brush stroke adding or clearing blocked zones.

    - ``blocked=True`` with ``raise_terrain=False`` (default) paints a flat invisible
      ``tools/toolsclip`` blocked zone (blocks infantry & vehicles without raising terrain).
    - ``blocked=True`` with ``raise_terrain=True`` enforces an unwalkable escarpment cliff.
    - ``blocked=False`` clears/unblocks terrain back into playable ground.
    """

    blocked: bool
    points: tuple[Point2D, ...]
    radius_hu: float
    raise_terrain: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.points, (list, tuple)):
            object.__setattr__(self, "points", tuple(self.points))


class TerrainStyle(Enum):
    FLAT = "FLAT"
    CANYON = "CANYON"
    HILLS = "HILLS"
    CUSTOM_HEIGHTMAP = "CUSTOM_HEIGHTMAP"
    COAST = "COAST"
    ISLANDS = "ISLANDS"
    HIGHLANDS = "HIGHLANDS"
    MESA = "MESA"
    MOUNTAIN_FORTRESS = "MOUNTAIN_FORTRESS"


# Curated high-end procedural landscapes exposed in the editor UI.
ACTIVE_LANDSCAPE_STYLES: tuple[TerrainStyle, ...] = (
    TerrainStyle.CANYON,
    TerrainStyle.COAST,
    TerrainStyle.ISLANDS,
    TerrainStyle.HIGHLANDS,
    TerrainStyle.MESA,
    TerrainStyle.MOUNTAIN_FORTRESS,
)
LEGACY_TERRAIN_STYLES: frozenset[TerrainStyle] = frozenset({TerrainStyle.FLAT, TerrainStyle.HILLS})
LAYOUT_SHAPED_STYLES: frozenset[TerrainStyle] = frozenset(ACTIVE_LANDSCAPE_STYLES)


class WallShape(Enum):
    GENTLE = "GENTLE"
    CLIFF = "CLIFF"


class WalkabilityMode(Enum):
    """D-103: OFF keeps heights untouched; AUTO closes raised zones."""

    OFF = "OFF"
    AUTO = "AUTO"


class TerrainVariation(Enum):
    SMOOTH = "SMOOTH"
    ROUGH = "ROUGH"


@dataclass(frozen=True)
class TerrainAnalysisSettings:
    """Persistent geometric settings for the terrain analyzer.

    The slope value is a named geometric test profile, not an Empires vehicle
    or engine limit.  Keeping it in the project state makes a reopened
    project display the same measurements as before it was saved.
    """

    max_slope_degrees: float | None = None
    sampling_spacing_hu: float | None = None


@dataclass(frozen=True)
class TerrainSettings:
    """Public V2 terrain parameters, represented in their actual units."""

    style: TerrainStyle = TerrainStyle.FLAT
    terrain_height_hu: float = 0.0
    wall_shape: WallShape = WallShape.GENTLE
    variation: TerrainVariation = TerrainVariation.SMOOTH
    default_route_width_hu: float = 1024.0
    # Optional explicit width for manually placed SIDE routes. ``None`` defaults to half of
    # ``default_route_width_hu`` (minimum 256 HU) so side routes are visually and tactically narrower.
    side_route_width_hu: float | None = None
    # Maximum longitudinal ramp grade (degrees) enforced by automatic terrain ramps along routes.
    # ``None`` disables automatic grading on attached routes (preserving legacy digests) while
    # free-ended lanes still carve automatic drivable ramps (default 18 deg).
    route_ramp_max_slope_deg: float | None = None
    # These fields are intentionally optional.  Existing schema-2 projects do
    # not contain them and continue to describe the same non-custom terrain.
    # A custom raster is an external input; its HU range must be explicit.
    heightmap_path: str | None = None
    heightmap_min_hu: float | None = None
    heightmap_max_hu: float | None = None
    # Optional blend weight (0..1) when applying a custom heightmap inside an active landscape archetype.
    heightmap_blend: float = 1.0
    # Optional explicit water plane elevation (HU); enables water in CUSTOM_HEIGHTMAP or overrides archetype water.
    water_level_hu: float | None = None
    # D-099: Canyon terrain flattens a disc of this radius (HU) around each
    # faction base so starter buildings and later construction fit without
    # blocking the route corridor.  ``None`` (projects saved before D-099)
    # keeps the previous corridor-only terrain.
    base_pad_radius_hu: float | None = 2048.0
    # D-112: the same flat-pad stamp at every resource, so a refinery (hull ~500 HU,
    # D-100) has level ground; measured on the 112 x 80 HU medium raster: 512 HU gives a 560 HU flat square.  ``None`` (projects
    # saved before D-112) keeps the previous corridor-only resource ends.
    resource_pad_radius_hu: float | None = 512.0
    # Empires-style adjacent flat Barracks build pad planned beside each resource node
    # (BE Barracks hull 1120 x 756 HU, NF 992 x 714 HU -> 896 HU radius fits both cleanly at any angle).
    # ``None`` disables default Barracks pads on resources with ``barracks_spot=None`` (keeps legacy projects bit-identical).
    resource_barracks_pad_radius_hu: float | None = None
    # D-116: smooth relief on corridor floors (0..this height, HU) so the ground is not a perfect plane; build
    # pads, resource pads and base pads stay flat.  Wavelength sets the size of the swells; peak slope is
    # about 1.5 * relief / wavelength (160 / 2560 HU -> 5.4 degrees).  ``0`` keeps the previous flat floors.
    floor_relief_hu: float = 0.0
    floor_relief_wavelength_hu: float = 2560.0
    # Small-scale rolling height differences (HU) applied across playable ground and routes after smoothing
    # so fine bumps/dips survive Gaussian smoothing while base, resource, and build pads stay flat (``0`` = off).
    floor_detail_hu: float = 0.0
    # D-122: canyon shaping and visible paths; ``0`` switches each one off (projects saved before D-122
    # keep their terrain).  ``slope_irregularity_hu``: peak offset of the wall lines, the corridor floor never
    # narrows.  ``smoothing_sigma_hu``: Gaussian sigma over all heights, build pads are flattened again.
    # ``junction_basin_radius_hu``: flat open disc at every junction.  ``route_path_width_hu``: visible
    # earth stripe along the routes (appearance only, no height or walkability effect).
    slope_irregularity_hu: float = 0.0
    smoothing_sigma_hu: float = 0.0
    junction_basin_radius_hu: float = 0.0
    route_path_width_hu: float = 0.0
    # D-123: rocky ridges and gullies (peak-to-peak HU): shifts the wall face sideways and roughens plateaus;
    # corridor floors and pads stay untouched.
    wall_roughness_hu: float = 0.0
    # D-124 (``0`` = off): ``floor_hills_hu`` peak height of mounds on open ground (cover; route centres and
    # pads stay flat), ``cover_density`` is the overall prop amount (0 = no props, 2 = normal),
    # ``route_path_jitter_hu`` makes the visible path ragged, ``edge_ridge_hu`` raises a skyline ridge at the
    # map edge.
    floor_hills_hu: float = 0.0
    cover_density: float = 0.0
    # Amount per prop family relative to ``cover_density`` (1 = normal, 0 = none).  Woods stand where vehicles
    # do not drive; ``field_tree_amount`` (0..1, 0.5 = normal) spreads a few loose trees over the open field.
    tree_amount: float = 1.0
    bush_amount: float = 1.0
    rock_amount: float = 1.0
    field_tree_amount: float = 0.5
    route_path_jitter_hu: float = 0.0
    edge_ridge_hu: float = 0.0
    # D-125 (appearance only, ``0`` = off): ``route_track_width_hu`` lays wheel-track decals along the
    # routes; ``ground_patch_strength`` (0..1) lets the second blend texture show through in patches.
    route_track_width_hu: float = 0.0
    ground_patch_strength: float = 0.0
    # D-126: horizontal rock ledges on the walls, one every this many HU of height (``0`` = off).
    wall_terrace_hu: float = 0.0
    # D-127: depth of drainage gullies carved into walls and plateaus (``0`` = off).
    wall_erosion_hu: float = 0.0
    # D-103: walkability zones.  AUTO marks raised zones (plateaus, map-edge
    # rims) unwalkable and enforces that in the heights; the overrides are
    # ``(x, y, walkable)`` points flipping the zone they lie in.  Projects
    # saved before D-103 load as OFF and keep their terrain.
    walkability_mode: WalkabilityMode = WalkabilityMode.AUTO
    walkability_overrides: tuple[tuple[float, float, bool], ...] = ()
    walkability_brush_strokes: tuple[WalkabilityBrushStroke, ...] = ()
    # D-146: deterministic local sculpt brush strokes applied on top of generated terrain.
    sculpt_strokes: tuple[SculptStroke, ...] = ()
    # Etappe 4a.2: deterministic Brush-to-Terrain Auto-Foundation specs (Preview = Export).
    brush_foundations: tuple[object, ...] = ()
    # Optional archetype geology sub-profile (e.g. "default" vs "four_tier_alpine" for Mountain Fortress).
    geology_profile: str = "default"

    @property
    def terrain_variation(self) -> TerrainVariation:
        """Explicitly named alias for the public terrain variation setting."""

        return self.variation

    @property
    def effective_side_route_width_hu(self) -> float:
        """Default width for new SIDE routes (explicit override or half of main route width)."""

        if self.side_route_width_hu is not None:
            return float(self.side_route_width_hu)
        return max(256.0, float(self.default_route_width_hu) * 0.5)

    def route_width_for_type(self, route_type: object) -> float:
        """Return default corridor width for ``route_type`` (MAIN vs SIDE)."""

        value = getattr(route_type, "value", route_type)
        if value == "SIDE":
            return self.effective_side_route_width_hu
        return float(self.default_route_width_hu)

    @property
    def custom_heightmap_path(self) -> str | None:
        """Compatibility alias for callers that name the style explicitly."""

        return self.heightmap_path
