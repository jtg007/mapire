"""Central registry of high-end V2 procedural landscape archetypes.

Pure Core metadata (no Qt, no VMF/Source imports).  Maps each ``TerrainStyle``
to its canonical landscape identity, ecology, default biome preset key,
water/treeline characteristics, and horizon behavior so ``core/props.py``,
``source/``, and ``ui/`` never hardcode ``style is TerrainStyle.CANYON`` chains.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..terrain_settings import ACTIVE_LANDSCAPE_STYLES, TerrainStyle


@dataclass(frozen=True)
class LandscapeProfile:
    """Declarative specification of one landscape archetype across the pipeline."""

    style: TerrainStyle
    key: str
    title: str
    description: str
    ecology: str
    default_texture_preset: str | None
    default_water_material: str | None = None
    default_soundscape: str = "coast.generic_ambient_01"
    uses_water: bool = False
    # Relative elevation fraction (0..1) above which trees stop spawning (e.g. Alpine treeline).
    treeline_fraction: float | None = None
    # True when routes drive automatic high-resolution raster & track bench leveling.
    route_resolving: bool = True
    # True when steep coastal/cliff faces receive rocky cliff_rock & wall-foot outcrops.
    has_cliff_outcrops: bool = True


LANDSCAPE_PROFILES: dict[TerrainStyle, LandscapeProfile] = {
    TerrainStyle.CANYON: LandscapeProfile(
        style=TerrainStyle.CANYON,
        key="canyon",
        title="Canyon",
        description="Steep stratified rock canyons with terraced ledges, erosion gullies, vista pass and lush valley floor.",
        ecology="temperate_canyon",
        default_texture_preset="canyon_grass",
        default_water_material=None,
        default_soundscape="coast.generic_ambient_01",
        uses_water=False,
        treeline_fraction=None,
        route_resolving=True,
        has_cliff_outcrops=True,
    ),
    TerrainStyle.COAST: LandscapeProfile(
        style=TerrainStyle.COAST,
        key="coast",
        title="Coast",
        description="Dramatic coastal cliffs, crescent beaches, headlands, inland passes and an open ocean horizon.",
        ecology="maritime_coast",
        default_texture_preset="coastal_sand_grass",
        default_water_material="common/nature/water/emp_water_tropical",
        default_soundscape="coast.generic_ambient_01",
        uses_water=True,
        treeline_fraction=None,
        route_resolving=True,
        has_cliff_outcrops=True,
    ),
    TerrainStyle.ISLANDS: LandscapeProfile(
        style=TerrainStyle.ISLANDS,
        key="islands",
        title="Islands",
        description="Tropical volcanic archipelago with harbor islands, palm beaches, driveable sandbars and 360° ocean.",
        ecology="tropical_archipelago",
        default_texture_preset="tropical_archipelago",
        default_water_material="common/nature/water/emp_water_tropical",
        default_soundscape="coast.generic_ambient_01",
        uses_water=True,
        treeline_fraction=None,
        route_resolving=True,
        has_cliff_outcrops=True,
    ),
    TerrainStyle.HIGHLANDS: LandscapeProfile(
        style=TerrainStyle.HIGHLANDS,
        key="highlands",
        title="Highlands",
        description="Multi-elevation alpine valley and elevated tactical plateaus linked by vehicle ramps, ridges and treeline snow.",
        ecology="alpine_highlands",
        default_texture_preset="alpine_snow",
        default_water_material=None,
        default_soundscape="coast.generic_ambient_01",
        uses_water=False,
        treeline_fraction=0.58,
        route_resolving=True,
        has_cliff_outcrops=True,
    ),
    TerrainStyle.MESA: LandscapeProfile(
        style=TerrainStyle.MESA,
        key="mesa",
        title="Mesa",
        description="Sun-baked desert basin with wind-carved sand dunes, flat-topped sandstone mesas and dry wadis.",
        ecology="arid_mesa",
        default_texture_preset="colorado_cliff",
        default_water_material=None,
        default_soundscape="d1_canals.util_windgusts",
        uses_water=False,
        treeline_fraction=None,
        route_resolving=True,
        has_cliff_outcrops=True,
    ),
    TerrainStyle.MOUNTAIN_FORTRESS: LandscapeProfile(
        style=TerrainStyle.MOUNTAIN_FORTRESS,
        key="mountain_fortress",
        title="Mountain Fortress",
        description=(
            "Symmetric high-alpine fortress valleys divided by a massive VVIS mountain massif, "
            "linked by two wide tank passes, elevated infantry cliff galleries, and pre-carved U-shaped casemate pockets."
        ),
        ecology="alpine_highlands",
        default_texture_preset="alpine_snow",
        default_water_material=None,
        default_soundscape="coast.generic_ambient_01",
        uses_water=False,
        treeline_fraction=0.56,
        route_resolving=True,
        has_cliff_outcrops=True,
    ),
}

_FALLBACK_PROFILE = LandscapeProfile(
    style=TerrainStyle.FLAT,
    key="legacy",
    title="Legacy",
    description="Internal or custom heightfield terrain.",
    ecology="temperate_canyon",
    default_texture_preset=None,
    default_water_material=None,
    uses_water=False,
    route_resolving=False,
    has_cliff_outcrops=False,
)


def landscape_profile(style: TerrainStyle) -> LandscapeProfile:
    """Return the declarative profile for ``style`` (with a safe fallback for legacy/custom styles)."""

    return LANDSCAPE_PROFILES.get(style, _FALLBACK_PROFILE)


def is_active_landscape(style: TerrainStyle) -> bool:
    return style in ACTIVE_LANDSCAPE_STYLES


def has_water_style(style: TerrainStyle) -> bool:
    return landscape_profile(style).uses_water


__all__ = [
    "LANDSCAPE_PROFILES",
    "LandscapeProfile",
    "has_water_style",
    "is_active_landscape",
    "landscape_profile",
]
