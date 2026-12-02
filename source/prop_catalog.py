"""Model catalog and ``prop_static`` export for the core's abstract decoration kinds (D-117).

Every model below ships in the client's Empires VPKs (``models_dir.vpk`` / ``models_legacy_dir.vpk``), checked with
``tools/measure_model_bounds.py``; HL2 ``props_wasteland`` rocks are *not* in the Empires VPKs and are not used.
The kind's footprint radius in ``core/props.py`` is the largest horizontal hull radius among its models.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from core import HeightField
from core.props import PROP_KINDS, PropPlacement

from .vmf.document import VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import format_float


@dataclass(frozen=True)
class PropModel:
    model: str
    z_offset_hu: float = 0.0   # origin above the ground sample; negative sinks the model
    fade_min_hu: float = -1.0  # -1: no distance fade
    fade_max_hu: float = -1.0
    no_shadow: bool = False    # ``disableshadows``: no shadow baked into the lightmaps


_ROCKS = "models/canyonrocks/"
_RAPPE = "models/custom/rappe/props_foliage/trees/"
_FOLIAGE = "models/common/props_foliage/"

# Hull radii (HU, from the studio headers): fir01 138, fir03 221, pine01 233, pine02 190, orex 210,
# spruce_tall 294, spruce_rand 220, spruce_short 159; fir02 80, fir04 129, pine_dead 96;
# cluster01b 444 (446x888), cluster02a 303, 02b 286, 02c 249, rocklarge_a 314, b 217, c 298;
# cluster03a 151, 03b 162, 03c 144, rockmedium_vara 75.
PROP_MODELS: dict[str, tuple[PropModel, ...]] = {
    "cliff_rock": (
        PropModel(_ROCKS + "rockcliff_cluster01b.mdl", -20.0),
        PropModel(_ROCKS + "rockcliff_cluster02a.mdl", -20.0),
        PropModel(_ROCKS + "rockcliff_cluster02b.mdl", -20.0),
        PropModel(_ROCKS + "rockcliff_cluster02c.mdl", -20.0),
    ),
    "tree": (
        PropModel(_RAPPE + "rappe_fir01.mdl", -30.0),
        PropModel(_RAPPE + "rappe_fir03.mdl", -30.0),
        PropModel(_RAPPE + "rappe_pine01.mdl", -30.0),
        PropModel(_RAPPE + "rappe_pine02.mdl", -30.0),
        PropModel(_FOLIAGE + "lake/spruce_tall.mdl", -35.0),
        PropModel(_FOLIAGE + "lake/spruce_rand.mdl", -30.0),
        PropModel(_FOLIAGE + "trees/tree_orex_static.mdl", -30.0),
    ),
    "tree_small": (
        PropModel(_RAPPE + "rappe_fir02.mdl", -20.0),
        PropModel(_RAPPE + "rappe_fir04.mdl", -20.0),
        PropModel(_RAPPE + "rappe_pine_dead.mdl", -20.0),
        PropModel(_FOLIAGE + "lake/spruce_short.mdl", -25.0),
    ),
    # canyonrocks clusters are modelled around their centre (hull z ~ -250..+250) and match warm canyon cliffs.
    # (lake/rocklarge_* are dark charcoal and clash on warm brown canyon rock, so they are omitted.)
    "rock_large": (
        PropModel(_ROCKS + "rockcliff_cluster02a.mdl", 60.0),
        PropModel(_ROCKS + "rockcliff_cluster02b.mdl", 60.0),
        PropModel(_ROCKS + "rockcliff_cluster02c.mdl", 40.0),
    ),
    "rock_medium": (
        PropModel(_ROCKS + "rockcliff_cluster03a.mdl", 20.0),
        PropModel(_ROCKS + "rockcliff_cluster03b.mdl", 20.0),
        PropModel(_ROCKS + "rockcliff_cluster03c.mdl", 20.0),
        PropModel(_FOLIAGE + "lake/rockmedium_vara.mdl", -5.0),
    ),
    # D-133: fade like the official maps (static props in the emp_ BSPs: bigbush1a/2a mostly 11000-12000 HU).
    # A prop that fades early leaves its baked VRAD shadow behind as a dark blot on the grass (seen in-game
    # on tg_kink1 with 3000-4500 HU).  ``grassclump01.mdl`` is deliberately omitted: its material
    # (``detail/detailspritesmodels.vmt``) uses ``UnlitGeneric`` without ``$vertexcolor``, causing bright
    # full-bright neon-green spots inside dark base shadows.
    "bush": (
        PropModel(_FOLIAGE + "shrubs/bigbush1a.mdl", 0.0, 11000.0, 12000.0),
        PropModel(_FOLIAGE + "shrubs/bigbush2a.mdl", 0.0, 11000.0, 12000.0),
    ),
}

# Verified VertexLitGeneric Empires VPK model sets per landscape ecology (all bounds & shaders measured locally;
# UnlitGeneric models such as grassclump01, snowtree1a, and desert_bush are deliberately excluded).
ECOLOGY_PROP_MODELS: dict[str, dict[str, tuple[PropModel, ...]]] = {
    "temperate_canyon": PROP_MODELS,
    "maritime_coast": {
        "cliff_rock": (
            PropModel(_FOLIAGE + "lake/rocklarge_a.mdl", -28.0),
            PropModel(_FOLIAGE + "lake/rocklarge_b.mdl", -24.0),
            PropModel(_FOLIAGE + "lake/rocklarge_c.mdl", -20.0),
            PropModel(_ROCKS + "rockcliff_cluster02a.mdl", -20.0),
        ),
        "tree": (
            PropModel(_FOLIAGE + "trees/lighttree04a.mdl", -24.0),
            PropModel(_FOLIAGE + "trees/lighttree04b.mdl", -24.0),
            PropModel(_FOLIAGE + "trees/tree_orex_static.mdl", -30.0),
            PropModel(_RAPPE + "rappe_pine01.mdl", -30.0),
            PropModel(_RAPPE + "rappe_pine02.mdl", -30.0),
        ),
        "tree_small": (
            PropModel(_FOLIAGE + "trees/palm02a.mdl", -10.0),
            PropModel(_FOLIAGE + "trees/palm02b.mdl", -10.0),
            PropModel(_RAPPE + "rappe_fir02.mdl", -20.0),
            PropModel(_FOLIAGE + "lake/spruce_short.mdl", -25.0),
        ),
        "rock_large": (
            PropModel(_FOLIAGE + "lake/rocklarge_a.mdl", -24.0),
            PropModel(_FOLIAGE + "lake/rocklarge_b.mdl", -20.0),
            PropModel(_FOLIAGE + "lake/rocklarge_c.mdl", -18.0),
        ),
        "rock_medium": (
            PropModel(_FOLIAGE + "lake/rockmedium_vara.mdl", -6.0),
            PropModel(_FOLIAGE + "lake/rockmedium_varb.mdl", -6.0),
            PropModel(_FOLIAGE + "lake/rockmedium_varc.mdl", -6.0),
            PropModel(_FOLIAGE + "misc/rock_large_000.mdl", -18.0),
        ),
        "bush": (
            PropModel(_FOLIAGE + "shrubs/bigbush1a.mdl", 0.0, 11000.0, 12000.0),
            PropModel(_FOLIAGE + "shrubs/bigbush2a.mdl", 0.0, 11000.0, 12000.0),
            PropModel(_FOLIAGE + "lake/busha.mdl", -4.0, 11000.0, 12000.0),
        ),
    },
    "tropical_archipelago": {
        "cliff_rock": (
            PropModel(_FOLIAGE + "lake/rocklarge_a.mdl", -28.0),
            PropModel(_FOLIAGE + "lake/rocklarge_b.mdl", -24.0),
            PropModel(_FOLIAGE + "lake/rocklarge_c.mdl", -20.0),
        ),
        "tree": (
            PropModel(_FOLIAGE + "trees/palm01a.mdl", -10.0),
            PropModel(_FOLIAGE + "trees/palm01b.mdl", -10.0),
            PropModel(_FOLIAGE + "trees/palm01c.mdl", -10.0),
            PropModel(_FOLIAGE + "trees/palms/palm01.mdl", -10.0),
            PropModel(_FOLIAGE + "trees/palms/palm02.mdl", -10.0),
            PropModel(_FOLIAGE + "trees/palms/palm03.mdl", -10.0),
            PropModel(_FOLIAGE + "wraybies/big_jungle_tree.mdl", -28.0),
        ),
        "tree_small": (
            PropModel(_FOLIAGE + "trees/palm02a.mdl", -8.0),
            PropModel(_FOLIAGE + "trees/palm02b.mdl", -8.0),
            PropModel(_FOLIAGE + "trees/palm02c.mdl", -8.0),
            PropModel(_FOLIAGE + "trees/palms/palm04.mdl", -8.0),
            PropModel(_FOLIAGE + "wraybies/small_jungle_tree.mdl", -14.0),
        ),
        "rock_large": (
            PropModel(_FOLIAGE + "lake/rocklarge_a.mdl", -24.0),
            PropModel(_FOLIAGE + "lake/rocklarge_b.mdl", -20.0),
            PropModel(_FOLIAGE + "lake/rocklarge_c.mdl", -18.0),
        ),
        "rock_medium": (
            PropModel(_FOLIAGE + "lake/rockmedium_vara.mdl", -6.0),
            PropModel(_FOLIAGE + "lake/rockmedium_varb.mdl", -6.0),
            PropModel(_FOLIAGE + "lake/rockmedium_varc.mdl", -6.0),
        ),
        "bush": (
            PropModel(_FOLIAGE + "wraybies/fern.mdl", -4.0, 11000.0, 12000.0),
            PropModel(_FOLIAGE + "lake/ferna.mdl", -2.0, 11000.0, 12000.0),
            PropModel(_FOLIAGE + "lake/fernb.mdl", -2.0, 11000.0, 12000.0),
            PropModel(_FOLIAGE + "lake/busha.mdl", -4.0, 11000.0, 12000.0),
        ),
    },
    "alpine_highlands": {
        "cliff_rock": (
            PropModel(_FOLIAGE + "lake/rocklarge_a.mdl", -26.0),
            PropModel(_FOLIAGE + "lake/rocklarge_b.mdl", -22.0),
            PropModel(_FOLIAGE + "lake/rocklarge_c.mdl", -20.0),
        ),
        "tree": (
            PropModel(_RAPPE + "rappe_fir01.mdl", -30.0),
            PropModel(_RAPPE + "rappe_fir03.mdl", -30.0),
            PropModel(_RAPPE + "rappe_pine01.mdl", -30.0),
            PropModel(_RAPPE + "rappe_pine02.mdl", -30.0),
            PropModel(_FOLIAGE + "lake/spruce_tall.mdl", -35.0),
        ),
        "tree_small": (
            PropModel(_RAPPE + "rappe_fir02.mdl", -20.0),
            PropModel(_RAPPE + "rappe_fir04.mdl", -20.0),
            PropModel(_RAPPE + "rappe_pine_dead.mdl", -20.0),
            PropModel(_FOLIAGE + "lake/spruce_short.mdl", -25.0),
        ),
        "rock_large": (
            PropModel(_FOLIAGE + "lake/rocklarge_a.mdl", -20.0),
            PropModel(_FOLIAGE + "lake/rocklarge_b.mdl", -18.0),
            PropModel(_FOLIAGE + "lake/rocklarge_c.mdl", -16.0),
            PropModel(_FOLIAGE + "misc/rock_large_000.mdl", -16.0),
        ),
        "rock_medium": (
            PropModel(_FOLIAGE + "lake/rockmedium_vara.mdl", -6.0),
            PropModel(_FOLIAGE + "lake/rockmedium_varb.mdl", -6.0),
            PropModel(_FOLIAGE + "lake/rockmedium_varc.mdl", -6.0),
            PropModel(_FOLIAGE + "misc/rock_large_000.mdl", -18.0),
        ),
        "bush": (
            PropModel(_FOLIAGE + "lake/busha.mdl", -4.0, 11000.0, 12000.0),
            PropModel(_FOLIAGE + "shrubs/bigbush1a.mdl", 0.0, 11000.0, 12000.0),
        ),
    },
    "arid_mesa": {
        "cliff_rock": (
            PropModel(_ROCKS + "rockcliff_cluster01b.mdl", -20.0),
            PropModel(_ROCKS + "rockcliff_cluster02a.mdl", -20.0),
            PropModel(_ROCKS + "rockcliff_cluster02b.mdl", -20.0),
            PropModel(_ROCKS + "rockcliff_cluster02c.mdl", -20.0),
        ),
        "tree": (
            PropModel(_RAPPE + "rappe_pine_dead.mdl", -20.0),
        ),
        "tree_small": (
            PropModel(_RAPPE + "rappe_pine_dead.mdl", -24.0),
        ),
        "rock_large": (
            PropModel(_ROCKS + "rockcliff_cluster02a.mdl", 60.0),
            PropModel(_ROCKS + "rockcliff_cluster02b.mdl", 60.0),
            PropModel(_ROCKS + "rockcliff_cluster02c.mdl", 40.0),
        ),
        "rock_medium": (
            PropModel(_ROCKS + "rockcliff_cluster03a.mdl", 20.0),
            PropModel(_ROCKS + "rockcliff_cluster03b.mdl", 20.0),
            PropModel(_ROCKS + "rockcliff_cluster03c.mdl", 20.0),
        ),
        "bush": (
            PropModel(_FOLIAGE + "lake/bushb.mdl", -4.0, 11000.0, 12000.0),
            PropModel(_FOLIAGE + "shrubs/bigbush2a.mdl", -6.0, 11000.0, 12000.0),
        ),
    },
}


def prop_models_for_ecology(ecology: str = "temperate_canyon") -> dict[str, tuple[PropModel, ...]]:
    """Return the verified model dictionary for one landscape ecology."""

    return ECOLOGY_PROP_MODELS.get(ecology, PROP_MODELS)


def prop_model_names(ecology: str | None = None) -> tuple[str, ...]:
    """All model names the catalog can emit (one ecology or all ecologies when ``None``)."""

    if ecology is not None:
        table = prop_models_for_ecology(ecology)
        return tuple(sorted({entry.model for entries in table.values() for entry in entries}))
    return tuple(
        sorted(
            {
                entry.model
                for table in ECOLOGY_PROP_MODELS.values()
                for entries in table.values()
                for entry in entries
            }
        )
    )


_COLLIDES = {kind.kind_id: kind.collides for kind in PROP_KINDS}
_FOOTPRINT = {kind.kind_id: kind.footprint_radius_hu for kind in PROP_KINDS}
SOLID_VPHYSICS = "6"
SOLID_NONE = "0"


def _local_gradient(field: HeightField, x: float, y: float) -> tuple[float, float]:
    step = 96.0
    half_w, half_h = field.world_width_hu / 2.0, field.world_height_hu / 2.0
    x0, x1 = max(-half_w, x - step), min(half_w, x + step)
    y0, y1 = max(-half_h, y - step), min(half_h, y + step)
    gx = (field.sample_world(x1, y) - field.sample_world(x0, y)) / max(x1 - x0, 1.0)
    gy = (field.sample_world(x, y1) - field.sample_world(x, y0)) / max(y1 - y0, 1.0)
    return gx, gy


def _local_slope(field: HeightField, x: float, y: float) -> float:
    gx, gy = _local_gradient(field, x, y)
    return math.hypot(gx, gy)


def build_prop_entities(
    placements: Iterable[PropPlacement],
    field: HeightField,
    ids: DeterministicIdAllocator,
    *,
    ecology: str = "temperate_canyon",
) -> tuple[VMFEntity, ...]:
    """One ``prop_static`` per placement; solid kinds use VPhysics collision, bushes none (as in the official maps)."""

    catalog = prop_models_for_ecology(ecology)
    entities: list[VMFEntity] = []
    for placement in placements:
        models = catalog[placement.kind_id]
        entry = models[placement.variant % len(models)]
        ground = field.sample_world(placement.x, placement.y)
        gx, gy = _local_gradient(field, placement.x, placement.y)
        slope = math.hypot(gx, gy)
        yaw = float(placement.yaw_degrees)
        if placement.kind_id == "cliff_rock" and slope > 1e-3:
            # Align the broad cliff-cluster face with the contour line and embed deeply into the foot/bench
            # so the downhill base never overhangs like a balcony.
            contour_yaw = math.degrees(math.atan2(gy, gx)) + 90.0
            jitter = ((placement.yaw_degrees % 40.0) - 20.0)
            yaw = (contour_yaw + jitter) % 360.0
            sink = min(155.0, 0.35 * _FOOTPRINT[placement.kind_id] * slope)
        else:
            # On a slope the downhill side of the footprint would float: sink by half the rise across the footprint.
            sink = 0.5 * _FOOTPRINT[placement.kind_id] * slope
        z = ground + entry.z_offset_hu - sink + float(placement.z_offset_hu)
        properties = [
            ("model", entry.model),
            ("origin", f"{format_float(placement.x)} {format_float(placement.y)} {format_float(z)}"),
            ("angles", f"0 {format_float(yaw)} 0"),
            ("skin", "0"),
            ("solid", SOLID_VPHYSICS if _COLLIDES[placement.kind_id] else SOLID_NONE),
            ("disablevertexlighting", "0"),
        ]
        if entry.fade_max_hu > 0.0:
            properties += [("fademindist", format_float(entry.fade_min_hu)), ("fademaxdist", format_float(entry.fade_max_hu))]
        if entry.no_shadow:
            properties.append(("disableshadows", "1"))
        entities.append(VMFEntity(entity_id=ids.allocate(), classname="prop_static", properties=tuple(properties)))
    return tuple(entities)
