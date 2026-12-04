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


FOLIAGE_KINDS = frozenset({"tree", "tree_small", "bush"})


@dataclass(frozen=True)
class PropModel:
    model: str
    z_offset_hu: float = 0.0   # origin above the ground sample; negative sinks the model
    fade_min_hu: float = -1.0  # -1: no distance fade
    fade_max_hu: float = -1.0
    no_shadow: bool = False    # ``disableshadows``: no shadow baked into the lightmaps
    skin: int = 0              # StudioMDL skin index (e.g. skin=2 warm brown canyon rock without $ssbump)


_ROCKS = "models/canyonrocks/"
_RAPPE = "models/custom/rappe/props_foliage/trees/"
_FOLIAGE = "models/common/props_foliage/"

# Hull radii (HU, from the studio headers): fir01 138, fir03 221, pine01 233, pine02 190,
# orex 210, poplar01a 130; fir02 80, fir04 129;
# cluster01b 444 (446x888), cluster02a 303, 02b 286, 02c 249, rocklarge_a 314, b 217, c 298;
# cluster03a 151, 03b 162, 03c 144, rockmedium_vara 75.
#
# Audited exclusions (measured in Empires HDR DX9):
# - ``lake/spruce_*.mdl``: sparse twig cards with ``$bumpmap`` + ``$allowalphatocoverage 1`` blow out
#   into snow-white speckles on sunlit cliff rims -> replaced by lush clean conifers & broadleaf trees.
# - ``shrubs/bigbush1a.mdl``: pale cream-white speckled leaves + bare gray twigs -> replaced by lush
#   green ``bigbush2a``, ``lake/busha/b/c``, and ``lake/ferna/b``.
# - ``trees/lighttree04a/b/c.mdl``: their ``treeBranch_oak01*`` leaf cards stay pitch black in-game even with
#   ``disableselfshadowing`` + ``ignorenormals`` -> ``tree_orex_static`` is the broadleaf tree.
# - ``canyonrocks/rockcliff_cluster*`` skin=0 uses ``rockcliff02a`` (cold gray + broken ``$ssbump 1``
#   on VertexLitGeneric!). Always use skin=2 (``rockcliff02c``, warm brown canyon sandstone) on warm
#   biomes or skin=3 (``rockcliff02d``, neutral granite) on cool biomes.
PROP_MODELS: dict[str, tuple[PropModel, ...]] = {
    "cliff_rock": (
        PropModel(_ROCKS + "rockcliff_cluster01b.mdl", -20.0, skin=2),
        PropModel(_ROCKS + "rockcliff_cluster02a.mdl", -20.0, skin=2),
        PropModel(_ROCKS + "rockcliff_cluster02b.mdl", -20.0, skin=2),
        PropModel(_ROCKS + "rockcliff_cluster02c.mdl", -20.0, skin=2),
    ),
    "tree": (
        PropModel(_RAPPE + "rappe_fir01.mdl", -28.0, skin=0),
        PropModel(_RAPPE + "rappe_fir03.mdl", -30.0, skin=0),
        PropModel(_RAPPE + "rappe_pine01.mdl", -30.0, skin=0),
        PropModel(_RAPPE + "rappe_pine02.mdl", -28.0, skin=0),
        PropModel(_FOLIAGE + "trees/tree_orex_static.mdl", -28.0, skin=0),
        PropModel(_FOLIAGE + "trees/tree_orex_static.mdl", -28.0, skin=1),
    ),
    "tree_small": (
        PropModel(_RAPPE + "rappe_fir02.mdl", -18.0, skin=0),
        PropModel(_RAPPE + "rappe_fir04.mdl", -20.0, skin=0),
        PropModel(_FOLIAGE + "trees/poplar01a.mdl", -18.0, skin=0),
        PropModel(_RAPPE + "rappe_fir01.mdl", -24.0, skin=0),
    ),
    # canyonrocks clusters are modelled around their centre (hull z ~ -250..+250); skin=2 matches warm canyon rock.
    "rock_large": (
        PropModel(_ROCKS + "rockcliff_cluster02a.mdl", 60.0, skin=2),
        PropModel(_ROCKS + "rockcliff_cluster02b.mdl", 60.0, skin=2),
        PropModel(_ROCKS + "rockcliff_cluster02c.mdl", 40.0, skin=2),
    ),
    "rock_medium": (
        PropModel(_ROCKS + "rockcliff_cluster03a.mdl", 20.0, skin=2),
        PropModel(_ROCKS + "rockcliff_cluster03b.mdl", 20.0, skin=2),
        PropModel(_ROCKS + "rockcliff_cluster03c.mdl", 20.0, skin=2),
    ),
    # D-133: fade like the official maps (static props in the emp_ BSPs: bigbush2a mostly 11000-12000 HU).
    # Only lush green foliage models (no ``grassclump01`` UnlitGeneric and no pale ``bigbush1a``).
    "bush": (
        PropModel(_FOLIAGE + "shrubs/bigbush2a.mdl", 0.0, 11000.0, 12000.0, skin=0),
        PropModel(_FOLIAGE + "lake/busha.mdl", -2.0, 11000.0, 12000.0, skin=0),
        PropModel(_FOLIAGE + "lake/bushb.mdl", -1.0, 11000.0, 12000.0, skin=0),
        PropModel(_FOLIAGE + "lake/bushc.mdl", -1.0, 11000.0, 12000.0, skin=0),
        PropModel(_FOLIAGE + "lake/ferna.mdl", 0.0, 11000.0, 12000.0, skin=0),
        PropModel(_FOLIAGE + "lake/fernb.mdl", 0.0, 11000.0, 12000.0, skin=0),
    ),
}

# Verified VertexLitGeneric Empires VPK model sets per landscape ecology (all bounds & shaders measured locally;
# UnlitGeneric models such as grassclump01, snowtree1a, desert_bush, pale bigbush1a, and white-speckled
# lake/spruce_* are deliberately excluded).
ECOLOGY_PROP_MODELS: dict[str, dict[str, tuple[PropModel, ...]]] = {
    "temperate_canyon": PROP_MODELS,
    "maritime_coast": {
        "cliff_rock": (
            PropModel(_FOLIAGE + "lake/rocklarge_a.mdl", -28.0),
            PropModel(_FOLIAGE + "lake/rocklarge_b.mdl", -24.0),
            PropModel(_FOLIAGE + "lake/rocklarge_c.mdl", -20.0),
            PropModel(_ROCKS + "rockcliff_cluster02a.mdl", -20.0, skin=3),
        ),
        "tree": (
            PropModel(_FOLIAGE + "trees/tree_orex_static.mdl", -28.0, skin=0),
            PropModel(_FOLIAGE + "trees/tree_orex_static.mdl", -28.0, skin=1),
            PropModel(_RAPPE + "rappe_pine01.mdl", -30.0, skin=0),
            PropModel(_RAPPE + "rappe_pine02.mdl", -28.0, skin=0),
        ),
        "tree_small": (
            PropModel(_FOLIAGE + "trees/palm02a.mdl", -10.0),
            PropModel(_FOLIAGE + "trees/palm02b.mdl", -10.0),
            PropModel(_RAPPE + "rappe_fir02.mdl", -20.0, skin=0),
            PropModel(_RAPPE + "rappe_fir04.mdl", -20.0, skin=0),
            PropModel(_FOLIAGE + "trees/poplar01a.mdl", -18.0),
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
            PropModel(_FOLIAGE + "shrubs/bigbush2a.mdl", 0.0, 11000.0, 12000.0),
            PropModel(_FOLIAGE + "lake/busha.mdl", -2.0, 11000.0, 12000.0),
            PropModel(_FOLIAGE + "lake/bushb.mdl", -1.0, 11000.0, 12000.0),
            PropModel(_FOLIAGE + "lake/ferna.mdl", 0.0, 11000.0, 12000.0),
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
            PropModel(_FOLIAGE + "trees/palm02a.mdl", -10.0),
            PropModel(_FOLIAGE + "wraybies/big_jungle_tree.mdl", -28.0),
        ),
        "tree_small": (
            PropModel(_FOLIAGE + "trees/palm02a.mdl", -8.0),
            PropModel(_FOLIAGE + "trees/palm02b.mdl", -8.0),
            PropModel(_FOLIAGE + "trees/palm02c.mdl", -8.0),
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
            PropModel(_FOLIAGE + "wraybies/fern.mdl", -2.0, 11000.0, 12000.0),
            PropModel(_FOLIAGE + "lake/ferna.mdl", 0.0, 11000.0, 12000.0),
            PropModel(_FOLIAGE + "lake/fernb.mdl", 0.0, 11000.0, 12000.0),
            PropModel(_FOLIAGE + "lake/busha.mdl", -2.0, 11000.0, 12000.0),
        ),
    },
    "alpine_highlands": {
        "cliff_rock": (
            PropModel(_FOLIAGE + "lake/rocklarge_a.mdl", -26.0),
            PropModel(_FOLIAGE + "lake/rocklarge_b.mdl", -22.0),
            PropModel(_FOLIAGE + "lake/rocklarge_c.mdl", -20.0),
            PropModel(_ROCKS + "rockcliff_cluster02a.mdl", -20.0, skin=3),
        ),
        "tree": (
            PropModel(_RAPPE + "rappe_fir01.mdl", -28.0, skin=0),
            PropModel(_RAPPE + "rappe_fir03.mdl", -30.0, skin=0),
            PropModel(_RAPPE + "rappe_pine01.mdl", -30.0, skin=0),
            PropModel(_RAPPE + "rappe_pine02.mdl", -28.0, skin=0),
            PropModel(_FOLIAGE + "trees/tree_orex_static.mdl", -28.0, skin=1),
        ),
        "tree_small": (
            PropModel(_RAPPE + "rappe_fir02.mdl", -18.0, skin=0),
            PropModel(_RAPPE + "rappe_fir04.mdl", -20.0, skin=0),
            PropModel(_RAPPE + "rappe_fir01.mdl", -24.0, skin=0),
        ),
        "rock_large": (
            PropModel(_FOLIAGE + "lake/rocklarge_a.mdl", -24.0),
            PropModel(_FOLIAGE + "lake/rocklarge_b.mdl", -22.0),
            PropModel(_FOLIAGE + "misc/rock_large_000.mdl", -18.0),
        ),
        "rock_medium": (
            PropModel(_FOLIAGE + "lake/rockmedium_vara.mdl", -6.0),
            PropModel(_FOLIAGE + "lake/rockmedium_varb.mdl", -6.0),
            PropModel(_FOLIAGE + "lake/rockmedium_varc.mdl", -6.0),
            PropModel(_FOLIAGE + "misc/rock_large_000.mdl", -18.0),
        ),
        "bush": (
            PropModel(_FOLIAGE + "lake/busha.mdl", -2.0, 11000.0, 12000.0),
            PropModel(_FOLIAGE + "lake/bushb.mdl", -1.0, 11000.0, 12000.0),
            PropModel(_FOLIAGE + "shrubs/bigbush2a.mdl", 0.0, 11000.0, 12000.0),
        ),
    },
    "arid_mesa": {
        "cliff_rock": (
            PropModel(_ROCKS + "rockcliff_cluster01b.mdl", -20.0, skin=2),
            PropModel(_ROCKS + "rockcliff_cluster02a.mdl", -20.0, skin=2),
            PropModel(_ROCKS + "rockcliff_cluster02b.mdl", -20.0, skin=2),
            PropModel(_ROCKS + "rockcliff_cluster02c.mdl", -20.0, skin=2),
        ),
        "tree": (
            PropModel(_RAPPE + "rappe_pine_dead.mdl", -20.0, skin=0),
        ),
        "tree_small": (
            PropModel(_RAPPE + "rappe_pine_dead.mdl", -24.0, skin=0),
        ),
        "rock_large": (
            PropModel(_ROCKS + "rockcliff_cluster02a.mdl", 60.0, skin=2),
            PropModel(_ROCKS + "rockcliff_cluster02b.mdl", 60.0, skin=2),
            PropModel(_ROCKS + "rockcliff_cluster02c.mdl", 40.0, skin=2),
        ),
        "rock_medium": (
            PropModel(_ROCKS + "rockcliff_cluster03a.mdl", 20.0, skin=2),
            PropModel(_ROCKS + "rockcliff_cluster03b.mdl", 20.0, skin=2),
            PropModel(_ROCKS + "rockcliff_cluster03c.mdl", 20.0, skin=2),
        ),
        "bush": (
            PropModel(_FOLIAGE + "lake/bushb.mdl", -2.0, 11000.0, 12000.0),
            PropModel(_FOLIAGE + "shrubs/bigbush2a.mdl", -4.0, 11000.0, 12000.0),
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


def _safe_lighting_origin(
    field: HeightField,
    x: float,
    y: float,
    ground: float,
    prop_z: float,
    gx: float,
    gy: float,
    kind_id: str,
) -> tuple[float, float, float]:
    """Return a sunlit air-space ``info_lighting`` coordinate strictly outside terrain & prop hulls.

    In Source 1, ``VertexLitGeneric`` models with ``$bumpmap`` (all canyon/lake rocks and bumped
    bark/shrubs) ignore baked per-vertex ``.vhv`` lighting and sample lighting exclusively at their
    single ``origin`` (or ``lightingorigin``).  Placing ``info_lighting`` outward along the terrain
    surface normal and at least 48 HU above local ground prevents embedded cliff boulders from ever
    sampling inside the pitch-black void under a displacement.
    """

    half_w = field.world_width_hu / 2.0
    half_h = field.world_height_hu / 2.0
    inv_n = 1.0 / math.sqrt(gx * gx + gy * gy + 1.0)
    nx, ny = -gx * inv_n, -gy * inv_n
    # Push further outward along the downhill normal for large cliff/talus boulders so the sample
    # sits cleanly in open daylight outside both the displacement and the rock's own collision hull.
    outward = 136.0 if kind_id == "cliff_rock" else (88.0 if kind_id == "rock_large" else (52.0 if kind_id == "rock_medium" else 28.0))
    lx = max(-half_w + 64.0, min(half_w - 64.0, x + nx * outward))
    ly = max(-half_h + 64.0, min(half_h - 64.0, y + ny * outward))
    local_ground = field.sample_world(lx, ly)
    min_lift = 72.0 if kind_id in ("cliff_rock", "rock_large") else 48.0
    lz = max(local_ground + min_lift, ground + min_lift, prop_z + 96.0)
    return lx, ly, lz


def build_prop_entities(
    placements: Iterable[PropPlacement],
    field: HeightField,
    ids: DeterministicIdAllocator,
    *,
    ecology: str = "temperate_canyon",
    include_lighting_origins: bool = True,
) -> tuple[VMFEntity, ...]:
    """Emit ``prop_static`` entities plus sunlit ``info_lighting`` anchors for sunken/embedded props."""

    catalog = prop_models_for_ecology(ecology)
    entities: list[VMFEntity] = []
    for placement in placements:
        models = catalog[placement.kind_id]
        entry = models[placement.variant % len(models)]
        ground = field.sample_world(placement.x, placement.y)
        gx, gy = _local_gradient(field, placement.x, placement.y)
        slope = math.hypot(gx, gy)
        yaw = float(placement.yaw_degrees)
        pitch = 0.0
        roll = 0.0
        if placement.kind_id == "cliff_rock" and slope > 1e-3:
            # Align the broad cliff-cluster face with the contour line and embed deeply into the foot/bench
            # so the downhill base never overhangs like a balcony.
            contour_yaw = math.degrees(math.atan2(gy, gx)) + 90.0
            jitter = ((placement.yaw_degrees % 44.0) - 22.0)
            yaw = (contour_yaw + jitter) % 360.0
            sink = max(14.0, min(145.0, 0.42 * _FOOTPRINT[placement.kind_id] * slope))
            pitch = (((placement.variant % 9) - 4) * 1.0)
            roll = ((((placement.variant >> 4) % 9) - 4) * 1.0)
        elif placement.kind_id in ("rock_large", "rock_medium"):
            # Sink boulders slightly deeper on slopes and add subtle natural tilt on non-manual slopes.
            sink = min(140.0, 0.56 * _FOOTPRINT[placement.kind_id] * slope + (6.0 if slope > 0.05 else 0.0))
            if slope > 0.05 and placement.zone != "manual":
                pitch = (((placement.variant % 11) - 5) * 1.2)
                roll = ((((placement.variant >> 4) % 11) - 5) * 1.2)
        else:
            # On a slope the downhill side of the footprint would float: sink by half the rise across the footprint.
            sink = min(120.0, 0.5 * _FOOTPRINT[placement.kind_id] * slope)
        z = ground + entry.z_offset_hu - sink + float(placement.z_offset_hu)
        prop_id = ids.allocate()
        properties = [
            ("model", entry.model),
            ("origin", f"{format_float(placement.x)} {format_float(placement.y)} {format_float(z)}"),
            ("angles", f"{format_float(pitch)} {format_float(yaw)} {format_float(roll)}"),
            ("skin", str(int(entry.skin))),
            ("solid", SOLID_VPHYSICS if _COLLIDES[placement.kind_id] else SOLID_NONE),
            ("disablevertexlighting", "0"),
        ]
        # Attach a compile-only info_lighting anchor (stripped at runtime, zero edict cost) for
        # every rock prop and any prop whose origin sits below terrain + 8 HU so VRAD never samples
        # inside the pitch-black void under a displacement.
        needs_light_anchor = include_lighting_origins and (
            placement.kind_id in ("cliff_rock", "rock_large", "rock_medium") or z < ground + 8.0
        )
        if needs_light_anchor:
            light_id = ids.allocate()
            light_name = f"tg_plight_{prop_id}"
            lx, ly, lz = _safe_lighting_origin(
                field, placement.x, placement.y, ground, z, gx, gy, placement.kind_id
            )
            properties.append(("lightingorigin", light_name))
            entities.append(
                VMFEntity(
                    entity_id=light_id,
                    classname="info_lighting",
                    properties=(
                        ("targetname", light_name),
                        ("origin", f"{format_float(lx)} {format_float(ly)} {format_float(lz)}"),
                    ),
                )
            )
        if entry.fade_max_hu > 0.0:
            properties += [("fademindist", format_float(entry.fade_min_hu)), ("fademaxdist", format_float(entry.fade_max_hu))]
        if placement.kind_id in FOLIAGE_KINDS:
            # VRAD runs with -StaticPropPolys: leaf cards otherwise shadow themselves and the back-facing
            # half of every crown bakes to black (measured in-game, 2026-12-04).
            properties += [("disableselfshadowing", "1"), ("ignorenormals", "1")]
        if entry.no_shadow:
            properties.append(("disableshadows", "1"))
        entities.append(VMFEntity(entity_id=prop_id, classname="prop_static", properties=tuple(properties)))
    return tuple(entities)
