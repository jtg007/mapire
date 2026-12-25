"""Model catalog and ``prop_static`` export for the core's abstract decoration kinds (D-117).

Every model below ships in the client's Empires VPKs (``models_dir.vpk`` / ``models_legacy_dir.vpk``), checked with
``tools/research/measure_model_bounds.py``; HL2 ``props_wasteland`` rocks are *not* in the Empires VPKs and are not used.
The kind's footprint radius in ``core/props.py`` is the largest horizontal hull radius among its models.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Iterable, Mapping, Sequence

from core import HeightField
from core.layout import (
    ALLOWED_SPAWN_PROP_KINDS,
    PROP_CATEGORY_KEYS,
    AllowedSpawnModels,
    PropCategoryModels,
    decode_prop_model_ref,
)
from core.project_state import CURRENT_PROP_CATALOG_VERSION
from core.props import PROP_KINDS, PropPlacement
from core.stock_prop_scaling import (
    is_identity_prop_scale,
    normalize_canonical_prop_model_path,
    quantize_stock_prop_scale,
)

from .vmf.document import VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import format_float


FOLIAGE_KINDS = frozenset({"tree", "tree_small", "bush"})


def canonical_prop_model_id(model_path: str, skin: int = 0) -> str:
    """Return the immutable canonical identifier for one ``(model_path, skin)`` prop entry."""

    norm = model_path.strip().replace("\\", "/").lstrip("/").lower()
    while "//" in norm:
        norm = norm.replace("//", "/")
    if norm.startswith("models/"):
        norm = norm[len("models/"):]
    if norm.endswith(".mdl"):
        norm = norm[:-4]
    skin_int = max(0, int(skin))
    return f"{norm}@skin{skin_int}" if skin_int > 0 else norm


def parse_prop_model_id(identifier: str) -> tuple[str, int | None]:
    """Parse a canonical ``model_id`` or ``.mdl`` path into ``(normalized_mdl_path, explicit_skin)``."""

    _path, decoded_id = decode_prop_model_ref(identifier)
    raw = decoded_id if decoded_id is not None else identifier
    norm = raw.strip().replace("\\", "/").lstrip("/").lower()
    while "//" in norm:
        norm = norm.replace("//", "/")
    if not norm:
        return ("", None)
    explicit_skin: int | None = None
    if "@skin" in norm:
        head, tail = norm.rsplit("@skin", 1)
        if head and tail.isdigit():
            norm = head
            explicit_skin = int(tail)
    if not norm.startswith("models/"):
        norm = f"models/{norm}"
    if not norm.endswith(".mdl"):
        norm = f"{norm}.mdl"
    return (norm, explicit_skin)


@dataclass(frozen=True)
class PropModel:
    model: str
    z_offset_hu: float = 0.0   # origin above the ground sample; negative sinks the model
    fade_min_hu: float = -1.0  # -1: no distance fade
    fade_max_hu: float = -1.0
    no_shadow: bool = False    # ``disableshadows``: no shadow baked into the lightmaps
    skin: int = 0              # StudioMDL skin index (e.g. skin=2 warm brown canyon rock without $ssbump)
    model_id: str = ""         # Stable immutable canonical model identifier (auto-derived when empty)
    slot: int | None = None    # Immutable fixed variant slot (0..S-1); None = extended catalog model

    def __post_init__(self) -> None:
        if not self.model_id:
            object.__setattr__(self, "model_id", canonical_prop_model_id(self.model, self.skin))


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
        PropModel(_ROCKS + "rockcliff_cluster01b.mdl", -24.0, -1.0, -1.0, skin=2, slot=0),
        PropModel(_ROCKS + "rockcliff_cluster02a.mdl", -24.0, -1.0, -1.0, skin=2, slot=1),
        PropModel(_ROCKS + "rockcliff_cluster02b.mdl", -24.0, -1.0, -1.0, skin=2, slot=2),
        PropModel(_ROCKS + "rockcliff_cluster02c.mdl", -24.0, -1.0, -1.0, skin=2, slot=3),
    ),
    "tree": (
        PropModel(_RAPPE + "rappe_fir01.mdl", -28.0, 18500.0, 21500.0, skin=0, slot=0),
        PropModel(_RAPPE + "rappe_fir03.mdl", -30.0, 18500.0, 21500.0, skin=0, slot=1),
        PropModel(_RAPPE + "rappe_pine01.mdl", -30.0, 18500.0, 21500.0, skin=0, slot=2),
        PropModel(_RAPPE + "rappe_pine02.mdl", -28.0, 18500.0, 21500.0, skin=0, slot=3),
        PropModel(_FOLIAGE + "trees/tree_orex_static.mdl", -28.0, 18500.0, 21500.0, skin=0, slot=4),
        PropModel(_FOLIAGE + "trees/tree_orex_static.mdl", -28.0, 18500.0, 21500.0, skin=1, slot=5),
    ),
    "tree_small": (
        PropModel(_RAPPE + "rappe_fir02.mdl", -18.0, 14000.0, 16500.0, skin=0, slot=0),
        PropModel(_RAPPE + "rappe_fir04.mdl", -20.0, 14000.0, 16500.0, skin=0, slot=1),
        PropModel(_FOLIAGE + "trees/poplar01a.mdl", -18.0, 14000.0, 16500.0, skin=0, slot=2),
        PropModel(_RAPPE + "rappe_fir01.mdl", -24.0, 14000.0, 16500.0, skin=0, slot=3),
        PropModel(_RAPPE + "rappe_pine_dead.mdl", -22.0, 14000.0, 16500.0, skin=0, slot=4),
    ),
    # 360-degree rounded boulders for wall-foot talus & outcrops (never flat-backed cliff slabs floating on grass).
    "rock_large": (
        PropModel(_FOLIAGE + "lake/rocklarge_a.mdl", -28.0, 18500.0, 21500.0, slot=0),
        PropModel(_FOLIAGE + "lake/rocklarge_b.mdl", -24.0, 18500.0, 21500.0, slot=1),
        PropModel(_FOLIAGE + "lake/rocklarge_c.mdl", -22.0, 18500.0, 21500.0, slot=2),
    ),
    "rock_medium": (
        PropModel(_FOLIAGE + "lake/rockmedium_vara.mdl", -8.0, 8000.0, 9800.0, slot=0),
        PropModel(_FOLIAGE + "lake/rockmedium_varb.mdl", -8.0, 8000.0, 9800.0, slot=1),
        PropModel(_FOLIAGE + "lake/rockmedium_varc.mdl", -8.0, 8000.0, 9800.0, slot=2),
    ),
    # Tier 1 non-solid small greenery: solid 0 + disableshadows 1 -> safe early fade at 2500-3500 HU
    # without leaving orphaned baked VRAD shadow blots on the ground.
    "bush": (
        PropModel(_FOLIAGE + "shrubs/bigbush2a.mdl", 0.0, 2500.0, 3500.0, no_shadow=True, skin=0, slot=0),
        PropModel(_FOLIAGE + "lake/busha.mdl", -2.0, 2500.0, 3500.0, no_shadow=True, skin=0, slot=1),
        PropModel(_FOLIAGE + "lake/bushb.mdl", -1.0, 2500.0, 3500.0, no_shadow=True, skin=0, slot=2),
        PropModel(_FOLIAGE + "lake/bushc.mdl", -1.0, 2500.0, 3500.0, no_shadow=True, skin=0, slot=3),
        PropModel(_FOLIAGE + "lake/ferna.mdl", 0.0, 2500.0, 3500.0, no_shadow=True, skin=0, slot=4),
        PropModel(_FOLIAGE + "lake/fernb.mdl", 0.0, 2500.0, 3500.0, no_shadow=True, skin=0, slot=5),
    ),
}

# Verified multi-tree $staticprop cluster models (100% clean VertexLitGeneric, zero oak01b black leaves)
# promoted on gentle non-drivable plateau/crest forest anchors to multiply canopy mass at zero extra slots.
ECOLOGY_TREE_CLUSTER_MODELS: dict[str, tuple[PropModel, ...]] = {
    "temperate_canyon": (
        PropModel(_FOLIAGE + "trees/orexcluster2a_static.mdl", -42.0, 24000.0, 27500.0, skin=0, slot=0),
    ),
    "maritime_coast": (
        PropModel(_FOLIAGE + "trees/orexcluster2a_static.mdl", -42.0, 24000.0, 27500.0, skin=0, slot=0),
    ),
    "tropical_archipelago": (
        PropModel(_FOLIAGE + "wraybies/big_jungle_tree_cluster.mdl", -36.0, 24000.0, 27500.0, skin=0, slot=0),
    ),
    "alpine_highlands": (
        PropModel(_FOLIAGE + "trees/orexcluster2a_static.mdl", -42.0, 24000.0, 27500.0, skin=0, slot=0),
    ),
}

# Verified VertexLitGeneric Empires VPK model sets per landscape ecology (all bounds & shaders measured locally;
# UnlitGeneric models such as grassclump01, snowtree1a, desert_bush, pale bigbush1a, and white-speckled
# lake/spruce_* are deliberately excluded).
ECOLOGY_PROP_MODELS: dict[str, dict[str, tuple[PropModel, ...]]] = {
    "temperate_canyon": PROP_MODELS,
    "maritime_coast": {
        "cliff_rock": (
            PropModel(_FOLIAGE + "lake/rocklarge_a.mdl", -28.0, -1.0, -1.0, slot=0),
            PropModel(_FOLIAGE + "lake/rocklarge_b.mdl", -24.0, -1.0, -1.0, slot=1),
            PropModel(_FOLIAGE + "lake/rocklarge_c.mdl", -20.0, -1.0, -1.0, slot=2),
            PropModel(_ROCKS + "rockcliff_cluster02a.mdl", -20.0, -1.0, -1.0, skin=3, slot=3),
        ),
        "tree": (
            PropModel(_FOLIAGE + "trees/tree_orex_static.mdl", -28.0, 18500.0, 21500.0, skin=0, slot=0),
            PropModel(_FOLIAGE + "trees/tree_orex_static.mdl", -28.0, 18500.0, 21500.0, skin=1, slot=1),
            PropModel(_RAPPE + "rappe_pine01.mdl", -30.0, 18500.0, 21500.0, skin=0, slot=2),
            PropModel(_RAPPE + "rappe_pine02.mdl", -28.0, 18500.0, 21500.0, skin=0, slot=3),
        ),
        "tree_small": (
            PropModel(_FOLIAGE + "trees/palm02a.mdl", -10.0, 14000.0, 16500.0, slot=0),
            PropModel(_FOLIAGE + "trees/palm02b.mdl", -10.0, 14000.0, 16500.0, slot=1),
            PropModel(_RAPPE + "rappe_fir02.mdl", -20.0, 14000.0, 16500.0, skin=0, slot=2),
            PropModel(_RAPPE + "rappe_fir04.mdl", -20.0, 14000.0, 16500.0, skin=0, slot=3),
            PropModel(_FOLIAGE + "trees/poplar01a.mdl", -18.0, 14000.0, 16500.0, slot=4),
        ),
        "rock_large": (
            PropModel(_FOLIAGE + "lake/rocklarge_a.mdl", -24.0, 18500.0, 21500.0, slot=0),
            PropModel(_FOLIAGE + "lake/rocklarge_b.mdl", -20.0, 18500.0, 21500.0, slot=1),
            PropModel(_FOLIAGE + "lake/rocklarge_c.mdl", -18.0, 18500.0, 21500.0, slot=2),
        ),
        "rock_medium": (
            PropModel(_FOLIAGE + "lake/rockmedium_vara.mdl", -6.0, 8000.0, 9800.0, slot=0),
            PropModel(_FOLIAGE + "lake/rockmedium_varb.mdl", -6.0, 8000.0, 9800.0, slot=1),
            PropModel(_FOLIAGE + "lake/rockmedium_varc.mdl", -6.0, 8000.0, 9800.0, slot=2),
        ),
        "bush": (
            PropModel(_FOLIAGE + "shrubs/bigbush2a.mdl", 0.0, 2500.0, 3500.0, no_shadow=True, slot=0),
            PropModel(_FOLIAGE + "lake/busha.mdl", -2.0, 2500.0, 3500.0, no_shadow=True, slot=1),
            PropModel(_FOLIAGE + "lake/bushb.mdl", -1.0, 2500.0, 3500.0, no_shadow=True, slot=2),
            PropModel(_FOLIAGE + "lake/ferna.mdl", 0.0, 2500.0, 3500.0, no_shadow=True, slot=3),
        ),
    },
    "tropical_archipelago": {
        "cliff_rock": (
            PropModel(_FOLIAGE + "lake/rocklarge_a.mdl", -28.0, -1.0, -1.0, slot=0),
            PropModel(_FOLIAGE + "lake/rocklarge_b.mdl", -24.0, -1.0, -1.0, slot=1),
            PropModel(_FOLIAGE + "lake/rocklarge_c.mdl", -20.0, -1.0, -1.0, slot=2),
        ),
        "tree": (
            PropModel(_FOLIAGE + "trees/palm01a.mdl", -10.0, 18500.0, 21500.0, slot=0),
            PropModel(_FOLIAGE + "trees/palm01b.mdl", -10.0, 18500.0, 21500.0, slot=1),
            PropModel(_FOLIAGE + "trees/palm01c.mdl", -10.0, 18500.0, 21500.0, slot=2),
            PropModel(_FOLIAGE + "trees/palm02a.mdl", -10.0, 18500.0, 21500.0, slot=3),
            PropModel(_FOLIAGE + "wraybies/big_jungle_tree.mdl", -28.0, 18500.0, 21500.0, slot=4),
        ),
        "tree_small": (
            PropModel(_FOLIAGE + "trees/palm02a.mdl", -8.0, 14000.0, 16500.0, slot=0),
            PropModel(_FOLIAGE + "trees/palm02b.mdl", -8.0, 14000.0, 16500.0, slot=1),
            PropModel(_FOLIAGE + "trees/palm02c.mdl", -8.0, 14000.0, 16500.0, slot=2),
            PropModel(_FOLIAGE + "wraybies/small_jungle_tree.mdl", -14.0, 14000.0, 16500.0, slot=3),
            PropModel(_FOLIAGE + "wraybies/small_jungle_tree_cluster.mdl", -16.0, 14000.0, 16500.0, slot=4),
        ),
        "rock_large": (
            PropModel(_FOLIAGE + "lake/rocklarge_a.mdl", -24.0, 18500.0, 21500.0, slot=0),
            PropModel(_FOLIAGE + "lake/rocklarge_b.mdl", -20.0, 18500.0, 21500.0, slot=1),
            PropModel(_FOLIAGE + "lake/rocklarge_c.mdl", -18.0, 18500.0, 21500.0, slot=2),
        ),
        "rock_medium": (
            PropModel(_FOLIAGE + "lake/rockmedium_vara.mdl", -6.0, 8000.0, 9800.0, slot=0),
            PropModel(_FOLIAGE + "lake/rockmedium_varb.mdl", -6.0, 8000.0, 9800.0, slot=1),
            PropModel(_FOLIAGE + "lake/rockmedium_varc.mdl", -6.0, 8000.0, 9800.0, slot=2),
        ),
        "bush": (
            PropModel(_FOLIAGE + "wraybies/fern.mdl", -2.0, 2500.0, 3500.0, no_shadow=True, slot=0),
            PropModel(_FOLIAGE + "lake/ferna.mdl", 0.0, 2500.0, 3500.0, no_shadow=True, slot=1),
            PropModel(_FOLIAGE + "lake/fernb.mdl", 0.0, 2500.0, 3500.0, no_shadow=True, slot=2),
            PropModel(_FOLIAGE + "lake/busha.mdl", -2.0, 2500.0, 3500.0, no_shadow=True, slot=3),
        ),
    },
    "alpine_highlands": {
        "cliff_rock": (
            PropModel(_FOLIAGE + "lake/rocklarge_a.mdl", -26.0, -1.0, -1.0, slot=0),
            PropModel(_FOLIAGE + "lake/rocklarge_b.mdl", -22.0, -1.0, -1.0, slot=1),
            PropModel(_FOLIAGE + "lake/rocklarge_c.mdl", -20.0, -1.0, -1.0, slot=2),
            PropModel(_ROCKS + "rockcliff_cluster02a.mdl", -20.0, -1.0, -1.0, skin=3, slot=3),
        ),
        "tree": (
            PropModel(_RAPPE + "rappe_fir01.mdl", -28.0, 18500.0, 21500.0, skin=0, slot=0),
            PropModel(_RAPPE + "rappe_fir03.mdl", -30.0, 18500.0, 21500.0, skin=0, slot=1),
            PropModel(_RAPPE + "rappe_pine01.mdl", -30.0, 18500.0, 21500.0, skin=0, slot=2),
            PropModel(_RAPPE + "rappe_pine02.mdl", -28.0, 18500.0, 21500.0, skin=0, slot=3),
            PropModel(_FOLIAGE + "trees/tree_orex_static.mdl", -28.0, 18500.0, 21500.0, skin=1, slot=4),
        ),
        "tree_small": (
            PropModel(_RAPPE + "rappe_fir02.mdl", -18.0, 14000.0, 16500.0, skin=0, slot=0),
            PropModel(_RAPPE + "rappe_fir04.mdl", -20.0, 14000.0, 16500.0, skin=0, slot=1),
            PropModel(_RAPPE + "rappe_fir01.mdl", -24.0, 14000.0, 16500.0, skin=0, slot=2),
            PropModel(_RAPPE + "rappe_pine_dead.mdl", -22.0, 14000.0, 16500.0, skin=0, slot=3),
        ),
        "rock_large": (
            PropModel(_FOLIAGE + "lake/rocklarge_a.mdl", -24.0, 18500.0, 21500.0, slot=0),
            PropModel(_FOLIAGE + "lake/rocklarge_b.mdl", -22.0, 18500.0, 21500.0, slot=1),
            PropModel(_FOLIAGE + "lake/rocklarge_c.mdl", -20.0, 18500.0, 21500.0, slot=2),
        ),
        "rock_medium": (
            PropModel(_FOLIAGE + "lake/rockmedium_vara.mdl", -6.0, 8000.0, 9800.0, slot=0),
            PropModel(_FOLIAGE + "lake/rockmedium_varb.mdl", -6.0, 8000.0, 9800.0, slot=1),
            PropModel(_FOLIAGE + "lake/rockmedium_varc.mdl", -6.0, 8000.0, 9800.0, slot=2),
        ),
        "bush": (
            PropModel(_FOLIAGE + "lake/busha.mdl", -2.0, 2500.0, 3500.0, no_shadow=True, slot=0),
            PropModel(_FOLIAGE + "lake/bushb.mdl", -1.0, 2500.0, 3500.0, no_shadow=True, slot=1),
            PropModel(_FOLIAGE + "shrubs/bigbush2a.mdl", 0.0, 2500.0, 3500.0, no_shadow=True, slot=2),
        ),
    },
    "arid_mesa": {
        "cliff_rock": (
            PropModel(_ROCKS + "rockcliff_cluster01b.mdl", -20.0, -1.0, -1.0, skin=2, slot=0),
            PropModel(_ROCKS + "rockcliff_cluster02a.mdl", -20.0, -1.0, -1.0, skin=2, slot=1),
            PropModel(_ROCKS + "rockcliff_cluster02b.mdl", -20.0, -1.0, -1.0, skin=2, slot=2),
            PropModel(_ROCKS + "rockcliff_cluster02c.mdl", -20.0, -1.0, -1.0, skin=2, slot=3),
        ),
        "tree": (
            PropModel(_RAPPE + "rappe_pine_dead.mdl", -20.0, 16000.0, 19000.0, skin=0, slot=0),
        ),
        "tree_small": (
            PropModel(_RAPPE + "rappe_pine_dead.mdl", -24.0, 14000.0, 16500.0, skin=0, slot=0),
        ),
        "rock_large": (
            PropModel(_FOLIAGE + "lake/rocklarge_a.mdl", -24.0, 18500.0, 21500.0, slot=0),
            PropModel(_FOLIAGE + "lake/rocklarge_b.mdl", -22.0, 18500.0, 21500.0, slot=1),
            PropModel(_FOLIAGE + "lake/rocklarge_c.mdl", -20.0, 18500.0, 21500.0, slot=2),
        ),
        "rock_medium": (
            PropModel(_FOLIAGE + "lake/rockmedium_vara.mdl", -8.0, 8000.0, 9800.0, slot=0),
            PropModel(_FOLIAGE + "lake/rockmedium_varb.mdl", -8.0, 8000.0, 9800.0, slot=1),
            PropModel(_FOLIAGE + "lake/rockmedium_varc.mdl", -8.0, 8000.0, 9800.0, slot=2),
        ),
        "bush": (
            PropModel(_FOLIAGE + "lake/bushb.mdl", -2.0, 2500.0, 3500.0, no_shadow=True, slot=0),
            PropModel(_FOLIAGE + "shrubs/bigbush2a.mdl", -4.0, 2500.0, 3500.0, no_shadow=True, slot=1),
        ),
    },
}

# Frozen per-version slot-count ceilings: existing maps (catalog_version=1) stay 100% locked to
# these exact slot rings even if future updates append or reorder models in ECOLOGY_PROP_MODELS.
PROP_CATALOG_VERSION_SLOT_LIMITS: dict[int, dict[str, dict[str, int]]] = {
    1: {
        "temperate_canyon": {"cliff_rock": 4, "tree": 6, "tree_small": 5, "rock_large": 3, "rock_medium": 3, "bush": 6},
        "maritime_coast": {"cliff_rock": 4, "tree": 4, "tree_small": 5, "rock_large": 3, "rock_medium": 3, "bush": 4},
        "tropical_archipelago": {"cliff_rock": 3, "tree": 5, "tree_small": 5, "rock_large": 3, "rock_medium": 3, "bush": 4},
        "alpine_highlands": {"cliff_rock": 4, "tree": 5, "tree_small": 4, "rock_large": 3, "rock_medium": 3, "bush": 3},
        "arid_mesa": {"cliff_rock": 4, "tree": 1, "tree_small": 1, "rock_large": 3, "rock_medium": 3, "bush": 2},
    },
}

TREE_CLUSTER_VERSION_SLOT_LIMITS: dict[int, dict[str, int]] = {
    1: {
        "temperate_canyon": 1,
        "maritime_coast": 1,
        "tropical_archipelago": 1,
        "alpine_highlands": 1,
    },
}


def prop_models_for_ecology(ecology: str = "temperate_canyon") -> dict[str, tuple[PropModel, ...]]:
    """Return the verified model dictionary for one landscape ecology."""

    return ECOLOGY_PROP_MODELS.get(ecology, PROP_MODELS)


def prop_model_names(ecology: str | None = None) -> tuple[str, ...]:
    """All model names the catalog can emit (one ecology or all ecologies when ``None``)."""

    if ecology is not None:
        table = prop_models_for_ecology(ecology)
        names = {entry.model for entries in table.values() for entry in entries}
        names.update(entry.model for entry in ECOLOGY_TREE_CLUSTER_MODELS.get(ecology, ()))
        return tuple(sorted(names))
    names = {
        entry.model
        for table in ECOLOGY_PROP_MODELS.values()
        for entries in table.values()
        for entry in entries
    }
    names.update(entry.model for entries in ECOLOGY_TREE_CLUSTER_MODELS.values() for entry in entries)
    return tuple(sorted(names))


# Hard Source Engine rule (AGENTS.md): audited broken models remain permanently banned.
BANNED_PROP_MODEL_SUBSTRINGS: tuple[str, ...] = (
    "lighttree04a.mdl",
    "lighttree04b.mdl",
    "lighttree04c.mdl",
    "palms/palm01.mdl",
    "palms/palm02.mdl",
    "palms/palm03.mdl",
    "palms/palm04.mdl",
    "lake/spruce_",
    "shrubs/bigbush1a.mdl",
    "imp_crateammo.mdl",
)


def is_banned_prop_model(model_path: str, skin: int = 0) -> bool:
    """True when ``model_path`` (or ``skin``) violates the audited Empires VPK prop catalog rules."""

    norm = model_path.strip().replace("\\", "/").lstrip("/").lower()
    if any(bad in norm for bad in BANNED_PROP_MODEL_SUBSTRINGS):
        return True
    if "rockcliff_cluster" in norm and int(skin) == 0:
        return True
    return False


@dataclass(frozen=True)
class AuditedPropEntry:
    """Searchable metadata for one audited Empires static prop model."""

    model_path: str
    display_name: str
    kind_id: str
    ecologies: tuple[str, ...]
    skin: int
    z_offset_hu: float
    fade_min_hu: float
    fade_max_hu: float
    no_shadow: bool
    footprint_radius_hu: float
    collides: bool
    is_foliage: bool
    kind_ids: tuple[str, ...] = ()
    model_id: str = ""

    def __post_init__(self) -> None:
        if not self.model_id:
            object.__setattr__(self, "model_id", canonical_prop_model_id(self.model_path, self.skin))


_FRIENDLY_MODEL_LABELS: dict[str, str] = {
    "rockcliff_cluster01b": "Cliff Rock 01B",
    "rockcliff_cluster02a": "Cliff Rock 02A",
    "rockcliff_cluster02b": "Cliff Rock 02B",
    "rockcliff_cluster02c": "Cliff Rock 02C",
    "rockcliff_cluster03a": "Cliff Rock 03A",
    "rockcliff_cluster03b": "Cliff Rock 03B",
    "rockcliff_cluster03c": "Cliff Rock 03C",
    "rocklarge_a": "Large Boulder A",
    "rocklarge_b": "Large Boulder B",
    "rocklarge_c": "Large Boulder C",
    "rockmedium_vara": "Small Boulder A",
    "rockmedium_varb": "Small Boulder B",
    "rockmedium_varc": "Small Boulder C",
    "rappe_fir01": "Fir Tree 01",
    "rappe_fir02": "Small Fir 02",
    "rappe_fir03": "Fir Tree 03",
    "rappe_fir04": "Small Fir 04",
    "rappe_pine01": "Pine Tree 01",
    "rappe_pine02": "Pine Tree 02",
    "rappe_pine_dead": "Dead Pine",
    "tree_orex_static": "Orex Broadleaf",
    "poplar01a": "Poplar 01A",
    "palm01a": "Tall Palm A",
    "palm01b": "Tall Palm B",
    "palm01c": "Tall Palm C",
    "palm02a": "Small Palm A",
    "palm02b": "Small Palm B",
    "palm02c": "Small Palm C",
    "big_jungle_tree": "Big Jungle Tree",
    "small_jungle_tree": "Small Jungle Tree",
    "small_jungle_tree_cluster": "Jungle Tree Cluster",
    "big_jungle_tree_cluster": "Big Jungle Cluster",
    "orexcluster2a_static": "Orex Tree Cluster",
    "bigbush2a": "Big Bush 2A",
    "busha": "Bush A",
    "bushb": "Bush B",
    "bushc": "Bush C",
    "ferna": "Fern A",
    "fernb": "Fern B",
    "fern": "Jungle Fern",
}


def friendly_prop_model_label(model_path: str, skin: int = 0) -> str:
    """Return a clear, compact human-readable label distinguishing Cliff Rocks, Boulders, Trees, and Bushes."""

    stem = model_path.strip().replace("\\", "/").rsplit("/", 1)[-1].lower()
    if stem.endswith(".mdl"):
        stem = stem[:-4]
    base = _FRIENDLY_MODEL_LABELS.get(stem)
    if base is None:
        return _pretty_model_name(model_path, skin)
    if stem == "tree_orex_static":
        return f"{base} (Autumn)" if int(skin) == 1 else f"{base} (Green)"
    if "rockcliff_cluster" in stem:
        return base
    return f"{base} (skin {int(skin)})" if int(skin) > 0 else base


COOL_GRANITE_ECOLOGIES: frozenset[str] = frozenset(
    {"maritime_coast", "alpine_highlands", "tropical_archipelago"}
)


def default_rockcliff_skin_for_ecology(ecology: str = "temperate_canyon") -> int:
    """Return the audited safe ``rockcliff_cluster*`` skin for ``ecology`` (never broken ``$ssbump`` skin 0)."""

    return 3 if ecology in COOL_GRANITE_ECOLOGIES else 2


def true_cliff_rock_models_for_ecology(ecology: str = "temperate_canyon") -> tuple[PropModel, ...]:
    """Return the 4 genuine ``canyonrocks/rockcliff_cluster*`` cliff-rock entries (zero round lake boulders)."""

    skin = default_rockcliff_skin_for_ecology(ecology)
    z_off = -24.0 if ecology == "temperate_canyon" else -20.0
    return (
        PropModel(_ROCKS + "rockcliff_cluster01b.mdl", z_off, 24000.0, 27500.0, skin=skin, slot=0),
        PropModel(_ROCKS + "rockcliff_cluster02a.mdl", z_off, 24000.0, 27500.0, skin=skin, slot=1),
        PropModel(_ROCKS + "rockcliff_cluster02b.mdl", z_off, 24000.0, 27500.0, skin=skin, slot=2),
        PropModel(_ROCKS + "rockcliff_cluster02c.mdl", z_off, 24000.0, 27500.0, skin=skin, slot=3),
    )


def spawn_model_catalog_for_ecology(
    ecology: str = "temperate_canyon",
    *,
    category_models: PropCategoryModels | None = None,
) -> dict[str, tuple[tuple[str, str], ...]]:
    """Return ``{kind_id: ((model_id, friendly_label), ...)}`` for the unified Prop Models UI.

    ``cliff_rock`` always lists genuine Cliff Rock models (never mixing round ``lake/rocklarge_*``
    boulders into the Cliff Rocks category on Coast, Highlands, or Islands).
    """

    table = prop_models_for_ecology(ecology)
    result: dict[str, tuple[tuple[str, str], ...]] = {}
    for kind_id in ALLOWED_SPAWN_PROP_KINDS:
        items: list[tuple[str, str]] = []
        seen: set[str] = set()
        raw_override = category_models.models_for_kind(kind_id) if category_models is not None else ()
        if raw_override:
            for candidate in raw_override:
                entry = (
                    _resolve_model_entry_by_path(candidate, table, kind_id=kind_id, ecology=ecology)
                    if candidate.lower().endswith(".mdl")
                    else resolve_prop_model_by_id(candidate, ecology=ecology, kind_id=kind_id, catalog=table)
                )
                if entry is None or is_banned_prop_model(entry.model, entry.skin):
                    continue
                if kind_id == "cliff_rock" and "rocklarge_" in entry.model.lower():
                    continue
                if entry.model_id not in seen:
                    seen.add(entry.model_id)
                    items.append((entry.model_id, friendly_prop_model_label(entry.model, entry.skin)))
        base_entries = (
            true_cliff_rock_models_for_ecology(ecology)
            if kind_id == "cliff_rock"
            else table.get(kind_id, ())
        )
        for entry in base_entries:
            if is_banned_prop_model(entry.model, entry.skin):
                continue
            if entry.model_id not in seen:
                seen.add(entry.model_id)
                items.append((entry.model_id, friendly_prop_model_label(entry.model, entry.skin)))
        result[kind_id] = tuple(items)
    return result


def _pretty_model_name(model_path: str, skin: int) -> str:
    stem = model_path.rsplit("/", 1)[-1]
    if stem.endswith(".mdl"):
        stem = stem[:-4]
    title = stem.replace("_", " ").strip().title()
    return f"{title} (skin {skin})" if skin > 0 else title


_VPK_DISCOVERY_CACHE: dict[str, tuple[AuditedPropEntry, ...]] = {}
# StudioMDL v44..49 header: flags uint32 sits at byte offset 152 (STUDIOHDR_FLAGS_STATIC_PROP = 0x10).
_STUDIOHDR_FLAGS_STATIC_PROP = 0x10


def _infer_kind_for_vpk_model(norm_path: str) -> str:
    low = norm_path.lower()
    if "bush" in low or "shrub" in low or "fern" in low or "grass" in low:
        return "bush"
    if "cliff" in low:
        return "cliff_rock"
    if "rock" in low or "boulder" in low or "stone" in low:
        return "rock_large" if ("large" in low or "big" in low) else "rock_medium"
    if "tree" in low or "pine" in low or "fir" in low or "palm" in low or "poplar" in low or "foliage" in low:
        return "tree"
    return "rock_medium"


def discover_vpk_static_props(game_dir) -> tuple[AuditedPropEntry, ...]:
    """Discover verified ``$staticprop`` MDL files from an Empires game directory / VPKs.

    Strictly excludes every audited broken model from ``AGENTS.md`` and caches per game_dir.
    """

    from pathlib import Path
    import struct
    from .material_catalog import MaterialCatalog, MaterialCatalogError

    if game_dir is None:
        return ()
    root = Path(game_dir)
    if not root.is_dir():
        return ()
    cache_key = str(root.resolve())
    cached = _VPK_DISCOVERY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    known = {(e.model_path.lower(), int(e.skin)) for e in audited_prop_catalog_entries()}
    try:
        catalog = MaterialCatalog(root)
    except MaterialCatalogError:
        return ()

    discovered: list[AuditedPropEntry] = []
    seen_paths: set[str] = set()
    # Collect candidate MDL paths from loose models/ and mounted VPKs.
    candidates: list[str] = []
    models_dir = root / "models"
    if models_dir.is_dir():
        for p in models_dir.rglob("*.mdl"):
            rel = p.relative_to(root).as_posix()
            candidates.append(rel)
    for vpk_index in getattr(catalog, "_vpks", ()):
        for rel in getattr(vpk_index, "entries", ()):
            if isinstance(rel, str) and rel.lower().startswith("models/") and rel.lower().endswith(".mdl"):
                candidates.append(rel)

    for rel in sorted(set(candidates)):
        norm = rel.replace("\\", "/").lstrip("/")
        low = norm.lower()
        if low in seen_paths or "skybox" in low or "weapons/" in low or "player/" in low or "vehicles/" in low:
            continue
        skin = 2 if "rockcliff_cluster" in low else 0
        if is_banned_prop_model(norm, skin) or (low, skin) in known:
            continue
        raw = catalog.read_file(norm)
        if raw is None or len(raw) < 160 or raw[:4] != b"IDST":
            continue
        flags = struct.unpack_from("<I", raw, 152)[0]
        if not (flags & _STUDIOHDR_FLAGS_STATIC_PROP):
            continue
        seen_paths.add(low)
        kind_id = _infer_kind_for_vpk_model(low)
        discovered.append(
            AuditedPropEntry(
                model_path=norm,
                display_name=_pretty_model_name(norm, skin),
                kind_id=kind_id,
                ecologies=("vpk_extra",),
                skin=skin,
                z_offset_hu=-8.0 if kind_id != "bush" else 0.0,
                fade_min_hu=-1.0,
                fade_max_hu=-1.0,
                no_shadow=False,
                footprint_radius_hu=160.0,
                collides=kind_id != "bush",
                is_foliage=kind_id in FOLIAGE_KINDS,
                kind_ids=(kind_id,),
            )
        )
    result = tuple(discovered)
    _VPK_DISCOVERY_CACHE[cache_key] = result
    return result


def audited_prop_catalog_entries() -> tuple[AuditedPropEntry, ...]:
    """Return every unique audited ``(model, skin)`` static-prop entry across all ecologies."""

    by_key: dict[tuple[str, int], dict[str, object]] = {}
    for eco_key, table in ECOLOGY_PROP_MODELS.items():
        for kind_id, entries in table.items():
            for pm in entries:
                norm = pm.model.strip().replace("\\", "/").lstrip("/").lower()
                if is_banned_prop_model(norm, pm.skin):
                    continue
                key = (norm, int(pm.skin))
                rec = by_key.get(key)
                if rec is None:
                    by_key[key] = {
                        "prop_model": pm,
                        "kind_id": kind_id,
                        "kind_ids": [kind_id],
                        "ecologies": [eco_key],
                    }
                else:
                    ecos = rec["ecologies"]
                    assert isinstance(ecos, list)
                    if eco_key not in ecos:
                        ecos.append(eco_key)
                    kids = rec["kind_ids"]
                    assert isinstance(kids, list)
                    if kind_id not in kids:
                        kids.append(kind_id)
    out: list[AuditedPropEntry] = []
    for norm, _skin in sorted(by_key):
        rec = by_key[(norm, _skin)]
        pm = rec["prop_model"]
        assert isinstance(pm, PropModel)
        kind_id = str(rec["kind_id"])
        kind_ids = tuple(rec["kind_ids"])  # type: ignore[arg-type]
        ecos = tuple(rec["ecologies"])  # type: ignore[arg-type]
        out.append(
            AuditedPropEntry(
                model_path=norm,
                display_name=_pretty_model_name(norm, pm.skin),
                kind_id=kind_id,
                ecologies=ecos,
                skin=int(pm.skin),
                z_offset_hu=float(pm.z_offset_hu),
                fade_min_hu=float(pm.fade_min_hu),
                fade_max_hu=float(pm.fade_max_hu),
                no_shadow=bool(pm.no_shadow),
                footprint_radius_hu=float(_FOOTPRINT.get(kind_id, 140.0)),
                collides=bool(_COLLIDES.get(kind_id, True)),
                is_foliage=(kind_id in FOLIAGE_KINDS),
                kind_ids=kind_ids,
            )
        )
    return tuple(out)


def default_category_models_for_ecology(ecology: str = "temperate_canyon") -> dict[str, tuple[str, ...]]:
    """Return deduplicated biome-default model paths for all 5 UI prop categories."""

    table = prop_models_for_ecology(ecology)
    result: dict[str, tuple[str, ...]] = {}
    for key in PROP_CATEGORY_KEYS:
        seen: list[str] = []
        source_kinds = ("rock_large", "cliff_rock") if key == "rock_large" else (key,)
        for kind_id in source_kinds:
            for entry in table.get(kind_id, ()):
                norm = entry.model.strip().replace("\\", "/").lstrip("/").lower()
                if norm not in seen and not is_banned_prop_model(norm, entry.skin):
                    seen.append(norm)
        result[key] = tuple(seen)
    return result


def _resolve_model_entry_by_path(
    model_path: str,
    catalog: dict[str, tuple[PropModel, ...]],
    *,
    kind_id: str | None = None,
    ecology: str = "temperate_canyon",
) -> PropModel | None:
    """Resolve one explicit model path while enforcing banned-model & rockcliff skin rules."""

    norm = model_path.strip().replace("\\", "/").lstrip("/").lower()
    if not norm:
        return None
    is_rockcliff = "rockcliff_cluster" in norm
    safe_skin = default_rockcliff_skin_for_ecology(ecology) if is_rockcliff else 0
    if is_banned_prop_model(norm, skin=safe_skin):
        return None
    # 1. Prefer an audited match in the active ecology (same kind first, then any kind) to keep biome skin 2 vs 3.
    if kind_id is not None and kind_id in catalog:
        for entry in catalog[kind_id]:
            if entry.model.lower() == norm and not is_banned_prop_model(entry.model, entry.skin):
                return entry
    for entries in catalog.values():
        for entry in entries:
            if entry.model.lower() == norm and not is_banned_prop_model(entry.model, entry.skin):
                return entry
    # 2. Fall back to any audited ecology table or verified cluster table entry (preserving biome granite/sandstone skin).
    for table in ECOLOGY_PROP_MODELS.values():
        for entries in table.values():
            for entry in entries:
                if entry.model.lower() == norm and not is_banned_prop_model(entry.model, entry.skin):
                    if is_rockcliff and int(entry.skin) != safe_skin:
                        return replace(
                            entry,
                            skin=safe_skin,
                            model_id=canonical_prop_model_id(entry.model, safe_skin),
                        )
                    return entry
    for entries in ECOLOGY_TREE_CLUSTER_MODELS.values():
        for entry in entries:
            if entry.model.lower() == norm and not is_banned_prop_model(entry.model, entry.skin):
                return entry
    # 3. Custom valid non-banned .mdl path: protect rockcliff_cluster against broken $ssbump skin=0.
    return PropModel(model=norm, z_offset_hu=0.0, skin=safe_skin)


def resolve_prop_model_by_id(
    model_id: str,
    *,
    ecology: str = "temperate_canyon",
    kind_id: str | None = None,
    catalog: dict[str, tuple[PropModel, ...]] | None = None,
) -> PropModel | None:
    """Resolve a canonical ``model_id`` (with optional ``@skinN``) or ``.mdl`` path safely."""

    norm_path, explicit_skin = parse_prop_model_id(model_id)
    if not norm_path:
        return None
    active_catalog = catalog if catalog is not None else prop_models_for_ecology(ecology)
    if explicit_skin is None:
        return _resolve_model_entry_by_path(norm_path, active_catalog, kind_id=kind_id, ecology=ecology)
    if is_banned_prop_model(norm_path, skin=explicit_skin):
        return None
    if kind_id is not None and kind_id in active_catalog:
        for entry in active_catalog[kind_id]:
            if entry.model.lower() == norm_path and int(entry.skin) == explicit_skin:
                return entry
    for entries in active_catalog.values():
        for entry in entries:
            if entry.model.lower() == norm_path and int(entry.skin) == explicit_skin:
                return entry
    for table in ECOLOGY_PROP_MODELS.values():
        for entries in table.values():
            for entry in entries:
                if entry.model.lower() == norm_path and int(entry.skin) == explicit_skin:
                    return entry
    for entries in ECOLOGY_TREE_CLUSTER_MODELS.values():
        for entry in entries:
            if entry.model.lower() == norm_path and int(entry.skin) == explicit_skin:
                return entry
    base = _resolve_model_entry_by_path(norm_path, active_catalog, kind_id=kind_id, ecology=ecology)
    if base is not None:
        return replace(
            base,
            skin=explicit_skin,
            model_id=canonical_prop_model_id(base.model, explicit_skin),
        )
    return PropModel(model=norm_path, z_offset_hu=0.0, skin=explicit_skin)


def _slotted_ring(
    entries: Sequence[PropModel],
    *,
    slot_limit: int | None,
) -> tuple[dict[int, PropModel], int]:
    """Build an immutable ``(slot -> PropModel, slot_modulus)`` ring independent of list length/order."""

    by_slot: dict[int, PropModel] = {}
    for entry in entries:
        if entry.slot is None or int(entry.slot) < 0:
            continue
        if slot_limit is not None and int(entry.slot) >= slot_limit:
            continue
        if is_banned_prop_model(entry.model, entry.skin):
            continue
        by_slot.setdefault(int(entry.slot), entry)
    if by_slot:
        modulus = max(int(slot_limit) if slot_limit is not None else 0, max(by_slot) + 1)
        return by_slot, max(1, modulus)
    valid = [entry for entry in entries if not is_banned_prop_model(entry.model, entry.skin)]
    if valid:
        return {idx: entry for idx, entry in enumerate(valid)}, len(valid)
    return {0: entries[0]}, 1


def slotted_prop_models(
    kind_id: str,
    *,
    ecology: str = "temperate_canyon",
    catalog_version: int = CURRENT_PROP_CATALOG_VERSION,
    models: Sequence[PropModel] | None = None,
) -> tuple[dict[int, PropModel], int]:
    """Return ``(by_slot, slot_modulus)`` for fixed-slot ``variant`` resolution."""

    catalog = prop_models_for_ecology(ecology)
    raw = models if models is not None else (catalog.get(kind_id) or PROP_MODELS[kind_id])
    ver_limits = PROP_CATALOG_VERSION_SLOT_LIMITS.get(int(catalog_version))
    slot_limit: int | None = None
    if ver_limits is not None:
        eco_limits = ver_limits.get(ecology) or ver_limits.get("temperate_canyon")
        if eco_limits is not None:
            slot_limit = eco_limits.get(kind_id)
    return _slotted_ring(raw, slot_limit=slot_limit)


def variant_slot_count(
    kind_id: str,
    *,
    ecology: str = "temperate_canyon",
    catalog_version: int = CURRENT_PROP_CATALOG_VERSION,
) -> int:
    """Return the fixed variant slot ring size for ``kind_id`` at ``catalog_version``."""

    _by_slot, modulus = slotted_prop_models(kind_id, ecology=ecology, catalog_version=catalog_version)
    return modulus


def _resolve_from_slot_ring(by_slot: dict[int, PropModel], slot_modulus: int, variant: int) -> PropModel:
    slot_idx = int(variant) % max(1, int(slot_modulus))
    direct = by_slot.get(slot_idx)
    if direct is not None:
        return direct
    ordered = [by_slot[k] for k in sorted(by_slot)]
    return ordered[slot_idx % len(ordered)]


def _resolve_model_list(
    raw_list: Sequence[str],
    catalog: dict[str, tuple[PropModel, ...]],
    *,
    ecology: str,
    kind_id: str,
) -> list[PropModel]:
    resolved: list[PropModel] = []
    for candidate in raw_list:
        entry = (
            _resolve_model_entry_by_path(candidate, catalog, kind_id=kind_id, ecology=ecology)
            if candidate.lower().endswith(".mdl")
            else resolve_prop_model_by_id(candidate, ecology=ecology, kind_id=kind_id, catalog=catalog)
        )
        if entry is not None and not is_banned_prop_model(entry.model, entry.skin):
            resolved.append(entry)
    return resolved


def resolve_prop_model_or_none(
    kind_id: str,
    variant: int,
    *,
    ecology: str = "temperate_canyon",
    model_path: str | None = None,
    model_id: str | None = None,
    category_models: PropCategoryModels | None = None,
    allowed_spawn_models: AllowedSpawnModels | None = None,
    catalog_version: int = CURRENT_PROP_CATALOG_VERSION,
    zone: str | None = None,
) -> PropModel | None:
    """Resolve :class:`PropModel`, returning ``None`` cleanly when ``allowed_spawn_models`` disables ``kind_id``.

    Resolution priority:
    1. Explicit per-placement ``model_path`` / ``model_id`` (manual props / prop-zone mix).
    2. Per-map ``allowed_spawn_models`` allow-list (``()`` -> ``None``, never divides by zero).
       When ``rock_large`` is filtered/disabled while ``cliff_rock`` uses biome defaults,
       ``cliff_rock`` resolves exclusively from genuine ``rockcliff_cluster*`` cliff rocks so
       round ``lake/rocklarge_*`` boulders never leak onto Coast/Highlands/Islands cliffs.
    3. Project-wide per-category list ``category_models`` (``cliff_rock`` maps to ``rock_large``).
    4. Active biome ecology's fixed-slot catalog ring (invariant to future catalog growth/reordering).
    """

    catalog = prop_models_for_ecology(ecology)
    decoded_path, decoded_id = decode_prop_model_ref(model_path)
    eff_model_id = model_id or decoded_id
    if decoded_path:
        resolved = _resolve_model_entry_by_path(decoded_path, catalog, kind_id=kind_id, ecology=ecology)
        if resolved is not None:
            return resolved
    if eff_model_id:
        resolved = resolve_prop_model_by_id(eff_model_id, ecology=ecology, kind_id=kind_id, catalog=catalog)
        if resolved is not None:
            return resolved
    if allowed_spawn_models is not None:
        allowed_list = allowed_spawn_models.models_for_kind(kind_id)
        if allowed_list is not None:
            if not allowed_list:
                return None
            resolved_allowed = _resolve_model_list(allowed_list, catalog, ecology=ecology, kind_id=kind_id)
            if not resolved_allowed:
                return None
            return resolved_allowed[int(variant) % len(resolved_allowed)]
        if kind_id == "cliff_rock" and allowed_spawn_models.models_for_kind("rock_large") is not None:
            true_cliffs = true_cliff_rock_models_for_ecology(ecology)
            by_slot, slot_modulus = _slotted_ring(true_cliffs, slot_limit=len(true_cliffs))
            return _resolve_from_slot_ring(by_slot, slot_modulus, int(variant))
    if zone == "cliff_mask" and kind_id == "cliff_rock":
        true_cliffs = true_cliff_rock_models_for_ecology(ecology)
        by_slot, slot_modulus = _slotted_ring(true_cliffs, slot_limit=len(true_cliffs))
        return _resolve_from_slot_ring(by_slot, slot_modulus, int(variant))
    if category_models is not None:
        raw_list = category_models.models_for_kind(kind_id)
        if raw_list:
            resolved_entries = _resolve_model_list(raw_list, catalog, ecology=ecology, kind_id=kind_id)
            if resolved_entries:
                return resolved_entries[int(variant) % len(resolved_entries)]
    by_slot, slot_modulus = slotted_prop_models(
        kind_id,
        ecology=ecology,
        catalog_version=catalog_version,
    )
    return _resolve_from_slot_ring(by_slot, slot_modulus, int(variant))


def effective_allowed_spawn_models(
    allowed_spawn_models: AllowedSpawnModels | None,
    *,
    kind_id: str,
    is_manual: bool,
) -> AllowedSpawnModels | None:
    """Return the ``AllowedSpawnModels`` filter to apply for one prop resolution.

    - Procedural placements (``is_manual=False``): honor the full filter, including ``()`` (spawn 0).
    - Manual / sprayed / moved ``Auto`` props (``is_manual=True``):
      - Explicit pinned ``model_path`` / ``model_id`` always takes priority #1 upstream.
      - Non-empty allow-lists (e.g. ``Poplar 01A`` unchecked in ``Small Trees``) are honored so
        unpinned ``Auto`` manual/sprayed/moved props update together with procedural props.
      - Empty allow-lists ``()`` (category disabled) return ``None`` so existing manual props are
        never silently deleted when a procedural category is turned off.
      - When ``cliff_rock`` uses biome defaults while ``rock_large`` is filtered/disabled, keep the
        filter active so ``Auto`` cliff rocks resolve to genuine ``rockcliff_cluster*`` slabs.
    """

    if allowed_spawn_models is None or not is_manual:
        return allowed_spawn_models
    allowed_list = allowed_spawn_models.models_for_kind(kind_id)
    if allowed_list is not None:
        return allowed_spawn_models if len(allowed_list) > 0 else None
    if kind_id == "cliff_rock" and allowed_spawn_models.models_for_kind("rock_large") is not None:
        return allowed_spawn_models
    return None


def resolve_prop_model(
    kind_id: str,
    variant: int,
    *,
    ecology: str = "temperate_canyon",
    model_path: str | None = None,
    model_id: str | None = None,
    category_models: PropCategoryModels | None = None,
    allowed_spawn_models: AllowedSpawnModels | None = None,
    catalog_version: int = CURRENT_PROP_CATALOG_VERSION,
) -> PropModel:
    """Resolve the exact :class:`PropModel` for preview and export (never divides by zero)."""

    entry = resolve_prop_model_or_none(
        kind_id,
        variant,
        ecology=ecology,
        model_path=model_path,
        model_id=model_id,
        category_models=category_models,
        allowed_spawn_models=allowed_spawn_models,
        catalog_version=catalog_version,
    )
    if entry is not None:
        return entry
    by_slot, slot_modulus = slotted_prop_models(
        kind_id,
        ecology=ecology,
        catalog_version=catalog_version,
    )
    return _resolve_from_slot_ring(by_slot, slot_modulus, int(variant))


_COLLIDES = {kind.kind_id: kind.collides for kind in PROP_KINDS}
_FOOTPRINT = {kind.kind_id: kind.footprint_radius_hu for kind in PROP_KINDS}
SOLID_VPHYSICS = "6"
SOLID_BBOX = "2"
SOLID_NONE = "0"

# Audited Empires VPK models that intentionally ship without a ``.phy`` VPhysics collision mesh.
# Emitting ``solid "6"`` (SOLID_VPHYSICS) causes Source Engine console spam
# ("SOLID_VPHYSICS static prop with no vphysics model!") and silently makes the prop non-solid.
NO_VPHYSICS_PROP_MODELS: frozenset[str] = frozenset(
    {
        "models/common/props_foliage/lake/rockmedium_varc.mdl",
        "models/common/props_foliage/lake/fence.mdl",
    }
)


UNREACHABLE_VISTA_PROP_ZONES: frozenset[str] = frozenset({"crest", "skybox_3d", "outer_rim"})
OPAQUE_FOG_DENSITY_THRESHOLD: float = 0.99
TIER1_BUSH_FADE_HU: tuple[float, float] = (2500.0, 3500.0)
TIER2_MICRO_DECO_FADE_HU: tuple[float, float] = (4500.0, 6500.0)
TIER3_COVER_FADE_MIN_FLOOR_HU: float = 7500.0
TIER3_COVER_FADE_MAX_CEIL_HU: float = 10000.0


def solid_for_prop_model(model: str, collides: bool) -> str:
    """Return the valid Source ``prop_static`` ``solid`` mode for ``model``."""

    if not collides:
        return SOLID_NONE
    norm = model.strip().replace("\\", "/").lstrip("/").lower()
    if norm in NO_VPHYSICS_PROP_MODELS:
        return SOLID_BBOX
    return SOLID_VPHYSICS


def solid_for_prop_placement(
    model: str,
    collides: bool,
    *,
    kind_id: str = "",
    zone: str | None = None,
) -> str:
    """Return Source ``solid`` mode enforcing ``solid 0`` on non-solid bushes & unreachable vista props."""

    if kind_id == "bush" or not collides:
        return SOLID_NONE
    if zone in UNREACHABLE_VISTA_PROP_ZONES:
        return SOLID_NONE
    return solid_for_prop_model(model, collides)


def resolve_prop_fade_distances(
    kind_or_tier: str,
    *,
    fog_end_hu: float | None = None,
    fog_max_density: float = 0.82,
    model_path: str = "",
    default_min_hu: float = -1.0,
    default_max_hu: float = -1.0,
) -> tuple[float, float]:
    """Resolve Empires-safe 4-tier ``(fademindist, fademaxdist)`` in HU (``(-1, 0)`` = no fade).

    - Tier 1 (non-solid small greenery: ``bush``): ``2500-3500 HU`` (always paired with ``solid 0`` & ``disableshadows 1``).
    - Tier 2 (pure micro-deco without gameplay cover / overlays): ``4500-6500 HU``.
    - Tier 3 (gameplay cover & Commander build-blockers: crates, barriers, ``rock_medium``, ``rock_large``,
      ``tree_small``, ``tree``): stays visible for RTS Commander camera & 5k-10k HU tank combat; solid small/medium
      cover fades at ``7500-10000 HU`` coupled to ``fog_end_hu``, trees staggered toward ``fog_end_hu``.
    - Tier 4 (terrain silhouettes: ``cliff_rock`` & ``rockcliff_cluster*``): NEVER fades before semi-transparent
      fog — only fades beyond ``fog_end_hu`` when ``fog_max_density >= 0.99``, otherwise returns ``(-1, 0)``.
    """

    kind = str(kind_or_tier or "").strip().lower()
    model_low = str(model_path or "").strip().lower()
    f_end = float(fog_end_hu) if fog_end_hu is not None and math.isfinite(float(fog_end_hu)) and float(fog_end_hu) > 0.0 else None
    f_density = float(fog_max_density) if math.isfinite(float(fog_max_density)) else 0.82

    # Tier 4: Terrain silhouettes (cliff_rock & rockcliff_cluster*)
    if kind == "cliff_rock" or "rockcliff_cluster" in model_low:
        if f_end is not None and f_density >= OPAQUE_FOG_DENSITY_THRESHOLD:
            return (round(f_end + 512.0), round(f_end + 2560.0))
        return (-1.0, 0.0)

    # Tier 1: Non-solid small greenery (bushes, ferns)
    if kind in ("bush", "tier1_foliage"):
        return TIER1_BUSH_FADE_HU

    # Tier 2: Pure micro-deco without gameplay cover / overlays
    if kind in ("micro_deco", "overlay", "tier2_micro_deco"):
        return TIER2_MICRO_DECO_FADE_HU

    # Tier 3a: Solid small/medium cover & Commander build-blockers (7500-10000 HU coupled to fog_end_hu)
    if kind in ("rock_medium", "cover_prop", "tier3_cover"):
        if f_end is None:
            return (8000.0, 9800.0)
        f_min = max(TIER3_COVER_FADE_MIN_FLOOR_HU, min(8500.0, round((f_end * 0.42) / 100.0) * 100.0))
        f_max = max(f_min + 1500.0, min(TIER3_COVER_FADE_MAX_CEIL_HU, round((f_end * 0.52) / 100.0) * 100.0))
        return (float(f_min), float(f_max))

    # Tier 3b: Medium trees staggered toward fog_end_hu
    if kind == "tree_small":
        if f_end is None:
            return (12000.0, 14500.0)
        f_min = max(10000.0, min(14500.0, round((f_end * 0.62) / 100.0) * 100.0))
        f_max = max(f_min + 2000.0, min(17000.0, round((f_end * 0.74) / 100.0) * 100.0))
        return (float(f_min), float(f_max))

    # Tier 3c: Large trees, tree clusters & large boulders staggered toward fog_end_hu
    if kind in ("tree", "rock_large"):
        if "cluster" in model_low and ("tree" in model_low or "orex" in model_low):
            if f_end is None:
                return (20000.0, 23500.0)
            if f_density >= OPAQUE_FOG_DENSITY_THRESHOLD:
                return (round(f_end + 256.0), round(f_end + 2048.0))
            f_min = max(16000.0, min(22000.0, round((f_end * 0.88) / 100.0) * 100.0))
            f_max = max(f_min + 2500.0, min(25000.0, round((f_end * 1.00) / 100.0) * 100.0))
            return (float(f_min), float(f_max))
        if f_end is None:
            return (16000.0, 19000.0)
        f_min = max(13000.0, min(19500.0, round((f_end * 0.78) / 100.0) * 100.0))
        f_max = max(f_min + 2500.0, min(22500.0, round((f_end * 0.92) / 100.0) * 100.0))
        return (float(f_min), float(f_max))

    if default_max_hu > 0.0:
        return (float(default_min_hu), float(default_max_hu))
    return (-1.0, 0.0)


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
    scale: float = 1.0,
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
    scale_mult = max(1.0, float(scale))
    outward = (
        136.0 if kind_id == "cliff_rock" else (88.0 if kind_id == "rock_large" else (52.0 if kind_id == "rock_medium" else 28.0))
    ) * scale_mult
    lx = max(-half_w + 64.0, min(half_w - 64.0, x + nx * outward))
    ly = max(-half_h + 64.0, min(half_h - 64.0, y + ny * outward))
    local_ground = field.sample_world(lx, ly)
    min_lift = (72.0 if kind_id in ("cliff_rock", "rock_large") else 48.0) * scale_mult
    lz = max(local_ground + min_lift, ground + min_lift, prop_z + 96.0 * scale_mult)
    return lx, ly, lz


def maybe_promote_tree_cluster(
    entry: PropModel,
    *,
    kind_id: str,
    zone: str | None,
    variant: int,
    slope: float,
    px_clamped: float,
    py_clamped: float,
    half_w: float,
    half_h: float,
    ecology: str,
    explicit_model: str | None = None,
    category_models: PropCategoryModels | None = None,
    allowed_spawn_models: AllowedSpawnModels | None = None,
    catalog_version: int = CURRENT_PROP_CATALOG_VERSION,
) -> PropModel:
    """Promote ~25% of gentle plateau/crest backdrop trees to verified multi-tree clusters.

    Shared by VMF export (:func:`build_prop_entities`) and the 3D viewport
    (:func:`source.preview_assets.resolve_prop_instances`) to guarantee ``Preview = Export``.
    Skipped whenever the user pins an explicit model, custom category list, or allowed-model filter.
    """

    has_category_override = category_models is not None and bool(category_models.models_for_kind(kind_id))
    has_spawn_filter = (
        allowed_spawn_models is not None
        and allowed_spawn_models.models_for_kind(kind_id) is not None
    )
    if (
        explicit_model is None
        and not has_category_override
        and not has_spawn_filter
        and kind_id == "tree"
        and zone in ("plateau", "crest")
        and slope <= 0.20
        and abs(px_clamped) <= half_w - 640.0
        and abs(py_clamped) <= half_h - 640.0
        and (int(variant) % 4 == 0)
    ):
        clusters = ECOLOGY_TREE_CLUSTER_MODELS.get(ecology)
        if clusters:
            ver_limits = TREE_CLUSTER_VERSION_SLOT_LIMITS.get(int(catalog_version))
            slot_limit = ver_limits.get(ecology) if ver_limits is not None else None
            by_slot, slot_modulus = _slotted_ring(clusters, slot_limit=slot_limit)
            return _resolve_from_slot_ring(by_slot, slot_modulus, int(variant) // 4)
    return entry


def compute_prop_grounding_transform(
    kind_id: str,
    variant: int,
    yaw_degrees: float,
    z_offset_hu: float,
    entry_z_offset_hu: float,
    ground_hu: float,
    gx: float,
    gy: float,
    *,
    is_manual: bool,
    footprint_hu: float | None = None,
) -> tuple[float, float, float, float, float]:
    """Compute grounded ``(z, yaw, pitch, roll, sink)`` for one prop (shared by Preview and VMF Export)."""

    footprint = float(_FOOTPRINT.get(kind_id, 100.0)) if footprint_hu is None else float(footprint_hu)
    slope = math.hypot(gx, gy)
    yaw = float(yaw_degrees)
    pitch = 0.0
    roll = 0.0
    if is_manual:
        if kind_id == "cliff_rock":
            sink = min(36.0, 0.14 * footprint * slope)
        elif kind_id in ("rock_large", "rock_medium"):
            sink = min(32.0, 0.16 * footprint * slope)
        else:
            sink = min(18.0, 0.12 * min(footprint, 120.0) * slope)
    elif kind_id == "cliff_rock":
        if slope > 1e-3:
            contour_yaw = math.degrees(math.atan2(gy, gx)) + 90.0
            jitter = (yaw % 44.0) - 22.0
            yaw = (contour_yaw + jitter) % 360.0
            pitch = ((int(variant) % 9) - 4) * 1.0
            roll = (((int(variant) >> 4) % 9) - 4) * 1.0
            sink = max(14.0, min(145.0, 0.42 * footprint * slope))
        else:
            sink = 0.0
    elif kind_id == "rock_large":
        sink = min(140.0, 0.56 * footprint * slope + (6.0 if slope > 0.05 else 0.0))
        if slope > 0.05:
            pitch = ((int(variant) % 11) - 5) * 1.2
            roll = (((int(variant) >> 4) % 11) - 5) * 1.2
    elif kind_id == "rock_medium":
        sink = min(56.0, 0.32 * footprint * slope + (4.0 if slope > 0.05 else 0.0))
        if slope > 0.05:
            pitch = ((int(variant) % 11) - 5) * 1.2
            roll = (((int(variant) >> 4) % 11) - 5) * 1.2
    else:
        base_radius = min(
            footprint,
            88.0 if kind_id == "tree" else (64.0 if kind_id == "tree_small" else footprint),
        )
        sink = min(36.0, 0.35 * base_radius * slope)
    z = float(ground_hu) + float(entry_z_offset_hu) - float(sink) + float(z_offset_hu)
    return (z, yaw, pitch, roll, sink)


def build_prop_entities(
    placements: Iterable[PropPlacement],
    field: HeightField,
    ids: DeterministicIdAllocator,
    *,
    ecology: str = "temperate_canyon",
    include_lighting_origins: bool = True,
    category_models: PropCategoryModels | None = None,
    allowed_spawn_models: AllowedSpawnModels | None = None,
    catalog_version: int = CURRENT_PROP_CATALOG_VERSION,
    fog_end_hu: float | None = None,
    fog_max_density: float = 0.82,
    scaled_prop_models: Mapping[tuple[str, float], str] | None = None,
) -> tuple[VMFEntity, ...]:
    """Emit ``prop_static`` entities plus sunlit ``info_lighting`` anchors for sunken/embedded props."""

    entities: list[VMFEntity] = []
    for placement in placements:
        half_w = field.world_width_hu / 2.0
        half_h = field.world_height_hu / 2.0
        px_clamped = max(-half_w, min(half_w, float(placement.x)))
        py_clamped = max(-half_h, min(half_h, float(placement.y)))
        ground = field.sample_world(px_clamped, py_clamped)
        gx, gy = _local_gradient(field, px_clamped, py_clamped)
        slope = math.hypot(gx, gy)
        decoded_path, decoded_id = decode_prop_model_ref(placement.model_path)
        is_manual = placement.zone == "manual"
        eff_allowed = effective_allowed_spawn_models(
            allowed_spawn_models,
            kind_id=placement.kind_id,
            is_manual=is_manual,
        )
        if is_manual:
            entry: PropModel | None = resolve_prop_model(
                placement.kind_id,
                placement.variant,
                ecology=ecology,
                model_path=decoded_path,
                model_id=decoded_id,
                category_models=category_models,
                allowed_spawn_models=eff_allowed,
                catalog_version=catalog_version,
            )
        else:
            entry = resolve_prop_model_or_none(
                placement.kind_id,
                placement.variant,
                ecology=ecology,
                model_path=decoded_path,
                model_id=decoded_id,
                category_models=category_models,
                allowed_spawn_models=eff_allowed,
                catalog_version=catalog_version,
                zone=placement.zone,
            )
        if entry is None:
            continue
        entry = maybe_promote_tree_cluster(
            entry,
            kind_id=placement.kind_id,
            zone=placement.zone,
            variant=placement.variant,
            slope=slope,
            px_clamped=px_clamped,
            py_clamped=py_clamped,
            half_w=half_w,
            half_h=half_h,
            ecology=ecology,
            explicit_model=decoded_path or decoded_id,
            category_models=category_models,
            allowed_spawn_models=eff_allowed,
            catalog_version=catalog_version,
        )
        prop_scale = float(getattr(placement, "scale", 1.0))
        scaled_footprint = float(_FOOTPRINT.get(placement.kind_id, 100.0)) * prop_scale
        z, yaw, pitch, roll, _sink = compute_prop_grounding_transform(
            placement.kind_id,
            placement.variant,
            placement.yaw_degrees,
            placement.z_offset_hu,
            float(entry.z_offset_hu) * prop_scale,
            ground,
            gx,
            gy,
            is_manual=(placement.zone == "manual"),
            footprint_hu=scaled_footprint,
        )
        export_model = entry.model
        if scaled_prop_models and not is_identity_prop_scale(prop_scale):
            canon_key = (
                normalize_canonical_prop_model_path(entry.model),
                quantize_stock_prop_scale(prop_scale),
            )
            export_model = scaled_prop_models.get(canon_key, entry.model)
        prop_id = ids.allocate()
        solid_mode = solid_for_prop_placement(
            entry.model,
            _COLLIDES[placement.kind_id],
            kind_id=placement.kind_id,
            zone=placement.zone,
        )
        properties = [
            ("model", export_model),
            ("origin", f"{format_float(placement.x)} {format_float(placement.y)} {format_float(z)}"),
            ("angles", f"{format_float(pitch)} {format_float(yaw)} {format_float(roll)}"),
            ("skin", str(int(entry.skin))),
            ("solid", solid_mode),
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
                field, placement.x, placement.y, ground, z, gx, gy, placement.kind_id, scale=prop_scale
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
        fade_min_hu, fade_max_hu = resolve_prop_fade_distances(
            placement.kind_id,
            fog_end_hu=fog_end_hu,
            fog_max_density=fog_max_density,
            model_path=entry.model,
            default_min_hu=entry.fade_min_hu,
            default_max_hu=entry.fade_max_hu,
        )
        if fade_min_hu < 0.0:
            properties += [("fademindist", "-1"), ("fademaxdist", "0")]
        elif fade_max_hu > 0.0:
            properties += [("fademindist", format_float(fade_min_hu)), ("fademaxdist", format_float(fade_max_hu))]
        if placement.kind_id in FOLIAGE_KINDS:
            # VRAD runs with -StaticPropPolys: leaf cards otherwise shadow themselves and the back-facing
            # half of every crown bakes to black (measured in-game, 2026-12-04).
            properties += [("disableselfshadowing", "1"), ("ignorenormals", "1")]
        if entry.no_shadow or placement.kind_id == "bush":
            properties.append(("disableshadows", "1"))
        entities.append(VMFEntity(entity_id=prop_id, classname="prop_static", properties=tuple(properties)))
    return tuple(entities)
