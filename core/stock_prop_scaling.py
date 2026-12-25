"""Pure-core 0.05-grid stock-prop true scaling rules, validation, naming & playtest OBB helpers.

Implements Stage C pure domain logic from ``docs/glb_import_and_true_scaling_spec.md``:
- Reuses Stage A's deterministic ``0.05``-grid quantization within ``[0.25, 4.00]`` with the
  zero-overhead ``scale == 1.0`` identity fast-path.
- Enforces non-destructive canonical ``model`` path rules (never persist baked hash paths) and
  rejects unscalable entity classes (anything other than ``prop_static``), audited broken models
  (``lighttree04a/b/c``, ``palms/palm01..04.mdl``, ``lake/spruce_``, ``shrubs/bigbush1a.mdl``,
  ``imp_crateammo.mdl``), and ``rockcliff_cluster*`` with ``$ssbump`` skin ``0``.
- Generates deterministic, collision-free ``models/mapire_scaled/sp_<stem>_<sNNN>_<hash10>.mdl``
  variant paths guaranteed to fit strictly inside Source's 64-byte ``studiohdr_t.name[64]``
  (``<= 63`` ASCII bytes including ``models/`` and ``.mdl``).
- Provides scaled AABB & rotated ``PlaytestSolidObb`` builders for VMF/procedural collision parity.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import math
from pathlib import PurePosixPath
import re
from typing import Any

from .errors import CoreError
from .mprefab_geometry import PlaytestSolidObb
from .mprefab_scaling import (
    MAX_STUDIOHDR_MODELNAME_LEN,
    MPREFAB_SCALED_MODEL_NAMESPACE,
    MPREFAB_SCALED_MODEL_ROOT_POSIX,
    MPREFAB_SCALE_DEFAULT,
    MPREFAB_SCALE_EPS,
    MPREFAB_SCALE_MAX,
    MPREFAB_SCALE_MIN,
    MPREFAB_SCALE_STEP,
    MprefabBakeStatusKind,
    Vec3,
    is_identity_scale,
    quantize_mprefab_scale,
    scale_bounds_hu,
    scale_tag_for_model,
    validate_mprefab_scale,
)

# Hard Source Engine Rule (AGENTS.md): audited broken models remain permanently banned.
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

_FOLIAGE_MODEL_TOKENS: tuple[str, ...] = (
    "/trees/",
    "/foliage/",
    "/shrubs/",
    "/bushes/",
    "tree",
    "bush",
    "fern",
    "shrub",
    "palm",
    "spruce",
    "pine",
    "larch",
    "oak",
    "birch",
    "cypress",
    "hedge",
    "grass",
)
_FOLIAGE_FALSE_POSITIVE_COMPOUNDS: tuple[str, ...] = (
    "alpine",
    "street",
    "napalm",
    "ambush",
    "inferno",
    "grasshopper",
    "cloak",
    "soak",
)
_FOLIAGE_MODEL_EXCLUSIONS: tuple[str, ...] = (
    "crate",
    "barrel",
    "fence",
    "bridge",
    "building",
    "vehicle",
    "tank",
    "wall",
)


def normalize_asset_path(raw: str | None) -> str:
    return str(raw or "").strip().replace("\\", "/").lstrip("/").lower()


def is_banned_prop_model_path(model_path: str | None) -> bool:
    norm = normalize_asset_path(model_path)
    return bool(norm) and any(bad in norm for bad in BANNED_PROP_MODEL_SUBSTRINGS)


def is_rockcliff_cluster_skin0(model_path: str | None, skin_raw: str | int | None) -> bool:
    norm = normalize_asset_path(model_path)
    if "rockcliff_cluster" not in norm:
        return False
    try:
        skin = int(float(str(skin_raw).strip())) if skin_raw not in (None, "") else 0
    except ValueError:
        skin = 0
    return skin == 0


def is_foliage_model_path(model_path: str | None) -> bool:
    norm = normalize_asset_path(model_path)
    if not norm or not norm.endswith(".mdl"):
        return False
    if any(exc in norm for exc in _FOLIAGE_MODEL_EXCLUSIONS):
        return False
    scrubbed = norm
    for comp in _FOLIAGE_FALSE_POSITIVE_COMPOUNDS:
        scrubbed = scrubbed.replace(comp, "")
    return any(tok in scrubbed for tok in _FOLIAGE_MODEL_TOKENS)

STOCK_PROP_SCALE_MIN: float = MPREFAB_SCALE_MIN
STOCK_PROP_SCALE_MAX: float = MPREFAB_SCALE_MAX
STOCK_PROP_SCALE_STEP: float = MPREFAB_SCALE_STEP
STOCK_PROP_SCALE_DEFAULT: float = MPREFAB_SCALE_DEFAULT
STOCK_PROP_SCALE_EPS: float = MPREFAB_SCALE_EPS
STOCK_PROP_BAKE_RECIPE_VERSION: int = 1

SCALABLE_STOCK_PROP_CLASSNAMES: frozenset[str] = frozenset({"prop_static"})
FOLIAGE_PROP_KIND_IDS: frozenset[str] = frozenset({"tree", "tree_small", "bush"})

StockPropBakeStatusKind = MprefabBakeStatusKind

_CLEAN_STEM_RE = re.compile(r"[^a-z0-9_]+")
_HEX_RE = re.compile(r"^[0-9a-f]{16,128}$")
_BAKED_PREFIXES: tuple[str, ...] = (
    f"{MPREFAB_SCALED_MODEL_ROOT_POSIX}/",
    f"{MPREFAB_SCALED_MODEL_NAMESPACE}/",
)


class StockPropScaleError(CoreError, ValueError):
    """Structured domain validation error for stock-prop uniform scaling."""

    def __init__(self, code: str, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.details = dict(details or {})


def is_identity_prop_scale(scale: float, *, eps: float = STOCK_PROP_SCALE_EPS) -> bool:
    """Return True when *scale* equals ``1.0`` within floating-point tolerance (0-overhead fast-path)."""

    return is_identity_scale(scale, eps=eps)


def quantize_stock_prop_scale(scale: float) -> float:
    """Clamp *scale* to ``[0.25, 4.00]`` and snap deterministically to the ``0.05`` grid."""

    try:
        return quantize_mprefab_scale(
            scale,
            step=STOCK_PROP_SCALE_STEP,
            min_scale=STOCK_PROP_SCALE_MIN,
            max_scale=STOCK_PROP_SCALE_MAX,
        )
    except ValueError as exc:
        raise StockPropScaleError("INVALID_PROP_SCALE", str(exc), details={"scale": scale}) from exc


def validate_stock_prop_scale(scale: float, *, strict_grid: bool = False) -> float:
    """Validate *scale* is finite, inside ``[0.25, 4.00]``, and (if strict) on the ``0.05`` grid."""

    try:
        return validate_mprefab_scale(
            scale,
            strict_grid=strict_grid,
            step=STOCK_PROP_SCALE_STEP,
            min_scale=STOCK_PROP_SCALE_MIN,
            max_scale=STOCK_PROP_SCALE_MAX,
        )
    except ValueError as exc:
        raise StockPropScaleError(
            "INVALID_PROP_SCALE",
            str(exc).replace("mprefab scale", "prop scale"),
            details={"scale": scale, "strict_grid": bool(strict_grid)},
        ) from exc


def normalize_canonical_prop_model_path(model_path: str | None) -> str:
    """Normalize a Source StudioMDL path to lowercase forward-slash ``models/...`` form."""

    norm = normalize_asset_path(model_path)
    while "//" in norm:
        norm = norm.replace("//", "/")
    return norm


def is_baked_scaled_model_path(model_path: str | None) -> bool:
    """Return True if *model_path* points to an internal baked variant under ``models/mapire_scaled/``."""

    norm = normalize_canonical_prop_model_path(model_path)
    return bool(norm) and any(norm.startswith(prefix) for prefix in _BAKED_PREFIXES)


def parse_prop_skin_index(
    skin: int | str | None = None,
    kv: Sequence[tuple[str, str]] = (),
    *,
    model_id: str | None = None,
) -> int:
    """Resolve effective integer ``skin`` from explicit arg, entity KV pairs, or ``model_id@skinN``."""

    raw: int | str | None = skin
    if raw is None and kv:
        for k, v in kv:
            if str(k).strip().lower() == "skin":
                raw = v
                break
    if raw is None and model_id and "@skin" in str(model_id).lower():
        tail = str(model_id).lower().rsplit("@skin", 1)[-1].strip()
        if tail.isdigit():
            raw = int(tail)
    if raw in (None, ""):
        return 0
    try:
        return int(float(str(raw).strip()))
    except (TypeError, ValueError):
        return 0


def validate_scalable_stock_prop(
    classname: str | None,
    model_path: str | None,
    scale: float,
    *,
    skin: int | str | None = None,
    kv: Sequence[tuple[str, str]] = (),
    model_id: str | None = None,
    require_model: bool = True,
    strict_grid: bool = False,
) -> float:
    """Validate that a stock prop entity/model is eligible for true uniform scaling.

    Returns the quantized scale on success or raises :class:`StockPropScaleError` with one of:
    - ``UNSCALABLE_ENTITY_CLASS`` (non-``prop_static`` classname, e.g. ``prop_physics``/``prop_dynamic``)
    - ``INVALID_PROP_SCALE`` (non-finite, bool, out of ``[0.25, 4.00]``, or off ``0.05`` grid)
    - ``MISSING_PROP_MODEL`` (empty/non-``.mdl`` model path when required)
    - ``BAKED_MODEL_PATH_NOT_CANONICAL`` (``models/mapire_scaled/...`` persisted instead of original)
    - ``BANNED_PROP_MODEL`` (audited broken stock model)
    - ``BANNED_ROCKCLIFF_SKIN0`` (``rockcliff_cluster*`` with broken ``$ssbump`` skin ``0``)
    """

    if classname is not None:
        cl = str(classname or "").strip().lower()
        if cl not in SCALABLE_STOCK_PROP_CLASSNAMES:
            raise StockPropScaleError(
                "UNSCALABLE_ENTITY_CLASS",
                f"Entity class '{classname}' cannot be uniformly scaled; only 'prop_static' supports true rebake scaling.",
                details={"classname": str(classname or "")},
            )

    q_scale = validate_stock_prop_scale(scale, strict_grid=strict_grid)

    norm_model = normalize_canonical_prop_model_path(model_path)
    resolved_skin = parse_prop_skin_index(skin, kv, model_id=model_id)

    if norm_model:
        if not norm_model.endswith(".mdl"):
            raise StockPropScaleError(
                "MISSING_PROP_MODEL",
                f"Prop model path {model_path!r} must end with '.mdl'.",
                details={"model_path": norm_model},
            )
        if is_baked_scaled_model_path(norm_model):
            raise StockPropScaleError(
                "BAKED_MODEL_PATH_NOT_CANONICAL",
                f"Cannot use internal baked variant '{norm_model}' as canonical prop model; always reference the original model path.",
                details={"model_path": norm_model},
            )
        if is_banned_prop_model_path(norm_model):
            raise StockPropScaleError(
                "BANNED_PROP_MODEL",
                f"Model '{norm_model}' is banned in Mapire due to broken Source/VRAD assets.",
                details={"model_path": norm_model},
            )
        if is_rockcliff_cluster_skin0(norm_model, resolved_skin):
            raise StockPropScaleError(
                "BANNED_ROCKCLIFF_SKIN0",
                f"Model '{norm_model}' with skin 0 ($ssbump) is banned; switch to skin 1 or 2 before scaling.",
                details={"model_path": norm_model, "skin": resolved_skin},
            )
    elif require_model:
        raise StockPropScaleError(
            "MISSING_PROP_MODEL",
            "prop_static requires a non-empty canonical '.mdl' model path to scale.",
            details={"classname": str(classname or "")},
        )

    if model_id:
        norm_id = normalize_canonical_prop_model_path(model_id)
        base_id = norm_id.rsplit("@skin", 1)[0] if "@skin" in norm_id else norm_id
        probe = base_id if base_id.endswith(".mdl") else f"{base_id}.mdl"
        if is_baked_scaled_model_path(probe):
            raise StockPropScaleError(
                "BAKED_MODEL_PATH_NOT_CANONICAL",
                f"Cannot use internal baked model_id '{model_id}' as canonical reference.",
                details={"model_id": model_id},
            )
        if is_banned_prop_model_path(probe):
            raise StockPropScaleError(
                "BANNED_PROP_MODEL",
                f"Catalog model '{model_id}' is banned in Mapire.",
                details={"model_id": model_id},
            )
        if is_rockcliff_cluster_skin0(probe, resolved_skin):
            raise StockPropScaleError(
                "BANNED_ROCKCLIFF_SKIN0",
                f"Catalog model '{model_id}' uses banned rockcliff_cluster skin 0.",
                details={"model_id": model_id, "skin": resolved_skin},
            )

    return q_scale


def is_foliage_prop_model(model_path: str | None, *, kind_id: str | None = None) -> bool:
    """Return True if *model_path* or *kind_id* requires Mapire's VRAD foliage hygiene flags."""

    if kind_id is not None and str(kind_id).strip().lower() in FOLIAGE_PROP_KIND_IDS:
        return True
    return is_foliage_model_path(model_path)


def compute_scaled_stock_prop_cache_key(
    source_sha256: str,
    scale: float,
    *,
    recipe_version: int = STOCK_PROP_BAKE_RECIPE_VERSION,
) -> str:
    """Compute the deterministic SHA-256 cache key for one ``(stock_prop_bytes, q_scale, recipe)``."""

    digest_in = str(source_sha256 or "").strip().lower()
    if not _HEX_RE.match(digest_in):
        raise StockPropScaleError(
            "INVALID_SOURCE_HASH",
            f"Invalid source_sha256 digest {source_sha256!r}: expected lowercase hex string.",
        )
    q = validate_stock_prop_scale(scale, strict_grid=False)
    ver = int(recipe_version)
    if ver < 1:
        raise StockPropScaleError("INVALID_RECIPE_VERSION", f"recipe_version must be >= 1, got {recipe_version!r}")
    payload = f"mapire:stock_prop_scale:v{ver}|{digest_in}|{q:.2f}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def scaled_stock_prop_variant_id(canonical_model_path: str, scale: float, cache_key: str) -> str:
    """Return a collision-free lowercase variant ID fitting strictly inside ``studiohdr_t.name[64]``.

    Guarantees ``len("models/mapire_scaled/" + variant_id + ".mdl") <= 63`` ASCII bytes.
    """

    norm = normalize_canonical_prop_model_path(canonical_model_path)
    stem = PurePosixPath(norm).stem if norm else "prop"
    clean_stem = _CLEAN_STEM_RE.sub("_", stem.lower()).strip("_") or "prop"
    key_hex = str(cache_key or "").strip().lower()
    if not _HEX_RE.match(key_hex):
        raise StockPropScaleError("INVALID_CACHE_KEY", f"Invalid cache_key {cache_key!r}")
    tag = scale_tag_for_model(validate_stock_prop_scale(scale, strict_grid=False))
    short_hash = key_hex[:10]
    # Exact ASCII budget for full path "models/mapire_scaled/sp_<stem>_<sNNN>_<hash10>.mdl" <= 63:
    # len("models/mapire_scaled/") (21) + len("sp_") (3) + len(stem) + 1 + 4 + 1 + 10 + len(".mdl") (4) <= 63
    # => max len(stem) = 63 - 44 = 19.
    fixed_len = len(MPREFAB_SCALED_MODEL_ROOT_POSIX) + 1 + 3 + 1 + len(tag) + 1 + len(short_hash) + 4
    max_stem = max(3, MAX_STUDIOHDR_MODELNAME_LEN - fixed_len)
    short_stem = clean_stem[:max_stem].rstrip("_") or "p"
    vid = f"sp_{short_stem}_{tag}_{short_hash}"
    full_path = f"{MPREFAB_SCALED_MODEL_ROOT_POSIX}/{vid}.mdl"
    if len(full_path.encode("ascii")) > MAX_STUDIOHDR_MODELNAME_LEN:
        raise StockPropScaleError(
            "MODELNAME_TOO_LONG",
            f"Scaled stock prop model path exceeds Source 63-byte studiohdr_t limit: {full_path!r}",
        )
    return vid


def scaled_stock_prop_qc_modelname(canonical_model_path: str, scale: float, cache_key: str) -> str:
    """Return the Source ``$modelname`` relative to ``models/`` (strictly ``<= 63`` bytes)."""

    vid = scaled_stock_prop_variant_id(canonical_model_path, scale, cache_key)
    return f"{MPREFAB_SCALED_MODEL_NAMESPACE}/{vid}.mdl"


def scaled_stock_prop_model_path(canonical_model_path: str, scale: float, cache_key: str) -> str:
    """Return the full lowercase POSIX path ``models/mapire_scaled/sp_<stem>_<sNNN>_<hash10>.mdl``."""

    return f"models/{scaled_stock_prop_qc_modelname(canonical_model_path, scale, cache_key)}"


def scale_prop_bounds_hu(
    bounds_min_hu: Sequence[float],
    bounds_max_hu: Sequence[float],
    scale: float,
) -> tuple[Vec3, Vec3]:
    """Uniformly scale a prop's local-space AABB ``(min_hu, max_hu)`` freshly from unscaled bounds."""

    return scale_bounds_hu(bounds_min_hu, bounds_max_hu, float(scale))


def scene_object_is_solid_prop(obj: Any) -> bool:
    """Return True if *obj* is a solid physical ``prop_static``/``prop_dynamic``/``prop_physics``."""

    cl = str(getattr(obj, "classname", "") or "").strip().lower()
    if cl not in ("prop_static", "prop_dynamic", "prop_physics"):
        return False
    for k, v in getattr(obj, "kv", ()):
        if str(k).strip().lower() == "solid":
            try:
                return int(str(v).strip()) != 0
            except ValueError:
                return True
    return True


def scene_object_world_obb(obj: Any) -> PlaytestSolidObb | None:
    """Build a rotated world-space :class:`PlaytestSolidObb` from a solid prop ``SceneObject``."""

    bmin = getattr(obj, "bounds_min", None)
    bmax = getattr(obj, "bounds_max", None)
    if bmin is None or bmax is None:
        return None
    hx = 0.5 * (float(bmax[0]) - float(bmin[0]))
    hy = 0.5 * (float(bmax[1]) - float(bmin[1]))
    hz = float(bmax[2]) - float(bmin[2])
    if hx <= 1e-3 or hy <= 1e-3 or hz <= 1e-3:
        return None
    origin = obj.origin
    angles = getattr(obj, "angles", (0.0, 0.0, 0.0))
    rad = math.radians(float(angles[1]) if len(angles) >= 2 else 0.0)
    cos_b, sin_b = math.cos(rad), math.sin(rad)
    lcx = 0.5 * (float(bmin[0]) + float(bmax[0]))
    lcy = 0.5 * (float(bmin[1]) + float(bmax[1]))
    cx = float(origin[0]) + lcx * cos_b - lcy * sin_b
    cy = float(origin[1]) + lcx * sin_b + lcy * cos_b
    z0 = float(origin[2]) + float(bmin[2])
    z1 = float(origin[2]) + float(bmax[2])
    return (cx, cy, cos_b, sin_b, max(4.0, hx), max(4.0, hy), z0, z1)


def collect_vmf_solid_prop_playtest_obbs(backend: Any) -> tuple[PlaytestSolidObb, ...]:
    """Collect rotated world-space :class:`PlaytestSolidObb` hulls for all active solid VMF props."""

    objects = getattr(backend, "objects", None)
    if objects is None or not hasattr(objects, "active_objects"):
        return ()
    obbs: list[PlaytestSolidObb] = []
    for obj in objects.active_objects(kind="prop"):
        if not scene_object_is_solid_prop(obj):
            continue
        obb = scene_object_world_obb(obj)
        if obb is not None:
            obbs.append(obb)
    return tuple(obbs)


__all__ = [
    "BANNED_PROP_MODEL_SUBSTRINGS",
    "FOLIAGE_PROP_KIND_IDS",
    "MAX_STUDIOHDR_MODELNAME_LEN",
    "SCALABLE_STOCK_PROP_CLASSNAMES",
    "STOCK_PROP_BAKE_RECIPE_VERSION",
    "STOCK_PROP_SCALE_DEFAULT",
    "STOCK_PROP_SCALE_EPS",
    "STOCK_PROP_SCALE_MAX",
    "STOCK_PROP_SCALE_MIN",
    "STOCK_PROP_SCALE_STEP",
    "StockPropBakeStatusKind",
    "StockPropScaleError",
    "collect_vmf_solid_prop_playtest_obbs",
    "compute_scaled_stock_prop_cache_key",
    "is_baked_scaled_model_path",
    "is_foliage_prop_model",
    "is_identity_prop_scale",
    "normalize_canonical_prop_model_path",
    "parse_prop_skin_index",
    "quantize_stock_prop_scale",
    "scale_prop_bounds_hu",
    "scaled_stock_prop_model_path",
    "scaled_stock_prop_qc_modelname",
    "scaled_stock_prop_variant_id",
    "scene_object_is_solid_prop",
    "scene_object_world_obb",
    "validate_scalable_stock_prop",
    "validate_stock_prop_scale",
]
