"""Pure-core deterministic 0.05-grid scaling model, SHA-256 cache key contract & lightmap guard.

Implements Stage A pure domain rules from ``docs/glb_import_and_true_scaling_spec.md``:
- Deterministic ``0.05``-step scale quantization within ``[0.25, 4.00]`` with zero-overhead
  identity fast-path (``scale == 1.0``).
- Collision-free Source 2013 ``$modelname`` / ``models/mapire_scaled/...`` naming guaranteed
  to fit strictly inside ``studiohdr_t.name[64]`` (``<= 63`` chars).
- Content-addressed SHA-256 cache key contract combining source bundle content hash,
  quantized scale, and bake recipe version.
- Power-of-two ``lightmapscale`` clamp protecting VBSP's 126-luxel limit and VRAD
  ``AllocBlock: full`` on upscaled brushes.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Literal, Sequence

Vec3 = tuple[float, float, float]

MPREFAB_SCALE_MIN: float = 0.25
MPREFAB_SCALE_MAX: float = 4.00
MPREFAB_SCALE_STEP: float = 0.05
MPREFAB_SCALE_DEFAULT: float = 1.00
MPREFAB_SCALE_EPS: float = 1e-6

MPREFAB_BAKE_RECIPE_VERSION: int = 1
MPREFAB_SCALED_MODEL_NAMESPACE: str = "mapire_scaled"
MPREFAB_SCALED_MODEL_ROOT_POSIX: str = f"models/{MPREFAB_SCALED_MODEL_NAMESPACE}"
MAX_STUDIOHDR_MODELNAME_LEN: int = 63

_CLEAN_ID_RE = re.compile(r"[^a-z0-9_]+")
_HEX_RE = re.compile(r"^[0-9a-f]{16,128}$")
_VALID_LIGHTMAP_SCALES: tuple[int, ...] = (4, 8, 16, 32, 64, 128)

MprefabBakeStatusKind = Literal["identity", "cached", "baking", "unbaked", "failed"]


def _coerce_finite_scale(scale: float) -> float:
    if isinstance(scale, bool):
        raise ValueError(f"mprefab scale must be numeric, got bool {scale!r}")
    try:
        val = float(scale)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"mprefab scale must be a finite number, got {scale!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"mprefab scale must be finite and positive, got {scale!r}")
    return val


def is_identity_scale(scale: float, *, eps: float = MPREFAB_SCALE_EPS) -> bool:
    """Return True when *scale* equals ``1.0`` within floating-point tolerance (fast-path, no rebake)."""

    return abs(float(scale) - 1.0) < float(eps)


def quantize_mprefab_scale(
    scale: float,
    *,
    step: float = MPREFAB_SCALE_STEP,
    min_scale: float = MPREFAB_SCALE_MIN,
    max_scale: float = MPREFAB_SCALE_MAX,
) -> float:
    """Clamp *scale* to ``[min_scale, max_scale]`` and snap deterministically to the ``0.05`` grid."""

    val = _coerce_finite_scale(scale)
    lo = float(min_scale)
    hi = float(max_scale)
    st = float(step)
    if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(st) and lo > 0.0 and hi >= lo and st > 0.0):
        raise ValueError(f"Invalid scale quantization bounds: [{min_scale}, {max_scale}] step {step}")
    clamped = max(lo, min(hi, val))
    snapped = round(round(clamped / st) * st, 4)
    snapped = max(lo, min(hi, snapped))
    if abs(snapped - 1.0) < MPREFAB_SCALE_EPS:
        return 1.0
    return round(snapped, 2) if abs(st - 0.05) < 1e-9 else snapped


def validate_mprefab_scale(
    scale: float,
    *,
    strict_grid: bool = False,
    step: float = MPREFAB_SCALE_STEP,
    min_scale: float = MPREFAB_SCALE_MIN,
    max_scale: float = MPREFAB_SCALE_MAX,
) -> float:
    """Validate *scale* is within ``[0.25, 4.00]`` (and optionally strictly on the ``0.05`` grid)."""

    val = _coerce_finite_scale(scale)
    lo = float(min_scale)
    hi = float(max_scale)
    if val < lo - 1e-6 or val > hi + 1e-6:
        raise ValueError(
            f"mprefab scale {val:g} out of allowed range [{lo:.2f}, {hi:.2f}]"
        )
    quantized = quantize_mprefab_scale(val, step=step, min_scale=lo, max_scale=hi)
    if strict_grid and abs(val - quantized) > 1e-4:
        raise ValueError(
            f"mprefab scale {val:g} is off the {step:.2f} quantization grid (nearest valid: {quantized:.2f})"
        )
    return quantized


def scale_vec3(vec: Sequence[float], scale: float) -> Vec3:
    """Uniformly scale a 3D vector in local prefab space."""

    s = float(scale)
    if is_identity_scale(s):
        return (float(vec[0]), float(vec[1]), float(vec[2]))
    return (float(vec[0]) * s, float(vec[1]) * s, float(vec[2]) * s)


def scale_bounds_hu(
    bounds_min_hu: Sequence[float],
    bounds_max_hu: Sequence[float],
    scale: float,
) -> tuple[Vec3, Vec3]:
    """Scale a local-space AABB ``(min_hu, max_hu)`` uniformly by *scale*."""

    s = float(scale)
    if is_identity_scale(s):
        mn = (float(bounds_min_hu[0]), float(bounds_min_hu[1]), float(bounds_min_hu[2]))
        mx = (float(bounds_max_hu[0]), float(bounds_max_hu[1]), float(bounds_max_hu[2]))
        return mn, mx
    ax0, ay0, az0 = float(bounds_min_hu[0]) * s, float(bounds_min_hu[1]) * s, float(bounds_min_hu[2]) * s
    ax1, ay1, az1 = float(bounds_max_hu[0]) * s, float(bounds_max_hu[1]) * s, float(bounds_max_hu[2]) * s
    return (
        (min(ax0, ax1), min(ay0, ay1), min(az0, az1)),
        (max(ax0, ax1), max(ay0, ay1), max(az0, az1)),
    )


def scale_tag_for_model(scale: float) -> str:
    """Return a compact, filesystem-safe lowercase tag for a quantized scale (e.g. ``1.35 -> 's135'``)."""

    q = quantize_mprefab_scale(scale)
    return f"s{int(round(q * 100.0)):03d}"


def compute_scaled_mprefab_cache_key(
    source_sha256: str,
    scale: float,
    *,
    recipe_version: int = MPREFAB_BAKE_RECIPE_VERSION,
) -> str:
    """Compute the deterministic SHA-256 cache key for one ``(source_bundle, quantized_scale, recipe)``."""

    digest_in = str(source_sha256 or "").strip().lower()
    if not _HEX_RE.match(digest_in):
        raise ValueError(f"Invalid source_sha256 digest {source_sha256!r}: expected lowercase hex string")
    q = validate_mprefab_scale(scale, strict_grid=False)
    ver = int(recipe_version)
    if ver < 1:
        raise ValueError(f"recipe_version must be >= 1, got {recipe_version!r}")
    payload = f"mapire:mprefab_scale:v{ver}|{digest_in}|{q:.2f}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def scaled_mprefab_variant_id(asset_id: str, scale: float, cache_key: str) -> str:
    """Return a collision-free lowercase variant identifier fitting inside Source's 64-byte MDL name."""

    clean_id = _CLEAN_ID_RE.sub("_", str(asset_id or "").strip().lower()).strip("_") or "mprefab"
    key_hex = str(cache_key or "").strip().lower()
    if not _HEX_RE.match(key_hex):
        raise ValueError(f"Invalid cache_key {cache_key!r}")
    tag = scale_tag_for_model(scale)
    short_hash = key_hex[:10]
    # Budget inside studiohdr_t.name[64] (63 usable bytes + NUL), even with "models/" prefix:
    # "models/mapire_scaled/" (21) + short_id + "_" (1) + tag (4) + "_" (1) + short_hash (10) + ".mdl" (4) <= 63
    # => max len(short_id) = 63 - 41 = 22.
    max_prefix = MAX_STUDIOHDR_MODELNAME_LEN - len(MPREFAB_SCALED_MODEL_ROOT_POSIX) - 1 - len(tag) - 1 - len(short_hash) - 5
    short_id = clean_id[: max(4, min(22, max_prefix))].rstrip("_") or "mp"
    return f"{short_id}_{tag}_{short_hash}"


def scaled_mprefab_qc_modelname(asset_id: str, scale: float, cache_key: str) -> str:
    """Return the Source ``$modelname`` relative to ``models/`` (strictly ``<= 63`` chars)."""

    vid = scaled_mprefab_variant_id(asset_id, scale, cache_key)
    modelname = f"{MPREFAB_SCALED_MODEL_NAMESPACE}/{vid}.mdl"
    if len(modelname) > MAX_STUDIOHDR_MODELNAME_LEN:
        raise ValueError(f"Scaled $modelname exceeds Source 63-char limit: {modelname!r}")
    return modelname


def scaled_mprefab_model_path(asset_id: str, scale: float, cache_key: str) -> str:
    """Return the full lowercase POSIX Source model path ``models/mapire_scaled/<variant>.mdl``."""

    return f"models/{scaled_mprefab_qc_modelname(asset_id, scale, cache_key)}"


def compute_scaled_lightmap_scale(
    base_lightmap_scale: int,
    scale: float,
    *,
    max_face_span_hu: float = 0.0,
    max_luxels_per_face: int = 124,
) -> int:
    """Return a safe power-of-two ``lightmapscale`` preventing VBSP >126 luxel / VRAD AllocBlock overflow."""

    base = max(4, int(base_lightmap_scale))
    s = max(1.0, float(scale))
    needed = float(base) * s
    span = max(0.0, float(max_face_span_hu))
    if span > 0.0:
        lux_cap = max(16, int(max_luxels_per_face))
        needed = max(needed, math.ceil((span * s) / float(lux_cap)))
    for cand in _VALID_LIGHTMAP_SCALES:
        if cand >= needed - 1e-6:
            return cand
    return _VALID_LIGHTMAP_SCALES[-1]


__all__ = [
    "MAX_STUDIOHDR_MODELNAME_LEN",
    "MPREFAB_BAKE_RECIPE_VERSION",
    "MPREFAB_SCALED_MODEL_NAMESPACE",
    "MPREFAB_SCALED_MODEL_ROOT_POSIX",
    "MPREFAB_SCALE_DEFAULT",
    "MPREFAB_SCALE_EPS",
    "MPREFAB_SCALE_MAX",
    "MPREFAB_SCALE_MIN",
    "MPREFAB_SCALE_STEP",
    "MprefabBakeStatusKind",
    "compute_scaled_lightmap_scale",
    "compute_scaled_mprefab_cache_key",
    "is_identity_scale",
    "quantize_mprefab_scale",
    "scale_bounds_hu",
    "scale_tag_for_model",
    "scale_vec3",
    "scaled_mprefab_model_path",
    "scaled_mprefab_qc_modelname",
    "scaled_mprefab_variant_id",
    "validate_mprefab_scale",
]
