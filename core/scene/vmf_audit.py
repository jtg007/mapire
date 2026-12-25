"""Pure-core Pre-Compile Limit Auditor, 1-Click Prop Optimizer & Leak Pointfile DTOs (VMF 2b + 2c).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Literal, Mapping, Sequence

from .vmf_atmosphere import (
    DEFAULT_SAFE_FARZ_HU,
    ResolvedVmfAtmosphere,
)
from .vmf_math import kv_ci as _kv_ci

if TYPE_CHECKING:
    from .interfaces import SceneObject
    from .vmf_backend import VmfOverlaySceneBackend

AuditSeverity = Literal["ok", "info", "warning", "error"]

# Source SDK 2013 / Empires 2.39 canonical limits (aligned with source/bsp_budget.py & telemetry.py)
LIMIT_BRUSHES: int = 8192
LIMIT_BRUSH_SIDES: int = 65536
LIMIT_DISPLACEMENTS: int = 2048
LIMIT_PROP_STATIC: int = 4096
LIMIT_EDICTS: int = 2048
EMPIRES_MIN_FREE_EDICTS_RECOMMENDED: int = 1200

# Entities stripped at compile time or never consuming a networked runtime edict slot
NON_EDICT_ENTITY_CLASSES: frozenset[str] = frozenset(
    {
        "func_detail", "func_viscluster", "func_occluder", "func_areaportal", "func_areaportalwindow",
        "prop_static", "info_lighting", "info_overlay", "info_overlay_accessor", "infodecal",
        "env_cubemap", "light", "light_environment", "light_spot", "info_null",
        "info_no_dynamic_shadow", "info_node", "info_node_air", "info_node_hint",
        "info_node_air_hint", "info_node_climb",
    }
)

# Hard Source Engine Rule (AGENTS.md): audited broken models remain permanently banned.
BANNED_PROP_MODEL_SUBSTRINGS: tuple[str, ...] = (
    "lighttree04a.mdl", "lighttree04b.mdl", "lighttree04c.mdl",
    "palms/palm01.mdl", "palms/palm02.mdl", "palms/palm03.mdl", "palms/palm04.mdl",
    "lake/spruce_", "shrubs/bigbush1a.mdl", "imp_crateammo.mdl",
)

_FOLIAGE_MODEL_TOKENS: tuple[str, ...] = (
    "/trees/", "/foliage/", "/shrubs/", "/bushes/",
    "tree", "bush", "fern", "shrub", "palm", "spruce", "pine", "larch", "oak", "birch", "cypress", "hedge", "grass",
)

# Non-foliage compound substrings that accidentally contain a foliage token (e.g. "alpine" -> "pine", "street" -> "tree").
_FOLIAGE_FALSE_POSITIVE_COMPOUNDS: tuple[str, ...] = (
    "alpine", "street", "napalm", "ambush", "inferno", "grasshopper", "cloak", "soak",
)

_TERRAIN_SILHOUETTE_TOKENS: tuple[str, ...] = (
    "rockcliff_cluster", "cliff_rock", "cliffwall", "mountain", "tun_cap", "tunnel_cap",
)


def normalize_asset_path(raw: str | None) -> str:
    return str(raw or "").strip().replace("\\", "/").lstrip("/").lower()


def is_banned_prop_model_path(model_path: str | None) -> bool:
    norm = normalize_asset_path(model_path)
    if not norm:
        return False
    return any(bad in norm for bad in BANNED_PROP_MODEL_SUBSTRINGS)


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
    """Return True for tree, bush, shrub, fern, or foliage ``.mdl`` paths needing VRAD foliage flags."""

    norm = normalize_asset_path(model_path)
    if not norm or not norm.endswith(".mdl"):
        return False
    # Avoid false positives on industrial/wooden props like "pinetable" or "grasshopper"
    if any(exc in norm for exc in ("crate", "barrel", "fence", "bridge", "building", "vehicle", "tank", "wall")):
        return False
    scrubbed = norm
    for comp in _FOLIAGE_FALSE_POSITIVE_COMPOUNDS:
        scrubbed = scrubbed.replace(comp, "")
    return any(tok in scrubbed for tok in _FOLIAGE_MODEL_TOKENS)


def compute_prop_fade_from_bounds(
    bounds_min: tuple[float, float, float] | None,
    bounds_max: tuple[float, float, float] | None,
    *,
    model_path: str = "",
    fog_end_hu: float | None = None,
    fog_max_density: float = 0.82,
) -> tuple[float, float]:
    """Compute Empires-safe ``(fademindist, fademaxdist)`` in HU from an ``.mdl`` bounding box.

    Mirrors the 4-tier Empires prop fading architecture:
    - Tier 4 (``rockcliff_cluster*`` / massive terrain silhouettes): ``(-1, 0)`` unless opaque fog.
    - Tier 1 (small foliage / bushes, diag < 180 HU): ``(2500, 3500)``.
    - Tier 2 (tiny micro-deco, diag < 96 HU): ``(4500, 6500)``.
    - Tier 3a (medium gameplay cover / props, diag < 260 HU): ``7500..10000 HU``.
    - Tier 3b (medium trees & boulders, diag < 520 HU): ``10000..17000 HU``.
    - Tier 3c (large trees, clusters & landmarks, diag >= 520 HU): ``13000..22500 HU``.
    """

    norm = normalize_asset_path(model_path)
    f_end = (
        float(fog_end_hu)
        if fog_end_hu is not None and math.isfinite(float(fog_end_hu)) and float(fog_end_hu) > 0.0
        else None
    )
    f_density = float(fog_max_density) if math.isfinite(float(fog_max_density)) else 0.82

    if any(tok in norm for tok in _TERRAIN_SILHOUETTE_TOKENS):
        if f_end is not None and f_density >= 0.99:
            return (round(f_end + 512.0), round(f_end + 2560.0))
        return (-1.0, 0.0)

    if bounds_min is not None and bounds_max is not None:
        dx = max(0.0, float(bounds_max[0]) - float(bounds_min[0]))
        dy = max(0.0, float(bounds_max[1]) - float(bounds_min[1]))
        dz = max(0.0, float(bounds_max[2]) - float(bounds_min[2]))
        diag = math.sqrt(dx * dx + dy * dy + dz * dz)
    else:
        diag = 160.0

    foliage = is_foliage_model_path(norm)
    if foliage and diag < 180.0:
        return (2500.0, 3500.0)
    if diag < 96.0:
        return (4500.0, 6500.0)
    if diag < 260.0:
        if f_end is None:
            return (8000.0, 9800.0)
        f_min = max(7500.0, min(8500.0, round((f_end * 0.42) / 100.0) * 100.0))
        f_max = max(f_min + 1500.0, min(10000.0, round((f_end * 0.52) / 100.0) * 100.0))
        return (float(f_min), float(f_max))
    if diag < 520.0:
        if f_end is None:
            return (12000.0, 14500.0)
        f_min = max(10000.0, min(14500.0, round((f_end * 0.62) / 100.0) * 100.0))
        f_max = max(f_min + 2000.0, min(17000.0, round((f_end * 0.74) / 100.0) * 100.0))
        return (float(f_min), float(f_max))
    # Large trees / boulders / clusters
    if f_end is None:
        return (16000.0, 19000.0)
    f_min = max(13000.0, min(19500.0, round((f_end * 0.78) / 100.0) * 100.0))
    f_max = max(f_min + 2500.0, min(22500.0, round((f_end * 0.92) / 100.0) * 100.0))
    return (float(f_min), float(f_max))


@dataclass(frozen=True)
class VmfBudgetMeter:
    """One Source Engine / Empires budget counter for the pre-compile audit dialog."""

    key: str
    label: str
    used: int
    limit: int
    warn_threshold: int
    detail: str = ""

    @property
    def pct(self) -> float:
        if self.limit <= 0:
            return 0.0
        return round(100.0 * float(self.used) / float(self.limit), 1)

    @property
    def severity(self) -> AuditSeverity:
        if self.used > self.limit:
            return "error"
        if self.used >= self.warn_threshold:
            return "warning"
        return "ok"


@dataclass(frozen=True)
class VmfAuditIssue:
    """One actionable diagnostic finding emitted by the VMF Pre-Compile Auditor."""

    code: str
    severity: AuditSeverity
    category: str
    title: str
    message: str
    object_ids: tuple[str, ...] = ()
    hammer_ids: tuple[int, ...] = ()
    position: tuple[float, float, float] | None = None
    fix_action: str | None = None


@dataclass(frozen=True)
class PropOptimizationPatch:
    """One non-destructive KV patch proposed by the 1-Click Prop Optimizer."""

    object_id: str
    hammer_id: int | None
    classname: str
    model: str
    values: tuple[tuple[str, str], ...]
    reason: str
    fade_min_hu: float | None = None
    fade_max_hu: float | None = None
    sets_foliage_flags: bool = False


@dataclass(frozen=True)
class PropOptimizationPlan:
    """Complete set of non-destructive prop fade & foliage-flag overrides."""

    patches: tuple[PropOptimizationPatch, ...] = ()
    skipped_count: int = 0
    fade_updated_count: int = 0
    foliage_flagged_count: int = 0

    @property
    def patch_count(self) -> int:
        return len(self.patches)


@dataclass(frozen=True)
class SkyCameraFogSnapshot:
    """Fog keyvalues read from a base VMF ``sky_camera`` entity for mismatch auditing."""

    hammer_id: int | None
    scale: float
    fogenable: bool
    fogcolor: str
    fogstart: float | None
    fogend: float | None
    fogmaxdensity: float | None


@dataclass(frozen=True)
class VmfAuditInput:
    """Pure-core input snapshot gathered from a read-only VMF + active overlay for auditing."""

    scene_name: str
    brushes: int
    brush_sides: int
    displacements: int
    displacement_powers: tuple[tuple[int, int], ...]
    all_entity_classnames: tuple[str, ...]
    active_objects: tuple[SceneObject, ...]
    atmosphere: ResolvedVmfAtmosphere
    sky_cameras: tuple[SkyCameraFogSnapshot, ...] = ()
    missing_models: tuple[str, ...] = ()
    missing_materials: tuple[str, ...] = ()
    non_decal_overlay_materials: tuple[str, ...] = ()
    bounds_by_model: Mapping[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = ()  # type: ignore[assignment]
    asset_check_available: bool = True


@dataclass(frozen=True)
class VmfAuditReport:
    """Complete pre-compile limit, hard-rule, asset, and prop optimization report."""

    scene_name: str
    meters: tuple[VmfBudgetMeter, ...]
    issues: tuple[VmfAuditIssue, ...]
    missing_models: tuple[str, ...]
    missing_materials: tuple[str, ...]
    power4_displacement_count: int
    edict_used: int
    edict_limit: int
    edict_top_classes: tuple[tuple[str, int], ...]
    prop_static_count: int
    banned_prop_ids: tuple[str, ...]
    rockcliff_skin0_ids: tuple[str, ...]
    optimization_plan: PropOptimizationPlan
    asset_check_available: bool = True

    @property
    def error_count(self) -> int:
        return sum(1 for item in self.issues if item.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for item in self.issues if item.severity == "warning")

    @property
    def ok(self) -> bool:
        return self.error_count == 0

    def format_summary(self) -> str:
        status = "PASS" if self.ok else f"{self.error_count} ERROR(S)"
        return (
            f"Pre-Compile Audit ({self.scene_name}): {status} · "
            f"{self.warning_count} warning(s) · "
            f"Edicts {self.edict_used}/{self.edict_limit} · "
            f"prop_static {self.prop_static_count} · "
            f"{self.optimization_plan.patch_count} prop(s) optimizable"
        )


def _parse_float_opt(raw: str | None) -> float | None:
    if raw is None or not str(raw).strip():
        return None
    try:
        v = float(str(raw).strip())
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def build_prop_optimization_plan(
    objects: Sequence[SceneObject],
    bounds_by_model: Mapping[str, tuple[tuple[float, float, float], tuple[float, float, float]]] | None = None,
    *,
    fog_end_hu: float | None = None,
    fog_max_density: float = 0.82,
    overwrite_existing_fade: bool = False,
) -> PropOptimizationPlan:
    """Plan non-destructive ``fademindist``/``fademaxdist`` and VRAD foliage flags for ``prop_static``."""

    bounds_map = {normalize_asset_path(k): v for k, v in (bounds_by_model or {}).items()}
    patches: list[PropOptimizationPatch] = []
    skipped = 0
    fade_cnt = 0
    foliage_cnt = 0

    for obj in sorted(objects, key=lambda o: o.object_id):
        if obj.classname.lower() != "prop_static":
            continue
        if obj.origin_layer == "procedural_zone" or obj.locked:
            skipped += 1
            continue
        mdl = normalize_asset_path(obj.model)
        if not mdl:
            skipped += 1
            continue

        kv = _kv_ci(obj)
        updates: dict[str, str] = {}
        reasons: list[str] = []

        # 1) Bounding-box-driven fade distances
        box = bounds_map.get(mdl)
        if box is not None:
            bmin, bmax = box
        else:
            bmin, bmax = obj.bounds_min, obj.bounds_max

        rec_min, rec_max = compute_prop_fade_from_bounds(
            bmin,
            bmax,
            model_path=mdl,
            fog_end_hu=fog_end_hu,
            fog_max_density=fog_max_density,
        )
        cur_fmax = _parse_float_opt(kv.get("fademaxdist"))
        has_active_fade = cur_fmax is not None and cur_fmax > 0.0
        applied_fade = False
        if rec_max > 0.0 and (overwrite_existing_fade or not has_active_fade):
            updates["fademindist"] = f"{int(round(rec_min))}"
            updates["fademaxdist"] = f"{int(round(rec_max))}"
            reasons.append(f"fade {int(round(rec_min))}–{int(round(rec_max))} HU")
            applied_fade = True

        # 2) Hard Source Engine Rule: foliage must export disableselfshadowing 1 + ignorenormals 1
        sets_foliage = False
        if is_foliage_model_path(mdl):
            if kv.get("disableselfshadowing", "0").strip() != "1":
                updates["disableselfshadowing"] = "1"
                sets_foliage = True
            if kv.get("ignorenormals", "0").strip() != "1":
                updates["ignorenormals"] = "1"
                sets_foliage = True
            if sets_foliage:
                reasons.append("VRAD foliage flags")

        if not updates:
            skipped += 1
            continue

        if applied_fade:
            fade_cnt += 1
        if sets_foliage:
            foliage_cnt += 1
        patches.append(
            PropOptimizationPatch(
                object_id=obj.object_id,
                hammer_id=obj.hammer_id,
                classname=obj.classname,
                model=mdl,
                values=tuple(sorted(updates.items())),
                reason=", ".join(reasons),
                fade_min_hu=rec_min if applied_fade else None,
                fade_max_hu=rec_max if applied_fade else None,
                sets_foliage_flags=sets_foliage,
            )
        )

    return PropOptimizationPlan(
        patches=tuple(patches),
        skipped_count=skipped,
        fade_updated_count=fade_cnt,
        foliage_flagged_count=foliage_cnt,
    )


def apply_prop_optimization_plan(
    backend: VmfOverlaySceneBackend,
    plan: PropOptimizationPlan,
    *,
    record_history: bool = True,
) -> int:
    """Apply all patches in ``plan`` as non-destructive overlay overrides in ONE atomic Undo step."""

    if not plan.patches:
        return 0
    doc = backend.overlay
    added_by_id = {e.entity_id: e for e in doc.added_entities}
    applied = 0
    for patch in plan.patches:
        val_dict = dict(patch.values)
        if not val_dict:
            continue
        if patch.hammer_id is not None:
            doc = doc.with_entity_set_kv(patch.hammer_id, val_dict)
            applied += 1
        elif patch.object_id in added_by_id:
            ent = added_by_id[patch.object_id]
            merged = dict(ent.keyvalues)
            merged.update(val_dict)
            updated = replace(ent, keyvalues=tuple(sorted(merged.items())))
            added_by_id[patch.object_id] = updated
            doc = doc.with_added_entity(updated)
            applied += 1
    if applied > 0:
        backend.apply_overlay(doc, record_history=record_history)
    return applied


def apply_rockcliff_skin_fix(
    backend: VmfOverlaySceneBackend,
    object_ids: Sequence[str],
    *,
    safe_skin: int = 2,
    record_history: bool = True,
) -> int:
    """Switch audited broken ``rockcliff_cluster*`` skin 0 props to a safe skin in ONE Undo step."""

    if not object_ids:
        return 0
    skin_str = str(max(1, int(safe_skin)))
    doc = backend.overlay
    added_by_id = {e.entity_id: e for e in doc.added_entities}
    applied = 0
    for oid in object_ids:
        obj = backend.objects.get(oid)
        if obj is None or obj.origin_layer == "procedural_zone":
            continue
        if obj.hammer_id is not None:
            doc = doc.with_entity_set_kv(obj.hammer_id, {"skin": skin_str})
            applied += 1
        elif obj.object_id in added_by_id:
            ent = added_by_id[obj.object_id]
            merged = dict(ent.keyvalues)
            merged["skin"] = skin_str
            updated = replace(ent, keyvalues=tuple(sorted(merged.items())))
            added_by_id[obj.object_id] = updated
            doc = doc.with_added_entity(updated)
            applied += 1
    if applied > 0:
        backend.apply_overlay(doc, record_history=record_history)
    return applied


def evaluate_vmf_audit(audit_input: VmfAuditInput) -> VmfAuditReport:
    """Run all pre-compile Source/Empires budget, Hard-Rule, asset, and prop checks."""

    issues: list[VmfAuditIssue] = []

    # 1) Edict / dynamic entity estimate (/ 2048)
    edict_counts: Counter[str] = Counter()
    edict_counts["worldspawn"] = 1
    prop_static_count = 0
    for raw_cls in audit_input.all_entity_classnames:
        cl = str(raw_cls or "").strip().lower()
        if not cl:
            continue
        if cl == "prop_static":
            prop_static_count += 1
            continue
        if cl in NON_EDICT_ENTITY_CLASSES:
            continue
        edict_counts[cl] += 1
    edict_used = sum(edict_counts.values())
    edict_free = max(0, LIMIT_EDICTS - edict_used)
    top_edict_classes = tuple(sorted(edict_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:6])

    # 2) Budget meters
    meters = (
        VmfBudgetMeter("brushes", "Brushes", int(audit_input.brushes), LIMIT_BRUSHES, int(LIMIT_BRUSHES * 0.80)),
        VmfBudgetMeter("brush_sides", "Brush Sides", int(audit_input.brush_sides), LIMIT_BRUSH_SIDES, int(LIMIT_BRUSH_SIDES * 0.80)),
        VmfBudgetMeter("displacements", "Displacements", int(audit_input.displacements), LIMIT_DISPLACEMENTS, int(LIMIT_DISPLACEMENTS * 0.80)),
        VmfBudgetMeter("prop_static", "prop_static", prop_static_count, LIMIT_PROP_STATIC, int(LIMIT_PROP_STATIC * 0.80)),
        VmfBudgetMeter(
            "edicts",
            "Runtime Edicts (est.)",
            edict_used,
            LIMIT_EDICTS,
            LIMIT_EDICTS - EMPIRES_MIN_FREE_EDICTS_RECOMMENDED,
            detail=f"{edict_free} free (≥{EMPIRES_MIN_FREE_EDICTS_RECOMMENDED} recommended for 40–64p Empires)",
        ),
    )

    for meter in meters:
        if meter.used > meter.limit:
            issues.append(
                VmfAuditIssue(
                    code=f"limit_exceeded_{meter.key}",
                    severity="error",
                    category="Limits",
                    title=f"{meter.label} exceeds Source limit ({meter.used:,} / {meter.limit:,})",
                    message=f"{meter.label} is at {meter.pct:.1f}% of the Source ceiling ({meter.limit:,}). VBSP or Empires runtime will fail.",
                )
            )
        elif meter.used >= meter.warn_threshold:
            extra = f" — {meter.detail}" if meter.detail else ""
            issues.append(
                VmfAuditIssue(
                    code=f"limit_high_{meter.key}",
                    severity="warning",
                    category="Limits",
                    title=f"{meter.label} near ceiling ({meter.used:,} / {meter.limit:,}, {meter.pct:.1f}%)",
                    message=f"High {meter.label.lower()} usage ({meter.used:,}/{meter.limit:,}){extra}.",
                )
            )

    # 3) Power-4 displacement warning
    power_map = dict(audit_input.displacement_powers)
    power4_count = int(power_map.get(4, 0))
    if power4_count > 0:
        issues.append(
            VmfAuditIssue(
                code="power4_displacements",
                severity="warning",
                category="Geometry",
                title=f"{power4_count} Power-4 displacement(s) detected",
                message=(
                    f"Map contains {power4_count} Power-4 displacement(s) (289 vertices / 512 tris each). "
                    "Power-4 displacements inflate physics hulls, lightmaps, and disp_verts and can cause "
                    "VBSP/physics instability in Empires — prefer Power 3 where possible."
                ),
            )
        )

    # 4) Hard Source Engine Rule: env_fog_controller farz & master flags
    atm = audit_input.atmosphere
    min_safe_farz = max(DEFAULT_SAFE_FARZ_HU, atm.recommended_safe_farz_hu)
    if not atm.has_fog_controller and not atm.has_overrides:
        issues.append(
            VmfAuditIssue(
                code="missing_fog_controller",
                severity="warning",
                category="Atmosphere",
                title="No env_fog_controller found in VMF",
                message=(
                    f"Without a master env_fog_controller setting farz ≥ {min_safe_farz:,} HU, "
                    "Empires falls back to r_mapextents * sqrt(3) ≈ 28,378 HU and clips large maps to black."
                ),
                fix_action="fix_farz",
            )
        )
    else:
        if atm.farz_hu is None or atm.farz_hu <= 0:
            issues.append(
                VmfAuditIssue(
                    code="farz_non_positive_trap",
                    severity="error",
                    category="Atmosphere",
                    title=f"farz={atm.farz_hu if atm.farz_hu is not None else 'unset'} triggers Empires black far-clip trap",
                    message=(
                        "Hard Source Engine Rule: env_fog_controller.farz <= 0 (including -1) falls back to "
                        "~28,378 HU in Empires client.dll and clips distant terrain to black. "
                        f"Set farz >= {min_safe_farz:,} HU."
                    ),
                    fix_action="fix_farz",
                )
            )
        elif atm.farz_hu < min_safe_farz:
            issues.append(
                VmfAuditIssue(
                    code="farz_too_small",
                    severity="error",
                    category="Atmosphere",
                    title=f"farz={atm.farz_hu:,} HU is below safe map diagonal ({min_safe_farz:,} HU)",
                    message=(
                        f"env_fog_controller.farz ({atm.farz_hu:,} HU) should be >= {min_safe_farz:,} HU "
                        "(3D playable diagonal + 8192 HU, minimum 49,152 HU)."
                    ),
                    fix_action="fix_farz",
                )
            )
        if not atm.fog_master or not atm.fog_enabled:
            issues.append(
                VmfAuditIssue(
                    code="fog_controller_not_master_or_disabled",
                    severity="warning",
                    category="Atmosphere",
                    title="env_fog_controller missing fogenable=1 or Master spawnflags=1",
                    message=(
                        "Hard Source Engine Rule: env_fog_controller must carry fogenable '1' and "
                        "spawnflags '1' (Master) so farz and horizon fog are guaranteed active on map load."
                    ),
                    fix_action="fix_farz",
                )
            )

    # 5) Hard Source Engine Rule: single sky_camera & 1:1 unscaled fog parity
    if len(audit_input.sky_cameras) > 1:
        issues.append(
            VmfAuditIssue(
                code="duplicate_sky_camera",
                severity="error",
                category="Atmosphere",
                title=f"{len(audit_input.sky_cameras)} sky_camera entities detected (must be <= 1)",
                message="Multiple sky_camera entities cause stacked/offset 3D skybox planes in Source Engine.",
            )
        )
    if audit_input.sky_cameras and not atm.sync_sky_camera_fog:
        mismatches: list[str] = []
        divided_by_16_suspected = False
        for cam in audit_input.sky_cameras:
            if cam.fogenable != atm.fog_enabled:
                mismatches.append(f"fogenable ({int(cam.fogenable)} vs {int(atm.fog_enabled)})")
            if cam.fogcolor.strip() and atm.fog_color.strip() and cam.fogcolor.strip() != atm.fog_color.strip():
                mismatches.append(f"fogcolor ({cam.fogcolor} vs {atm.fog_color})")
            if cam.fogstart is not None and abs(cam.fogstart - atm.fog_start_hu) > 32.0:
                mismatches.append(f"fogstart ({cam.fogstart:g} vs {atm.fog_start_hu:g})")
                if cam.scale > 1.0 and abs(cam.fogstart * cam.scale - atm.fog_start_hu) < max(64.0, atm.fog_start_hu * 0.15):
                    divided_by_16_suspected = True
            if cam.fogend is not None and abs(cam.fogend - atm.fog_end_hu) > 64.0:
                mismatches.append(f"fogend ({cam.fogend:g} vs {atm.fog_end_hu:g})")
                if cam.scale > 1.0 and abs(cam.fogend * cam.scale - atm.fog_end_hu) < max(128.0, atm.fog_end_hu * 0.15):
                    divided_by_16_suspected = True
        if mismatches:
            div_note = (
                " Appears divided by skybox scale (16) — Source Engine already divides by scale internally!"
                if divided_by_16_suspected
                else ""
            )
            issues.append(
                VmfAuditIssue(
                    code="sky_camera_fog_mismatch",
                    severity="error" if divided_by_16_suspected else "warning",
                    category="Atmosphere",
                    title="sky_camera fog does not match env_fog_controller (1:1 world units)",
                    message=(
                        f"Mismatch detected: {', '.join(mismatches[:4])}.{div_note} "
                        "Use 'Sync sky_camera Fog' to lock exact undivided world-unit distances."
                    ),
                    fix_action="sync_sky_camera_fog",
                )
            )

    # 6) Banned props & rockcliff_cluster* Skin 0
    banned_objs: list[SceneObject] = []
    rockcliff0_objs: list[SceneObject] = []
    for obj in audit_input.active_objects:
        if not obj.model:
            continue
        kv = _kv_ci(obj)
        if is_banned_prop_model_path(obj.model):
            banned_objs.append(obj)
        if is_rockcliff_cluster_skin0(obj.model, kv.get("skin", "0")):
            rockcliff0_objs.append(obj)

    if banned_objs:
        sample_models = sorted({normalize_asset_path(o.model) for o in banned_objs})[:4]
        issues.append(
            VmfAuditIssue(
                code="banned_prop_models",
                severity="error",
                category="Props",
                title=f"{len(banned_objs)} audited banned prop(s) detected",
                message=(
                    f"Found broken/non-$staticprop model(s) banned by Empires catalog rules: "
                    f"{', '.join(sample_models)}."
                ),
                object_ids=tuple(o.object_id for o in banned_objs),
                hammer_ids=tuple(o.hammer_id for o in banned_objs if o.hammer_id is not None),
                position=banned_objs[0].origin,
            )
        )

    if rockcliff0_objs:
        issues.append(
            VmfAuditIssue(
                code="rockcliff_cluster_skin0",
                severity="error",
                category="Props",
                title=f"{len(rockcliff0_objs)} rockcliff_cluster* prop(s) using broken $ssbump skin 0",
                message=(
                    "rockcliff_cluster* skin 0 uses broken $ssbump rockcliff02a (flat gray/broken shading in Empires). "
                    "Switch to skin 2 or 3."
                ),
                object_ids=tuple(o.object_id for o in rockcliff0_objs),
                hammer_ids=tuple(o.hammer_id for o in rockcliff0_objs if o.hammer_id is not None),
                position=rockcliff0_objs[0].origin,
                fix_action="fix_rockcliff_skin",
            )
        )

    # 7) Missing .mdl and .vmt assets
    missing_mdls = tuple(sorted({normalize_asset_path(m) for m in audit_input.missing_models if m}))
    missing_vmts = tuple(sorted({normalize_asset_path(m) for m in audit_input.missing_materials if m}))
    if missing_mdls:
        preview = ", ".join(missing_mdls[:5])
        more = f" (+{len(missing_mdls) - 5} more)" if len(missing_mdls) > 5 else ""
        missing_objs = tuple(
            o for o in audit_input.active_objects if normalize_asset_path(o.model) in set(missing_mdls)
        )
        issues.append(
            VmfAuditIssue(
                code="missing_mdl_assets",
                severity="warning",
                category="Assets",
                title=f"{len(missing_mdls)} missing .mdl model(s)",
                message=f"Unresolved .mdl assets across map folder, companion BSP, and Empires VPKs: {preview}{more}.",
                object_ids=tuple(o.object_id for o in missing_objs[:20]),
                position=missing_objs[0].origin if missing_objs else None,
            )
        )
    if missing_vmts:
        preview = ", ".join(missing_vmts[:5])
        more = f" (+{len(missing_vmts) - 5} more)" if len(missing_vmts) > 5 else ""
        issues.append(
            VmfAuditIssue(
                code="missing_vmt_assets",
                severity="warning",
                category="Assets",
                title=f"{len(missing_vmts)} missing .vmt material(s)",
                message=f"Unresolved brush/displacement materials (will show purple/black checkerboards): {preview}{more}.",
            )
        )
    non_decal_ov = tuple(sorted({str(m).strip() for m in audit_input.non_decal_overlay_materials if m}))
    if non_decal_ov:
        preview = ", ".join(non_decal_ov[:5])
        more = f" (+{len(non_decal_ov) - 5} more)" if len(non_decal_ov) > 5 else ""
        issues.append(
            VmfAuditIssue(
                code="overlay_missing_decal_flag",
                severity="warning",
                category="Assets",
                title=f"{len(non_decal_ov)} info_overlay material(s) missing '$decal' '1' (Z-fighting risk)",
                message=f"Opaque/non-$decal info_overlay VMTs cause displacement Z-fighting in Source: {preview}{more}.",
            )
        )
    if not audit_input.asset_check_available:
        issues.append(
            VmfAuditIssue(
                code="asset_check_game_dir_unset",
                severity="info",
                category="Assets",
                title="Empires game directory not configured (partial asset audit)",
                message="Configure your Empires game folder to verify all VPK .mdl/.vmt assets.",
            )
        )

    # 8) 1-Click Prop Optimization plan (fade distances + VRAD foliage flags)
    opt_plan = build_prop_optimization_plan(
        audit_input.active_objects,
        audit_input.bounds_by_model,
        fog_end_hu=atm.fog_end_hu,
        fog_max_density=atm.fog_max_density,
    )
    if opt_plan.foliage_flagged_count > 0:
        foliage_ids = tuple(p.object_id for p in opt_plan.patches if p.sets_foliage_flags)
        issues.append(
            VmfAuditIssue(
                code="foliage_missing_vrad_flags",
                severity="warning",
                category="Props",
                title=f"{opt_plan.foliage_flagged_count} foliage prop(s) missing disableselfshadowing/ignorenormals",
                message=(
                    "Hard Source Engine Rule: under VRAD -StaticPropPolys, foliage props must set "
                    "disableselfshadowing=1 and ignorenormals=1 to avoid pitch-black canopies."
                ),
                object_ids=foliage_ids[:32],
                fix_action="optimize_props",
            )
        )
    if opt_plan.fade_updated_count > 0:
        issues.append(
            VmfAuditIssue(
                code="props_without_fade_distance",
                severity="info",
                category="Performance",
                title=f"{opt_plan.fade_updated_count} prop_static(s) have no fade distance configured",
                message=(
                    f"1-Click Prop Optimizer can assign bounding-box-based fademindist/fademaxdist to "
                    f"{opt_plan.fade_updated_count} prop(s) as non-destructive overlay overrides."
                ),
                fix_action="optimize_props",
            )
        )

    # 9) Multiplayer DX9 FPS guard: warn on runtime light_dynamic entities
    dyn_lights = tuple(
        o for o in audit_input.active_objects if o.classname.strip().lower() == "light_dynamic"
    )
    if dyn_lights:
        issues.append(
            VmfAuditIssue(
                code="multiplayer_light_dynamic",
                severity="warning",
                category="Performance",
                title=f"{len(dyn_lights)} light_dynamic entity/entities hurt 64p DX9 FPS",
                message=(
                    "Source DX9 light_dynamic entities re-light geometry every frame and consume networked edicts. "
                    "Convert them to baked unnamed light_spot + switchable env_sprite beacons via 'convert_dynamic_lights'."
                ),
                object_ids=tuple(o.object_id for o in dyn_lights[:32]),
                hammer_ids=tuple(o.hammer_id for o in dyn_lights if o.hammer_id is not None),
                position=dyn_lights[0].origin,
                fix_action="convert_dynamic_lights",
            )
        )

    return VmfAuditReport(
        scene_name=audit_input.scene_name,
        meters=meters,
        issues=tuple(issues),
        missing_models=missing_mdls,
        missing_materials=missing_vmts,
        power4_displacement_count=power4_count,
        edict_used=edict_used,
        edict_limit=LIMIT_EDICTS,
        edict_top_classes=top_edict_classes,
        prop_static_count=prop_static_count,
        banned_prop_ids=tuple(o.object_id for o in banned_objs),
        rockcliff_skin0_ids=tuple(o.object_id for o in rockcliff0_objs),
        optimization_plan=opt_plan,
        asset_check_available=audit_input.asset_check_available,
    )


# ---------------------------------------------------------------------------
# Leak Pointfile (.lin) Core DTO & Entity Matching (VMF 2c)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VmfLeakPointfile:
    """Parsed VBSP ``.lin`` leak pointfile ready for 3D overlay rendering and navigation."""

    source_path: str
    points: tuple[tuple[float, float, float], ...]
    entity_point: tuple[float, float, float]
    void_breach_point: tuple[float, float, float]
    entity_object_id: str | None = None
    entity_classname: str | None = None
    entity_hammer_id: int | None = None
    total_length_hu: float = 0.0

    @property
    def segment_count(self) -> int:
        return max(0, len(self.points) - 1)


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def match_leak_pointfile_entity(
    pointfile: VmfLeakPointfile,
    objects: Sequence[SceneObject],
    *,
    hint_classname: str = "",
    hint_origin: tuple[float, float, float] | None = None,
    max_match_distance_hu: float = 96.0,
) -> VmfLeakPointfile:
    """Resolve the leaking entity and orient ``entity_point`` vs ``void_breach_point``.

    Valve's ``vbsp`` ``WriteLeakFile()`` writes vertices from ``outside_node`` (void)
    inward to the leaking entity origin (``points[-1]``). If an entity matches ``points[0]``
    significantly closer than ``points[-1]`` (e.g. custom/reversed pointfile), endpoints are
    oriented accordingly so "Jump to Leak Entity" and "Jump to Void Breach" are always accurate.
    """

    if len(pointfile.points) < 2:
        return pointfile

    p_first = pointfile.points[0]
    p_last = pointfile.points[-1]

    # Decide which endpoint is the entity using hint_origin if provided
    entity_is_first = False
    if hint_origin is not None:
        if _dist3(hint_origin, p_first) + 1.0 < _dist3(hint_origin, p_last):
            entity_is_first = True

    best_last: tuple[float, SceneObject] | None = None
    best_first: tuple[float, SceneObject] | None = None
    hint_cls_l = hint_classname.strip().lower()

    for obj in objects:
        d_last = _dist3(obj.origin, p_last)
        d_first = _dist3(obj.origin, p_first)
        # Small tie-breaker preference for matching VBSP-reported classname
        bonus = -4.0 if (hint_cls_l and obj.classname.lower() == hint_cls_l) else 0.0
        if d_last <= max_match_distance_hu:
            score = d_last + bonus
            if best_last is None or score < best_last[0]:
                best_last = (score, obj)
        if d_first <= max_match_distance_hu:
            score = d_first + bonus
            if best_first is None or score < best_first[0]:
                best_first = (score, obj)

    matched: SceneObject | None = None
    if entity_is_first and best_first is not None:
        matched = best_first[1]
    elif not entity_is_first and best_last is not None:
        matched = best_last[1]
    elif best_last is not None and (best_first is None or best_last[0] <= best_first[0]):
        matched = best_last[1]
        entity_is_first = False
    elif best_first is not None:
        matched = best_first[1]
        entity_is_first = True

    ent_pt = p_first if entity_is_first else p_last
    void_pt = p_last if entity_is_first else p_first
    return replace(
        pointfile,
        entity_point=ent_pt,
        void_breach_point=void_pt,
        entity_object_id=matched.object_id if matched is not None else pointfile.entity_object_id,
        entity_classname=(
            matched.classname
            if matched is not None
            else (hint_classname.strip() or pointfile.entity_classname)
        ),
        entity_hammer_id=matched.hammer_id if matched is not None else pointfile.entity_hammer_id,
    )


__all__ = [
    "AuditSeverity",
    "BANNED_PROP_MODEL_SUBSTRINGS",
    "EMPIRES_MIN_FREE_EDICTS_RECOMMENDED",
    "LIMIT_BRUSHES",
    "LIMIT_BRUSH_SIDES",
    "LIMIT_DISPLACEMENTS",
    "LIMIT_EDICTS",
    "LIMIT_PROP_STATIC",
    "NON_EDICT_ENTITY_CLASSES",
    "PropOptimizationPatch",
    "PropOptimizationPlan",
    "SkyCameraFogSnapshot",
    "VmfAuditInput",
    "VmfAuditIssue",
    "VmfAuditReport",
    "VmfBudgetMeter",
    "VmfLeakPointfile",
    "apply_prop_optimization_plan",
    "apply_rockcliff_skin_fix",
    "build_prop_optimization_plan",
    "compute_prop_fade_from_bounds",
    "evaluate_vmf_audit",
    "is_banned_prop_model_path",
    "is_foliage_model_path",
    "is_rockcliff_cluster_skin0",
    "match_leak_pointfile_entity",
    "normalize_asset_path",
]
