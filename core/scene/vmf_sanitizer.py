"""Pure-core BSPSource-Decompile-Sanitizer rules, dry-run DTOs & prop-snap planner (VMF 6c).

Rules are stored non-destructively in ``VmfOverlayDocument.sanitizer_ops`` (omitted from JSON
when inactive for 100% legacy ``schema_version = 1`` compatibility) and applied ONLY during
non-destructive VMF export (never touching the original base VMF).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

from .vmf_audit import (
    is_banned_prop_model_path,
    is_foliage_model_path,
    is_rockcliff_cluster_skin0,
    normalize_asset_path,
)

if TYPE_CHECKING:
    from .interfaces import SceneObject, SurfaceQuery
    from .vmf_backend import VmfOverlaySceneBackend

BannedPropAction = Literal["replace", "delete"]
SanitizerSeverity = Literal["info", "warning", "error"]

# Verified official Empires VPK replacements for every audited banned prop substring (AGENTS.md).
DEFAULT_BANNED_PROP_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("lighttree04a.mdl", "models/common/props_foliage/trees/tree_orex_static.mdl"),
    ("lighttree04b.mdl", "models/common/props_foliage/trees/tree_orex_static.mdl"),
    ("lighttree04c.mdl", "models/common/props_foliage/trees/tree_orex_static.mdl"),
    ("palms/palm01.mdl", "models/common/props_foliage/trees/tree_orex_static.mdl"),
    ("palms/palm02.mdl", "models/common/props_foliage/trees/tree_orex_static.mdl"),
    ("palms/palm03.mdl", "models/common/props_foliage/trees/tree_orex_static.mdl"),
    ("palms/palm04.mdl", "models/common/props_foliage/trees/tree_orex_static.mdl"),
    ("lake/spruce_", "models/custom/rappe/props_foliage/trees/rappe_fir01.mdl"),
    ("shrubs/bigbush1a.mdl", "models/common/props_foliage/shrubs/bigbush2a.mdl"),
    ("imp_crateammo.mdl", "models/imperial/props/imp_crate1.mdl"),
)

DEFAULT_FALLBACK_TREE_REPLACEMENT = "models/common/props_foliage/trees/tree_orex_static.mdl"


def resolve_banned_prop_replacement(
    model_path: str | None,
    custom_overrides: Mapping[str, str] | None = None,
) -> str | None:
    """Return a verified Empires replacement ``.mdl`` path for an audited banned prop, or ``None``."""
    norm = normalize_asset_path(model_path)
    if not norm or not is_banned_prop_model_path(norm):
        return None
    if custom_overrides:
        for needle, repl in custom_overrides.items():
            n_clean = normalize_asset_path(needle)
            r_clean = normalize_asset_path(repl)
            if n_clean and r_clean and n_clean in norm:
                return r_clean
    for needle, repl in DEFAULT_BANNED_PROP_REPLACEMENTS:
        if needle in norm:
            return repl
    return DEFAULT_FALLBACK_TREE_REPLACEMENT


@dataclass(frozen=True)
class VmfSanitizerConfig:
    """Configurable non-destructive BSPSource cleanup rules stored in ``*.mapire.json``."""

    downsample_power4_displacements: bool = False
    replace_banned_props: bool = False
    banned_prop_action: BannedPropAction = "replace"
    patch_rockcliff_skin0: bool = False
    rockcliff_safe_skin: int = 2
    snap_floating_buried_props: bool = False
    float_threshold_hu: float = 12.0
    buried_threshold_hu: float = 24.0
    max_snap_distance_hu: float = 192.0
    filter_micro_brushes: bool = False
    micro_brush_threshold_hu: float = 1.0
    filter_degenerate_faces: bool = False
    # Optional precomputed deterministic (hammer_id, target_z_hu) pairs from 3D BVH dry-run
    snap_targets: tuple[tuple[int, float], ...] = ()

    def __post_init__(self) -> None:
        action = str(self.banned_prop_action or "replace").strip().lower()
        if action not in ("replace", "delete"):
            action = "replace"
        safe_skin = max(1, min(15, int(self.rockcliff_safe_skin)))
        float_th = max(1.0, min(512.0, float(self.float_threshold_hu)))
        buried_th = max(1.0, min(512.0, float(self.buried_threshold_hu)))
        max_snap = max(max(float_th, buried_th), min(2048.0, float(self.max_snap_distance_hu)))
        micro_th = max(0.05, min(16.0, float(self.micro_brush_threshold_hu)))
        norm_snaps = tuple(
            sorted(
                {int(hid): round(float(z), 4) for hid, z in self.snap_targets if math.isfinite(float(z))}.items(),
                key=lambda item: item[0],
            )
        )
        object.__setattr__(self, "downsample_power4_displacements", bool(self.downsample_power4_displacements))
        object.__setattr__(self, "replace_banned_props", bool(self.replace_banned_props))
        object.__setattr__(self, "banned_prop_action", action)
        object.__setattr__(self, "patch_rockcliff_skin0", bool(self.patch_rockcliff_skin0))
        object.__setattr__(self, "rockcliff_safe_skin", safe_skin)
        object.__setattr__(self, "snap_floating_buried_props", bool(self.snap_floating_buried_props))
        object.__setattr__(self, "float_threshold_hu", float_th)
        object.__setattr__(self, "buried_threshold_hu", buried_th)
        object.__setattr__(self, "max_snap_distance_hu", max_snap)
        object.__setattr__(self, "filter_micro_brushes", bool(self.filter_micro_brushes))
        object.__setattr__(self, "micro_brush_threshold_hu", micro_th)
        object.__setattr__(self, "filter_degenerate_faces", bool(self.filter_degenerate_faces))
        object.__setattr__(self, "snap_targets", norm_snaps)

    @property
    def is_empty(self) -> bool:
        return not (
            self.downsample_power4_displacements
            or self.replace_banned_props
            or self.patch_rockcliff_skin0
            or self.snap_floating_buried_props
            or self.filter_micro_brushes
            or self.filter_degenerate_faces
        )

    def active_rule_count(self) -> int:
        return sum(
            1
            for flag in (
                self.downsample_power4_displacements,
                self.replace_banned_props,
                self.patch_rockcliff_skin0,
                self.snap_floating_buried_props,
                self.filter_micro_brushes,
                self.filter_degenerate_faces,
            )
            if flag
        )

    def snap_target_map(self) -> dict[int, float]:
        return {int(hid): float(z) for hid, z in self.snap_targets}

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "downsample_power4_displacements": self.downsample_power4_displacements,
            "replace_banned_props": self.replace_banned_props,
            "banned_prop_action": self.banned_prop_action,
            "patch_rockcliff_skin0": self.patch_rockcliff_skin0,
            "rockcliff_safe_skin": self.rockcliff_safe_skin,
            "snap_floating_buried_props": self.snap_floating_buried_props,
            "float_threshold_hu": round(self.float_threshold_hu, 2),
            "buried_threshold_hu": round(self.buried_threshold_hu, 2),
            "max_snap_distance_hu": round(self.max_snap_distance_hu, 2),
            "filter_micro_brushes": self.filter_micro_brushes,
            "micro_brush_threshold_hu": round(self.micro_brush_threshold_hu, 3),
            "filter_degenerate_faces": self.filter_degenerate_faces,
        }
        if self.snap_targets:
            out["snap_targets"] = [[int(hid), round(float(z), 4)] for hid, z in self.snap_targets]
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> "VmfSanitizerConfig | None":
        if not isinstance(raw, dict):
            return None
        raw_snaps = raw.get("snap_targets")
        snaps: list[tuple[int, float]] = []
        if isinstance(raw_snaps, (list, tuple)):
            for item in raw_snaps:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    try:
                        snaps.append((int(item[0]), float(item[1])))
                    except (TypeError, ValueError):
                        continue
        elif isinstance(raw_snaps, dict):
            for k, v in raw_snaps.items():
                try:
                    snaps.append((int(k), float(v)))
                except (TypeError, ValueError):
                    continue
        cfg = cls(
            downsample_power4_displacements=bool(raw.get("downsample_power4_displacements", False)),
            replace_banned_props=bool(raw.get("replace_banned_props", False)),
            banned_prop_action=str(raw.get("banned_prop_action", "replace")),  # type: ignore[arg-type]
            patch_rockcliff_skin0=bool(raw.get("patch_rockcliff_skin0", False)),
            rockcliff_safe_skin=int(raw.get("rockcliff_safe_skin", 2)),
            snap_floating_buried_props=bool(raw.get("snap_floating_buried_props", False)),
            float_threshold_hu=float(raw.get("float_threshold_hu", 12.0)),
            buried_threshold_hu=float(raw.get("buried_threshold_hu", 24.0)),
            max_snap_distance_hu=float(raw.get("max_snap_distance_hu", 192.0)),
            filter_micro_brushes=bool(raw.get("filter_micro_brushes", False)),
            micro_brush_threshold_hu=float(raw.get("micro_brush_threshold_hu", 1.0)),
            filter_degenerate_faces=bool(raw.get("filter_degenerate_faces", False)),
            snap_targets=tuple(snaps),
        )
        return None if cfg.is_empty else cfg


@dataclass(frozen=True)
class VmfSanitizerFinding:
    """One dry-run action detected by the BSPSource Decompile Sanitizer."""

    rule: str  # "power4_disp" | "banned_prop" | "rockcliff_skin0" | "snap_prop" | "micro_brush" | "degenerate_solid"
    severity: SanitizerSeverity
    target_id: str
    hammer_id: int | None
    summary: str
    detail: str
    position: tuple[float, float, float] | None = None
    proposed_z: float | None = None


@dataclass(frozen=True)
class VmfSanitizerDryRunReport:
    """Complete dry-run preview produced before committing sanitizer rules to the sidecar."""

    scene_name: str
    config: VmfSanitizerConfig
    findings: tuple[VmfSanitizerFinding, ...] = ()
    power4_count: int = 0
    banned_prop_count: int = 0
    rockcliff_skin0_count: int = 0
    snap_prop_count: int = 0
    micro_brush_count: int = 0
    degenerate_solid_count: int = 0
    computed_snap_targets: tuple[tuple[int, float], ...] = ()

    @property
    def total_actions(self) -> int:
        return len(self.findings)

    def format_summary(self) -> str:
        return (
            f"Sanitizer Dry-Run ({self.scene_name}): {self.total_actions} action(s) — "
            f"P4→P3: {self.power4_count} · Banned props: {self.banned_prop_count} · "
            f"Rockcliff skin0: {self.rockcliff_skin0_count} · Snap props: {self.snap_prop_count} · "
            f"Micro-brushes: {self.micro_brush_count} · Degenerate solids: {self.degenerate_solid_count}"
        )


def _kv_ci(obj: "SceneObject") -> dict[str, str]:
    return {str(k).lower(): str(v) for k, v in obj.kv}


def collect_entity_sanitizer_findings(
    objects: Sequence["SceneObject"],
    surface: "SurfaceQuery | None",
    config: VmfSanitizerConfig,
) -> tuple[tuple[VmfSanitizerFinding, ...], tuple[tuple[int, float], ...]]:
    """Evaluate prop-level sanitizer rules (banned props, rockcliff skin 0, float/buried snap)."""
    findings: list[VmfSanitizerFinding] = []
    snap_targets: list[tuple[int, float]] = []

    for obj in sorted(objects, key=lambda o: (o.hammer_id if o.hammer_id is not None else 10**9, o.object_id)):
        if obj.origin_layer == "procedural_zone":
            continue
        cls_l = obj.classname.strip().lower()
        mdl = normalize_asset_path(obj.model)
        kv = _kv_ci(obj)

        if config.replace_banned_props and mdl and is_banned_prop_model_path(mdl):
            repl = resolve_banned_prop_replacement(mdl)
            if config.banned_prop_action == "delete":
                summary = f"Delete banned {obj.classname} ({mdl})"
                detail = "Audited broken Empires model will be stripped on export."
            else:
                foliage_note = " + VRAD foliage flags" if is_foliage_model_path(repl) else ""
                summary = f"Replace banned {mdl} → {repl}"
                detail = f"Non-destructive model swap on export{foliage_note}."
            findings.append(
                VmfSanitizerFinding(
                    rule="banned_prop",
                    severity="warning",
                    target_id=obj.object_id,
                    hammer_id=obj.hammer_id,
                    summary=summary,
                    detail=detail,
                    position=obj.origin,
                )
            )

        if config.patch_rockcliff_skin0 and mdl and is_rockcliff_cluster_skin0(mdl, kv.get("skin")):
            findings.append(
                VmfSanitizerFinding(
                    rule="rockcliff_skin0",
                    severity="warning",
                    target_id=obj.object_id,
                    hammer_id=obj.hammer_id,
                    summary=f"Patch rockcliff_cluster skin 0 → {config.rockcliff_safe_skin}",
                    detail=f"{mdl} uses broken $ssbump skin 0; export patches skin to {config.rockcliff_safe_skin}.",
                    position=obj.origin,
                )
            )

        if (
            config.snap_floating_buried_props
            and surface is not None
            and cls_l == "prop_static"
            and obj.hammer_id is not None
            and not (config.replace_banned_props and config.banned_prop_action == "delete" and is_banned_prop_model_path(mdl))
        ):
            ox, oy, oz = float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2])
            hit = surface.sample_ground(ox, oy, ref_z=oz)
            if hit is None:
                continue
            ground_z = float(hit.z)
            # Account for model local min-Z when real bounds exist (e.g. origin at bbox center vs base)
            bmin_z = float(obj.bounds_min[2]) if (obj.bounds_min is not None and not obj.bounds_is_fallback) else 0.0
            foot_z = oz + bmin_z
            clearance = foot_z - ground_z
            needs_snap = False
            kind_lbl = ""
            if clearance > config.float_threshold_hu and clearance <= config.max_snap_distance_hu:
                needs_snap = True
                kind_lbl = f"Floating +{clearance:.1f} HU"
            elif clearance < -config.buried_threshold_hu and abs(clearance) <= config.max_snap_distance_hu:
                needs_snap = True
                kind_lbl = f"Buried {clearance:.1f} HU"
            if needs_snap:
                new_z = round(ground_z - bmin_z, 3)
                snap_targets.append((int(obj.hammer_id), new_z))
                findings.append(
                    VmfSanitizerFinding(
                        rule="snap_prop",
                        severity="info",
                        target_id=obj.object_id,
                        hammer_id=obj.hammer_id,
                        summary=f"Snap {obj.label or obj.classname} ({kind_lbl})",
                        detail=f"Origin Z {oz:.1f} → {new_z:.1f} HU onto {hit.surface_kind} (ground Z {ground_z:.1f}).",
                        position=obj.origin,
                        proposed_z=new_z,
                    )
                )

    return tuple(findings), tuple(sorted(snap_targets, key=lambda item: item[0]))


def recommend_default_sanitizer_config(backend: "VmfOverlaySceneBackend") -> VmfSanitizerConfig:
    """Build a smart default config pre-checking issues actually present in ``backend``."""
    base = backend.base_data
    powers = dict(base.stats.displacement_powers)
    objs = backend.objects.active_objects()
    has_banned = any(obj.model and is_banned_prop_model_path(obj.model) for obj in objs)
    has_rock_skin0 = any(
        obj.model and is_rockcliff_cluster_skin0(obj.model, _kv_ci(obj).get("skin"))
        for obj in objs
    )
    return VmfSanitizerConfig(
        downsample_power4_displacements=powers.get(4, 0) > 0,
        replace_banned_props=has_banned,
        patch_rockcliff_skin0=has_rock_skin0,
        snap_floating_buried_props=False,
        filter_micro_brushes=base.stats.micro_brushes_skipped > 0,
        filter_degenerate_faces=base.stats.degenerate_faces_skipped > 0,
    )


__all__ = [
    "BannedPropAction",
    "DEFAULT_BANNED_PROP_REPLACEMENTS",
    "SanitizerSeverity",
    "VmfSanitizerConfig",
    "VmfSanitizerDryRunReport",
    "VmfSanitizerFinding",
    "collect_entity_sanitizer_findings",
    "recommend_default_sanitizer_config",
    "resolve_banned_prop_replacement",
]
