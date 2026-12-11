"""Pure-core 1-Click BSP-Rescue analyzer & atomic 1-Undo Empires repair planner (Etappe 3).

Detects decompiled BSP artifacts and Hard Source Engine Rule violations on a loaded
``VmfOverlaySceneBackend`` and builds a single non-destructive ``VmfOverlayDocument``
fixing all issues in ONE atomic Undo step:

- Power-4 → Power-3 displacement sanitizer
- Audited banned prop replacement (``lighttree04*``, ``palms/palm01..04``, etc.)
- ``rockcliff_cluster*`` ``$ssbump`` Skin 0 → safe Skin 2 fix (live overlay KV + export sanitizer)
- Micro-brush & degenerate-face decompile filters
- Hard Source Engine Rule: ``env_fog_controller`` ``fogenable=1``, ``spawnflags=1`` (Master),
  explicit positive ``farz >= 49152`` (never ``-1``)
- Hard Source Engine Rule: ``sky_camera`` 1:1 unscaled world-unit fog sync (never ``/ 16``)
- Team spawn ``Auto-Unstick`` (+8 HU above 3D BVH floor) for sunken/floating spawns

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

from .vmf_atmosphere import (
    DEFAULT_SAFE_FARZ_HU,
    build_safe_farz_override,
    build_sync_sky_camera_fog_override,
    resolve_vmf_atmosphere,
    resolve_vmf_atmosphere_from_snapshot,
)
from .vmf_audit import (
    SkyCameraFogSnapshot,
    is_banned_prop_model_path,
    is_rockcliff_cluster_skin0,
)
from .vmf_balance_audit import (
    VmfBalanceAuditReport,
    audit_vmf_spawns_and_balance_from_snapshot,
    build_unstick_spawns_overlay,
)
from .vmf_math import kv_ci as _kv_ci
from .vmf_sanitizer import VmfSanitizerConfig

if TYPE_CHECKING:
    from .interfaces import SceneBounds, SceneObject
    from .overlay import VmfOverlayDocument
    from .vmf_backend import VmfOverlaySceneBackend
    from .vmf_surface_store import VmfBaseData

BspRescueSeverity = Literal["warning", "error"]


@dataclass(frozen=True)
class VmfBspRescueFinding:
    """One actionable decompile artifact or Hard Source Rule issue detected for 1-Click Rescue."""

    code: str
    severity: BspRescueSeverity
    count: int
    title: str
    detail: str
    auto_fixable: bool = True


@dataclass(frozen=True)
class VmfBspRescueReport:
    """Structured analysis result produced off-main-thread after BSP/VMF load."""

    scene_name: str
    is_bsp_import: bool
    findings: tuple[VmfBspRescueFinding, ...] = ()
    power4_count: int = 0
    banned_prop_ids: tuple[str, ...] = ()
    rockcliff_skin0_ids: tuple[str, ...] = ()
    micro_brush_count: int = 0
    degenerate_face_count: int = 0
    needs_farz_fix: bool = False
    recommended_farz_hu: int = DEFAULT_SAFE_FARZ_HU
    needs_sky_camera_sync: bool = False
    stuck_spawn_ids: tuple[str, ...] = ()
    balance_report: VmfBalanceAuditReport | None = None

    @property
    def finding_count(self) -> int:
        return len(self.findings)

    @property
    def total_affected_items(self) -> int:
        return sum(max(1, int(f.count)) for f in self.findings)

    @property
    def needs_repair(self) -> bool:
        return bool(self.findings)

    @property
    def has_errors(self) -> bool:
        return any(f.severity == "error" for f in self.findings)

    def format_banner_summary(self) -> str:
        if not self.findings:
            return f"Empires Check ({self.scene_name}): Clean — no BSP rescue fixes needed."
        prefix = "BSP Rescue" if self.is_bsp_import else "Empires Hard-Rule Check"
        tags = ", ".join(f.title for f in self.findings[:4])
        if len(self.findings) > 4:
            tags += f" (+{len(self.findings) - 4} more)"
        return f"{prefix}: {len(self.findings)} fixable issue(s) — {tags}"

    def format_tooltip(self) -> str:
        if not self.findings:
            return "All Empires Hard Rules and decompile checks passed."
        lines = [
            "1-Click Empires-Repair (1 atomic Undo step, non-destructive sidecar overlay):"
        ]
        for f in self.findings:
            lines.append(f"• [{f.severity.upper()}] {f.title}: {f.detail}")
        return "\n".join(lines)


@dataclass(frozen=True)
class VmfBspRescueResult:
    """Summary returned after committing 1-Click BSP-Rescue onto a backend."""

    applied: bool
    enabled_power4_sanitizer: bool = False
    enabled_banned_prop_sanitizer: bool = False
    enabled_micro_brush_sanitizer: bool = False
    enabled_degenerate_face_sanitizer: bool = False
    banned_prop_count: int = 0
    rockcliff_skin0_fixed: int = 0
    farz_set_hu: int | None = None
    sky_camera_fog_synced: bool = False
    spawns_unstuck: int = 0
    summary_parts: tuple[str, ...] = ()

    def format_summary(self) -> str:
        if not self.applied or not self.summary_parts:
            return "1-Click Empires-Repair: No changes needed."
        return "1-Click Empires-Repair applied: " + " · ".join(self.summary_parts)


def _detect_sky_camera_fog_mismatch(
    cam: SkyCameraFogSnapshot | None,
    *,
    has_sky_camera: bool,
    sync_enabled: bool,
    fog_enabled: bool,
    fog_color: str,
    fog_start_hu: float,
    fog_end_hu: float,
    will_enable_fog: bool,
    is_bsp_import: bool,
) -> tuple[bool, bool, str]:
    """Return ``(needs_sync, divided_by_16_suspected, detail)`` for ``sky_camera`` fog parity."""
    if not has_sky_camera or sync_enabled:
        return False, False, ""

    if cam is None:
        if is_bsp_import or will_enable_fog:
            return (
                True,
                False,
                "3D skybox sky_camera detected without 1:1 unscaled world-unit fog lock.",
            )
        return False, False, ""

    eff_fog_enabled = True if will_enable_fog else bool(fog_enabled)
    mismatches: list[str] = []
    divided_by_16 = False
    if cam.fogenable != eff_fog_enabled:
        mismatches.append(f"fogenable ({int(cam.fogenable)} vs {int(eff_fog_enabled)})")
    if cam.fogcolor.strip() and fog_color.strip() and cam.fogcolor.strip() != fog_color.strip():
        mismatches.append(f"fogcolor ({cam.fogcolor} vs {fog_color})")
    if cam.fogstart is not None and abs(cam.fogstart - fog_start_hu) > 32.0:
        mismatches.append(f"fogstart ({cam.fogstart:g} vs {fog_start_hu:g})")
        if cam.scale > 1.0 and abs(cam.fogstart * cam.scale - fog_start_hu) < max(64.0, fog_start_hu * 0.15):
            divided_by_16 = True
    if cam.fogend is not None and abs(cam.fogend - fog_end_hu) > 64.0:
        mismatches.append(f"fogend ({cam.fogend:g} vs {fog_end_hu:g})")
        if cam.scale > 1.0 and abs(cam.fogend * cam.scale - fog_end_hu) < max(128.0, fog_end_hu * 0.15):
            divided_by_16 = True

    if not mismatches:
        return False, False, ""
    div_note = " (appears divided by 16 — Source divides by scale internally)" if divided_by_16 else ""
    return True, divided_by_16, f"sky_camera fog mismatch: {', '.join(mismatches[:3])}{div_note}."


@dataclass(frozen=True)
class VmfRescueAnalysisSnapshot:
    """Immutable point-in-time scene snapshot for thread-safe off-main-thread BSP-Rescue & Balance Audit."""

    scene_name: str
    is_bsp_import: bool | None
    overlay_doc: "VmfOverlayDocument"
    active_objects: tuple["SceneObject", ...]
    base_data: "VmfBaseData"
    surface_bounds: "SceneBounds"
    surface_bvh: Any
    analyzed_revision: int
    backend_token: int


def capture_vmf_rescue_snapshot(
    backend: "VmfOverlaySceneBackend",
    *,
    is_bsp_import: bool | None = None,
) -> VmfRescueAnalysisSnapshot:
    """Freeze immutable scene state from *backend* on the main thread before spawning a background worker."""
    return VmfRescueAnalysisSnapshot(
        scene_name=str(backend.base_data.scene_name),
        is_bsp_import=is_bsp_import,
        overlay_doc=backend.overlay,
        active_objects=tuple(backend.objects.active_objects()),
        base_data=backend.base_data,
        surface_bounds=backend.surface.bounds,
        surface_bvh=backend.surface.bvh,
        analyzed_revision=int(backend.objects.overlay_revision),
        backend_token=id(backend),
    )


def analyze_vmf_bsp_rescue_snapshot(
    snapshot: VmfRescueAnalysisSnapshot,
) -> VmfBspRescueReport:
    """Analyze a frozen :class:`VmfRescueAnalysisSnapshot` completely off-main-thread (zero live backend access)."""
    base = snapshot.base_data
    overlay = snapshot.overlay_doc
    san = overlay.sanitizer_ops
    is_bsp_import = snapshot.is_bsp_import

    eff_is_bsp = (
        bool(is_bsp_import)
        if is_bsp_import is not None
        else (
            bool(base.bsp_path)
            or any(w.code == "BSP_DECOMPILE_NOTICE" for w in base.warnings)
        )
    )

    findings: list[VmfBspRescueFinding] = []

    # 1) Power-4 displacements (Source / Empires instability & VBSP limits)
    raw_power4 = int(dict(base.stats.displacement_powers).get(4, 0))
    power4_unfixed = raw_power4 if (raw_power4 > 0 and not (san is not None and san.downsample_power4_displacements)) else 0
    if power4_unfixed > 0:
        findings.append(
            VmfBspRescueFinding(
                code="power4_displacements",
                severity="error",
                count=power4_unfixed,
                title=f"{power4_unfixed} Power-4 disp(s)",
                detail=f"Downsample {power4_unfixed} Power-4 displacement(s) to Empires-safe Power-3 on export.",
            )
        )

    # 2) Banned prop models & rockcliff_cluster* $ssbump Skin 0
    active_objs = snapshot.active_objects
    banned_ids: list[str] = []
    rockcliff0_ids: list[str] = []
    for obj in active_objs:
        if obj.origin_layer == "procedural_zone" or not obj.model:
            continue
        if is_banned_prop_model_path(obj.model):
            banned_ids.append(obj.object_id)
        kv = _kv_ci(obj)
        if is_rockcliff_cluster_skin0(obj.model, kv.get("skin", "0")):
            rockcliff0_ids.append(obj.object_id)

    banned_unfixed = tuple(banned_ids) if (banned_ids and not (san is not None and san.replace_banned_props)) else ()
    if banned_unfixed:
        findings.append(
            VmfBspRescueFinding(
                code="banned_props",
                severity="error",
                count=len(banned_unfixed),
                title=f"{len(banned_unfixed)} banned prop(s)",
                detail="Enable non-destructive sanitizer replacement for audited broken Empires models.",
            )
        )

    rockcliff_unfixed = tuple(rockcliff0_ids)
    if rockcliff_unfixed:
        findings.append(
            VmfBspRescueFinding(
                code="rockcliff_skin0",
                severity="warning",
                count=len(rockcliff_unfixed),
                title=f"{len(rockcliff_unfixed)} rockcliff skin 0",
                detail="Patch broken $ssbump rockcliff_cluster* skin 0 to safe skin 2.",
            )
        )

    # 3) Decompile micro-brushes / degenerate faces (only when base loader reported them)
    raw_micro = int(base.stats.micro_brushes_skipped)
    micro_unfixed = raw_micro if (raw_micro > 0 and not (san is not None and san.filter_micro_brushes)) else 0
    if micro_unfixed > 0:
        findings.append(
            VmfBspRescueFinding(
                code="micro_brushes",
                severity="warning",
                count=micro_unfixed,
                title=f"{micro_unfixed} micro-brush(es)",
                detail="Enable decompile micro-brush sanitizer filter on export.",
            )
        )

    raw_degen = int(base.stats.degenerate_faces_skipped)
    degen_unfixed = raw_degen if (raw_degen > 0 and not (san is not None and san.filter_degenerate_faces)) else 0
    if degen_unfixed > 0:
        findings.append(
            VmfBspRescueFinding(
                code="degenerate_faces",
                severity="warning",
                count=degen_unfixed,
                title=f"{degen_unfixed} degenerate face(s)",
                detail="Enable degenerate-solid sanitizer filter on export.",
            )
        )

    # 4) Hard Source Engine Rule: env_fog_controller farz >= 49152 + Master + fogenable=1
    atm = resolve_vmf_atmosphere_from_snapshot(
        base,
        snapshot.surface_bounds,
        active_objs,
        overlay.world_overrides,
    )
    rec_farz = max(DEFAULT_SAFE_FARZ_HU, int(atm.recommended_safe_farz_hu))
    needs_farz = not atm.farz_is_safe
    if needs_farz:
        cur_farz_lbl = str(atm.farz_hu) if atm.farz_hu is not None else "unset"
        sev: BspRescueSeverity = "error" if (atm.farz_hu is None or atm.farz_hu <= 0 or atm.farz_hu < rec_farz) else "warning"
        findings.append(
            VmfBspRescueFinding(
                code="unsafe_farz",
                severity=sev,
                count=1,
                title=f"farz={cur_farz_lbl}",
                detail=f"Lock env_fog_controller to fogenable=1, Master (spawnflags=1), farz={rec_farz:,} HU.",
            )
        )

    # 5) Hard Source Engine Rule: sky_camera 1:1 unscaled world-unit fog parity
    needs_sky_sync, div16, sky_detail = _detect_sky_camera_fog_mismatch(
        base.sky_camera_fog,
        has_sky_camera=atm.has_sky_camera,
        sync_enabled=atm.sync_sky_camera_fog,
        fog_enabled=atm.fog_enabled,
        fog_color=atm.fog_color,
        fog_start_hu=atm.fog_start_hu,
        fog_end_hu=atm.fog_end_hu,
        will_enable_fog=needs_farz,
        is_bsp_import=eff_is_bsp,
    )
    if needs_sky_sync:
        findings.append(
            VmfBspRescueFinding(
                code="sky_camera_fog_mismatch",
                severity="error" if div16 else "warning",
                count=1,
                title="sky_camera 1:1 fog",
                detail=sky_detail,
            )
        )

    # 6) Stuck / floating team spawns (3D BVH Auto-Unstick to +8 HU) — shared single-pass BalanceAuditReport
    bal_report = audit_vmf_spawns_and_balance_from_snapshot(active_objs, snapshot.surface_bvh)
    obj_by_id = {o.object_id: o for o in active_objs}
    fixable_spawn_ids: list[str] = []
    for item in bal_report.spawn_items:
        if item.status not in ("stuck_in_geometry", "floating") or item.ground_z is None:
            continue
        obj = obj_by_id.get(item.object_id)
        if obj is None or obj.locked or obj.origin_layer == "procedural_zone":
            continue
        fixable_spawn_ids.append(item.object_id)
    if fixable_spawn_ids:
        findings.append(
            VmfBspRescueFinding(
                code="stuck_spawns",
                severity="error",
                count=len(fixable_spawn_ids),
                title=f"{len(fixable_spawn_ids)} stuck spawn(s)",
                detail=f"Auto-unstick {len(fixable_spawn_ids)} sunken/floating team spawn(s) to +8 HU above floor.",
            )
        )

    return VmfBspRescueReport(
        scene_name=snapshot.scene_name,
        is_bsp_import=eff_is_bsp,
        findings=tuple(findings),
        power4_count=power4_unfixed,
        banned_prop_ids=banned_unfixed,
        rockcliff_skin0_ids=rockcliff_unfixed,
        micro_brush_count=micro_unfixed,
        degenerate_face_count=degen_unfixed,
        needs_farz_fix=needs_farz,
        recommended_farz_hu=rec_farz,
        needs_sky_camera_sync=needs_sky_sync,
        stuck_spawn_ids=tuple(fixable_spawn_ids),
        balance_report=bal_report,
    )


def analyze_vmf_bsp_rescue(
    backend: "VmfOverlaySceneBackend",
    *,
    is_bsp_import: bool | None = None,
) -> VmfBspRescueReport:
    """Analyze a loaded VMF/BSP scene for decompile artifacts and Hard Source Engine Rule violations."""
    return analyze_vmf_bsp_rescue_snapshot(
        capture_vmf_rescue_snapshot(backend, is_bsp_import=is_bsp_import)
    )


def build_bsp_rescue_overlay(
    backend: "VmfOverlaySceneBackend",
    report: VmfBspRescueReport | None = None,
    *,
    lift_hu: float = 8.0,
    rockcliff_safe_skin: int = 2,
) -> tuple["VmfOverlayDocument", VmfBspRescueResult]:
    """Compose all 1-Click BSP-Rescue fixes onto a single ``VmfOverlayDocument`` (1 atomic Undo)."""
    rep = report if report is not None else analyze_vmf_bsp_rescue(backend)
    doc = backend.overlay
    if not rep.needs_repair:
        return doc, VmfBspRescueResult(applied=False)

    parts: list[str] = []

    # 1) Non-destructive BSPSource sanitizer rules (Power-4, banned props, rockcliff skin 0, micro/degen)
    existing_san = doc.sanitizer_ops or VmfSanitizerConfig()
    enable_p4 = rep.power4_count > 0
    enable_banned = bool(rep.banned_prop_ids)
    enable_rock = bool(rep.rockcliff_skin0_ids)
    enable_micro = rep.micro_brush_count > 0
    enable_degen = rep.degenerate_face_count > 0
    safe_skin = max(1, min(15, int(rockcliff_safe_skin)))

    if enable_p4 or enable_banned or enable_rock or enable_micro or enable_degen:
        merged_san = replace(
            existing_san,
            downsample_power4_displacements=existing_san.downsample_power4_displacements or enable_p4,
            replace_banned_props=existing_san.replace_banned_props or enable_banned,
            banned_prop_action="replace" if enable_banned else existing_san.banned_prop_action,
            patch_rockcliff_skin0=existing_san.patch_rockcliff_skin0 or enable_rock,
            rockcliff_safe_skin=safe_skin if enable_rock else existing_san.rockcliff_safe_skin,
            filter_micro_brushes=existing_san.filter_micro_brushes or enable_micro,
            filter_degenerate_faces=existing_san.filter_degenerate_faces or enable_degen,
        )
        doc = doc.with_sanitizer_ops(merged_san)
        if enable_p4:
            parts.append(f"Power-4→Power-3 ({rep.power4_count})")
        if enable_banned:
            parts.append(f"Banned props→safe ({len(rep.banned_prop_ids)})")
        if enable_micro:
            parts.append(f"Micro-brushes filter ({rep.micro_brush_count})")
        if enable_degen:
            parts.append(f"Degenerate-face filter ({rep.degenerate_face_count})")

    # 2) Direct overlay KV skin patch for rockcliff_cluster* skin 0 so preview + active objects update live
    rock_fixed = 0
    if rep.rockcliff_skin0_ids:
        skin_str = str(safe_skin)
        added_by_id = {e.entity_id: e for e in doc.added_entities}
        for oid in rep.rockcliff_skin0_ids:
            obj = backend.objects.get(oid)
            if obj is None or obj.origin_layer == "procedural_zone" or obj.locked:
                continue
            if obj.hammer_id is not None:
                doc = doc.with_entity_set_kv(obj.hammer_id, {"skin": skin_str})
                rock_fixed += 1
            elif obj.object_id in added_by_id:
                ent = added_by_id[obj.object_id]
                merged_kv = dict(ent.keyvalues)
                merged_kv["skin"] = skin_str
                updated = replace(ent, keyvalues=tuple(sorted(merged_kv.items())))
                added_by_id[obj.object_id] = updated
                doc = doc.with_added_entity(updated)
                rock_fixed += 1
        if rock_fixed > 0:
            parts.append(f"rockcliff skin 0→{safe_skin} ({rock_fixed})")

    # 3) Hard Source Engine Rule: farz >= 49152 + Master + fogenable=1 + 1:1 unscaled sky_camera fog
    farz_set: int | None = None
    sky_synced = False
    if rep.needs_sky_camera_sync:
        world_ov = build_sync_sky_camera_fog_override(backend)
        doc = doc.with_world_overrides(world_ov)
        farz_set = world_ov.farz
        sky_synced = True
        if rep.needs_farz_fix and farz_set is not None:
            parts.append(f"farz={farz_set:,} HU (Master)")
        parts.append("sky_camera 1:1 fog sync")
    elif rep.needs_farz_fix:
        world_ov = build_safe_farz_override(backend)
        doc = doc.with_world_overrides(world_ov)
        farz_set = world_ov.farz
        if farz_set is not None:
            parts.append(f"farz={farz_set:,} HU (Master)")

    # 4) Auto-Unstick sunken/floating team spawns to +lift_hu (+8 HU) above 3D BVH floor
    spawns_unstuck = 0
    if rep.stuck_spawn_ids:
        doc, spawns_unstuck = build_unstick_spawns_overlay(
            backend,
            rep.balance_report,
            lift_hu=lift_hu,
            base_overlay=doc,
        )
        if spawns_unstuck > 0:
            parts.append(f"Unstuck {spawns_unstuck} spawn(s) (+{lift_hu:g} HU)")

    applied = doc != backend.overlay
    return (
        doc,
        VmfBspRescueResult(
            applied=applied,
            enabled_power4_sanitizer=enable_p4,
            enabled_banned_prop_sanitizer=enable_banned,
            enabled_micro_brush_sanitizer=enable_micro,
            enabled_degenerate_face_sanitizer=enable_degen,
            banned_prop_count=len(rep.banned_prop_ids),
            rockcliff_skin0_fixed=rock_fixed,
            farz_set_hu=farz_set,
            sky_camera_fog_synced=sky_synced,
            spawns_unstuck=spawns_unstuck,
            summary_parts=tuple(parts),
        ),
    )


def apply_bsp_rescue(
    backend: "VmfOverlaySceneBackend",
    report: VmfBspRescueReport | None = None,
    *,
    lift_hu: float = 8.0,
    rockcliff_safe_skin: int = 2,
    record_history: bool = True,
) -> VmfBspRescueResult:
    """Apply all 1-Click BSP-Rescue fixes to ``backend`` in ONE atomic Undo step."""
    doc, result = build_bsp_rescue_overlay(
        backend,
        report,
        lift_hu=lift_hu,
        rockcliff_safe_skin=rockcliff_safe_skin,
    )
    if result.applied and doc != backend.overlay:
        backend.apply_overlay(doc, record_history=record_history)
    return result


__all__ = [
    "BspRescueSeverity",
    "VmfBspRescueFinding",
    "VmfBspRescueReport",
    "VmfBspRescueResult",
    "VmfRescueAnalysisSnapshot",
    "analyze_vmf_bsp_rescue",
    "analyze_vmf_bsp_rescue_snapshot",
    "apply_bsp_rescue",
    "build_bsp_rescue_overlay",
    "capture_vmf_rescue_snapshot",
]
