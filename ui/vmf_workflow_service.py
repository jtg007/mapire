"""Qt-free headless orchestration service for VMF 6 Visgroups, Structures/Instances, Sanitizer & Rebase.

Stays 100% free of Qt, widgets, and OpenGL (registered in ``ALLOWED_HEADLESS_UI_MODULES``) while
routing every disk-reading sanitizer dry-run and sub-VMF inspection through immutable worker
snapshots executed off the Qt main thread by :class:`ui.vmf_io_worker.VmfSceneIoWorker`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event
from typing import Any, Iterable, Literal, Mapping, Sequence

from core.app_paths import user_cache_dir
from core.scene import (
    VmfBalanceAuditReport,
    VmfBrushStructure,
    VmfBspRescueReport,
    VmfBspRescueResult,
    VmfPrefabInstance,
    VmfQuickHideState,
    VmfRebaseApplyResult,
    VmfRebasePlan,
    VmfRescueAnalysisSnapshot,
    VmfSanitizerConfig,
    VmfSanitizerDryRunReport,
    VmfSelectionRef,
    VmfStructureKind,
    analyze_vmf_bsp_rescue_snapshot,
    apply_bsp_rescue,
    apply_vmf_rebase,
    capture_vmf_rescue_snapshot,
    extract_vmf_instances,
    extract_vmf_structures,
    next_vmf_instance_id,
    next_vmf_structure_id,
    normalize_instance_vmf_path,
    normalize_vmf_structure_kind,
    plan_vmf_rebase,
    recommend_default_sanitizer_config,
    sample_grounded_origin,
    upsert_vmf_instance,
    upsert_vmf_structure,
)
from source.vmf_scene_io_service import (
    BspSceneImportRequest,
    VmfInstanceInspectRequest,
    VmfSanitizerDryRunRequest,
    VmfSceneIoService,
    VmfSceneLoadResult,
)

from .editor_session import EditorSession
from .scene_controller import SceneController


@dataclass(frozen=True)
class BspSceneImportSnapshot:
    """Immutable worker snapshot for off-main-thread BSP → VMF decompile + non-destructive load."""

    job_id: int
    request: BspSceneImportRequest
    service: VmfSceneIoService
    expected_revision_token: tuple[object, ...]
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> VmfSceneLoadResult:
        return self.service.import_bsp_scene(self.request)


@dataclass(frozen=True)
class VmfSanitizerDryRunSnapshot:
    """Immutable worker snapshot for off-main-thread BSPSource-Decompile-Sanitizer dry-run."""

    job_id: int
    request: VmfSanitizerDryRunRequest
    service: VmfSceneIoService
    expected_backend_id: int
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> VmfSanitizerDryRunReport:
        return self.service.run_sanitizer_dry_run(self.request)


@dataclass(frozen=True)
class VmfBspRescueCheckSnapshot:
    """Immutable worker snapshot for off-main-thread BSP-Rescue & Empires Hard-Rule check.

    Holds ONLY the frozen pure-core :class:`VmfRescueAnalysisSnapshot` — never the live mutable
    ``VmfOverlaySceneBackend`` — along with ``analyzed_revision`` and ``expected_backend_id``
    (``backend_token``) so stale worker completions can never overwrite newer UI state.
    """

    job_id: int
    analysis_snapshot: VmfRescueAnalysisSnapshot
    expected_backend_id: int
    analyzed_revision: int
    silent: bool = True
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    @property
    def backend_token(self) -> int:
        return self.expected_backend_id

    def execute(self) -> VmfBspRescueReport:
        return analyze_vmf_bsp_rescue_snapshot(self.analysis_snapshot)


@dataclass(frozen=True)
class VmfInstanceInspectSnapshot:
    """Immutable worker snapshot for off-main-thread external ``func_instance`` VMF inspection."""

    job_id: int
    request: VmfInstanceInspectRequest
    service: VmfSceneIoService
    expected_backend_id: int
    target_instance_id: str | None = None
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self):
        return self.service.inspect_instance_vmf(self.request)


class VmfWorkflowService:
    """Qt-free headless facade for VMF 6a–6d Visgroups, Structures/Instances, Sanitizer & Rebase."""

    def __init__(
        self,
        session: EditorSession,
        vmf_io_service: VmfSceneIoService,
        *,
        get_mirror_axis: Any = None,
    ) -> None:
        self._session = session
        self._vmf_io = vmf_io_service
        self._get_mirror_axis = get_mirror_axis
        self._active_structure_kind: VmfStructureKind = "bunker"
        self._active_structure_yaw_deg: float = 0.0
        self._last_sanitizer_report: VmfSanitizerDryRunReport | None = None
        self._last_rebase_plan: VmfRebasePlan | None = None
        self._last_bsp_rescue_report: VmfBspRescueReport | None = None
        self._last_bsp_rescue_overlay_rev: int = -1
        self._last_bsp_rescue_backend_id: int = 0
        self._last_bsp_rescue_is_bsp: bool | None = None
        self._bsp_rescue_tracking_backend_id: int = 0

    @property
    def scene_controller(self) -> SceneController:
        return self._session.scene_controller

    @property
    def selected_structure_id(self) -> str | None:
        for ref in self.scene_controller.selected_refs:
            if ref.kind == "structure":
                return ref.item_id
        return None

    def select_structure(self, structure_id: str | None) -> None:
        if structure_id is not None:
            self.scene_controller.select_ref(VmfSelectionRef("structure", str(structure_id)))
            return
        cur = self.scene_controller.selected_refs
        if any(r.kind == "structure" for r in cur):
            self.scene_controller.select_refs([r for r in cur if r.kind != "structure"])

    @property
    def selected_instance_id(self) -> str | None:
        for ref in self.scene_controller.selected_refs:
            if ref.kind == "instance":
                return ref.item_id
        return None

    def select_instance(self, instance_id: str | None) -> None:
        if instance_id is not None:
            self.scene_controller.select_ref(VmfSelectionRef("instance", str(instance_id)))
            return
        cur = self.scene_controller.selected_refs
        if any(r.kind == "instance" for r in cur):
            self.scene_controller.select_refs([r for r in cur if r.kind != "instance"])

    @property
    def active_structure_kind(self) -> VmfStructureKind:
        return self._active_structure_kind

    def set_active_structure_kind(self, kind: str) -> None:
        self._active_structure_kind = normalize_vmf_structure_kind(kind)

    @property
    def active_structure_yaw_deg(self) -> float:
        return self._active_structure_yaw_deg

    def set_active_structure_yaw_deg(self, yaw: float) -> None:
        self._active_structure_yaw_deg = float(yaw) % 360.0

    @property
    def last_sanitizer_report(self) -> VmfSanitizerDryRunReport | None:
        return self._last_sanitizer_report

    def set_last_sanitizer_report(self, report: VmfSanitizerDryRunReport | None) -> None:
        self._last_sanitizer_report = report

    @property
    def last_rebase_plan(self) -> VmfRebasePlan | None:
        return self._last_rebase_plan

    @property
    def last_bsp_rescue_report(self) -> VmfBspRescueReport | None:
        return self._last_bsp_rescue_report

    @property
    def last_bsp_rescue_overlay_rev(self) -> int:
        return self._last_bsp_rescue_overlay_rev

    @property
    def last_bsp_rescue_backend_id(self) -> int:
        return self._last_bsp_rescue_backend_id

    @property
    def last_bsp_rescue_is_bsp(self) -> bool | None:
        return self._last_bsp_rescue_is_bsp

    def is_bsp_rescue_tracked_for(self, backend_id: int) -> bool:
        return self._bsp_rescue_tracking_backend_id == int(backend_id) and int(backend_id) != 0

    def cached_balance_report_for(
        self,
        backend_id: int,
        overlay_revision: int,
    ) -> VmfBalanceAuditReport | None:
        """Return the shared BalanceAuditReport computed by BSP-Rescue if revision & backend match."""
        rep = self._last_bsp_rescue_report
        if (
            rep is not None
            and rep.balance_report is not None
            and self._last_bsp_rescue_backend_id == int(backend_id)
            and self._last_bsp_rescue_overlay_rev == int(overlay_revision)
        ):
            return rep.balance_report
        return None

    def set_last_bsp_rescue_report(
        self,
        report: VmfBspRescueReport | None,
        *,
        overlay_revision: int | None = None,
        backend_id: int | None = None,
    ) -> None:
        self._last_bsp_rescue_report = report
        if report is None:
            self._last_bsp_rescue_overlay_rev = -1
            self._last_bsp_rescue_backend_id = 0
            return
        self._last_bsp_rescue_is_bsp = bool(report.is_bsp_import)
        if backend_id is not None:
            self._last_bsp_rescue_backend_id = int(backend_id)
            self._bsp_rescue_tracking_backend_id = int(backend_id)
        else:
            be = self.scene_controller.vmf_backend
            bid = id(be) if be is not None else 0
            self._last_bsp_rescue_backend_id = bid
            if bid:
                self._bsp_rescue_tracking_backend_id = bid
        if overlay_revision is not None:
            self._last_bsp_rescue_overlay_rev = int(overlay_revision)
        else:
            be = self.scene_controller.vmf_backend
            self._last_bsp_rescue_overlay_rev = int(be.objects.overlay_revision) if be is not None else -1

    def clear_transient_state(self) -> None:
        self._last_sanitizer_report = None
        self._last_rebase_plan = None
        self._last_bsp_rescue_report = None
        self._last_bsp_rescue_overlay_rev = -1
        self._last_bsp_rescue_backend_id = 0
        self._last_bsp_rescue_is_bsp = None
        self._bsp_rescue_tracking_backend_id = 0

    # ------------------------------------------------------------------ 6a: Base-VMF Visgroups

    @property
    def hidden_visgroup_ids(self) -> frozenset[int]:
        be = self.scene_controller.vmf_backend
        return be.hidden_visgroup_ids if be is not None else frozenset()

    @property
    def isolated_visgroup_id(self) -> int | None:
        be = self.scene_controller.vmf_backend
        return be.isolated_visgroup_id if be is not None else None

    def set_visgroup_filter(
        self,
        *,
        hidden_ids: Iterable[int] = (),
        isolated_id: int | None = None,
    ) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        changed = be.set_visgroup_filter(hidden_ids=hidden_ids, isolated_id=isolated_id)
        if changed:
            self.scene_controller.notify_vmf_view_changed()
        return changed

    def reset_visgroup_filter(self) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        changed = be.reset_visgroup_filter()
        if changed:
            self.scene_controller.notify_vmf_view_changed()
        return changed

    # ------------------------------------------------------------------ Etappe 3: Hammer++ Quick-Hide (H / Shift+H / Alt+H)

    @property
    def quick_hide_state(self) -> VmfQuickHideState:
        be = self.scene_controller.vmf_backend
        return be.quick_hide_state if be is not None else VmfQuickHideState()

    @property
    def quick_hide_active(self) -> bool:
        be = self.scene_controller.vmf_backend
        return bool(be.quick_hide_active) if be is not None else False

    def quick_hide_selection(self, *, side_ids: Sequence[int] = ()) -> tuple[bool, str]:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False, ""
        sel_refs = tuple(self.scene_controller.selected_refs)
        target_sides = () if sel_refs else tuple(int(s) for s in side_ids if int(s) >= 0)
        if not sel_refs and not target_sides:
            return False, "Quick-Hide (H): Select an object or point at a solid first."
        changed = be.quick_hide(refs=sel_refs, side_ids=target_sides)
        if not changed:
            return False, ""
        if sel_refs:
            self.scene_controller.select_ref(None)
        self.scene_controller.notify_vmf_view_changed()
        if sel_refs:
            msg = f"Quick-Hidden {len(sel_refs)} object(s) — Alt+H to show all (view-only)."
        else:
            msg = "Quick-Hidden brush solid — Alt+H to show all (view-only)."
        return True, msg

    def quick_isolate_selection(self, *, side_ids: Sequence[int] = ()) -> tuple[bool, str]:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False, ""
        sel_refs = tuple(self.scene_controller.selected_refs)
        target_sides = () if sel_refs else tuple(int(s) for s in side_ids if int(s) >= 0)
        if not sel_refs and not target_sides:
            return False, "Isolate (Shift+H): Select an object or point at a solid first."
        changed = be.quick_isolate(refs=sel_refs, side_ids=target_sides)
        if not changed:
            return False, ""
        self.scene_controller.notify_vmf_view_changed()
        if sel_refs:
            msg = f"Isolated {len(sel_refs)} object(s) — Alt+H to show all (view-only)."
        else:
            msg = "Isolated brush solid — Alt+H to show all (view-only)."
        return True, msg

    def quick_unhide_all(self) -> tuple[bool, str]:
        be = self.scene_controller.vmf_backend
        if be is None or not be.quick_hide_active:
            return False, ""
        changed = be.quick_unhide_all()
        if not changed:
            return False, ""
        self.scene_controller.notify_vmf_view_changed()
        return True, "Revealed all Quick-Hidden entities and solids (Alt+H)."

    # ------------------------------------------------------------------ 6b: Structures (func_detail) & func_instance

    def structures(self) -> tuple[VmfBrushStructure, ...]:
        be = self.scene_controller.vmf_backend
        return extract_vmf_structures(be.overlay) if be is not None else ()

    def instances(self) -> tuple[VmfPrefabInstance, ...]:
        be = self.scene_controller.vmf_backend
        return extract_vmf_instances(be.overlay) if be is not None else ()

    def place_structure(
        self,
        kind: str,
        x: float,
        y: float,
        *,
        z: float | None = None,
        yaw_degrees: float | None = None,
        length_hu: float = 0.0,
        width_hu: float = 0.0,
        height_hu: float = 0.0,
        z_offset_hu: float = 0.0,
        faction: str | None = None,
        material_override: str = "",
        include_accent_props: bool = True,
        label: str = "",
    ) -> VmfBrushStructure | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        origin = (
            (float(x), float(y), float(z))
            if z is not None
            else sample_grounded_origin(be.surface, x, y, fallback_z=be.surface.bounds.min_z)
        )
        sid = next_vmf_structure_id(be.overlay)
        norm_kind = normalize_vmf_structure_kind(kind)
        yaw = self._active_structure_yaw_deg if yaw_degrees is None else float(yaw_degrees) % 360.0
        st = VmfBrushStructure(
            structure_id=sid,
            kind=norm_kind,
            origin=origin,
            yaw_degrees=yaw,
            length_hu=length_hu,
            width_hu=width_hu,
            height_hu=height_hu,
            z_offset_hu=z_offset_hu,
            faction=faction,
            material_override=material_override,
            include_accent_props=include_accent_props,
            label=label,
        )
        nxt = upsert_vmf_structure(be.overlay, st)
        axis = self._get_mirror_axis() if callable(self._get_mirror_axis) else None
        if axis is not None and axis.enabled:
            from core.scene import append_mirrored_structure_to_doc

            nxt, _partner = append_mirrored_structure_to_doc(nxt, be.surface, st, axis)
        be.apply_overlay(nxt, record_history=True)
        self.select_structure(st.structure_id)
        self.scene_controller.notify_vmf_overlay_mutated()
        return st

    def update_structure(self, updated: VmfBrushStructure) -> VmfBrushStructure | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        nxt = upsert_vmf_structure(be.overlay, updated)
        if nxt == be.overlay:
            return updated
        be.apply_overlay(nxt, record_history=True)
        self.select_structure(updated.structure_id)
        self.scene_controller.notify_vmf_overlay_mutated()
        return updated

    def delete_structures(self, structure_ids: Sequence[str]) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None or not structure_ids:
            return False
        from core.scene import delete_vmf_selection_refs, expand_vmf_refs_with_mirror_partners

        axis = self._get_mirror_axis() if callable(self._get_mirror_axis) else None
        refs = tuple(VmfSelectionRef("structure", str(sid)) for sid in structure_ids)
        expanded = expand_vmf_refs_with_mirror_partners(be, refs, axis)
        if delete_vmf_selection_refs(be, expanded, record_history=True) <= 0:
            return False
        self.scene_controller._prune_selection()
        self.scene_controller.notify_vmf_overlay_mutated()
        return True

    def place_instance(
        self,
        file: str,
        x: float,
        y: float,
        *,
        z: float | None = None,
        angles: tuple[float, float, float] = (0.0, 0.0, 0.0),
        fixup_style: int = 0,
        targetname: str = "",
        replace_params: Sequence[tuple[str, str]] = (),
        bounds_half_extents: tuple[float, float, float] = (96.0, 96.0, 96.0),
        label: str = "",
    ) -> VmfPrefabInstance | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        origin = (
            (float(x), float(y), float(z))
            if z is not None
            else sample_grounded_origin(be.surface, x, y, fallback_z=be.surface.bounds.min_z)
        )
        iid = next_vmf_instance_id(be.overlay)
        norm_file = normalize_instance_vmf_path(file, source_vmf_path=be.base_data.source_vmf_path or None)
        inst = VmfPrefabInstance(
            instance_id=iid,
            file=norm_file,
            origin=origin,
            angles=angles,
            fixup_style=fixup_style,
            targetname=targetname,
            replace_params=tuple(replace_params),
            bounds_half_extents=bounds_half_extents,
            label=label,
        )
        nxt = upsert_vmf_instance(be.overlay, inst)
        axis = self._get_mirror_axis() if callable(self._get_mirror_axis) else None
        if axis is not None and axis.enabled:
            from core.scene import append_mirrored_instance_to_doc

            nxt, _partner = append_mirrored_instance_to_doc(nxt, be.surface, inst, axis)
        be.apply_overlay(nxt, record_history=True)
        self.select_instance(inst.instance_id)
        self.scene_controller.notify_vmf_overlay_mutated()
        return inst

    def update_instance(self, updated: VmfPrefabInstance) -> VmfPrefabInstance | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        norm_file = normalize_instance_vmf_path(updated.file, source_vmf_path=be.base_data.source_vmf_path or None)
        inst = replace(updated, file=norm_file)
        nxt = upsert_vmf_instance(be.overlay, inst)
        if nxt == be.overlay:
            return inst
        be.apply_overlay(nxt, record_history=True)
        self.select_instance(inst.instance_id)
        self.scene_controller.notify_vmf_overlay_mutated()
        return inst

    def delete_instances(self, instance_ids: Sequence[str]) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None or not instance_ids:
            return False
        from core.scene import delete_vmf_selection_refs, expand_vmf_refs_with_mirror_partners

        axis = self._get_mirror_axis() if callable(self._get_mirror_axis) else None
        refs = tuple(VmfSelectionRef("instance", str(iid)) for iid in instance_ids)
        expanded = expand_vmf_refs_with_mirror_partners(be, refs, axis)
        if delete_vmf_selection_refs(be, expanded, record_history=True) <= 0:
            return False
        self.scene_controller._prune_selection()
        self.scene_controller.notify_vmf_overlay_mutated()
        return True

    def capture_instance_inspect_snapshot(
        self,
        instance_vmf_path: str | Path,
        *,
        job_id: int,
        target_instance_id: str | None = None,
        cancel_event: Event | None = None,
    ) -> VmfInstanceInspectSnapshot:
        be = self.scene_controller.vmf_backend
        if be is None:
            raise ValueError("No VMF scene is currently open.")
        req = VmfInstanceInspectRequest(instance_vmf_path=Path(instance_vmf_path))
        return VmfInstanceInspectSnapshot(
            job_id=int(job_id),
            request=req,
            service=self._vmf_io,
            expected_backend_id=id(be),
            target_instance_id=target_instance_id,
            cancel_event=cancel_event if cancel_event is not None else Event(),
        )

    # ------------------------------------------------------------------ 6c: BSPSource-Decompile-Sanitizer

    def current_sanitizer_config(self) -> VmfSanitizerConfig | None:
        be = self.scene_controller.vmf_backend
        return be.overlay.sanitizer_ops if be is not None else None

    def recommended_sanitizer_config(self) -> VmfSanitizerConfig:
        be = self.scene_controller.vmf_backend
        if be is None:
            return VmfSanitizerConfig()
        if be.overlay.sanitizer_ops is not None:
            return be.overlay.sanitizer_ops
        return recommend_default_sanitizer_config(be)

    def capture_sanitizer_dry_run_snapshot(
        self,
        config: VmfSanitizerConfig,
        *,
        job_id: int,
        cancel_event: Event | None = None,
    ) -> VmfSanitizerDryRunSnapshot:
        be = self.scene_controller.vmf_backend
        if be is None:
            raise ValueError("No VMF scene is currently open.")
        req = VmfSanitizerDryRunRequest(backend=be, config=config)
        return VmfSanitizerDryRunSnapshot(
            job_id=int(job_id),
            request=req,
            service=self._vmf_io,
            expected_backend_id=id(be),
            cancel_event=cancel_event if cancel_event is not None else Event(),
        )

    def apply_sanitizer_config(
        self,
        config: VmfSanitizerConfig | None,
        *,
        snap_targets: Sequence[tuple[int, float]] | None = None,
    ) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        eff_cfg = config
        if eff_cfg is not None and snap_targets is not None and eff_cfg.snap_floating_buried_props:
            eff_cfg = replace(eff_cfg, snap_targets=tuple(snap_targets))
        nxt = be.overlay.with_sanitizer_ops(eff_cfg)
        if nxt == be.overlay:
            return False
        be.apply_overlay(nxt, record_history=True)
        self.scene_controller.notify_vmf_overlay_mutated()
        return True

    def clear_sanitizer_config(self) -> bool:
        return self.apply_sanitizer_config(None)

    # ------------------------------------------------------------------ Etappe 3: 1-Click BSP-Rescue

    def capture_bsp_rescue_check_snapshot(
        self,
        *,
        job_id: int,
        is_bsp_import: bool | None = None,
        silent: bool = True,
        cancel_event: Event | None = None,
    ) -> VmfBspRescueCheckSnapshot:
        be = self.scene_controller.vmf_backend
        if be is None:
            raise ValueError("No VMF scene is currently open.")
        eff_bsp = is_bsp_import if is_bsp_import is not None else self._last_bsp_rescue_is_bsp
        if eff_bsp is not None:
            self._last_bsp_rescue_is_bsp = bool(eff_bsp)
        self._bsp_rescue_tracking_backend_id = id(be)
        frozen = capture_vmf_rescue_snapshot(be, is_bsp_import=eff_bsp)
        return VmfBspRescueCheckSnapshot(
            job_id=int(job_id),
            analysis_snapshot=frozen,
            expected_backend_id=frozen.backend_token,
            analyzed_revision=frozen.analyzed_revision,
            silent=bool(silent),
            cancel_event=cancel_event if cancel_event is not None else Event(),
        )

    def apply_bsp_rescue(
        self,
        report: VmfBspRescueReport | None = None,
        *,
        lift_hu: float = 8.0,
    ) -> VmfBspRescueResult:
        be = self.scene_controller.vmf_backend
        if be is None:
            return VmfBspRescueResult(applied=False)
        prev_is_bsp = (
            report.is_bsp_import
            if report is not None
            else (
                self._last_bsp_rescue_report.is_bsp_import
                if self._last_bsp_rescue_report is not None
                else self._last_bsp_rescue_is_bsp
            )
        )
        if prev_is_bsp is not None:
            self._last_bsp_rescue_is_bsp = bool(prev_is_bsp)
        self._bsp_rescue_tracking_backend_id = id(be)
        cached_matches = (
            self._last_bsp_rescue_report is not None
            and self._last_bsp_rescue_backend_id == id(be)
            and self._last_bsp_rescue_overlay_rev == int(be.objects.overlay_revision)
        )
        use_report = report if report is not None else (self._last_bsp_rescue_report if cached_matches else None)
        res = apply_bsp_rescue(be, use_report, lift_hu=lift_hu, record_history=True)
        if res.applied:
            # Invalidate stale pre-repair report so async follow-up re-analyzes off-main-thread
            self.set_last_bsp_rescue_report(None)
            self.scene_controller.notify_vmf_overlay_mutated()
        return res

    # ------------------------------------------------------------------ 6d: Hammer++ Smart Rebase

    def needs_rebase(self) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        rec = be.reconciliation
        return (not rec.sha256_matches) or bool(rec.conflicts)

    def plan_rebase(
        self,
        *,
        search_radius_hu: float = 32.0,
        require_classname_match: bool = True,
        require_model_match: bool = False,
    ) -> VmfRebasePlan | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        plan = plan_vmf_rebase(
            be.overlay,
            be.base_data.objects,
            base_sha256=be.base_data.source_vmf_sha256,
            search_radius_hu=search_radius_hu,
            require_classname_match=require_classname_match,
            require_model_match=require_model_match,
        )
        self._last_rebase_plan = plan
        return plan

    def apply_rebase(
        self,
        decisions: Mapping[int, int | Literal["discard", "keep"]],
        *,
        update_sha256: bool = True,
    ) -> VmfRebaseApplyResult | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        updated_doc, result = apply_vmf_rebase(
            be.overlay,
            decisions,
            base_objects=be.base_data.objects,
            new_sha256=be.base_data.source_vmf_sha256,
            update_sha256=update_sha256,
        )
        id_map: dict[str, str] = {}
        for old_hid, new_hid in result.remapped_hammer_ids:
            new_obj = be.base_object_by_hammer_id(int(new_hid))
            new_oid = new_obj.object_id if new_obj is not None else f"vmf:{int(new_hid)}"
            id_map[f"vmf:{int(old_hid)}"] = new_oid
            id_map[f"ent_{int(old_hid)}"] = new_oid
        drop_ids = frozenset(
            oid
            for old_hid in result.discarded_hammer_ids
            for oid in (f"vmf:{int(old_hid)}", f"ent_{int(old_hid)}")
        )
        qh_changed = False
        sel_changed = False
        if updated_doc != be.overlay:
            be.apply_overlay(updated_doc, record_history=True)
            qh_changed = be.remap_quick_hide_after_rebase(id_map, drop_ids)
            sel_changed = self.scene_controller.remap_and_prune_selection_after_rebase(id_map, drop_ids)
            self.scene_controller.notify_vmf_overlay_mutated()
        else:
            qh_changed = be.remap_quick_hide_after_rebase(id_map, drop_ids) or be.prune_quick_hide()
            sel_changed = self.scene_controller.remap_and_prune_selection_after_rebase(id_map, drop_ids)
            if qh_changed or sel_changed:
                self.scene_controller.notify_vmf_view_changed()
        return result

    # ------------------------------------------------------------------ BSP → VMF Non-Destructive Import

    def suggest_bsp_output_vmf_path(self, bsp_path: str | Path) -> Path:
        """Choose a safe, deterministic default output ``.vmf`` path for importing *bsp_path*."""
        src = Path(bsp_path)
        proj_dir = self._session.project_dir
        if proj_dir is not None and proj_dir.is_dir():
            return proj_dir / f"{src.stem}_decompiled.vmf"
        game_dir = self._session.game_dir
        if game_dir is not None:
            try:
                src.resolve().relative_to(game_dir.resolve())
                return user_cache_dir("mapire") / "bsp_imports" / src.stem / f"{src.stem}_decompiled.vmf"
            except (OSError, ValueError):
                pass
        return src.parent / f"{src.stem}_decompiled.vmf"

    def capture_bsp_import(
        self,
        bsp_path: str | Path,
        *,
        job_id: int,
        output_vmf_path: str | Path | None = None,
        use_disk_cache: bool = True,
        fix_cubemap_textures: bool = True,
        restore_tool_materials: bool = True,
        separate_func_detail: bool = True,
        merge_touching_func_detail: bool = True,
        include_displacements: bool = True,
        include_static_props: bool = True,
        include_overlays: bool = True,
        include_cubemaps: bool = True,
        include_areaportals_and_occluders: bool = True,
        extract_pakfile_assets: bool = True,
        cancel_event: Event | None = None,
    ) -> BspSceneImportSnapshot:
        """Capture an immutable off-main-thread BSP import snapshot for ``VmfSceneIoWorker``."""
        src = Path(bsp_path)
        target_vmf = Path(output_vmf_path) if output_vmf_path is not None else self.suggest_bsp_output_vmf_path(src)
        req = BspSceneImportRequest(
            bsp_path=src,
            output_vmf_path=target_vmf,
            game_dir=self._session.game_dir,
            use_disk_cache=use_disk_cache,
            load_sidecar=True,
            build_preview_package=True,
            max_preview_texture_px=512,
            fix_cubemap_textures=fix_cubemap_textures,
            restore_tool_materials=restore_tool_materials,
            separate_func_detail=separate_func_detail,
            merge_touching_func_detail=merge_touching_func_detail,
            include_displacements=include_displacements,
            include_static_props=include_static_props,
            include_overlays=include_overlays,
            include_cubemaps=include_cubemaps,
            include_areaportals_and_occluders=include_areaportals_and_occluders,
            extract_pakfile_assets=extract_pakfile_assets,
        )
        return BspSceneImportSnapshot(
            job_id=int(job_id),
            request=req,
            service=self._vmf_io,
            expected_revision_token=self._session.active_revision_token,
            cancel_event=cancel_event if cancel_event is not None else Event(),
        )


__all__ = [
    "BspSceneImportSnapshot",
    "VmfBspRescueCheckSnapshot",
    "VmfInstanceInspectSnapshot",
    "VmfSanitizerDryRunSnapshot",
    "VmfWorkflowService",
]
