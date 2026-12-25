"""Stateless Qt Studio controller & Live-MCP ops for Etappe 4b Guardians (VIS, Areaportal, Leak, Gauge).

Pure Qt view controller — zero ``source.*``, ``tools.*``, ``srctools``, or ``mapire_native``
imports, zero QTimers, zero polling loops. Coordinates:
- ``Check`` tab :class:`StudioGuardiansCard` (both Procedural and VMF modes)
- ``BrushToolOptionsStrip`` quick Vehicle Clearance Gauge toggle
- ``Ctrl+K`` Command Palette guardian actions
- Live Studio TCP Bridge ``run_studio_guardians`` handler
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Sequence

from core.agent_guardians import (
    parse_guardian_tool_kwargs,
    run_studio_guardians_for_procedural,
    run_studio_guardians_for_vmf,
)
from core.live_leak_radar import (
    LiveLeakRadarReport,
    scan_live_leaks_for_procedural,
    scan_live_leaks_for_vmf,
)
from core.tracktrain_builder import (
    scan_tracktrain_and_parenting_for_procedural,
    scan_tracktrain_and_parenting_for_vmf,
)
from core.vis_and_portal_guardian import (
    build_fix_vis_splitters_procedural,
    build_fix_vis_splitters_vmf,
    scan_areaportal_seals_for_procedural,
    scan_areaportal_seals_for_vmf,
    scan_vis_splitters_for_procedural,
    scan_vis_splitters_for_vmf,
)

from .map_overlay import VIEW_3D

if TYPE_CHECKING:
    from .main_window import MainWindow


def _guardian_cards(window: MainWindow) -> tuple[Any, ...]:
    cards: list[Any] = []
    pc = getattr(getattr(window, "procedural_check_tab", None), "guardians_card", None)
    if pc is not None:
        cards.append(pc)
    vc = getattr(getattr(getattr(window, "vmf_inspector_panel", None), "check_tab", None), "guardians_card", None)
    if vc is not None:
        cards.append(vc)
    return tuple(cards)


def _sync_all_gauge_toggles(
    window: MainWindow,
    *,
    enabled: bool,
    vehicle_id: str,
    build_check: str | None = None,
) -> None:
    for card in _guardian_cards(window):
        card.sync_gauge_controls(enabled=enabled, vehicle_id=vehicle_id, build_check=build_check)
    vp = getattr(window, "_viewport_3d", None)
    if vp is not None:
        bstrip = getattr(getattr(vp, "tool_options_bar", None), "brush_options_strip", None)
        if bstrip is not None and hasattr(bstrip, "set_clearance_gauge_active"):
            bstrip.set_clearance_gauge_active(enabled, vehicle_id=vehicle_id)
    ed = getattr(window, "map_editor", None)
    if ed is not None:
        bstrip2 = getattr(getattr(ed, "tool_options_bar", None), "brush_options_strip", None)
        if bstrip2 is not None and hasattr(bstrip2, "set_clearance_gauge_active"):
            bstrip2.set_clearance_gauge_active(enabled, vehicle_id=vehicle_id)


def wire_studio_guardians_signals(window: MainWindow) -> None:
    """Connect Check-tab Guardian cards (Procedural & VMF) to stateless Studio ops."""
    for card in _guardian_cards(window):
        card.scan_requested.connect(lambda: run_studio_guardians_scan_ui(window, show_overlays=True))
        card.fix_vis_splitters_requested.connect(lambda: fix_vis_splitters_ui(window, target_ids="all_flagged"))
        card.jump_to_finding_requested.connect(
            lambda x, y, z, lbl: jump_to_guardian_point_ui(window, x, y, z, lbl)
        )
        card.clearance_gauge_toggled.connect(lambda en: toggle_clearance_gauge_ui(window, enabled=en))
        card.clearance_vehicle_changed.connect(lambda vid: toggle_clearance_gauge_ui(window, vehicle_id=vid))
        card.clearance_build_check_changed.connect(
            lambda bld: toggle_clearance_gauge_ui(window, build_check=bld)
        )


def jump_to_guardian_point_ui(
    window: MainWindow,
    x: float,
    y: float,
    z: float,
    label: str = "Guardian finding",
) -> bool:
    """Focus 2D and 3D Studio cameras smoothly onto a guardian finding coordinate."""
    window.map_editor.pan_to_world(float(x), float(y))
    vp = getattr(window, "_viewport_3d", None)
    if vp is None and (window.session.is_vmf_overlay_mode or window.project_controller.terrain_result is not None):
        vp = window._ensure_viewport_3d()
    if vp is not None:
        vp.focus_world(float(x), float(y), float(z))
        vp.canvas.update()
    window.statusBar().showMessage(f"Focused {label} at ({x:.0f}, {y:.0f}, {z:.0f}).", 3000)
    return True


def run_studio_guardians_scan_ui(
    window: MainWindow,
    *,
    show_overlays: bool = True,
) -> dict[str, Any]:
    """Run Live Leak Radar, VIS-Splitter & Areaportal Seal scan and update Check tab + 3D overlays."""
    is_vmf = bool(window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None)
    if is_vmf:
        be = window.scene_controller.vmf_backend
        vis = scan_vis_splitters_for_vmf(be)
        ap = scan_areaportal_seals_for_vmf(be)
        leak = scan_live_leaks_for_vmf(be)
        tt = scan_tracktrain_and_parenting_for_vmf(be)
    else:
        st = window.project_controller.state
        tr = window.project_controller.terrain_result
        vis = scan_vis_splitters_for_procedural(st)
        ap = scan_areaportal_seals_for_procedural(st)
        leak = scan_live_leaks_for_procedural(st, tr)
        tt = scan_tracktrain_and_parenting_for_procedural(st)

    rows: list[tuple[str, tuple[float, float, float] | None, str]] = []
    if leak.has_leak:
        exit_pt = leak.leak_exit_hu or (leak.leaking_entity.origin_hu if leak.leaking_entity is not None else None)
        rows.append((f"[LEAK] {leak.message}", exit_pt, f"Leak Gap ({leak.code})"))
    for af in ap.findings:
        if af.status != "SEALED_OK":
            rows.append((f"[PORTAL] {af.message}", af.gap_hint_hu or af.center_hu, f"{af.classname} {af.portal_id}"))
    for vf in vis.findings:
        rows.append((f"[VIS {vf.severity.upper()}] {vf.reason_summary}", vf.center_hu, f"VIS Splitter {vf.target_id}"))
    for tf in tt.findings:
        rows.append((f"[{tf.code}] {tf.message}", tf.origin_hu, f"{tf.classname} {tf.entity_id}"))

    total_issues = vis.splitter_count + ap.leak_count + (1 if leak.has_leak else 0) + tt.issue_count
    if total_issues == 0 and not leak.seal_verified:
        badge_text = "Unverified (Empty)" if leak.code == "NO_SEALING_GEOMETRY" else "Unverified (No Seed)"
        badge_tone = "warn"
        rows.insert(0, (f"[UNVERIFIED] {leak.message}", None, f"Leak Radar ({leak.code})"))
        summary = f"Seal unverified ({leak.code}) — {leak.message}"
    elif total_issues == 0:
        badge_text, badge_tone = "All Clear", "accent"
        summary = (
            f"0 leaks · 0 VIS splitters ({vis.protected_sealer_count} sealers protected) · "
            f"{ap.portal_count} areaportal(s) sealed · {tt.total_dynamic_edicts} edicts "
            f"({leak.elapsed_ms + vis.elapsed_ms + ap.elapsed_ms + tt.elapsed_ms:.1f} ms)."
        )
    else:
        badge_text = f"{total_issues} issue{'s' if total_issues != 1 else ''}"
        badge_tone = "danger" if (leak.has_leak or ap.leak_count > 0 or tt.error_count > 0) else "warn"
        summary = (
            f"Leak: {'YES' if leak.has_leak else '0'} · VIS splitters: {vis.splitter_count} · "
            f"Areaportal leaks: {ap.leak_count} · Track/Parenting: {tt.issue_count} — click any item below to jump."
        )

    for card in _guardian_cards(window):
        card.set_scan_results(
            summary_text=summary,
            badge_text=badge_text,
            badge_tone=badge_tone,
            vis_splitter_count=vis.splitter_count,
            rows=rows,
        )

    vp = getattr(window, "_viewport_3d", None)
    if show_overlays and vp is not None:
        vp.canvas._leak_overlay.set_pointfile(leak.to_leak_pointfile())
        vp.canvas._clearance_gauge_3d.set_guardian_highlights(
            vis_findings=vis.findings,
            areaportal_findings=tuple(f for f in ap.findings if f.status != "SEALED_OK"),
        )
        vp.canvas.update()

    window.statusBar().showMessage(f"Guardians: {summary}", 4000)
    return {
        "vis_splitters": vis.to_dict(),
        "areaportal_seals": ap.to_dict(),
        "leak_radar": leak.to_dict(),
        "tracktrain_parenting": tt.to_dict(),
        "total_issues": total_issues,
    }


def fix_vis_splitters_ui(
    window: MainWindow,
    *,
    target_ids: Sequence[str] | str = "all_flagged",
) -> dict[str, Any]:
    """1-click atomic VIS-Splitter -> ``func_detail`` healing (1× Ctrl+Z) + immediate overlay refresh."""
    is_vmf = bool(window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None)
    if is_vmf:
        be = window.scene_controller.vmf_backend
        res = build_fix_vis_splitters_vmf(be, target_ids=target_ids)
        if res.changed and res.next_doc is not None:
            be.apply_overlay(res.next_doc, record_history=True)
            window._vmf_presenter.sync_views(refresh_panel=True)
    else:
        res = build_fix_vis_splitters_procedural(window.project_controller.state, target_ids=target_ids)
        if res.changed and res.command is not None:
            window.project_controller.execute(res.command)

    vp = getattr(window, "_viewport_3d", None)
    if vp is not None:
        vp.canvas._brush_renderer.invalidate()
        if vp.canvas._clearance_gauge_3d.enabled:
            vp.canvas._clearance_gauge_3d.refresh_live_for_canvas(vp.canvas)
        vp.canvas.update()

    # Re-scan immediately so VIS highlights & button counts update live
    run_studio_guardians_scan_ui(window, show_overlays=True)
    if res.changed:
        window.statusBar().showMessage(
            f"Converted {res.healed_count} VIS splitter(s) to func_detail (Ctrl+Z undoes).", 4000
        )
    else:
        window.statusBar().showMessage("No unprotected VIS splitters to convert.", 3000)
    return res.to_dict()


def toggle_clearance_gauge_ui(
    window: MainWindow,
    *,
    enabled: bool | None = None,
    vehicle_id: str | None = None,
    build_check: str | None = None,
) -> dict[str, Any]:
    """Toggle or configure the 160-FPS 3D Vehicle Clearance Gauge (0% overhead when off)."""
    vp = getattr(window, "_viewport_3d", None)
    if vp is None and (window.session.is_vmf_overlay_mode or window.project_controller.terrain_result is not None):
        vp = window._ensure_viewport_3d()
    if vp is None:
        return {"enabled": False, "vehicle_id": vehicle_id or "nf_heavy"}

    gauge = vp.canvas._clearance_gauge_3d
    if vehicle_id is not None:
        gauge.set_vehicle_id(vehicle_id)
    if build_check is not None:
        gauge.set_build_check_building(None if str(build_check).lower() == "off" else str(build_check))
    next_en = (not gauge.enabled) if enabled is None else bool(enabled)
    gauge.set_enabled(next_en)
    rep = gauge.refresh_live_for_canvas(vp.canvas) if next_en else None
    _sync_all_gauge_toggles(
        window,
        enabled=gauge.enabled,
        vehicle_id=gauge.vehicle_id,
        build_check=gauge.build_check_building,
    )
    vp.canvas.update()
    if next_en and rep is not None:
        window.statusBar().showMessage(
            f"Vehicle Clearance Gauge ON ({rep.profile.short_label}: {rep.overall_status}, "
            f"{len(rep.chokepoints)} gate(s), {len(rep.ramps)} ramp(s)).",
            3500,
        )
    elif not next_en:
        window.statusBar().showMessage("Vehicle Clearance Gauge OFF (0% overhead).", 2500)
    return {
        "enabled": gauge.enabled,
        "vehicle_id": gauge.vehicle_id,
        "build_check_building": gauge.build_check_building,
        "report": rep.to_dict() if rep is not None else None,
    }


def jump_to_live_leak_gap_ui(window: MainWindow) -> bool:
    """Run instant Live Leak Radar and focus the 3D camera onto the leak exit gap (or report sealed)."""
    is_vmf = bool(window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None)
    leak: LiveLeakRadarReport = (
        scan_live_leaks_for_vmf(window.scene_controller.vmf_backend)
        if is_vmf
        else scan_live_leaks_for_procedural(
            window.project_controller.state, window.project_controller.terrain_result
        )
    )
    vp = getattr(window, "_viewport_3d", None)
    if vp is None and (is_vmf or window.project_controller.terrain_result is not None):
        vp = window._ensure_viewport_3d()
    if vp is not None:
        vp.canvas._leak_overlay.set_pointfile(leak.to_leak_pointfile())
        vp.canvas.update()
    if not leak.has_leak:
        window.statusBar().showMessage(f"Live Leak Radar: {leak.message}", 3500)
        return True
    target = leak.leak_exit_hu or (leak.leaking_entity.origin_hu if leak.leaking_entity is not None else (0.0, 0.0, 64.0))
    window.map_editor.set_view_mode(VIEW_3D, user=True)
    return jump_to_guardian_point_ui(window, target[0], target[1], target[2], f"Leak Gap ({leak.code})")


def handle_guardian_palette_command(window: MainWindow, op: str) -> bool:
    """Execute one ``Ctrl+K`` guardian command."""
    if op == "scan_all":
        run_studio_guardians_scan_ui(window, show_overlays=True)
        return True
    if op == "fix_vis_splitters":
        fix_vis_splitters_ui(window, target_ids="all_flagged")
        return True
    if op == "jump_leak_gap":
        return jump_to_live_leak_gap_ui(window)
    if op == "toggle_clearance_gauge":
        toggle_clearance_gauge_ui(window, enabled=None)
        return True
    return False


def collect_live_fgd_schema_inputs(
    window: MainWindow,
    *,
    is_vmf: bool,
    project_state_override: Any | None = None,
) -> dict[str, Any]:
    """Collect lightweight in-RAM entity/brush descriptors for off-GUI FGD schema checks (0 disk I/O)."""
    point_ents: list[dict[str, Any]] = []
    brush_ents: list[dict[str, Any]] = []
    if is_vmf and window.scene_controller.vmf_backend is not None:
        be = window.scene_controller.vmf_backend
        for obj in be.objects.active_objects():
            kvs = tuple(getattr(obj, "kv", ()) or ())
            tn = next((str(v).strip() for k, v in kvs if str(k).strip().lower() == "targetname"), "")
            mdl = str(getattr(obj, "model", "") or "") or next(
                (str(v).strip() for k, v in kvs if str(k).strip().lower() == "model"), ""
            )
            has_solids = bool((getattr(obj, "origin_layer", "") == "base" and getattr(obj, "kind", "") == "cap_point") or mdl.startswith("*"))
            point_ents.append({
                "entity_id": str(obj.object_id), "classname": str(obj.classname), "targetname": tn,
                "model": mdl, "origin_hu": [float(v) for v in obj.origin], "has_solids": has_solids,
                "connections": [[str(a), str(b)] for a, b in (getattr(obj, "connections", ()) or ())],
            })
        ov = be.overlay
        b_counts: dict[str, int] = {}
        for br in getattr(ov, "convex_brushes", ()):
            if br.brush_entity_id:
                b_counts[br.brush_entity_id] = b_counts.get(br.brush_entity_id, 0) + 1
        for bent in getattr(ov, "brush_entities", ()):
            brush_ents.append({
                "entity_id": str(bent.brush_entity_id), "classname": str(bent.classname),
                "targetname": str(bent.targetname or ""), "solid_count": b_counts.get(bent.brush_entity_id, 0),
                "origin_hu": [float(v) for v in bent.origin_hu] if bent.origin_hu is not None else None,
                "connections": [[str(a), str(b)] for a, b in (getattr(bent, "connections", ()) or ())],
            })
    else:
        st = project_state_override if project_state_override is not None else window.project_controller.state
        for p in st.manual_props:
            point_ents.append({
                "entity_id": str(p.prop_id), "classname": "prop_static", "targetname": "",
                "model": str(p.model_path or ""), "origin_hu": [float(p.x), float(p.y), float(p.z_offset_hu)],
                "has_solids": False, "connections": [],
            })
        for ent in getattr(st, "added_entities", ()):
            kvs = tuple(getattr(ent, "keyvalues", ()) or ())
            tn = next((str(v).strip() for k, v in kvs if str(k).strip().lower() == "targetname"), "")
            mdl = str(getattr(ent, "model", "") or "") or next(
                (str(v).strip() for k, v in kvs if str(k).strip().lower() == "model"), ""
            )
            point_ents.append({
                "entity_id": str(ent.entity_id), "classname": str(ent.classname), "targetname": tn,
                "model": mdl, "origin_hu": [float(v) for v in ent.origin], "has_solids": False,
                "connections": [[str(a), str(b)] for a, b in (getattr(ent, "connections", ()) or ())],
            })
        b_counts = {}
        for br in st.convex_brushes:
            if br.brush_entity_id:
                b_counts[br.brush_entity_id] = b_counts.get(br.brush_entity_id, 0) + 1
        for bent in getattr(st, "brush_entities", ()):
            brush_ents.append({
                "entity_id": str(bent.brush_entity_id), "classname": str(bent.classname),
                "targetname": str(bent.targetname or ""), "solid_count": b_counts.get(bent.brush_entity_id, 0),
                "origin_hu": [float(v) for v in bent.origin_hu] if bent.origin_hu is not None else None,
                "connections": [[str(a), str(b)] for a, b in (getattr(bent, "connections", ()) or ())],
            })
    return {
        "game_dir": str(window.session.game_dir) if window.session.game_dir is not None else None,
        "point_entities": point_ents,
        "brush_entities": brush_ents,
    }


def live_run_studio_guardians(window: MainWindow, params: Mapping[str, Any]) -> dict[str, Any]:
    """Live Studio TCP Bridge handler for ``mapire_run_studio_guardians``."""
    kwargs = parse_guardian_tool_kwargs(params)
    apply_overlays = bool(params.get("apply_viewport_overlays", False))

    is_vmf = bool(window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None)
    if is_vmf:
        payload = run_studio_guardians_for_vmf(window.scene_controller.vmf_backend, **kwargs)
    else:
        payload = run_studio_guardians_for_procedural(
            window.project_controller.state,
            window.project_controller.terrain_result,
            **kwargs,
        )

    if apply_overlays:
        run_studio_guardians_scan_ui(window, show_overlays=True)
        if kwargs.get("include_clearance", True):
            toggle_clearance_gauge_ui(
                window,
                enabled=True,
                vehicle_id=kwargs.get("vehicle", "nf_heavy"),
                build_check=kwargs.get("build_check_building") or "off",
            )

    if bool(params.get("_attach_fgd_schema_inputs", False)) and kwargs.get("include_fgd_schema", True):
        payload["_fgd_schema_inputs"] = collect_live_fgd_schema_inputs(window, is_vmf=is_vmf)
    payload["execution_mode"] = "live_gui"
    return payload


_collect_live_fgd_schema_inputs = collect_live_fgd_schema_inputs


__all__ = [
    "collect_live_fgd_schema_inputs",
    "fix_vis_splitters_ui",
    "handle_guardian_palette_command",
    "jump_to_guardian_point_ui",
    "jump_to_live_leak_gap_ui",
    "live_run_studio_guardians",
    "run_studio_guardians_scan_ui",
    "toggle_clearance_gauge_ui",
    "wire_studio_guardians_signals",
]
