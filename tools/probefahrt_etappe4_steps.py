"""Etappe 4b & 4c live-desktop & real-GPU Probefahrt verification steps.

Invoked exclusively by :mod:`tools.desktop_probefahrt` with the shared runtime
context. Never imported by ``core/``, ``source/``, or ``ui/``, and never imports
:mod:`tools.desktop_probefahrt` (keeps the tool dependency graph strictly acyclic).
"""

from __future__ import annotations

import math
from typing import Any

from tools.desktop_probefahrt_steps import STATUS_PASS, _set_camera_view


def _focus_camera_on_point(ctx: Any, x: float, y: float, z: float, *, distance_hu: float = 520.0) -> None:
    _set_camera_view(ctx, target_xyz=(float(x), float(y), float(z)), yaw_deg=35.0, pitch_deg=24.0, distance_hu=distance_hu)


def step13_etappe4b_guardians_gpu_proof(ctx: Any, arts: list[str]) -> tuple[str, str]:
    """Verify Etappe 4b Guardians (Leak Radar, VIS-Splitter Fix, Clearance Gauge & 0-px Drift) on real GPU."""
    from core.convex_brush_builders import make_box_brush, make_oriented_box_brush
    from core.convex_brush_csg_safe import OpeningSpec, punch_brush_opening
    from core.scene.overlay import AddedEntity
    from ui.studio_guardians_ops import (
        fix_vis_splitters_ui,
        run_studio_guardians_scan_ui,
        toggle_clearance_gauge_ui,
    )

    win, vp, be = ctx.win, ctx.vp, ctx.be
    canvas = vp.canvas
    gx, gy, gz = ctx.ground_xyz

    # 1) 0-px Layout-Drift check across all 4 tabs + Check-tab StudioGuardiansCard expand/collapse
    win.workflow_tabs.setCurrentIndex(2)
    ctx.pump(50)
    base_sizes = tuple(int(v) for v in win.main_splitter.sizes())
    base_vp_w = int(win.map_stack.width())
    gcard = win.vmf_inspector_panel.check_tab.guardians_card
    max_drift = 0
    for tab_idx in (0, 1, 2, 3, 2):
        win.workflow_tabs.setCurrentIndex(tab_idx)
        ctx.pump(25)
        cur_sizes = tuple(int(v) for v in win.main_splitter.sizes())
        max_drift = max(max_drift, abs(cur_sizes[0] - base_sizes[0]), abs(cur_sizes[1] - base_sizes[1]), abs(int(win.map_stack.width()) - base_vp_w))
    for expanded in (True, False, True):
        gcard.set_expanded(expanded, persist=False)
        ctx.pump(30)
        cur_sizes = tuple(int(v) for v in win.main_splitter.sizes())
        max_drift = max(max_drift, abs(cur_sizes[0] - base_sizes[0]), abs(cur_sizes[1] - base_sizes[1]), abs(int(win.map_stack.width()) - base_vp_w))
    if max_drift > 0:
        raise RuntimeError(f"Layout-Drift bei Check-Tab/Guardians-Drawer festgestellt: {max_drift} px (> 0 px)")

    # Clean baseline overlay snapshot before injecting temporary Etappe 4b test props
    orig_doc = be.overlay
    canvas._leak_overlay.clear()
    canvas._clearance_gauge_3d.clear_all()
    canvas._clearance_gauge_3d.set_enabled(False)
    ctx.pump(30)

    # Place a 35-deg rotated decorative worldspawn VIS-splitter pillar + a 240x180 gate near ground_xyz
    ang = math.radians(35.0)
    u_vec = (math.cos(ang), math.sin(ang), 0.0)
    v_vec = (-math.sin(ang), math.cos(ang), 0.0)
    w_vec = (0.0, 0.0, 1.0)
    pillar_xy = (gx + 160.0, gy + 160.0)
    bad_pillar = make_oriented_box_brush(
        "pf4b_vis_pillar",
        (pillar_xy[0], pillar_xy[1], gz),
        u_vec,
        v_vec,
        w_vec,
        36.0,
        36.0,
        144.0,
        material="concrete/concretewall001a",
        target_class="worldspawn",
    )
    gate_wall = make_box_brush(
        "pf4b_gate",
        (gx - 384.0, gy - 48.0, gz),
        (gx + 384.0, gy + 48.0, gz + 320.0),
        material="concrete/concretewall001a",
        target_class="func_detail",
    )
    gate_parts = punch_brush_opening(
        gate_wall,
        OpeningSpec(width_hu=240.0, height_hu=180.0, face_selector="+y"),
    )

    try:
        be.apply_overlay(
            be.overlay.with_brushes_and_entities(
                (*be.overlay.convex_brushes, bad_pillar, *gate_parts),
                be.overlay.brush_entities,
            ),
            record_history=True,
        )
        canvas._brush_renderer.invalidate()
        ctx.pump(50)

        # 2) VIS-Splitter 3D Highlight GPU pixel proof + 1-Click Fix -> func_detail (1x Ctrl+Z)
        _focus_camera_on_point(ctx, pillar_xy[0], pillar_xy[1], gz + 72.0, distance_hu=420.0)
        ctx.pump(40)
        rgb_vis_off = ctx.grab("step13a_vis_before.png", arts)

        scan_res = run_studio_guardians_scan_ui(win, show_overlays=True)
        ctx.pump(50)
        vis_ids = [f["target_id"] for f in scan_res["vis_splitters"]["findings"]]
        if "pf4b_vis_pillar" not in vis_ids:
            raise RuntimeError(f"VIS-Splitter 'pf4b_vis_pillar' wurde nicht erkannt: {vis_ids}")
        rgb_vis_on = ctx.grab("step13b_vis_highlight.png", arts)
        _m_vis, vis_pct, _l_vis = ctx.diff(rgb_vis_off, rgb_vis_on)
        ctx.assert_gl_ok("Schritt 13 VIS-Splitter-Highlight")
        if vis_pct < 0.05:
            raise RuntimeError(f"VIS-Splitter 3D-Highlight nicht im GPU-Framebuffer sichtbar (diff={vis_pct:.3f}%)")

        # 1-Click Heal -> func_detail (exactly 1 Undo step)
        hist_before = be.history.undo_depth
        fix_res = fix_vis_splitters_ui(win, target_ids=("pf4b_vis_pillar",))
        ctx.pump(50)
        if not fix_res.get("changed") or "pf4b_vis_pillar" not in fix_res.get("converted_brush_ids", ()):
            raise RuntimeError(f"1-Klick-VIS-Heilung fehlgeschlagen: {fix_res}")
        if be.history.undo_depth != hist_before + 1:
            raise RuntimeError(f"VIS-Heilung erzeugte {be.history.undo_depth - hist_before} Undo-Schritte statt exakt 1")
        healed_br = next((b for b in be.overlay.convex_brushes if b.brush_id == "pf4b_vis_pillar"), None)
        if healed_br is None or healed_br.target_class != "func_detail":
            raise RuntimeError("pf4b_vis_pillar wurde nicht auf func_detail umgestellt")

        # Verify 1x Undo restores worldspawn 1:1
        if not be.undo():
            raise RuntimeError("Ctrl+Z Undo nach 1-Klick-VIS-Heilung fehlgeschlagen")
        restored_br = next((b for b in be.overlay.convex_brushes if b.brush_id == "pf4b_vis_pillar"), None)
        if restored_br is None or restored_br.target_class != "worldspawn":
            raise RuntimeError("1x Ctrl+Z stellte pf4b_vis_pillar nicht auf worldspawn zurück")
        # Re-apply heal via redo so remaining scene stays clean
        be.redo()
        canvas._brush_renderer.invalidate()
        canvas._clearance_gauge_3d.set_guardian_highlights(vis_findings=(), areaportal_findings=())
        ctx.pump(40)

        # 3) Live Leak Radar 3D red thread GPU pixel proof (temporarily disable Step-7 Cordon so void is real)
        b = be.surface.bounds
        stray_origin = (float(b.max_x) + 640.0, float(b.center_y), float(b.center_z))
        stray_ent = AddedEntity(
            entity_id="pf4b_stray_leak_ent",
            classname="light",
            origin=stray_origin,
            angles=(0.0, 0.0, 0.0),
            kind="entity",
        )
        be.apply_overlay(be.overlay.with_cordon(None).with_added_entity(stray_ent), record_history=True)
        _focus_camera_on_point(
            ctx,
            0.5 * (stray_origin[0] + float(b.max_x)),
            stray_origin[1],
            stray_origin[2],
            distance_hu=760.0,
        )
        ctx.pump(40)
        canvas._leak_overlay.clear()
        rgb_leak_off = ctx.grab("step13c_leak_before.png", arts)

        leak_scan = run_studio_guardians_scan_ui(win, show_overlays=True)
        ctx.pump(50)
        if not leak_scan["leak_radar"]["has_leak"]:
            raise RuntimeError(f"Live-Leak-Radar erkannte Stray-Entity nicht: {leak_scan['leak_radar']}")
        rgb_leak_on = ctx.grab("step13d_leak_thread.png", arts)
        _m_lk, leak_pct, _l_lk = ctx.diff(rgb_leak_off, rgb_leak_on)
        ctx.assert_gl_ok("Schritt 13 Live-Leak-Radar-Faden")
        if leak_pct < 0.02:
            raise RuntimeError(f"Live-Leak-Radar-Faden nicht im GPU-Framebuffer sichtbar (diff={leak_pct:.3f}%)")

        # Undo stray entity & clear leak overlay
        be.undo()
        canvas._leak_overlay.clear()
        ctx.pump(30)

        # 4) 3D Vehicle Clearance Gauge overlay GPU pixel proof (nf_heavy on 240x180 gate -> BLOCKED)
        _focus_camera_on_point(ctx, gx, gy, gz + 110.0, distance_hu=540.0)
        ctx.pump(40)
        toggle_clearance_gauge_ui(win, enabled=False)
        ctx.pump(35)
        rgb_gauge_off = ctx.grab("step13e_gauge_off.png", arts)

        g_res = toggle_clearance_gauge_ui(win, enabled=True, vehicle_id="nf_heavy")
        ctx.pump(50)
        rep = g_res.get("report") or {}
        chokes = rep.get("chokepoints") or []
        if not chokes or chokes[0]["status"] != "BLOCKED":
            raise RuntimeError(f"240x180-Tor meldete für nf_heavy kein BLOCKED: {chokes}")
        rgb_gauge_on = ctx.grab("step13f_gauge_on.png", arts)
        _m_gg, gauge_pct, _l_gg = ctx.diff(rgb_gauge_off, rgb_gauge_on)
        ctx.assert_gl_ok("Schritt 13 Panzer-Durchfahrts-Overlay")
        if gauge_pct < 0.08:
            raise RuntimeError(f"3D-Panzer-Durchfahrts-Overlay nicht im GPU-Framebuffer sichtbar (diff={gauge_pct:.3f}%)")

        toggle_clearance_gauge_ui(win, enabled=False)
        canvas._clearance_gauge_3d.clear_all()
        canvas._leak_overlay.clear()
        gcard.set_expanded(False, persist=False)
        ctx.pump(35)
    finally:
        # Leave scene & overlays clean before final hygiene teardown step
        canvas._clearance_gauge_3d.set_enabled(False)
        canvas._clearance_gauge_3d.clear_all()
        canvas._leak_overlay.clear()
        be.apply_overlay(orig_doc, record_history=False)
        canvas._brush_renderer.invalidate()
        ctx.pump(30)

    return (
        STATUS_PASS,
        f"0-px Drift ({max_drift} px) · VIS-Highlight Δ={vis_pct:.2f}% + 1×Ctrl+Z Heal · "
        f"Leak-Faden Δ={leak_pct:.2f}% · Panzer-Gauge(nf_heavy 240×180=BLOCKED) Δ={gauge_pct:.2f}% · glError=0",
    )


def step14_etappe4c_source_details_gpu_proof(ctx: Any, arts: list[str]) -> tuple[str, str]:
    """Verify Etappe 4c (Ropes, Tracktrain +X/path_track, 4-Corner Overlay & 180-deg Arch Vault) on real GPU."""
    from core.convex_brush_arch import ArchBrushSpec, create_arch_brushes_for_vmf
    from core.rope_catenary import RopeSpanSpec, build_rope_span_for_vmf
    from core.surface_overlays import SurfaceOverlaySpec, place_or_update_surface_overlay_for_vmf
    from core.tracktrain_builder import TracktrainRouteSpec, build_tracktrain_route_for_vmf

    win, vp, be = ctx.win, ctx.vp, ctx.be
    canvas = vp.canvas
    gx, gy, gz = ctx.ground_xyz

    # 1) 0-px Layout-Drift guard across tabs before/after Source-Details rendering
    base_sizes = tuple(int(v) for v in win.main_splitter.sizes())
    base_vp_w = int(win.map_stack.width())
    max_drift = 0
    for tab_idx in (0, 1, 2, 3, 1):
        win.workflow_tabs.setCurrentIndex(tab_idx)
        ctx.pump(25)
        cur_sizes = tuple(int(v) for v in win.main_splitter.sizes())
        max_drift = max(
            max_drift,
            abs(cur_sizes[0] - base_sizes[0]),
            abs(cur_sizes[1] - base_sizes[1]),
            abs(int(win.map_stack.width()) - base_vp_w),
        )
    if max_drift > 0:
        raise RuntimeError(f"Layout-Drift in Schritt 14 festgestellt: {max_drift} px (> 0 px)")

    orig_doc = be.overlay
    win._vmf_presenter.on_object_selected(None)
    ctx.pump(30)

    try:
        # 2) Hanging 3-wire rope parabolas + diagonal path_track arrows + func_tracktrain +X bow arrow
        _focus_camera_on_point(ctx, gx, gy, gz + 128.0, distance_hu=560.0)
        ctx.pump(45)
        rgb_rt_off = ctx.grab("step14a_details_before.png", arts)

        doc = be.overlay
        doc, _rope_res = build_rope_span_for_vmf(
            doc,
            RopeSpanSpec(
                anchors_hu=(
                    (gx - 220.0, gy - 140.0, gz + 240.0),
                    (gx + 220.0, gy + 140.0, gz + 240.0),
                ),
                sag_hu=64.0,
                width_hu=5.0,
                parallel_offsets_hu=((-40.0, 0.0), (0.0, 24.0), (40.0, 0.0)),
                prefix="pf4c_rope",
            ),
            base_objects=be.base_data.objects,
        )
        doc, train_res = build_tracktrain_route_for_vmf(
            doc,
            TracktrainRouteSpec(
                waypoints_hu=(
                    (gx - 80.0, gy - 80.0, gz + 96.0),
                    (gx + 140.0, gy + 140.0, gz + 96.0),
                    (gx - 80.0, gy + 240.0, gz + 96.0),
                ),
                mode="loop",
                motion_kind="turning_train",
                chassis_size_hu=(160.0, 80.0, 48.0),
                chassis_material="COMMON/CONCRETE/CONCRETEWALL03",
                prefix="pf4c_train",
            ),
            base_objects=be.base_data.objects,
        )
        if not train_res.enforced_plus_x_law:
            raise RuntimeError("Tracktrain +X-Ausrichtungsgesetz wurde nicht erzwungen")
        be.apply_overlay(doc, record_history=True)
        canvas._brush_renderer.invalidate()
        canvas._source_details_3d.invalidate()
        ctx.pump(60)
        rgb_rt_on = ctx.grab("step14b_ropes_and_tracktrain.png", arts)
        _m_rt, rt_pct, _l_rt = ctx.diff(rgb_rt_off, rgb_rt_on)
        ctx.assert_gl_ok("Schritt 14 Seilparabeln & Tracktrain")
        if rt_pct < 0.08:
            raise RuntimeError(f"3D-Seilparabeln/Tracktrain nicht sichtbar auf GPU (diff={rt_pct:.3f}%)")

        # 3) Projected 4-corner info_overlay + 4 grabbable corner handles
        _set_camera_view(
            ctx,
            target_xyz=(float(gx), float(gy), float(gz + 16.0)),
            yaw_deg=35.0,
            pitch_deg=55.0,
            distance_hu=380.0,
        )
        ctx.pump(45)
        rgb_ov_off = ctx.grab("step14c_overlay_before.png", arts)

        doc_ov, ov_res = place_or_update_surface_overlay_for_vmf(
            be.overlay,
            SurfaceOverlaySpec(
                origin_hu=(gx, gy, gz + 12.0),
                normal=(0.0, 0.0, 1.0),
                corners_uv_hu=((-96.0, -72.0), (96.0, -72.0), (128.0, 72.0), (-128.0, 72.0)),
                material="COMMON/CONCRETE/CONCRETEWALL03",
                render_order=2,
                targetname="pf4c_4corner_ov",
            ),
        )
        be.apply_overlay(doc_ov, record_history=True)
        win._vmf_presenter.on_object_selected(ov_res.entity_id)
        canvas._source_details_3d.invalidate()
        ctx.pump(60)
        rgb_ov_on = ctx.grab("step14d_overlay_4corner.png", arts)
        _m_ov, ov_pct, _l_ov = ctx.diff(rgb_ov_off, rgb_ov_on)
        ctx.assert_gl_ok("Schritt 14 4-Ecken-info_overlay")
        if ov_pct < 0.05:
            raise RuntimeError(f"Projiziertes 4-Ecken-info_overlay nicht sichtbar auf GPU (diff={ov_pct:.3f}%)")

        # 4) 180-deg parametric avalanche tunnel vault (outer_radius=256, wall_thickness=32, 8 segments, func_detail)
        win._vmf_presenter.on_object_selected(None)
        _set_camera_view(
            ctx,
            target_xyz=(float(gx), float(gy), float(gz + 128.0)),
            yaw_deg=40.0,
            pitch_deg=24.0,
            distance_hu=580.0,
        )
        ctx.pump(45)
        rgb_arch_off = ctx.grab("step14e_arch_before.png", arts)

        doc_arch, arch_res = create_arch_brushes_for_vmf(
            be.overlay,
            ArchBrushSpec(
                center_hu=(gx, gy, gz),
                axis="Y",
                outer_radius_hu=256.0,
                wall_thickness_hu=32.0,
                length_hu=384.0,
                arc_deg=180.0,
                segments=8,
                material="COMMON/CONCRETE/CONCRETEWALL03",
                tie_to_func_detail=True,
                label_prefix="pf4c_tunnel",
            ),
        )
        if len(arch_res.brush_ids) != 8:
            raise RuntimeError(f"Erwartet 8 Bogen-Segmente, erhalten: {len(arch_res.brush_ids)}")
        be.apply_overlay(doc_arch, record_history=True)
        canvas._brush_renderer.invalidate()
        canvas._source_details_3d.invalidate()
        ctx.pump(60)
        rgb_arch_on = ctx.grab("step14f_arch_vault.png", arts)
        _m_ar, arch_pct, _l_ar = ctx.diff(rgb_arch_off, rgb_arch_on)
        ctx.assert_gl_ok("Schritt 14 180-Grad-Gewölbebogen")
        if arch_pct < 0.15:
            raise RuntimeError(f"180°-Gewölbebogen nicht sichtbar auf GPU (diff={arch_pct:.3f}%)")

        # Verify 0-px layout drift remained 0 after rendering all 4 systems
        end_sizes = tuple(int(v) for v in win.main_splitter.sizes())
        max_drift = max(
            max_drift,
            abs(end_sizes[0] - base_sizes[0]),
            abs(end_sizes[1] - base_sizes[1]),
            abs(int(win.map_stack.width()) - base_vp_w),
        )
        if max_drift > 0:
            raise RuntimeError(f"Layout-Drift nach Schritt 14: {max_drift} px (> 0 px)")
    finally:
        win._vmf_presenter.on_object_selected(None)
        be.apply_overlay(orig_doc, record_history=False)
        canvas._brush_renderer.invalidate()
        canvas._source_details_3d.invalidate()
        ctx.pump(35)

    return (
        STATUS_PASS,
        f"0-px Drift ({max_drift} px) · Seile+Tracktrain(+X) Δ={rt_pct:.2f}% · "
        f"4-Ecken-Overlay Δ={ov_pct:.2f}% · 180°-Gewölbe(8 Seg.) Δ={arch_pct:.2f}% · glError=0",
    )


__all__ = [
    "step13_etappe4b_guardians_gpu_proof",
    "step14_etappe4c_source_details_gpu_proof",
]
