"""The 7 automated live-desktop & real-GPU Probefahrt verification steps.

Invoked exclusively by :mod:`tools.desktop_probefahrt` with a runtime context
providing framebuffer capture, event pumping, GL inspection, and `/tmp` staging.
Never imported by ``core/``, ``source/``, or ``ui/``.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Callable

import numpy as np

STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_EXPORT_SEALED_OK = "EXPORT_SEALED_OK (vbsp nicht konfiguriert)"


def _set_camera_view(
    ctx: Any,
    *,
    target_xyz: tuple[float, float, float],
    yaw_deg: float,
    pitch_deg: float,
    distance_hu: float,
) -> None:
    vp = ctx.vp
    zs = max(0.05, float(vp.canvas.z_scale))
    vp.camera.set_target(float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2]) * zs)
    vp.camera.yaw_deg = float(yaw_deg)
    vp.camera.pitch_deg = float(pitch_deg)
    vp.camera.distance_hu = float(distance_hu)
    vp.canvas._frame_dirty = True
    vp.canvas.update()
    ctx.pump(25)


def _camera_pose_world(vp: Any) -> tuple[float, float, float, float, float, float]:
    cam, zs = vp.camera, max(0.05, float(vp.canvas.z_scale))
    return (
        float(cam.target_x),
        float(cam.target_y),
        float(cam.target_z) / zs,
        float(cam.yaw_deg),
        float(cam.pitch_deg),
        float(cam.distance_hu),
    )


def _find_clear_ground_spot(be: Any) -> tuple[float, float, float]:
    b = be.surface.bounds
    cx, cy = 0.5 * (float(b.min_x) + float(b.max_x)), 0.5 * (float(b.min_y) + float(b.max_y))
    span = min(float(b.max_x - b.min_x), float(b.max_y - b.min_y)) * 0.28
    cands: list[tuple[float, float]] = [(cx, cy)]
    for scale in (0.15, 0.35, 0.65, 1.0):
        d = max(128.0, span * scale)
        cands.extend(((cx + d, cy), (cx - d, cy), (cx, cy + d), (cx, cy - d), (cx + d, cy + d), (cx - d, cy - d)))
    for obj in be.objects.active_objects():
        if obj.classname in ("emp_resource_point", "emp_info_player_imp", "emp_info_player_nf", "prop_static"):
            cands.append((float(obj.origin[0]), float(obj.origin[1])))
            if len(cands) >= 48:
                break
    fallback: tuple[float, float, float] | None = None
    for x, y in cands:
        hit = be.surface.sample_ground(x, y)
        if hit is not None and math.isfinite(hit.z):
            if hit.normal[2] >= 0.7:
                return (float(x), float(y), float(hit.z))
            if fallback is None:
                fallback = (float(x), float(y), float(hit.z))
    return fallback if fallback is not None else (cx, cy, 0.5 * (float(b.min_z) + float(b.max_z)))


def _find_cutaway_target(be: Any) -> tuple[tuple[float, float, float], float, float]:
    b = be.surface.bounds
    verts = be.surface.triangle_mesh.vertices
    zs = verts[:, 2] if verts.size else np.array([float(b.min_z), float(b.max_z)], dtype=np.float32)
    z_lo, z_hi = float(np.percentile(zs, 20)), float(np.percentile(zs, 85))
    for obj in be.objects.active_objects():
        if obj.classname not in ("light_spot", "light"):
            continue
        ox, oy, oz = float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2])
        top = be.surface.raycast((ox, oy, float(b.max_z) + 512.0), (0.0, 0.0, -1.0), 16384.0)
        if top is None or top.z <= oz + 48.0:
            continue
        cut_z = 0.5 * (oz + float(top.z))
        low = be.surface.raycast((ox, oy, float(b.max_z) + 512.0), (0.0, 0.0, -1.0), 16384.0, max_z=cut_z)
        if low is not None and float(top.z) - float(low.z) >= 96.0:
            return (ox, oy, float(top.z) - 64.0), float(cut_z), 1200.0
    cx, cy = 0.5 * (float(b.min_x) + float(b.max_x)), 0.5 * (float(b.min_y) + float(b.max_y))
    cut_z = 0.5 * (z_lo + z_hi)
    dist = max(900.0, min(6000.0, 0.35 * max(float(b.max_x - b.min_x), float(b.max_y - b.min_y))))
    return (cx, cy, cut_z), float(cut_z), dist


def _pick_visible_prop_model(be: Any, has_game_dir: bool) -> tuple[str, tuple[tuple[str, str], ...]]:
    for obj in be.objects.active_objects():
        if obj.classname == "prop_static" and obj.model:
            mdl = str(obj.model)
            return mdl, ((("skin", "2"), ("solid", "6")) if "rockcliff_cluster" in mdl.lower() else (("solid", "6"),))
    if has_game_dir:
        return "models/canyonrocks/rockcliff_cluster03b.mdl", (("skin", "2"), ("solid", "6"))
    return "models/props_c17/oildrum001.mdl", (("solid", "6"),)


def _verify_quick_hide_cycle(
    ctx: Any,
    *,
    tag: str,
    select_fn: Callable[[], None],
    clear_select_fn: Callable[[], None],
    check_hidden_fn: Callable[[], bool],
    check_isolated_fn: Callable[[], bool],
    arts: list[str],
) -> tuple[float, float]:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    win, vp, be = ctx.win, ctx.vp, ctx.be
    clear_select_fn()
    ctx.pump(60)
    vis_rgb = ctx.grab(f"step3_{tag}_vis.png", arts)

    select_fn()
    vp.canvas.setFocus()
    ctx.pump(40)
    QTest.keyClick(win, Qt.Key.Key_H)
    ctx.pump(60)
    if not be.quick_hide_active or not check_hidden_fn():
        raise RuntimeError(f"Echtes H hat {tag} nicht in VmfQuickHideState versteckt")
    hid_rgb = ctx.grab(f"step3_{tag}_hid.png", arts)
    _, hide_pct, _ = ctx.diff(vis_rgb, hid_rgb)
    if hide_pct < 0.05:
        raise RuntimeError(f"{tag}-Hide (H) zeigte keine reale GPU-Pixel-Änderung ({hide_pct:.3f}%)")

    QTest.keyClick(win, Qt.Key.Key_H, Qt.KeyboardModifier.AltModifier)
    ctx.pump(60)
    if be.quick_hide_active or ctx.diff(vis_rgb, ctx.grab())[0] > 1.2:
        raise RuntimeError(f"Alt+H stellte {tag}-Zustand/Framebuffer nicht wieder her")

    select_fn()
    vp.canvas.setFocus()
    ctx.pump(40)
    QTest.keyClick(win, Qt.Key.Key_H, Qt.KeyboardModifier.ShiftModifier)
    ctx.pump(60)
    if not be.quick_hide_state.isolated_active or not check_isolated_fn():
        raise RuntimeError(f"Echtes Shift+H hat {tag} nicht isoliert")
    iso_rgb = ctx.grab(f"step3_{tag}_iso.png", arts)
    _, iso_pct, _ = ctx.diff(vis_rgb, iso_rgb)
    if iso_pct < 3.0:
        raise RuntimeError(f"{tag}-Isolate (Shift+H) änderte Framebuffer kaum ({iso_pct:.2f}%)")

    QTest.keyClick(win, Qt.Key.Key_H, Qt.KeyboardModifier.AltModifier)
    clear_select_fn()
    ctx.pump(60)
    if be.quick_hide_active or ctx.diff(vis_rgb, ctx.grab())[0] > 1.2:
        raise RuntimeError(f"Alt+H nach {tag}-Isolate stellte Zustand/Framebuffer nicht wieder her")
    return hide_pct, iso_pct


# ------------------------------------------------------------------ Steps 1..7


def step1_unified_open_and_gl_render(ctx: Any, arts: list[str]) -> tuple[str, str]:
    from PySide6.QtTest import QTest
    from ui.map_overlay import VIEW_3D

    win = ctx.win
    if not win.open_workspace_file(ctx.staged_vmf, check_dirty=False):
        raise RuntimeError(f"Unified-Open abgelehnt für {ctx.staged_vmf}")
    win.wait_for_pending_io()
    ctx.pump(80)
    be = win.scene_controller.vmf_backend
    if not win.session.is_vmf_overlay_mode or be is None:
        raise RuntimeError("VMF-Overlay-Modus nach Unified-Open nicht aktiv")
    win.map_editor.set_view_mode(VIEW_3D, user=True)
    ctx.pump(120)
    vp = win.viewport_3d
    if vp is None or not QTest.qWaitForWindowExposed(win, 3000):
        raise RuntimeError("3D-Viewport nicht bereit/exponiert")
    ctx.be, ctx.vp = be, vp
    rgb = ctx.grab("step1_open_3d.png", arts)
    ctx.gl_info = ctx.read_gl_info()
    mean_l, std_l, uniq = ctx.non_uniform(rgb)
    if std_l < 4.0 or uniq < 32:
        raise RuntimeError(f"3D-Framebuffer leer/uniform (mean={mean_l:.1f}, std={std_l:.2f}, colors={uniq})")
    ctx.ground_xyz = _find_clear_ground_spot(be)
    return (
        STATUS_PASS,
        f"{be.base_data.scene_name} ({be.base_data.stats.triangles:,} Tris), "
        f"{rgb.shape[1]}x{rgb.shape[0]} (std={std_l:.1f}, colors={uniq})",
    )


def step2_zero_px_layout_stability(ctx: Any, _arts: list[str]) -> tuple[str, str]:
    from ui.collapsible_drawer import CollapsibleAdvancedSection

    win, vp, be = ctx.win, ctx.vp, ctx.be
    expected_tabs = ["Scene", "World & Style", "Check", "Build"]
    actual_tabs = [win.workflow_tabs.tabText(i).replace("&&", "&") for i in range(win.workflow_tabs.count())]
    if actual_tabs != expected_tabs:
        raise RuntimeError(f"Tab-Titel unerwartet: {actual_tabs!r}")
    first_ent = next(iter(be.objects.active_objects()), None)
    if first_ent is not None:
        win._vmf_presenter.on_object_selected(first_ent.object_id)
    prev_pair = (-1, -1)
    for _ in range(12):
        ctx.pump(25)
        cur = (win.width(), vp.width())
        if cur == prev_pair:
            break
        prev_pair = cur
    base_win_w, base_vp_w, base_stack_w = win.width(), vp.width(), win.map_stack.width()

    def _check_0px(ctx_lbl: str) -> None:
        if (win.width(), vp.width(), win.map_stack.width()) != (base_win_w, base_vp_w, base_stack_w):
            raise RuntimeError(
                f"Layout-Sprung bei {ctx_lbl}: Δwin={win.width() - base_win_w}px, "
                f"Δvp3d={vp.width() - base_vp_w}px, Δstack={win.map_stack.width() - base_stack_w}px"
            )

    toggled = 0
    for tab_idx, tab_name in enumerate(expected_tabs):
        win.workflow_tabs.setCurrentIndex(tab_idx)
        ctx.pump(35)
        _check_0px(f"Tab '{tab_name}'")
        for dr in win.workflow_tabs.widget(tab_idx).findChildren(CollapsibleAdvancedSection):
            if dr.minimumSizeHint().width() != 0:
                raise RuntimeError(f"Drawer {dr.title!r}: minimumSizeHint().width()={dr.minimumSizeHint().width()}")
            was_exp = dr.is_expanded
            for tgt in (True, False):
                if dr.toggle_button.isVisible() and dr.is_expanded != tgt:
                    dr.toggle_button.click()
                else:
                    dr.set_expanded(tgt, persist=False)
                ctx.pump(20)
                _check_0px(f"Tab '{tab_name}' Drawer '{dr.title}' exp={tgt}")
            if dr.is_expanded != was_exp:
                dr.set_expanded(was_exp, persist=False)
                ctx.pump(15)
            toggled += 1
    win.workflow_tabs.setCurrentIndex(0)
    win._vmf_presenter.on_object_selected(None)
    ctx.pump(30)
    _check_0px("Rückkehr Scene-Tab")
    if toggled < 5:
        raise RuntimeError(f"Zu wenige Drawers geprüft ({toggled})")
    return STATUS_PASS, f"4/4 Tabs + {toggled} Drawers auf/zu: 0 px Drift (Fenster={base_win_w}px, 3D-Viewport={base_vp_w}px)"


def step3_quick_hide_entity_and_mprefab(ctx: Any, arts: list[str]) -> tuple[str, str]:
    from PySide6.QtGui import QShortcut
    from core import RegisterMprefabDefinition
    from core.scene import VmfSelectionRef
    from ui.studio_workspace_tabs import find_ambiguous_window_shortcuts

    win, be = ctx.win, ctx.be
    gx, gy, gz = ctx.ground_xyz
    ambiguous: list[str] = []
    if find_ambiguous_window_shortcuts(win):
        raise RuntimeError(f"Mehrdeutige Window-Shortcuts: {find_ambiguous_window_shortcuts(win)}")
    for sc in win.findChildren(QShortcut):
        sc.activatedAmbiguously.connect(lambda s=sc: ambiguous.append(s.key().toString()))

    mdl, kv = _pick_visible_prop_model(be, ctx.game_dir is not None)
    added = win.scene_controller.add_entity("prop_static", (gx - 96.0, gy, gz), angles=(0.0, 30.0, 0.0), model=mdl, keyvalues=kv, ground_snap=True)
    if added is None:
        raise RuntimeError("Test-prop_static konnte nicht platziert werden")
    ent_id = added.object_id
    win._vmf_presenter.sync_views(refresh_panel=True)
    ctx.pump(180)
    eobj = be.objects.get(ent_id)
    assert eobj is not None
    _set_camera_view(ctx, target_xyz=(eobj.origin[0], eobj.origin[1], eobj.origin[2] + 48.0), yaw_deg=35.0, pitch_deg=24.0, distance_hu=420.0)
    e_hid, e_iso = _verify_quick_hide_cycle(
        ctx, tag="entity",
        select_fn=lambda: win._vmf_presenter.on_object_selected(ent_id),
        clear_select_fn=lambda: win._vmf_presenter.on_object_selected(None),
        check_hidden_fn=lambda: ent_id in be.quick_hide_state.hidden_object_ids,
        check_isolated_fn=lambda: ent_id in be.quick_hide_state.isolated_object_ids,
        arts=arts,
    )

    mp_def, mp_src = ctx.load_mprefab()
    win.project_controller.execute(RegisterMprefabDefinition(mp_def))
    win._vmf_presenter.selection_presenter.on_mprefab_place_3d(mp_def.asset_id, gx + 144.0, gy, gz, 0.0, 0.0)
    ctx.pump(250)
    mp_insts = be.overlay.mprefab_instances()
    if not mp_insts:
        raise RuntimeError("Test-.mprefab konnte nicht platziert werden")
    mp = mp_insts[-1]
    mp_ref = VmfSelectionRef("mprefab", mp.instance_id)
    _set_camera_view(ctx, target_xyz=(mp.origin[0], mp.origin[1], mp.origin[2] + 72.0), yaw_deg=40.0, pitch_deg=22.0, distance_hu=520.0)
    m_hid, m_iso = _verify_quick_hide_cycle(
        ctx, tag="mprefab",
        select_fn=lambda: win._vmf_presenter.selection_presenter.on_vmf_ref_selected("mprefab", mp.instance_id),
        clear_select_fn=lambda: win._vmf_presenter.selection_presenter.on_vmf_ref_selected(None, None),
        check_hidden_fn=lambda: mp_ref in be.quick_hide_state.hidden_refs,
        check_isolated_fn=lambda: mp_ref in be.quick_hide_state.isolated_refs,
        arts=arts,
    )
    if ambiguous:
        raise RuntimeError(f"Mehrdeutige QShortcut-Auslösungen: {ambiguous}")
    return STATUS_PASS, f"Entity H={e_hid:.2f}%/Shift+H={e_iso:.1f}% · .mprefab ({mp_src}) H={m_hid:.2f}%/Shift+H={m_iso:.1f}% · Alt+H-Restore OK"


def step4_command_palette_live_jumps(ctx: Any, arts: list[str]) -> tuple[str, str]:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from ui.command_palette_service import parse_minimap_sector_query

    win, vp, be = ctx.win, ctx.vp, ctx.be
    _gx, _gy, gz = ctx.ground_xyz
    b = be.surface.bounds
    parsed_sec = parse_minimap_sector_query("B2", (float(b.min_x), float(b.max_x), float(b.min_y), float(b.max_y)), default_z=gz)
    if parsed_sec is None:
        raise RuntimeError("Sektor B2 für diese Map-Bounds nicht verfügbar")
    sec_code, (sx, sy, _sz) = parsed_sec
    _set_camera_view(ctx, target_xyz=(sx + 4096.0, sy - 4096.0, gz + 300.0), yaw_deg=10.0, pitch_deg=30.0, distance_hu=1500.0)

    def _palette_run(query: str) -> None:
        vp.canvas.setFocus()
        ctx.pump(35)
        QTest.keyClick(win, Qt.Key.Key_K, Qt.KeyboardModifier.ControlModifier)
        ctx.pump(70)
        pop = win.command_palette_controller.popup
        if pop is None or not pop.isVisible():
            raise RuntimeError(f"Ctrl+K öffnete Popup nicht (Query={query!r})")
        QTest.keyClicks(pop.search_edit, query)
        ctx.pump(60)
        QTest.keyClick(pop.search_edit, Qt.Key.Key_Return)
        ctx.pump(80)
        if pop.isVisible():
            raise RuntimeError(f"CommandPalettePopup schloss nach Enter nicht (Query={query!r})")

    _palette_run("B2")
    tx, ty, *_ = _camera_pose_world(vp)
    sec_err = math.hypot(tx - sx, ty - sy)
    if sec_err > 4.0:
        raise RuntimeError(f"Sektor-{sec_code}-Sprung ungenau: Δ={sec_err:.2f} HU")

    hid_ents = [o for o in be.objects.active_objects() if o.hammer_id is not None]
    if not hid_ents:
        raise RuntimeError("Keine Entity mit HammerID in der VMF")
    tgt = max(hid_ents, key=lambda o: math.hypot(o.origin[0] - sx, o.origin[1] - sy))
    hid = int(tgt.hammer_id)  # type: ignore[arg-type]
    _palette_run(f"#{hid}")
    tx2, ty2, tz2, *_ = _camera_pose_world(vp)
    ent_err = math.dist((tx2, ty2, tz2), (float(tgt.origin[0]), float(tgt.origin[1]), float(tgt.origin[2])))
    if ent_err > 4.0 or win.scene_controller.selected_object_id != tgt.object_id:
        raise RuntimeError(f"#{hid}-Sprung fehlgeschlagen (Δ={ent_err:.2f} HU, sel={win.scene_controller.selected_object_id})")
    ctx.grab("step4_palette_jump.png", arts)
    return STATUS_PASS, f"Sektor {sec_code} Δ={sec_err:.2f} HU · #{hid} ({tgt.classname}) Δ={ent_err:.2f} HU · Popup sauber geschlossen"


def step5_qwertz_altgr_bookmark_guard(ctx: Any, _arts: list[str]) -> tuple[str, str]:
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    win, vp, be = ctx.win, ctx.vp, ctx.be
    gx, gy, gz = ctx.ground_xyz
    _set_camera_view(ctx, target_xyz=(gx + 600.0, gy - 600.0, gz + 220.0), yaw_deg=48.0, pitch_deg=26.0, distance_hu=1100.0)
    vp.canvas.setFocus()
    ctx.pump(40)
    for key_d in (Qt.Key.Key_1, Qt.Key.Key_7, Qt.Key.Key_8, Qt.Key.Key_9):
        QTest.keyClick(win, key_d, Qt.KeyboardModifier.ControlModifier)
    ctx.pump(50)
    bm_before = {bm.slot: bm for bm in be.camera_bookmarks}
    if not {1, 7, 8, 9}.issubset(bm_before):
        raise RuntimeError(f"Ctrl+1/7/8/9 speicherten Bookmarks nicht ({sorted(bm_before)})")

    _set_camera_view(ctx, target_xyz=(gx - 1200.0, gy + 1100.0, gz + 420.0), yaw_deg=172.0, pitch_deg=18.0, distance_hu=1950.0)
    cam_before = _camera_pose_world(vp)

    ent = next((o for o in be.objects.active_objects() if not o.locked and o.origin_layer != "procedural_zone"), None)
    if ent is None:
        raise RuntimeError("Keine editierbare Entity für Inspector-Feld")
    win.workflow_tabs.setCurrentIndex(0)
    win._vmf_presenter.on_object_selected(ent.object_id)
    ctx.pump(50)
    kv_ed = win.vmf_inspector_panel.kv_editor
    kv_ed.kv_key_combo.setCurrentText("targetname")
    ctx.pump(30)
    kv_edit = kv_ed.kv_val_edit
    orig_tn = kv_edit.text()
    kv_edit.clear()
    kv_edit.setFocus()
    ctx.pump(40)
    if QApplication.focusWidget() is not kv_edit:
        raise RuntimeError("Inspector-Keyvalue-Feld erhielt keinen Fokus")

    altgr = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier
    grid_before = float(vp.canvas._brush_blockout.grid_hu)
    for digit_key in (Qt.Key.Key_7, Qt.Key.Key_8, Qt.Key.Key_9):
        QTest.keyClick(kv_edit, digit_key, altgr)
    ctx.pump(25)
    kv_edit.clear()
    for key_code, mods, glyph in (
        (Qt.Key.Key_7, altgr, "{"),
        (Qt.Key.Key_8, altgr, "["),
        (Qt.Key.Key_9, altgr, "]"),
        (Qt.Key.Key_Comma, Qt.KeyboardModifier.NoModifier, ","),
        (Qt.Key.Key_Period, Qt.KeyboardModifier.NoModifier, "."),
    ):
        ov_ev = QKeyEvent(QEvent.Type.ShortcutOverride, key_code, mods, glyph)
        QApplication.sendEvent(kv_edit, ov_ev)
        if not ov_ev.isAccepted():
            raise RuntimeError(f"ShortcutOverride für {glyph!r} im Inspector-Feld nicht geblockt")
        QApplication.sendEvent(kv_edit, QKeyEvent(QEvent.Type.KeyPress, key_code, mods, glyph))
        QApplication.sendEvent(kv_edit, QKeyEvent(QEvent.Type.KeyRelease, key_code, mods, glyph))
    ctx.pump(45)

    typed = kv_edit.text()
    grid_after_input = float(vp.canvas._brush_blockout.grid_hu)
    cam_after = _camera_pose_world(vp)
    move_hu = math.dist(cam_before[:3], cam_after[:3])
    ang_drift = max(abs(cam_after[i] - cam_before[i]) for i in (3, 4, 5))
    kv_edit.setText(orig_tn)
    vp.canvas.setFocus()
    ctx.pump(25)
    if typed != "{[],.":
        raise RuntimeError(f"AltGr-/Grid-Text fehlt im Inspector-Feld: {typed!r}")
    if grid_after_input != grid_before:
        raise RuntimeError(f"Brush-Grid veränderte sich beim Tippen im Inspector ({grid_before} -> {grid_after_input})")
    if move_hu != 0.0 or ang_drift != 0.0:
        raise RuntimeError(f"Kamera bewegte sich bei AltGr/Grid-Tasten: Δpos={move_hu:.6f} HU, Δang={ang_drift:.6f}")
    if {bm.slot: bm for bm in be.camera_bookmarks} != bm_before:
        raise RuntimeError("Kamera-Bookmarks wurden durch Ctrl+Alt+7/8/9 verändert")

    # Verify Brush-Grid keys ',' / '.' & '[' / ']' on focused 3D canvas step grid cleanly with 0.000 HU camera drift!
    QTest.keyClick(vp.canvas, Qt.Key.Key_Period)
    ctx.pump(20)
    grid_up = float(vp.canvas._brush_blockout.grid_hu)
    QTest.keyClick(vp.canvas, Qt.Key.Key_Comma)
    ctx.pump(20)
    grid_back = float(vp.canvas._brush_blockout.grid_hu)
    QTest.keyClick(vp.canvas, Qt.Key.Key_BracketRight)
    QTest.keyClick(vp.canvas, Qt.Key.Key_BracketLeft)
    ctx.pump(20)
    cam_after_grid = _camera_pose_world(vp)
    grid_cam_drift = math.dist(cam_before[:3], cam_after_grid[:3])
    if grid_up <= grid_before or grid_back != grid_before or grid_cam_drift != 0.0:
        raise RuntimeError(
            f"Brush-Grid-Tasten [, ], ',', '.' fehlerhaft (vor={grid_before}, hoch={grid_up}, zurück={grid_back}, Δcam={grid_cam_drift:.4f})"
        )
    return STATUS_PASS, f"Bookmark #1 OK · Feld={typed!r} · Grid {grid_before:g}->{grid_up:g}->{grid_back:g} HU · Drift={move_hu:.3f} HU"


def step6_cutaway_spotlight_and_undo(ctx: Any, arts: list[str]) -> tuple[str, str]:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    win, vp, be = ctx.win, ctx.vp, ctx.be
    gx, gy, gz = ctx.ground_xyz
    cut_target, cut_z, cut_dist = _find_cutaway_target(be)
    win._vmf_presenter.on_object_selected(None)
    _set_camera_view(ctx, target_xyz=cut_target, yaw_deg=35.0, pitch_deg=52.0, distance_hu=cut_dist)
    cut_off_rgb = ctx.grab("step6a_cutaway_off.png", arts)
    vp.z_cutaway_button.z_slider.setValue(int(round(cut_z)))
    ctx.pump(60)
    eff_z = vp.effective_cutaway_z()
    if eff_z is None or abs(eff_z - round(cut_z)) > 2.0 or win.map_editor.effective_cutaway_z() != eff_z:
        raise RuntimeError(f"Z-Cutaway nicht synchron aktiviert (eff_z={eff_z}, soll≈{cut_z:.0f})")
    cut_on_rgb = ctx.grab("step6a_cutaway_on.png", arts)
    cut_diff, cut_pct, _ = ctx.diff(cut_off_rgb, cut_on_rgb)
    if cut_pct < 1.0 or cut_diff < 1.5:
        raise RuntimeError(f"Z-Cutaway zeigte zu geringe GPU-Änderung (diff={cut_diff:.2f}, changed={cut_pct:.2f}%)")
    vp.z_cutaway_button.reset_button.click()
    ctx.pump(55)
    if vp.effective_cutaway_z() is not None or ctx.diff(cut_off_rgb, ctx.grab())[0] > 1.2:
        raise RuntimeError("Z-Cutaway-Reset stellte Zustand/GPU-Bild nicht wieder her")

    orig_light, orig_cone, orig_inner = "24 28 36 25", "18", "8"
    spot_origin = (gx, gy + 160.0, gz + 176.0)
    spot = win.scene_controller.add_entity(
        "light_spot", spot_origin, angles=(-90.0, 0.0, 0.0),
        keyvalues=(
            ("pitch", "-90"), ("_light", orig_light), ("_lightHDR", "-1 -1 -1 1"), ("_lightscaleHDR", "1"),
            ("_cone", orig_cone), ("_inner_cone", orig_inner), ("_exponent", "1"),
            ("_fifty_percent_distance", "480"), ("_zero_percent_distance", "1400"),
        ),
        ground_snap=False,
    )
    if spot is None:
        raise RuntimeError("Test-light_spot konnte nicht platziert werden")
    spot_id = spot.object_id
    win._vmf_presenter.sync_views(refresh_panel=True)
    _set_camera_view(ctx, target_xyz=(spot_origin[0], spot_origin[1], gz + 24.0), yaw_deg=28.0, pitch_deg=44.0, distance_hu=420.0)
    win._vmf_presenter.on_object_selected(spot_id)
    ctx.pump(60)
    kv_ed = win.vmf_inspector_panel.kv_editor
    if kv_ed._obj is None or kv_ed._obj.object_id != spot_id:
        raise RuntimeError("Inspector zeigt das ausgewählte light_spot nicht an")

    undo_before = be.history.undo_depth
    lit_before = ctx.grab("step6b_spot_before.png", arts)
    kv_ed.kv_changed.emit(spot_id, {"_light": "255 180 60 220", "_cone": "52", "_inner_cone": "34"}, False)
    ctx.pump(30)
    if not be.history.has_active_preview:
        raise RuntimeError("Spotlight-Preview aktivierte keinen Preview-Zustand")
    kv_ed.kv_changed.emit(spot_id, {"_light": "255 210 90 500", "_cone": "82", "_inner_cone": "62"}, False)
    ctx.pump(45)
    lit_prev = ctx.grab("step6b_spot_preview.png", arts)
    _, prev_pct, prev_dl = ctx.diff(lit_before, lit_prev)
    if prev_dl <= 0.4 or prev_pct < 0.5:
        raise RuntimeError(f"Spotlight-Preview änderte GPU-Helligkeit nicht (Δluma={prev_dl:+.2f}, {prev_pct:.2f}%)")
    kv_ed.kv_changed.emit(spot_id, {"_light": "255 210 90 500", "_cone": "82", "_inner_cone": "62"}, True)
    ctx.pump(50)
    if be.history.has_active_preview or (be.history.undo_depth - undo_before) != 1:
        raise RuntimeError(f"Spotlight-Commit muss exakt 1 Undo-Eintrag erzeugen (Δ={be.history.undo_depth - undo_before})")
    lit_comm = ctx.grab("step6b_spot_commit.png", arts)
    _, comm_pct, comm_dl = ctx.diff(lit_before, lit_comm)
    if comm_dl <= 0.4 or comm_pct < 0.5:
        raise RuntimeError(f"Spotlight-Commit zeigte keine reale Helligkeitsänderung (Δluma={comm_dl:+.2f})")

    vp.canvas.setFocus()
    ctx.pump(30)
    QTest.keyClick(win, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    ctx.pump(60)
    if be.history.undo_depth != undo_before:
        raise RuntimeError(f"Ctrl+Z stellte Undo-Tiefe nicht wieder her ({be.history.undo_depth} != {undo_before})")
    r_spot = be.objects.get(spot_id)
    r_kv = {str(k).lower(): str(v) for k, v in (r_spot.kv if r_spot is not None else ())}
    if r_kv.get("_light") != orig_light or r_kv.get("_cone") != orig_cone:
        raise RuntimeError(f"Ctrl+Z stellte light_spot-KVs nicht wieder her: {r_kv}")
    lit_undo = ctx.grab("step6b_spot_undo.png", arts)
    undo_diff = ctx.diff(lit_before, lit_undo)[0]
    if undo_diff > 1.2:
        raise RuntimeError(f"Ctrl+Z stellte GPU-Bild nicht wieder her (diff={undo_diff:.2f})")
    return STATUS_PASS, f"Z-Cutaway@{eff_z:.0f}HU={cut_pct:.1f}% Pixel · Spot Δluma={comm_dl:+.2f} ({comm_pct:.1f}% Pixel, Undo=+1) · Ctrl+Z diff={undo_diff:.2f}"


def step7_fast_region_cordon_compile(ctx: Any, arts: list[str]) -> tuple[str, str]:
    from core.scene import fit_cordon_around_point
    from source.compiler.profiles import CompileProfile
    from source.export_and_compile_service import ExportAndCompileService, VmfSceneCompilePrepRequest
    from source.vmf_scene_io_service import VmfSceneExportRequest, VmfSceneIoService

    win, be = ctx.win, ctx.be
    gx, gy, gz = ctx.ground_xyz
    win.workflow_tabs.setCurrentIndex(3)
    cordon = fit_cordon_around_point(
        (gx, gy, gz), bounds=None, half_xy_hu=1024.0, z_pad_down_hu=256.0, z_pad_up_hu=768.0, enabled=True, snap_grid_hu=64.0
    )
    win._vmf_presenter.on_cordon_changed(cordon, True)
    _set_camera_view(ctx, target_xyz=(gx, gy, gz + 128.0), yaw_deg=45.0, pitch_deg=35.0, distance_hu=2400.0)
    ctx.pump(60)
    ctx.grab("step7_cordon_box.png", arts)

    if ctx.vbsp_path is not None and ctx.game_dir is not None:
        svc = ExportAndCompileService()
        prep = svc.prepare_vmf_scene_compile(
            VmfSceneCompilePrepRequest(
                backend=be,
                compiler_executable=ctx.vbsp_path,
                game_dir=ctx.game_dir,
                compile_profile=CompileProfile.FAST_REGION_CORDON,
                staging_base_dir=ctx.tmp_root / "cordon_compile_stage",
            )
        )
        if not prep.success or prep.job is None:
            raise RuntimeError(f"FAST_REGION_CORDON Staging fehlgeschlagen: {prep.error_message}")
        job = replace(
            prep.job,
            vbsp_request=replace(prep.job.vbsp_request, timeout_seconds=float(ctx.cordon_timeout)),
            lighting_request=(
                replace(prep.job.lighting_request, timeout_seconds=float(ctx.cordon_timeout))
                if prep.job.lighting_request is not None
                else None
            ),
            deploy_config=None,
        )
        cres = svc.execute_compile_job(job).compile_result
        staged_cordon_vmf = job.vbsp_request.input_vmf_path
        prt_path, lin_path, bsp_path = staged_cordon_vmf.with_suffix(".prt"), staged_cordon_vmf.with_suffix(".lin"), cres.output_bsp_path
        if not cres.success or cres.return_code != 0:
            diag = "; ".join(f"[{d.code}] {d.message}" for d in cres.diagnostics[:4])
            raise RuntimeError(f"FAST_REGION_CORDON fehlgeschlagen (stage={cres.stage.value}, rc={cres.return_code}): {diag}")
        if lin_path.exists() or cres.leak_pointfile_path is not None:
            raise RuntimeError(f"Cordon-Compile meldete Leak (.lin existiert: {lin_path})")
        if not prt_path.is_file() or prt_path.stat().st_size <= 0:
            raise RuntimeError(f".prt-Portaldatei fehlt/leer (0-Leak-Beweis): {prt_path}")
        if bsp_path is None or not bsp_path.is_file() or bsp_path.stat().st_size <= 0:
            raise RuntimeError(f"Erzeugte .bsp-Datei fehlt/leer: {bsp_path}")
        ctx.verify_source_untouched()
        return (
            STATUS_PASS,
            f"Echter Compile OK ({ctx.toolchain_label}, rc=0, {cres.duration_seconds:.1f}s) · "
            f".prt={prt_path.stat().st_size:,} B (0 Leaks) · .bsp={bsp_path.stat().st_size:,} B",
        )

    cordon_out = ctx.tmp_root / "cordon_export_stage" / f"{be.base_data.scene_name}_cordon.vmf"
    cordon_out.parent.mkdir(parents=True, exist_ok=True)
    exp = VmfSceneIoService().export_scene(
        VmfSceneExportRequest(
            source_vmf_path=ctx.staged_vmf,
            overlay=be.overlay,
            procedural_objects=tuple(be.evaluated_procedural_objects()),
            output_vmf_path=cordon_out,
            apply_cordon=True,
        )
    )
    if not exp.report.cordon_applied:
        raise RuntimeError("Cordon-Export wurde nicht angewendet")
    audit = ctx.audit_cordon(cordon_out, cordon)
    ctx.verify_source_untouched()
    return (
        STATUS_EXPORT_SEALED_OK,
        f"Versiegelter Cordon-VMF-Export ({cordon_out.stat().st_size:,} B): {audit} ({ctx.toolchain_label})",
    )
