"""Etappe 1–3 live-desktop & real-GPU Probefahrt verification steps (Steps 8–12).

Invoked exclusively by :mod:`tools.desktop_probefahrt` with the shared runtime
context. Never imported by ``core/``, ``source/``, or ``ui/``, and never imports
:mod:`tools.desktop_probefahrt` (keeps the tool dependency graph strictly acyclic).
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import struct
import threading
import time
from typing import Any, Callable, TypeVar

import numpy as np

from tools.desktop_probefahrt_steps import STATUS_PASS, _set_camera_view

T = TypeVar("T")


def _run_while_pumping_qt(app: Any, fn: Callable[[], T], timeout_s: float = 20.0) -> T:
    box: dict[str, Any] = {}
    done = threading.Event()

    def _worker() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001
            box["exc"] = exc
        finally:
            done.set()

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    deadline = time.monotonic() + timeout_s
    while not done.is_set() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    th.join(timeout=1.0)
    app.processEvents()
    if not done.is_set():
        raise TimeoutError(f"Live-MCP-Anfrage lief nach {timeout_s:.1f}s ins Timeout")
    if "exc" in box:
        raise box["exc"]
    return box["value"]


def _build_pbr_monolith_glb_bytes() -> bytes:
    """Build a valid high-contrast glTF 2.0 ``.glb`` (3.2m x 3.2m x 4.4m) with embedded PBR PNGs."""
    from PIL import Image

    def _png(rgba: tuple[int, int, int, int], stripe: tuple[int, int, int, int] | None = None) -> bytes:
        img = Image.new("RGBA", (32, 32), rgba)
        if stripe is not None:
            px = img.load()
            for y in range(32):
                for x in range(32):
                    if ((x // 4) + (y // 4)) % 2 == 0:
                        px[x, y] = stripe
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def _box_mesh(hx: float, hy_top: float, hz: float) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]], list[tuple[float, float]], list[int]]:
        x0, x1, y0, y1, z0, z1 = -hx, hx, 0.0, hy_top, -hz, hz
        faces = [
            (((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)), (0.0, 0.0, 1.0)),
            (((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)), (0.0, 0.0, -1.0)),
            (((x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)), (1.0, 0.0, 0.0)),
            (((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)), (-1.0, 0.0, 0.0)),
            (((x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)), (0.0, 1.0, 0.0)),
            (((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)), (0.0, -1.0, 0.0)),
        ]
        pos: list[tuple[float, float, float]] = []
        nrm: list[tuple[float, float, float]] = []
        uvs: list[tuple[float, float]] = []
        idx: list[int] = []
        for quad, n in faces:
            base = len(pos)
            pos.extend(quad)
            nrm.extend([n] * 4)
            uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
            idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])
        return pos, nrm, uvs, idx

    pos, nrm, uvs, idx = _box_mesh(1.6, 4.4, 1.6)
    bin_buf = bytearray()
    bvs: list[dict[str, Any]] = []
    accs: list[dict[str, Any]] = []

    def _bv(raw: bytes, target: int | None = None) -> int:
        while len(bin_buf) % 4:
            bin_buf.append(0)
        off = len(bin_buf)
        bin_buf.extend(raw)
        entry: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            entry["target"] = target
        bvs.append(entry)
        return len(bvs) - 1

    pb = b"".join(struct.pack("<3f", *p) for p in pos)
    nb = b"".join(struct.pack("<3f", *n) for n in nrm)
    ub = b"".join(struct.pack("<2f", *u) for u in uvs)
    ib = b"".join(struct.pack("<H", i) for i in idx)
    pmin = [min(p[k] for p in pos) for k in range(3)]
    pmax = [max(p[k] for p in pos) for k in range(3)]

    a_pos = len(accs)
    accs.append({"bufferView": _bv(pb, 34962), "componentType": 5126, "count": len(pos), "type": "VEC3", "min": pmin, "max": pmax})
    a_nrm = len(accs)
    accs.append({"bufferView": _bv(nb, 34962), "componentType": 5126, "count": len(nrm), "type": "VEC3"})
    a_uv = len(accs)
    accs.append({"bufferView": _bv(ub, 34962), "componentType": 5126, "count": len(uvs), "type": "VEC2"})
    a_idx = len(accs)
    accs.append({"bufferView": _bv(ib, 34963), "componentType": 5123, "count": len(idx), "type": "SCALAR"})

    # Build a watertight 8-vertex collision box mesh for UCX_PbrMonolith_01 (0 open boundary edges).
    hx, hy_top, hz = 1.6, 4.4, 1.6
    ucx_pos = [
        (-hx, 0.0, -hz), (hx, 0.0, -hz), (hx, hy_top, -hz), (-hx, hy_top, -hz),
        (-hx, 0.0, hz), (hx, 0.0, hz), (hx, hy_top, hz), (-hx, hy_top, hz),
    ]
    ucx_idx = [
        4, 5, 6, 4, 6, 7,
        1, 0, 3, 1, 3, 2,
        5, 1, 2, 5, 2, 6,
        0, 4, 7, 0, 7, 3,
        7, 6, 2, 7, 2, 3,
        0, 1, 5, 0, 5, 4,
    ]
    upb = b"".join(struct.pack("<3f", *p) for p in ucx_pos)
    uib = b"".join(struct.pack("<H", i) for i in ucx_idx)
    a_upos = len(accs)
    accs.append({"bufferView": _bv(upb, 34962), "componentType": 5126, "count": len(ucx_pos), "type": "VEC3", "min": pmin, "max": pmax})
    a_uidx = len(accs)
    accs.append({"bufferView": _bv(uib, 34963), "componentType": 5123, "count": len(ucx_idx), "type": "SCALAR"})

    img_payloads = (
        _png((235, 110, 28, 255), (28, 196, 235, 255)),
        _png((128, 128, 255, 255)),
        _png((0, 150, 90, 255)),
    )
    images = [{"bufferView": _bv(raw), "mimeType": "image/png"} for raw in img_payloads]
    textures = [{"source": i} for i in range(len(images))]
    while len(bin_buf) % 4:
        bin_buf.append(0)

    prim = {"attributes": {"POSITION": a_pos, "NORMAL": a_nrm, "TEXCOORD_0": a_uv}, "indices": a_idx, "material": 0}
    ucx_prim = {"attributes": {"POSITION": a_upos}, "indices": a_uidx}
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "PbrMonolith", "mesh": 0},
            {"name": "UCX_PbrMonolith_01", "mesh": 1},
        ],
        "meshes": [{"name": "PbrMonolithMesh", "primitives": [prim]}, {"name": "UCXMesh", "primitives": [ucx_prim]}],
        "materials": [
            {
                "name": "pbr_checker",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 2},
                    "metallicFactor": 0.3,
                    "roughnessFactor": 0.55,
                },
                "normalTexture": {"index": 1},
            }
        ],
        "textures": textures,
        "images": images,
        "accessors": accs,
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    jb = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(jb) % 4:
        jb += b" "
    total = 12 + 8 + len(jb) + 8 + len(bin_buf)
    return (
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(jb), 0x4E4F534A) + jb
        + struct.pack("<II", len(bin_buf), 0x004E4942) + bytes(bin_buf)
    )


def _select_thawable_base_wall(be: Any) -> tuple[Any, tuple[float, float, float], tuple[float, float, float], float, float]:
    """Pick a visible, non-sealer, non-displacement Base-VMF wall solid with a clear outward face."""
    from core.scene.vmf_world_brush_thaw import check_base_solid_thaw_protection

    best: tuple[float, Any, tuple[float, float, float], tuple[float, float, float], float, float] | None = None
    for snap in be.base_data.base_solids:
        if snap.has_displacement or snap.solid_id in be.overlay.replaced_world_solid_ids:
            continue
        prot, _ = check_base_solid_thaw_protection(
            snap,
            base_inspection_volumes=be.base_data.inspection_volumes,
            base_solids=be.base_data.base_solids,
            overlay=be.overlay,
        )
        if prot is not None:
            continue
        sx = float(snap.bounds_max[0] - snap.bounds_min[0])
        sy = float(snap.bounds_max[1] - snap.bounds_min[1])
        sz = float(snap.bounds_max[2] - snap.bounds_min[2])
        if sz < 112.0:
            continue
        # Prefer thin upright walls where one horizontal axis is >= 144 HU and thickness <= 128 HU.
        cx = 0.5 * (float(snap.bounds_min[0]) + float(snap.bounds_max[0]))
        cy = 0.5 * (float(snap.bounds_min[1]) + float(snap.bounds_max[1]))
        cz = 0.5 * (float(snap.bounds_min[2]) + float(snap.bounds_max[2]))
        if sx <= 128.0 and sy >= 144.0:
            width_u, thick, n_cand = sy, sx, ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0))
        elif sy <= 128.0 and sx >= 144.0:
            width_u, thick, n_cand = sx, sy, ((0.0, 1.0, 0.0), (0.0, -1.0, 0.0))
        else:
            continue
        # Check which outward face has an unobstructed camera line-of-sight of >= 220 HU.
        for nx, ny, nz in n_cand:
            face_start = (
                cx + nx * (0.5 * thick + 8.0),
                cy + ny * (0.5 * thick + 8.0),
                cz,
            )
            hit = be.surface.raycast(face_start, (nx, ny, nz), 380.0)
            clearance = 380.0 if hit is None else float(hit.distance_hu)
            if clearance < 180.0:
                continue
            score = min(width_u, 512.0) * min(sz, 320.0) + clearance * 60.0
            if best is None or score > best[0]:
                best = (score, snap, (cx, cy, cz), (nx, ny, nz), width_u, sz)
    if best is None:
        raise RuntimeError("Kein freies, auftaubares Basis-VMF-Wandsolid mit freier Sichtachse gefunden")
    _, snap, center, normal, width_u, height_z = best
    return snap, center, normal, width_u, height_z


# ------------------------------------------------------------------ Step 8


def step8_live_mcp_bridge_and_drag_guard(ctx: Any, arts: list[str]) -> tuple[str, str]:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from core.live_bridge_protocol import ERR_BUSY_ACTIVE_GESTURE
    from tools.mapire_mcp import MapireMcpServer

    win, vp, be = ctx.win, ctx.vp, ctx.be
    if win.live_bridge is None or not win.live_bridge.is_listening:
        raise RuntimeError("StudioLiveBridgeTCPServer lauscht nicht auf dem offenen GL-Fenster")
    manifests = list(ctx.sessions_dir.glob("session_*.json"))
    if not manifests:
        raise RuntimeError(f"Kein isoliertes session_*.json-Manifest in {ctx.sessions_dir}")

    gx, gy, gz = ctx.ground_xyz
    win._vmf_presenter.on_object_selected(None)
    _set_camera_view(ctx, target_xyz=(gx + 280.0, gy - 220.0, gz + 72.0), yaw_deg=35.0, pitch_deg=26.0, distance_hu=460.0)
    ctx.pump(60)
    before_rgb = ctx.grab("step8_mcp_before.png", arts)
    undo_before = be.history.undo_depth
    pre_brush_count = len(be.overlay.convex_brushes)

    server = MapireMcpServer(sessions_dir=ctx.sessions_dir)
    try:
        def _rpc(name: str, arguments: dict[str, Any], rid: int) -> dict[str, Any]:
            resp = _run_while_pumping_qt(
                ctx.app,
                lambda: server.handle_message(
                    {"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
                ),
            )
            if resp is None or "result" not in resp:
                raise RuntimeError(f"Ungültige MCP-Antwort für {name}: {resp}")
            return resp["result"]

        st = _rpc("mapire_bridge_status", {}, 1)
        if st.get("isError") or st.get("structuredContent", {}).get("execution_mode") != "live_gui":
            raise RuntimeError(f"Live-MCP-Bridge nicht im live_gui-Modus: {st}")

        # 1) Drag-Guard: active 3D drag gesture MUST reject live writes with STUDIO_BUSY_ACTIVE_GESTURE!
        prev_drag = getattr(vp.canvas, "_drag_mode", None)
        vp.canvas._drag_mode = "orbit"
        try:
            busy_res = _rpc(
                "mapire_apply_scene_batch",
                {
                    "operations": [
                        {
                            "op": "create_convex_brush",
                            "shape": "box",
                            "bounds_min": [gx + 184.0, gy - 316.0, gz],
                            "bounds_max": [gx + 376.0, gy - 124.0, gz + 160.0],
                            "material": "CONCRETE/CONCRETEWALL001A",
                        }
                    ]
                },
                2,
            )
        finally:
            vp.canvas._drag_mode = prev_drag
        busy_sc = busy_res.get("structuredContent") or {}
        if not busy_res.get("isError") or busy_sc.get("error_code") != ERR_BUSY_ACTIVE_GESTURE:
            raise RuntimeError(f"Drag-Guard lehnte Write nicht mit {ERR_BUSY_ACTIVE_GESTURE} ab: {busy_res}")
        if be.history.undo_depth != undo_before or len(be.overlay.convex_brushes) != pre_brush_count:
            raise RuntimeError("Drag-Guard-Ablehnung mutierte trotzdem die Szene")

        # 2) Valid live batch over TCP changes real GPU framebuffer pixels!
        batch_res = _rpc(
            "mapire_apply_scene_batch",
            {
                "operations": [
                    {
                        "op": "create_convex_brush",
                        "shape": "box",
                        "bounds_min": [gx + 184.0, gy - 316.0, gz],
                        "bounds_max": [gx + 376.0, gy - 124.0, gz + 160.0],
                        "material": "CONCRETE/CONCRETEWALL001A",
                    }
                ]
            },
            3,
        )
        if batch_res.get("isError") or not batch_res.get("structuredContent", {}).get("ok"):
            raise RuntimeError(f"Live-MCP-Batch fehlgeschlagen: {batch_res}")
        if be.history.undo_depth != undo_before + 1:
            raise RuntimeError(f"Live-MCP-Batch erzeugte nicht exakt 1 Undo (Δ={be.history.undo_depth - undo_before})")
        ctx.pump(80)
        after_rgb = ctx.grab("step8_mcp_batch.png", arts)
        mean_diff, changed_pct, _ = ctx.diff(before_rgb, after_rgb)
        if changed_pct < 1.5 or mean_diff < 1.5:
            raise RuntimeError(f"Live-MCP-Batch zeigte keinen realen GPU-Pixel-Diff ({changed_pct:.2f}%, diff={mean_diff:.2f})")

        # 3) 1x genuine Ctrl+Z restores exact before GPU framebuffer!
        win.raise_()
        win.activateWindow()
        vp.canvas.setFocus()
        ctx.pump(40)
        QTest.keyClick(win, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        ctx.pump(70)
        if be.history.undo_depth != undo_before or len(be.overlay.convex_brushes) != pre_brush_count:
            raise RuntimeError(
                f"1x Ctrl+Z stellte Szenen-Zustand nach Live-MCP-Batch nicht wieder her "
                f"(undo={be.history.undo_depth} vs {undo_before}, brushes={len(be.overlay.convex_brushes)} vs {pre_brush_count}, "
                f"active={win.isActiveWindow()}, undo_enabled={win._actions['undo'].isEnabled()}, drag={win.has_active_drag_gesture()})"
            )
        undo_rgb = ctx.grab("step8_mcp_undo.png", arts)
        undo_diff = ctx.diff(before_rgb, undo_rgb)[0]
        if undo_diff > 1.2:
            raise RuntimeError(f"1x Ctrl+Z stellte Vorher-GPU-Bild nicht wieder her (diff={undo_diff:.2f})")
    finally:
        server.dispose()

    return (
        STATUS_PASS,
        f"TCP live_gui · Drag-Guard={ERR_BUSY_ACTIVE_GESTURE} · Live-Batch Δ={changed_pct:.1f}% Pixel · 1× Ctrl+Z diff={undo_diff:.2f}",
    )


# ------------------------------------------------------------------ Step 9


def step9_true_scale_gpu_matrix_and_esc_cancel(ctx: Any, arts: list[str]) -> tuple[str, str]:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    win, vp, be = ctx.win, ctx.vp, ctx.be
    win.workflow_tabs.setCurrentIndex(0)

    # 1) .mprefab Live GPU Scale Preview (1.00x -> 1.45x) + Esc Cancel
    mps = be.overlay.mprefab_instances()
    if not mps:
        raise RuntimeError("Kein platziertes .mprefab für Schritt 9 gefunden")
    mp = mps[-1]
    _set_camera_view(ctx, target_xyz=(mp.origin[0], mp.origin[1], mp.origin[2] + 72.0), yaw_deg=40.0, pitch_deg=22.0, distance_hu=480.0)
    win._vmf_presenter.selection_presenter.on_vmf_ref_selected("mprefab", mp.instance_id)
    ctx.pump(70)
    mp_field = win.vmf_inspector_panel.scene_tab.mprefab_card.scale_field
    undo_mp = be.history.undo_depth
    mp_rgb_100 = ctx.grab("step9_mp_100.png", arts)

    t0 = time.perf_counter()
    mp_field._pressed = True
    mp_field._did_drag = True
    mp_field._press_start_value = 1.0
    mp_field.valuePreviewed.emit(1.25)
    mp_field.valuePreviewed.emit(1.45)
    ctx.pump(55)
    mp_prev_ms = (time.perf_counter() - t0) * 1000.0
    if not be.history.has_active_preview or be.history._index != undo_mp:
        raise RuntimeError("Live-Scale-Preview auf .mprefab aktivierte keinen non-committing Preview-Zustand")
    if mp_prev_ms > 1200.0:
        raise RuntimeError(f".mprefab Live-Scale-Preview blockierte Main-Thread ({mp_prev_ms:.1f} ms)")
    mp_rgb_145 = ctx.grab("step9_mp_145.png", arts)
    _, mp_pct, _ = ctx.diff(mp_rgb_100, mp_rgb_145)
    if mp_pct < 0.3:
        raise RuntimeError(f".mprefab Live-Scale 1.00->1.45× zeigte keinen GPU-Matrix-Diff ({mp_pct:.2f}%)")

    mp_field.setFocus()
    ctx.pump(25)
    QTest.keyClick(mp_field, Qt.Key.Key_Escape)
    ctx.pump(60)
    mp_after = next((m for m in be.overlay.mprefab_instances() if m.instance_id == mp.instance_id), None)
    if be.history.has_active_preview or be.history.undo_depth != undo_mp or mp_after is None or abs(mp_after.scale - 1.0) > 1e-3:
        raise RuntimeError(f"Esc-Cancel auf .mprefab stellte Zustand/Scale nicht zurück (scale={getattr(mp_after, 'scale', None)})")
    mp_esc_diff = ctx.diff(mp_rgb_100, ctx.grab("step9_mp_esc.png", arts))[0]
    if mp_esc_diff > 1.2:
        raise RuntimeError(f"Esc-Cancel auf .mprefab stellte GPU-Bild nicht wieder her (diff={mp_esc_diff:.2f})")

    # 2) Stock prop_static Live GPU Scale Preview (1.00x -> 1.45x) + Esc Cancel
    prop_obj = next(
        (o for o in reversed(be.objects.active_objects()) if o.classname == "prop_static" and o.model and not o.locked),
        None,
    )
    if prop_obj is None:
        raise RuntimeError("Kein editierbares prop_static für Schritt 9 gefunden")
    _set_camera_view(
        ctx,
        target_xyz=(prop_obj.origin[0], prop_obj.origin[1], prop_obj.origin[2] + 48.0),
        yaw_deg=35.0,
        pitch_deg=24.0,
        distance_hu=400.0,
    )
    win._vmf_presenter.on_object_selected(prop_obj.object_id)
    ctx.pump(70)
    prop_field = win.vmf_inspector_panel.kv_editor.essential_card.prop_scale_field
    undo_prop = be.history.undo_depth
    prop_rgb_100 = ctx.grab("step9_prop_100.png", arts)

    t1 = time.perf_counter()
    prop_field._pressed = True
    prop_field._did_drag = True
    prop_field._press_start_value = 1.0
    prop_field.valuePreviewed.emit(1.25)
    prop_field.valuePreviewed.emit(1.45)
    ctx.pump(55)
    prop_prev_ms = (time.perf_counter() - t1) * 1000.0
    if not be.history.has_active_preview or be.history._index != undo_prop:
        raise RuntimeError("Live-Scale-Preview auf prop_static aktivierte keinen Preview-Zustand")
    if prop_prev_ms > 1200.0:
        raise RuntimeError(f"prop_static Live-Scale-Preview blockierte Main-Thread ({prop_prev_ms:.1f} ms)")
    prop_rgb_145 = ctx.grab("step9_prop_145.png", arts)
    _, prop_pct, _ = ctx.diff(prop_rgb_100, prop_rgb_145)
    if prop_pct < 0.2:
        raise RuntimeError(f"prop_static Live-Scale 1.00->1.45× zeigte keinen GPU-Matrix-Diff ({prop_pct:.2f}%)")

    prop_field.setFocus()
    ctx.pump(25)
    QTest.keyClick(prop_field, Qt.Key.Key_Escape)
    ctx.pump(60)
    prop_after = be.objects.get(prop_obj.object_id)
    if be.history.has_active_preview or be.history.undo_depth != undo_prop or prop_after is None or abs(prop_after.scale - 1.0) > 1e-3:
        raise RuntimeError(f"Esc-Cancel auf prop_static stellte Zustand/Scale nicht zurück (scale={getattr(prop_after, 'scale', None)})")
    prop_esc_diff = ctx.diff(prop_rgb_100, ctx.grab("step9_prop_esc.png", arts))[0]
    if prop_esc_diff > 1.2:
        raise RuntimeError(f"Esc-Cancel auf prop_static stellte GPU-Bild nicht wieder her (diff={prop_esc_diff:.2f})")

    win._vmf_presenter.on_object_selected(None)
    ctx.pump(35)
    return (
        STATUS_PASS,
        f".mprefab 1.00->1.45× Δ={mp_pct:.2f}% ({mp_prev_ms:.0f}ms, Esc diff={mp_esc_diff:.2f}) · "
        f"prop_static 1.00->1.45× Δ={prop_pct:.2f}% ({prop_prev_ms:.0f}ms, Esc diff={prop_esc_diff:.2f})",
    )


# ------------------------------------------------------------------ Step 10


def step10_direct_glb_pbr_gl_render(ctx: Any, arts: list[str]) -> tuple[str, str]:
    from core import MprefabDefinition, RegisterMprefabDefinition
    from source.glb_read import glb_scene_to_parsed_model, load_glb_scene
    from source.pbr_to_source_vmt import convert_glb_material_to_source
    from ui.mprefab_service import MPREFAB_GL_SCOPE

    win, vp, be = ctx.win, ctx.vp, ctx.be
    glb_dir = ctx.tmp_root / "glb_pbr_step10"
    glb_dir.mkdir(parents=True, exist_ok=True)
    glb_path = glb_dir / "probefahrt_pbr_monolith.glb"
    glb_path.write_bytes(_build_pbr_monolith_glb_bytes())

    scene = load_glb_scene(glb_path, scale_preset="source_52")
    converted = convert_glb_material_to_source(scene.materials[0], asset_id="probefahrt_pbr_monolith")
    vtf_files = [k for k, v in converted.files.items() if k.endswith(".vtf") and v.startswith(b"VTF\x00")]
    if not vtf_files or not converted.has_normal_map:
        raise RuntimeError(f"PBR->VTF-Konvertierung unvollständig (VTFs={vtf_files}, normal={converted.has_normal_map})")

    # Try real compile_glb_to_mprefab (Wine StudioMDL) when game_dir is available; fall back to direct PBR ParsedModel staging.
    mode_lbl = "direct_pbr_mesh"
    defn: MprefabDefinition | None = None
    if ctx.game_dir is not None:
        out = win._mprefab_service.compile_glb_to_mprefab(
            glb_path,
            asset_id="probefahrt_pbr_monolith",
            cache_root=glb_dir / "cache",
            game_dir=ctx.game_dir,
            imported_defs=win.project_controller.state.mprefab_definitions,
        )
        if out.ok and out.item is not None:
            defn = out.item.definition
            mode_lbl = "studiomdl_vtf_mdl"

    if defn is None:
        defn = MprefabDefinition(
            asset_id="probefahrt_pbr_monolith",
            kind="prop",
            model_path="models/mapire_custom/probefahrt_pbr_monolith/probefahrt_pbr_monolith.mdl",
            bounds_min_hu=scene.bounds_min_hu,
            bounds_max_hu=scene.bounds_max_hu,
            collision_solid_count=len(scene.collision_hulls),
            bundle_path=str(glb_path),
            source_format="glb",
            collision_mode="ucx",
        )
        parsed = glb_scene_to_parsed_model(scene, model_path=defn.model_path, max_texture_px=256)
        vp.canvas.stage_parsed_prop_model(defn.model_path, parsed, skin=0, scope=MPREFAB_GL_SCOPE, force_replace=True)

    gx, gy, gz = ctx.ground_xyz
    place_xyz = (gx - 260.0, gy - 200.0, gz)
    win._vmf_presenter.on_object_selected(None)
    _set_camera_view(ctx, target_xyz=(place_xyz[0], place_xyz[1], place_xyz[2] + 96.0), yaw_deg=32.0, pitch_deg=20.0, distance_hu=460.0)
    ctx.pump(60)
    before_rgb = ctx.grab("step10_glb_before.png", arts)

    win.project_controller.execute(RegisterMprefabDefinition(defn))
    win._vmf_presenter.selection_presenter.on_mprefab_place_3d(defn.asset_id, place_xyz[0], place_xyz[1], place_xyz[2], 15.0, 0.0)
    # Wait up to 4s for async MprefabModelPrefetcher to stage the compiled MDL + PBR VTF textures onto GPU.
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline:
        ctx.pump(40)
        if vp.canvas.has_cached_prop_model(defn.model_path, 0, scope=MPREFAB_GL_SCOPE):
            break
    if not vp.canvas.has_cached_prop_model(defn.model_path, 0, scope=MPREFAB_GL_SCOPE):
        parsed = glb_scene_to_parsed_model(scene, model_path=defn.model_path, max_texture_px=256)
        vp.canvas.stage_parsed_prop_model(defn.model_path, parsed, skin=0, scope=MPREFAB_GL_SCOPE, force_replace=True)
        mode_lbl += "+fallback_stage"
    win._vmf_presenter.selection_presenter.on_vmf_ref_selected(None, None)
    ctx.pump(80)
    after_rgb = ctx.grab("step10_glb_pbr.png", arts)
    mean_d, changed_pct, _ = ctx.diff(before_rgb, after_rgb)
    if changed_pct < 1.0 or mean_d < 1.2:
        raise RuntimeError(f"Direct-.glb PBR zeigte keinen ausreichenden GPU-Pixel-Beweis ({changed_pct:.2f}%, diff={mean_d:.2f})")
    ctx.assert_gl_ok("Schritt 10 Direct-.glb PBR")
    return STATUS_PASS, f".glb PBR ({mode_lbl}, {len(vtf_files)} VTFs) gerendert: Δ={changed_pct:.1f}% Pixel (diff={mean_d:.2f}), glError=0"


# ------------------------------------------------------------------ Step 11


def step11_brushwork_ortho_and_vmf_thaw_gpu(ctx: Any, arts: list[str]) -> tuple[str, str]:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from core import make_box_brush, punch_brush_opening_detailed
    from core.convex_brush import remove_convex_brushes, upsert_convex_brush
    from core.convex_brush_csg_safe import OpeningSpec
    from ui.brush_entity_studio_ops import thaw_targeted_base_vmf_solid_studio

    win, vp, be = ctx.win, ctx.vp, ctx.be
    gx, gy, gz = ctx.ground_xyz

    # A) ConvexBrush Blockout + Punch Opening on GPU
    wall_b = make_box_brush(
        be.overlay.next_convex_brush_id(),
        (gx - 32.0, gy + 240.0, gz),
        (gx + 32.0, gy + 560.0, gz + 224.0),
        material="CONCRETE/CONCRETEWALL001A",
        auto_nodraw_hidden=False,
    )
    be.apply_overlay(be.overlay.with_convex_brush(wall_b), record_history=True)
    win.scene_controller.notify_vmf_overlay_mutated()
    win._vmf_presenter.sync_views(refresh_panel=True)
    vp.canvas._brush_renderer.invalidate()
    _set_camera_view(ctx, target_xyz=(gx, gy + 400.0, gz + 112.0), yaw_deg=90.0, pitch_deg=10.0, distance_hu=380.0)
    ctx.pump(70)
    solid_br_rgb = ctx.grab("step11a_brush_solid.png", arts)

    gate_res = punch_brush_opening_detailed(
        wall_b,
        OpeningSpec(face_selector="+x", width_hu=192.0, height_hu=160.0, sill_offset_hu=0.0),
        existing_brushes=be.overlay.convex_brushes,
    )
    nxt_b = remove_convex_brushes(be.overlay.convex_brushes, (wall_b.brush_id,))
    for piece in gate_res.brushes:
        nxt_b = upsert_convex_brush(nxt_b, piece)
    be.apply_overlay(be.overlay.with_brushes_and_entities(nxt_b, be.overlay.brush_entities), record_history=True)
    win.scene_controller.notify_vmf_overlay_mutated()
    win._vmf_presenter.sync_views(refresh_panel=True)
    vp.canvas._brush_renderer.invalidate()
    ctx.pump(70)
    punched_br_rgb = ctx.grab("step11a_brush_punched.png", arts)
    _, br_pct, _ = ctx.diff(solid_br_rgb, punched_br_rgb)
    if br_pct < 1.0:
        raise RuntimeError(f"ConvexBrush Punch Opening zeigte zu geringen GPU-Diff ({br_pct:.2f}%)")

    # B) Perspective <-> Ortho-Snap (F6 Top / F7 Front / F8 Side -> back to Perspective)
    vp.canvas.setFocus()
    ctx.pump(30)
    persp_rgb = ctx.grab("step11b_persp.png", arts)
    ortho_diffs: list[str] = []
    for key_qt, exp_mode in ((Qt.Key.Key_F6, "top"), (Qt.Key.Key_F7, "front"), (Qt.Key.Key_F8, "side")):
        QTest.keyClick(vp.canvas, key_qt)
        ctx.pump(60)
        if vp.canvas._ortho_snap.mode != exp_mode:
            raise RuntimeError(f"Ortho-Snap Taste {exp_mode} wechselte nicht (aktuell={vp.canvas._ortho_snap.mode!r})")
        o_rgb = ctx.grab(f"step11b_ortho_{exp_mode}.png", arts)
        _, opct, _ = ctx.diff(persp_rgb, o_rgb)
        if opct < 2.0:
            raise RuntimeError(f"Ortho-Modus {exp_mode} zeigte keinen GPU-Pixel-Diff ({opct:.2f}%)")
        ortho_diffs.append(f"{exp_mode}={opct:.1f}%")
    # Toggle F8 once more to return cleanly to Perspective!
    QTest.keyClick(vp.canvas, Qt.Key.Key_F8)
    ctx.pump(60)
    if vp.canvas._ortho_snap.is_ortho:
        raise RuntimeError(f"F8-Toggle kehrte nicht zu Perspektive zurück ({vp.canvas._ortho_snap.mode!r})")

    # C) Thaw a real Base-VMF world solid + Punch Opening -> static wall vanishes from World VBO & survives Alt+H!
    snap, center, normal, width_u, height_z = _select_thawable_base_wall(be)
    # Place camera in front of outward normal looking straight through the wall!
    yaw_look = math.degrees(math.atan2(normal[0], normal[1])) % 360.0
    cam_dist = 240.0
    _set_camera_view(ctx, target_xyz=center, yaw_deg=yaw_look, pitch_deg=4.0, distance_hu=cam_dist)
    win._vmf_presenter.on_object_selected(None)
    ctx.pump(80)
    base_before_rgb = ctx.grab("step11c_base_wall_before.png", arts)

    if not thaw_targeted_base_vmf_solid_studio(win, solid_id=snap.solid_id):
        raise RuntimeError(f"Auftauen von Basis-VMF-Solid #{snap.solid_id} fehlgeschlagen")
    if snap.solid_id not in be.overlay.replaced_world_solid_ids:
        raise RuntimeError(f"Solid #{snap.solid_id} nach Thaw nicht in replaced_world_solid_ids")
    thawed_br = next((b for b in be.overlay.convex_brushes if b.source_base_solid_id == snap.solid_id), None)
    if thawed_br is None:
        raise RuntimeError(f"Aufgetauter ConvexBrush für Solid #{snap.solid_id} fehlt")

    # Punch a large central opening so the background shows right through where the static Base-VMF wall stood!
    face_sel = "+x" if abs(normal[0]) >= abs(normal[1]) else "+y"
    open_w = max(64.0, min(224.0, math.floor((width_u - 32.0) / 16.0) * 16.0))
    open_h = max(80.0, min(192.0, math.floor((height_z - 32.0) / 16.0) * 16.0))
    th_gate = punch_brush_opening_detailed(
        thawed_br,
        OpeningSpec(face_selector=face_sel, width_hu=open_w, height_hu=open_h, sill_offset_hu=0.0),
        existing_brushes=be.overlay.convex_brushes,
    )
    nxt_th = remove_convex_brushes(be.overlay.convex_brushes, (thawed_br.brush_id,))
    for p in th_gate.brushes:
        nxt_th = upsert_convex_brush(nxt_th, p)
    be.apply_overlay(be.overlay.with_brushes_and_entities(nxt_th, be.overlay.brush_entities), record_history=True)
    win.scene_controller.notify_vmf_overlay_mutated()
    win._vmf_presenter.selection_presenter.on_vmf_ref_selected(None, None)
    win._vmf_presenter.sync_views(refresh_panel=True)
    vp.canvas._brush_renderer.invalidate()
    ctx.pump(90)
    thaw_punched_rgb = ctx.grab("step11c_base_wall_thaw_punched.png", arts)
    _, thaw_pct, _ = ctx.diff(base_before_rgb, thaw_punched_rgb)
    if thaw_pct < 0.8:
        raise RuntimeError(
            f"Aufgetaute & ausgestempelte Basis-Wand #{snap.solid_id} zeigte keinen Welt-VBO-Durchblick ({thaw_pct:.2f}%)"
        )

    # Press Alt+H (Unhide All) -> thawed wall MUST stay permanently replaced in World VBO!
    vp.canvas.setFocus()
    ctx.pump(30)
    QTest.keyClick(win, Qt.Key.Key_H, Qt.KeyboardModifier.AltModifier)
    ctx.pump(70)
    if snap.solid_id not in be.overlay.replaced_world_solid_ids:
        raise RuntimeError(f"Alt+H entfernte Solid #{snap.solid_id} unerlaubt aus replaced_world_solid_ids")
    alt_h_diff = ctx.diff(thaw_punched_rgb, ctx.grab("step11c_after_alt_h.png", arts))[0]
    if alt_h_diff > 1.2:
        raise RuntimeError(f"Alt+H ließ aufgetaute Basis-Wand im Welt-VBO wieder auftauchen (diff={alt_h_diff:.2f})")

    return (
        STATUS_PASS,
        f"Brush-Opening Δ={br_pct:.1f}% · Ortho({', '.join(ortho_diffs)}) · "
        f"VMF-Thaw #{snap.solid_id} Durchblick Δ={thaw_pct:.1f}% (Alt+H diff={alt_h_diff:.2f})",
    )


# ------------------------------------------------------------------ Step 12


def step12_idle_worker_and_gl_hygiene(ctx: Any, _arts: list[str]) -> tuple[str, str]:
    from PySide6.QtCore import QThread, QThreadPool, QTimer

    win, vp = ctx.win, ctx.vp
    canvas = vp.canvas

    # 1) 0% Idle Polling Timers in open idle Studio window!
    win._vmf_presenter.on_object_selected(None)
    win.statusBar().clearMessage()
    ctx.pump(450)
    active_timers = [
        f"{t.objectName() or type(t).__name__}(parent={type(t.parent()).__name__}, interval={t.interval()}ms, singleShot={t.isSingleShot()})"
        for t in win.findChildren(QTimer)
        if t.isActive()
    ]
    if active_timers:
        raise RuntimeError(f"Aktive Polling-Timer im Ruhezustand gefunden: {active_timers}")

    # Verify GL error is strictly 0 before scene switch & teardown.
    ctx.assert_gl_ok("Schritt 12 vor Szenenwechsel")

    # 2) Scene switch (VMF -> Procedural) + Worker hygiene (0 hanging QThreads)
    win.close_vmf_scene(check_dirty=False)
    win.wait_for_pending_io()
    ctx.pump(180)
    running_after_switch = [
        f"{type(t).__name__}(parent={type(t.parent()).__name__})"
        for t in win.findChildren(QThread)
        if t.isRunning()
    ]
    if running_after_switch:
        raise RuntimeError(f"Hängende QThread-Worker nach Szenenwechsel: {running_after_switch}")

    # 3) Window close + full GL resource & session-manifest teardown hygiene
    win.close()
    ctx.window_closed = True
    ctx.pump(120)

    running_after_close = [
        f"{type(t).__name__}(parent={type(t.parent()).__name__})"
        for t in win.findChildren(QThread)
        if t.isRunning()
    ]
    if running_after_close:
        raise RuntimeError(f"Hängende QThread-Worker nach Fenster-Schließen: {running_after_close}")
    pool_active = int(QThreadPool.globalInstance().activeThreadCount())
    if pool_active != 0:
        raise RuntimeError(f"QThreadPool hat noch {pool_active} laufende Worker nach Teardown")

    # Verify 0 orphaned OpenGL VAOs / VBOs / FBOs / Programs on canvas!
    gl_leaks: list[str] = []
    if getattr(canvas, "_gl_ready", False):
        gl_leaks.append("_gl_ready=True")
    if getattr(canvas, "_gl_ctx", None) is not None:
        gl_leaks.append("_gl_ctx!=None")
    if getattr(canvas, "_gl_fbo", None) is not None:
        gl_leaks.append("_gl_fbo!=None")
    if getattr(canvas, "_vao", None) is not None:
        gl_leaks.append("_vao!=None")
    if getattr(canvas, "_layer_vbos", None):
        gl_leaks.append(f"_layer_vbos={len(canvas._layer_vbos)}")
    if getattr(canvas, "_vmf_gl_batches", None):
        gl_leaks.append(f"_vmf_gl_batches={len(canvas._vmf_gl_batches)}")
    if getattr(canvas, "_structure_gl_batches", None):
        gl_leaks.append(f"_structure_gl_batches={len(canvas._structure_gl_batches)}")
    if hasattr(canvas, "_vao_cache") and len(getattr(canvas._vao_cache, "_vaos", {})) > 0:
        gl_leaks.append(f"_vao_cache={len(canvas._vao_cache._vaos)}")
    if hasattr(canvas, "_prog_cache") and len(getattr(canvas._prog_cache, "_programs", {})) > 0:
        gl_leaks.append(f"_prog_cache={len(canvas._prog_cache._programs)}")
    if hasattr(canvas, "_brush_renderer") and getattr(canvas._brush_renderer, "_world_batches", ()):
        gl_leaks.append(f"_brush_renderer={len(canvas._brush_renderer._world_batches)}")
    if hasattr(canvas, "_clearance_gauge_3d"):
        cg = canvas._clearance_gauge_3d
        if any(getattr(cg, attr, None) is not None for attr in ("_fill_vbo", "_line_vbo", "_xray_vbo")):
            gl_leaks.append("_clearance_gauge_3d_vbos!=None")
    if hasattr(canvas, "_source_details_3d"):
        sd = canvas._source_details_3d
        if any(getattr(sd, attr, None) is not None for attr in ("_solid_vbo", "_ov_fb_vbo", "_line_vbo")) or getattr(sd, "_tex_batches", ()):
            gl_leaks.append("_source_details_3d_gl!=None")
    if gl_leaks:
        raise RuntimeError(f"Verwaiste OpenGL-Ressourcen nach Teardown: {', '.join(gl_leaks)}")

    # Verify 0 orphaned session_*.json manifests in isolated sessions_dir!
    leftover_sessions = sorted(p.name for p in ctx.sessions_dir.glob("session_*.json"))
    if leftover_sessions:
        raise RuntimeError(f"Verwaiste session_*.json nach Fenster-Schließen: {leftover_sessions}")

    return STATUS_PASS, "0 aktive Idle-Timer · 0 hängende QThreads · 0 verwaiste GL-VAOs/VBOs/FBOs/Progs · 0 session_*.json"


__all__ = [
    "step8_live_mcp_bridge_and_drag_guard",
    "step9_true_scale_gpu_matrix_and_esc_cancel",
    "step10_direct_glb_pbr_gl_render",
    "step11_brushwork_ortho_and_vmf_thaw_gpu",
    "step12_idle_worker_and_gl_hygiene",
]
