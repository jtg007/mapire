"""Stateless live-Studio viewport capture, camera readout, and compatibility MCP ops.

Pure Qt view helper paired with :mod:`ui.studio_live_bridge`. Imports zero ``source.*``,
``tools.*``, ``srctools``, or ``mapire_native`` modules directly; all Source/export/compile
operations route through ``window.workspace``.
"""

from __future__ import annotations

from dataclasses import replace
import io
import math
from pathlib import Path
import shutil
import tempfile
import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from core import (
    Base,
    Faction,
    MinimapSettings,
    Point2D,
    ProjectState,
    Resource,
    SculptKind,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    WallShape,
    analyze_terrain,
    ensure_valid,
    generate_terrain,
    measure_symmetry,
    plan_mountain_fortress_layout,
    render_minimap,
)
from core.atomic_io import atomic_write_bytes, prune_temp_capture_dirs
from core.agent_scene_batch import BatchValidationError
from core.empires_build_catalog import BuildingKind
from core.empires_build_rules import EmpiresBuildContext, evaluate_placement_point
from core.mprefab import extract_vmf_mprefabs
from core.mprefab_geometry import (
    MPREFAB_SAFE_COORD_LIMIT_HU,
    collect_mprefab_build_obstacles,
    resolve_mprefab_world_vis_blockers,
)
from core.mprefab_scaling import is_identity_scale, validate_mprefab_scale
from core.scene.vmf_collision_ghost import evaluate_vmf_entity_placement_hull
from core.terrain.alpine_fortress_layout import build_mountain_fortress_default_state
from core.terrain.mountain_fortress_v3_layout import (
    build_four_tier_mountain_fortress_state,
    is_four_tier_alpine_profile,
    normalize_mountain_fortress_profile,
)
from core.terrain.prefab_pocket import pocket_spec_from_stroke

from .blockout_service import BlockoutGlbService
from .mprefab_service import (
    DEFAULT_GLB_SCALE_PRESET,
    get_mprefab_bake_status,
    invalidate_mprefab_scale_status,
    resolve_mprefab_ground_z,
)
from .studio_live_query_ops import resolve_live_camera_spec
from .z_cutaway_controller import ZCutawayState

if TYPE_CHECKING:
    from .main_window import MainWindow

_GL_RENDERER_ENUM: int = 0x1F01
_ARCHETYPES = {s.value.lower(): s for s in TerrainStyle}
_SYMMETRIES = {
    "off": SymmetryMode.OFF,
    "none": SymmetryMode.OFF,
    "point_180": SymmetryMode.POINT_180,
    "point": SymmetryMode.POINT_180,
    "mirror_x": SymmetryMode.MIRROR_X,
    "mirror_y": SymmetryMode.MIRROR_Y,
    "quad_xy": SymmetryMode.QUAD_XY,
    "quad": SymmetryMode.QUAD_XY,
}


def read_window_gl_renderer(window: MainWindow) -> str | None:
    """Safely inspect ``GL_RENDERER`` from an already-initialized 3D viewport without forcing GL creation."""

    app = QApplication.instance()
    if app is not None and app.platformName().lower() == "offscreen":
        return "offscreen"
    vp = window.viewport_3d
    if vp is None:
        return None
    canvas = getattr(vp, "canvas", None)
    if canvas is None or not getattr(canvas, "_gl_ready", False):
        return None
    try:
        canvas.makeCurrent()
        try:
            ctx = canvas.context()
            if ctx is None:
                return None
            funcs = ctx.functions()
            raw = funcs.glGetString(_GL_RENDERER_ENUM)
            if isinstance(raw, bytes):
                return raw.decode("utf-8", errors="replace").strip() or None
            return str(raw).strip() if raw else None
        finally:
            canvas.doneCurrent()
    except Exception:
        return None


def read_live_camera_dict(window: MainWindow) -> dict[str, Any]:
    """Read current 3D OrbitFlyCamera pose (or 2D cursor fallback) in world HU coordinates."""

    vp = window.viewport_3d
    is_3d = bool(vp is not None and window.map_stack.currentWidget() is vp)
    if vp is not None:
        cam = vp.camera
        zs = max(0.05, float(getattr(vp.canvas, "z_scale", 1.0)))
        eye_raw = cam.eye()
        tgt_raw = cam.target
        eye = (float(eye_raw[0]), float(eye_raw[1]), float(eye_raw[2]) / zs)
        tgt = (float(tgt_raw[0]), float(tgt_raw[1]), float(tgt_raw[2]) / zs)
        dx, dy, dz = tgt[0] - eye[0], tgt[1] - eye[1], tgt[2] - eye[2]
        nrm = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
        return {
            "is_3d_active": is_3d,
            "eye_hu": [round(eye[0], 2), round(eye[1], 2), round(eye[2], 2)],
            "target_hu": [round(tgt[0], 2), round(tgt[1], 2), round(tgt[2], 2)],
            "forward": [round(dx / nrm, 5), round(dy / nrm, 5), round(dz / nrm, 5)],
            "yaw": round(float(cam.yaw_deg) % 360.0, 2),
            "pitch": round(float(cam.pitch_deg), 2),
            "distance_hu": round(float(cam.distance_hu), 2),
            "fov": round(float(cam.fov_deg), 2),
        }

    try:
        cx, cy, cz = window.map_editor.cursor_world_xyz()
    except ValueError:
        cx, cy = 0.0, 0.0
        tr = window.project_controller.terrain_result
        if tr is not None:
            hf = tr.heightfield
            cx = max(float(hf.min_x_hu) + 1e-3, min(float(hf.max_x_hu) - 1e-3, 0.0))
            cy = max(float(hf.min_y_hu) + 1e-3, min(float(hf.max_y_hu) - 1e-3, 0.0))
            cz = float(hf.sample_world(cx, cy))
        else:
            cz = 0.0
    eye_z = float(cz) + 4096.0
    return {
        "is_3d_active": False,
        "eye_hu": [round(float(cx), 2), round(float(cy), 2), round(eye_z, 2)],
        "target_hu": [round(float(cx), 2), round(float(cy), 2), round(float(cz), 2)],
        "forward": [0.0, 0.0, -1.0],
        "yaw": 0.0,
        "pitch": 88.0,
        "distance_hu": 4096.0,
        "fov": 55.0,
    }


def apply_camera_pose_to_viewport(vp: Any, cam_spec: Mapping[str, Any]) -> None:
    """Apply ``eye``/``target`` or ``target``+``yaw_deg``/``pitch_deg``/``distance_hu`` to *vp*."""

    cam = vp.camera
    zs = max(0.05, float(getattr(vp.canvas, "z_scale", 1.0)))
    tgt = cam_spec.get("target") or cam_spec.get("target_hu") or cam_spec.get("origin_hu")
    if tgt is not None:
        tx, ty, tz = float(tgt[0]), float(tgt[1]), float(tgt[2]) if len(tgt) >= 3 else 0.0
    else:
        tx, ty, tz = float(cam.target_x), float(cam.target_y), float(cam.target_z) / zs

    eye = cam_spec.get("eye") or cam_spec.get("eye_hu")
    if eye is not None:
        ex, ey, ez = float(eye[0]), float(eye[1]), float(eye[2])
        dx, dy, dz = tx - ex, ty - ey, (tz - ez) * zs
        dist = max(cam.MIN_DISTANCE_HU, min(cam.MAX_DISTANCE_HU, math.sqrt(dx * dx + dy * dy + dz * dz)))
        yaw = math.degrees(math.atan2(dx, dy)) % 360.0
        pitch = max(cam.MIN_PITCH_DEG, min(cam.MAX_PITCH_DEG, math.degrees(math.atan2(-dz, max(1e-6, math.hypot(dx, dy))))))
    else:
        yaw = float(cam_spec.get("yaw_deg", cam_spec.get("yaw", cam.yaw_deg)))
        pitch = float(cam_spec.get("pitch_deg", cam_spec.get("pitch", cam.pitch_deg)))
        dist = float(cam_spec.get("distance_hu", cam.distance_hu))
        dist = max(cam.MIN_DISTANCE_HU, min(cam.MAX_DISTANCE_HU, dist))
    fov = float(cam_spec.get("fov_deg", cam_spec.get("fov", cam.fov_deg)))

    cam.set_target(tx, ty, tz * zs)
    cam.yaw_deg = yaw % 360.0
    cam.pitch_deg = max(cam.MIN_PITCH_DEG, min(cam.MAX_PITCH_DEG, pitch))
    cam.distance_hu = dist
    cam.fov_deg = max(20.0, min(110.0, fov))
    if hasattr(vp.canvas, "_mark_dirty_and_update"):
        vp.canvas._mark_dirty_and_update()
    else:
        vp.canvas.update()


def toggle_collision_ghost_on_viewport(
    window: MainWindow,
    *,
    enabled: bool,
    origin_hu: Sequence[float] | None = None,
    yaw_degrees: float = 0.0,
    classname: str = "prop_static",
) -> bool:
    """Enable or clear the zero-VBO OpenGL 3.3 Collision Ghost overlay on the 3D canvas."""

    vp = window.viewport_3d
    if vp is None:
        return False
    ghost = getattr(vp.canvas, "_collision_ghost_3d", None)
    if ghost is None:
        return False
    if not enabled:
        ghost.clear(preserve_anchor=False)
        vp.canvas.update()
        return False
    be = window.scene_controller.vmf_backend
    if be is None:
        return False
    if origin_hu is not None and len(origin_hu) >= 2:
        ox, oy = float(origin_hu[0]), float(origin_hu[1])
        oz = float(origin_hu[2]) if len(origin_hu) >= 3 else 0.0
        if len(origin_hu) < 3:
            hit = be.surface.sample_ground(ox, oy)
            oz = float(hit.z) if hit is not None else 0.0
    else:
        cam = read_live_camera_dict(window)
        tgt = cam["target_hu"]
        ox, oy, oz = float(tgt[0]), float(tgt[1]), float(tgt[2])
    build_ctx = ghost.cached_build_context(be)
    ev = evaluate_vmf_entity_placement_hull(
        be,
        classname=classname,
        origin_xyz=(ox, oy, oz),
        yaw_degrees=float(yaw_degrees),
        build_ctx=build_ctx,
    )
    ghost.set_evaluation(ev)
    vp.canvas.update()
    return True


def _qimage_to_pil(qimg: QImage) -> Image.Image:
    rgba = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = int(rgba.width()), int(rgba.height())
    if w <= 0 or h <= 0:
        return Image.new("RGB", (320, 200), (18, 22, 28))
    return Image.frombytes("RGBA", (w, h), bytes(rgba.constBits())).convert("RGB")


def _grab_fallback_image(window: MainWindow, width: int, height: int) -> Image.Image:
    ctrl = window.project_controller
    if not window.session.is_vmf_overlay_mode and ctrl.terrain_result is not None:
        mini = render_minimap(ctrl.state, ctrl.terrain_result, MinimapSettings(output_width_px=width, output_height_px=height))
        return Image.fromarray(mini.image, mode="RGB")
    pix = window.map_editor.grab()
    if not pix.isNull():
        img = _qimage_to_pil(pix.toImage())
        return img.resize((width, height), Image.Resampling.LANCZOS) if img.size != (width, height) else img
    return Image.new("RGB", (width, height), (20, 24, 30))


def _save_png_and_metrics(img: Image.Image, target: Path, label: str, camera_dict: dict[str, Any]) -> dict[str, Any]:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False, compress_level=6)
    atomic_write_bytes(target, buf.getvalue())
    arr = np.asarray(img, dtype=np.float32)
    mean_rgb = [round(float(arr[..., c].mean()), 1) for c in range(3)] if arr.ndim == 3 and arr.shape[2] >= 3 else [0.0, 0.0, 0.0]
    return {
        "label": label,
        "png_path": str(target.resolve()),
        "size_px": [int(img.width), int(img.height)],
        "mean_rgb": mean_rgb,
        "camera": camera_dict,
    }


_CAPTURE_PRESET_SIZES: dict[str, tuple[int, int]] = {"fast_agent": (960, 540), "hd": (1600, 900)}


def capture_live_studio_views(
    window: MainWindow,
    *,
    include_current_view: bool = True,
    cameras: Sequence[Mapping[str, Any]] = (),
    width: int | None = None,
    height: int | None = None,
    preset: str = "fast_agent",
    z_cutaway: Mapping[str, Any] | None = None,
    collision_ghost: Mapping[str, Any] | None = None,
    output_dir: str | None = None,
    include_chalk_overlay: bool = True,
    in_game: bool | None = None,
) -> dict[str, Any]:
    """Capture live GPU OpenGL 3.3 frames (or deterministic fallback when offscreen) into temp PNGs."""

    t0 = time.perf_counter()
    preset_key = str(preset or "fast_agent").strip().lower()
    if preset_key not in _CAPTURE_PRESET_SIZES:
        preset_key = "fast_agent"
    def_w, def_h = _CAPTURE_PRESET_SIZES[preset_key]
    pw = max(256, min(2560, int(def_w if width is None else width)))
    ph = max(160, min(1440, int(def_h if height is None else height)))
    if output_dir:
        out_root = Path(output_dir).expanduser().resolve()
        out_root.mkdir(parents=True, exist_ok=True)
    else:
        base_tmp = Path(tempfile.gettempdir()) / "mapire_live_views"
        base_tmp.mkdir(parents=True, exist_ok=True)
        out_root = Path(tempfile.mkdtemp(prefix="capture_", dir=str(base_tmp)))
        prune_temp_capture_dirs(base_tmp, exclude=out_root)

    app = QApplication.instance()
    is_offscreen = bool(app is not None and app.platformName().lower() == "offscreen")
    has_3d_content = bool(window.session.is_vmf_overlay_mode or window.project_controller.terrain_result is not None)
    vp = window.viewport_3d
    if vp is None and has_3d_content and not is_offscreen:
        vp = window._ensure_viewport_3d()
        window._sync_viewport_3d_scene()

    use_gl = bool(vp is not None and not is_offscreen and getattr(vp.canvas, "_gl_ready", False))
    if vp is not None and not is_offscreen and not use_gl:
        try:
            use_gl = bool(vp.canvas._ensure_gl())
        except Exception:
            use_gl = False

    # Save user camera, cutaway & collision ghost so inspection is 100% non-destructive.
    saved_cam: tuple[float, float, float, float, float, float, float] | None = None
    if vp is not None:
        c = vp.camera
        saved_cam = (c.target_x, c.target_y, c.target_z, c.yaw_deg, c.pitch_deg, c.distance_hu, c.fov_deg)
    zc_ctrl = window._studio_tabs.z_cutaway_controller
    saved_cutaway: ZCutawayState = zc_ctrl.state
    saved_ghost_eval = getattr(getattr(vp.canvas, "_collision_ghost_3d", None), "evaluation", None) if vp is not None else None
    collab_ov = getattr(vp.canvas, "_collab_overlay_3d", None) if vp is not None else None
    saved_show_chalk = bool(collab_ov.show_chalk) if collab_ov is not None else True
    saved_in_game = bool(vp.canvas.in_game_mode) if vp is not None else False

    views: list[dict[str, Any]] = []
    try:
        if collab_ov is not None:
            collab_ov.show_chalk = bool(include_chalk_overlay)
        if z_cutaway is not None:
            nxt_zc = saved_cutaway
            if "cut_z_hu" in z_cutaway and z_cutaway["cut_z_hu"] is not None:
                nxt_zc = nxt_zc.with_cut_z(float(z_cutaway["cut_z_hu"]), auto_enable=bool(z_cutaway.get("enabled", True)))
            elif "enabled" in z_cutaway:
                nxt_zc = nxt_zc.with_enabled(bool(z_cutaway["enabled"]))
            zc_ctrl.set_state(nxt_zc)

        if collision_ghost is not None and vp is not None:
            toggle_collision_ghost_on_viewport(
                window,
                enabled=bool(collision_ghost.get("enabled", True)),
                origin_hu=collision_ghost.get("origin_hu"),
                yaw_degrees=float(collision_ghost.get("yaw_degrees", 0.0)),
                classname=str(collision_ghost.get("classname") or "prop_static"),
            )

        shot_specs: list[tuple[str, Mapping[str, Any] | None]] = []
        if include_current_view:
            shot_specs.append(("current_viewport", None))
        for idx, cam_spec in enumerate(cameras[:8]):
            lbl = str(cam_spec.get("label") or f"angle_{idx + 1}")
            shot_specs.append((lbl, cam_spec))
        if not shot_specs:
            shot_specs.append(("current_viewport", None))

        for idx, (lbl, spec) in enumerate(shot_specs):
            resolved_spec = resolve_live_camera_spec(window, spec) if spec is not None else None
            if resolved_spec is not None and not spec.get("label") and resolved_spec.get("label"):
                lbl = str(resolved_spec["label"])
            if vp is not None:
                shot_ig = resolved_spec.get("in_game") if (isinstance(resolved_spec, Mapping) and resolved_spec.get("in_game") is not None) else in_game
                if shot_ig is not None and bool(shot_ig) != bool(vp.canvas.in_game_mode):
                    vp.set_in_game_mode(bool(shot_ig))
                if resolved_spec is not None:
                    apply_camera_pose_to_viewport(vp, resolved_spec)
            cam_snapshot = read_live_camera_dict(window)
            if resolved_spec is not None and vp is None and "target" in resolved_spec:
                cam_snapshot = {**cam_snapshot, "target_hu": list(resolved_spec["target"])}
            if use_gl and vp is not None:
                qimg = vp.canvas.grabFramebuffer()
                pil = _qimage_to_pil(qimg)
                if pil.size != (pw, ph):
                    pil = pil.resize((pw, ph), Image.Resampling.LANCZOS)
            else:
                pil = _grab_fallback_image(window, pw, ph)
            safe_slug = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in lbl.lower()).strip("_") or f"view_{idx}"
            out_png = out_root / f"{idx:02d}_{safe_slug}.png"
            view_row = _save_png_and_metrics(pil, out_png, lbl, cam_snapshot)
            if resolved_spec is not None and resolved_spec.get("_resolved_from"):
                view_row["resolved_from"] = str(resolved_spec["_resolved_from"])
                view_row["resolved_target_hu"] = list(resolved_spec["target"])
            views.append(view_row)
    finally:
        if vp is not None and bool(vp.canvas.in_game_mode) != saved_in_game:
            vp.set_in_game_mode(saved_in_game)
        if vp is not None and saved_cam is not None:
            c = vp.camera
            c.set_target(saved_cam[0], saved_cam[1], saved_cam[2])
            c.yaw_deg, c.pitch_deg, c.distance_hu, c.fov_deg = saved_cam[3], saved_cam[4], saved_cam[5], saved_cam[6]
            if getattr(vp.canvas, "_collision_ghost_3d", None) is not None:
                vp.canvas._collision_ghost_3d.set_evaluation(saved_ghost_eval)
            if collab_ov is not None:
                collab_ov.show_chalk = saved_show_chalk
            vp.canvas.update()
        if zc_ctrl.state != saved_cutaway:
            zc_ctrl.set_state(saved_cutaway)

    return {
        "ok": True,
        "preset": preset_key,
        "renderer": "live_opengl_33" if use_gl else "studio_fallback",
        "gl_renderer": read_window_gl_renderer(window),
        "output_dir": str(out_root),
        "view_count": len(views),
        "views": views,
        "include_chalk_overlay": bool(include_chalk_overlay),
        "total_seconds": round(time.perf_counter() - t0, 4),
    }


def live_load_or_generate(window: MainWindow, params: Mapping[str, Any]) -> dict[str, Any]:
    """Handle ``mapire_load_or_generate`` directly inside the live Studio window."""

    t0 = time.perf_counter()
    game_dir = params.get("game_dir")
    if game_dir:
        window.workspace.set_game_dir(Path(str(game_dir)))

    proj_path = params.get("project_path")
    if proj_path:
        target = Path(str(proj_path)).expanduser().resolve()
        ok = window.open_workspace_file(target, interactive_bsp=False, check_dirty=False)
        if not ok:
            raise ValueError(f"Studio could not open workspace file: {target}")
        if window._vmf_presenter.io_running:
            window._vmf_presenter.wait_for_io()
        if not window.session.is_vmf_overlay_mode and window.project_controller.terrain_result is None:
            window.project_controller.replace_terrain(generate_terrain(window.project_controller.state))
            window._refresh()
        mode = "loaded"
    else:
        if window.session.is_vmf_overlay_mode:
            window.close_vmf_scene(check_dirty=False)
        arch_raw = str(params.get("archetype") or "mountain_fortress").strip().lower().replace("-", "_").replace(" ", "_")
        if arch_raw not in _ARCHETYPES:
            raise ValueError(f"Unsupported archetype {arch_raw!r}; expected one of {sorted(_ARCHETYPES)}")
        style = _ARCHETYPES[arch_raw]
        sym_raw = str(params.get("symmetry_mode") or "point_180").strip().lower().replace("-", "_").replace(" ", "_")
        sym = _SYMMETRIES.get(sym_raw, SymmetryMode.POINT_180)
        seed = int(params.get("seed", 42))
        w = float(params.get("width_hu", 24576.0))
        h = float(params.get("height_hu", 24576.0))
        map_name = params.get("map_name")
        geo_profile = normalize_mountain_fortress_profile(params.get("geology_profile"))
        populate_structures = bool(params.get("populate_structures", True)) and not bool(params.get("bare_terrain", False))
        export_vmf_raw = params.get("export_vmf_path")
        if style is TerrainStyle.MOUNTAIN_FORTRESS and is_four_tier_alpine_profile(geo_profile):
            state = ensure_valid(
                build_four_tier_mountain_fortress_state(
                    seed=seed, width_hu=w, height_hu=h, symmetry_mode=sym,
                    map_name=map_name, populate_structures=populate_structures,
                )
            )
        elif style is TerrainStyle.MOUNTAIN_FORTRESS:
            state = ensure_valid(
                build_mountain_fortress_default_state(
                    seed=seed, width_hu=w, height_hu=h, symmetry_mode=sym,
                    map_name=map_name, cover_density=0.78 if populate_structures else 0.0,
                )
            )
        else:
            ts = TerrainSettings(style=style, wall_shape=WallShape.CLIFF, terrain_height_hu=1536.0)
            state = ensure_valid(
                ProjectState(
                    map_name=map_name or f"emp_{style.value.lower()}_s{seed}",
                    seed=seed,
                    map_width_hu=w,
                    map_height_hu=h,
                    be_base=Base(Faction.BE, -w * 0.36, 0.0, radius_hu=2048.0),
                    nf_base=Base(Faction.NF, w * 0.36, 0.0, radius_hu=2048.0),
                    resources=(
                        Resource("res_be_1", -w * 0.28, h * 0.16, radius_hu=512.0),
                        Resource("res_nf_1", w * 0.28, -h * 0.16, radius_hu=512.0),
                    ),
                    symmetry_mode=sym,
                    terrain_settings=ts,
                )
            )
        terrain = generate_terrain(state)
        window.workspace.new_project(replace(state, terrain_result=terrain))
        if export_vmf_raw:
            target = Path(str(export_vmf_raw)).expanduser().resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            window.workspace.export_starter_vmf(
                target, overwrite=True, populate_structures=populate_structures, stage_game_assets=False
            )
            stale_ov = target.with_suffix(".mapire.json")
            if stale_ov.is_file():
                stale_ov.unlink()
            ok = window.open_workspace_file(target, interactive_bsp=False, check_dirty=False)
            if not ok:
                raise ValueError(f"Studio could not open exported VMF: {target}")
            if window._vmf_presenter.io_running:
                window._vmf_presenter.wait_for_io()
            mode = "generated_and_loaded"
        else:
            window._refresh()
            mode = "generated"

    is_vmf = window.session.is_vmf_overlay_mode
    if is_vmf and window.scene_controller.vmf_backend is not None:
        be = window.scene_controller.vmf_backend
        b = be.surface.bounds
        return {
            "ok": True,
            "execution_mode": "live_gui",
            "mode": mode,
            "workflow": "vmf_overlay",
            "map_name": be.base_data.scene_name,
            "document_path": str(window.session.active_document_path) if window.session.active_document_path else None,
            "map_size_hu": [round(float(b.max_x - b.min_x), 2), round(float(b.max_y - b.min_y), 2)],
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
        }

    st = window.project_controller.state
    tr = window.project_controller.terrain_result
    field = tr.heightfield if tr is not None else None
    return {
        "ok": True,
        "execution_mode": "live_gui",
        "mode": mode,
        "workflow": "procedural",
        "map_name": st.map_name,
        "archetype": st.terrain_settings.style.value.lower(),
        "seed": int(st.seed),
        "symmetry_mode": st.symmetry_mode.value,
        "map_size_hu": [float(st.map_width_hu), float(st.map_height_hu)],
        "height_range_hu": [round(float(field.values.min()), 2), round(float(field.values.max()), 2)] if field is not None else None,
        "mprefab_count": len(st.mprefab_instances),
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def live_get_scene_and_pockets(window: MainWindow) -> dict[str, Any]:
    """Return compact scene blueprint and cliff pockets from the active live Studio session."""

    if window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None:
        be = window.scene_controller.vmf_backend
        b = be.surface.bounds
        placed_mp = [
            {
                "instance_id": m.instance_id,
                "asset_id": m.asset_id,
                "origin_hu": {
                    "x": round(float(m.origin[0]), 2),
                    "y": round(float(m.origin[1]), 2),
                    "z": round(float(m.origin[2]), 2),
                },
                "yaw_degrees": round(float(m.angles[1]) % 360.0, 2),
                "scale": round(float(m.scale), 2),
                "size_hu": [round(float(v), 2) for v in m.scaled_size_hu],
                "source_format": str(getattr(m, "source_format", "") or "blend"),
                "collision_mode": str(getattr(m, "collision_mode", "") or ("convex" if m.solid else "nonsolid")),
                "bake_cache_status": get_mprefab_bake_status(m.bundle_path or m.asset_id, float(m.scale)),
            }
            for m in extract_vmf_mprefabs(be.overlay)
        ]
        return {
            "ok": True,
            "execution_mode": "live_gui",
            "workflow": "vmf_overlay",
            "scene": {
                "map_name": be.base_data.scene_name,
                "document_path": str(window.session.active_document_path) if window.session.active_document_path else None,
                "bounds_min_hu": [round(float(b.min_x), 2), round(float(b.min_y), 2), round(float(b.min_z), 2)],
                "bounds_max_hu": [round(float(b.max_x), 2), round(float(b.max_y), 2), round(float(b.max_z), 2)],
                "entity_count": len(tuple(be.objects.active_objects())),
                "mprefab_count": len(placed_mp),
                "placed_mprefabs": placed_mp,
            },
            "pockets": [],
        }

    ctrl = window.project_controller
    if ctrl.terrain_result is None:
        ctrl.replace_terrain(generate_terrain(ctrl.state))
        window._refresh()
    st, terrain = ctrl.state, ctrl.terrain_result
    assert terrain is not None
    field = terrain.heightfield
    pockets: list[dict[str, Any]] = []
    if st.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS and not is_four_tier_alpine_profile(st.terrain_settings.geology_profile):
        plan = plan_mountain_fortress_layout(
            st.map_width_hu,
            st.map_height_hu,
            base_points=tuple(Point2D(b.x, b.y) for b in st.bases),
            relief_scale_hu=max(float(st.terrain_settings.terrain_height_hu), 1536.0),
        )
        for s in plan.pocket_slots:
            clx = max(float(field.min_x_hu) + 1e-3, min(float(field.max_x_hu) - 1e-3, float(s.x)))
            cly = max(float(field.min_y_hu) + 1e-3, min(float(field.max_y_hu) - 1e-3, float(s.y)))
            fz = float(field.sample_world(clx, cly))
            pockets.append({
                "slot_id": s.slot_id,
                "source": "archetype_precarved",
                "origin_hu": {"x": round(s.x, 2), "y": round(s.y, 2), "z": round(fz, 2)},
                "yaw_degrees": round(float(s.yaw_degrees) % 360.0, 2),
                "dimensions_hu": {"width": round(s.width_hu, 2), "depth": round(s.depth_hu, 2)},
            })
    for idx, stroke in enumerate(st.terrain_settings.sculpt_strokes):
        if stroke.kind is SculptKind.POCKET and (sp := pocket_spec_from_stroke(stroke, field.values, field.world_width_hu, field.world_height_hu)) is not None:
            pockets.append({
                "slot_id": f"sculpt_pocket_{idx + 1}",
                "source": "sculpt_pocket",
                "origin_hu": {"x": round(sp.center_x, 2), "y": round(sp.center_y, 2), "z": round(sp.floor_z_hu, 2)},
                "yaw_degrees": round(float(sp.yaw_degrees) % 360.0, 2),
                "dimensions_hu": {"width": round(sp.half_width_hu * 2.0, 2), "depth": round(sp.half_length_hu * 2.0, 2)},
            })
    dmap = {d.asset_id: d for d in st.mprefab_definitions}
    placed_mp = [
        {
            "instance_id": m.instance_id,
            "asset_id": m.asset_id,
            "origin_hu": {
                "x": round(float(m.x), 2),
                "y": round(float(m.y), 2),
                "z": round(resolve_mprefab_ground_z(field, m.x, m.y, m.z_offset_hu), 2),
            },
            "yaw_degrees": round(float(m.yaw_degrees) % 360.0, 2),
            "scale": round(float(m.scale), 2),
            "size_hu": [round(float(v) * float(m.scale), 2) for v in dmap[m.asset_id].size_hu] if m.asset_id in dmap else None,
            "source_format": dmap[m.asset_id].effective_source_format if m.asset_id in dmap else "blend",
            "collision_mode": dmap[m.asset_id].collision_mode if m.asset_id in dmap else ("convex" if m.solid else "nonsolid"),
            "bake_cache_status": get_mprefab_bake_status(
                dmap[m.asset_id].bundle_path if (m.asset_id in dmap and dmap[m.asset_id].bundle_path) else m.asset_id,
                float(m.scale),
            ),
        }
        for m in st.mprefab_instances
    ]
    return {
        "ok": True,
        "execution_mode": "live_gui",
        "workflow": "procedural",
        "scene": {
            "map_name": st.map_name,
            "archetype": st.terrain_settings.style.value.lower(),
            "seed": int(st.seed),
            "symmetry_mode": st.symmetry_mode.value,
            "map_size_hu": [float(st.map_width_hu), float(st.map_height_hu)],
            "height_range_hu": [round(float(field.values.min()), 2), round(float(field.values.max()), 2)],
            "mprefab_count": len(st.mprefab_instances),
            "placed_mprefabs": placed_mp,
        },
        "pockets": pockets,
    }


def live_import_glb(window: MainWindow, params: Mapping[str, Any]) -> dict[str, Any]:
    """Audit, compile/hot-reload, and optionally place a Direct ``.glb`` inside live Studio."""

    raw_glb = str(params.get("glb_path") or params.get("path") or "").strip()
    if not raw_glb:
        return {"ok": False, "execution_mode": "live_gui", "error_code": "MISSING_GLB_PATH", "error": "glb_path is required."}
    glb_path = Path(raw_glb).expanduser().resolve()
    scale_preset = params.get("scale_preset", DEFAULT_GLB_SCALE_PRESET)
    collision_mode = str(params.get("collision_mode") or "auto")
    asset_id = params.get("asset_id")

    if bool(params.get("audit_only", False)):
        try:
            rep = window._mprefab_service.inspect_glb(
                glb_path,
                asset_id=str(asset_id) if asset_id else None,
                scale_preset=scale_preset,
                collision_mode=collision_mode,
            )
        except Exception as exc:
            return {
                "ok": False,
                "execution_mode": "live_gui",
                "audit_only": True,
                "error_code": str(getattr(exc, "code", "GLB_PARSE_ERROR")),
                "error": str(exc),
            }
        return {
            "ok": rep.collision_ok,
            "execution_mode": "live_gui",
            "audit_only": True,
            "inspection": rep.to_dict(),
            **({"error_code": rep.collision_error_code, "error": rep.collision_error_message, "issues": list(rep.collision_issues)} if not rep.collision_ok else {}),
        }

    injected_runner = getattr(getattr(window, "_mprefab_window_bridge", None), "glb_runner", None)
    compile_runner = getattr(injected_runner, "_compile_runner", None)
    outcome = window._mprefab_service.compile_glb_to_mprefab(
        glb_path,
        asset_id=str(asset_id) if asset_id else None,
        output_path=params.get("output_path"),
        cache_root=params.get("cache_root"),
        scale_preset=scale_preset,
        collision_mode=collision_mode,
        kind=str(params.get("kind") or "auto"),
        surfaceprop=str(params.get("surfaceprop") or "concrete"),
        max_texture_px=int(params.get("max_texture_px", 1024)),
        force_rebuild=bool(params.get("force_rebuild", False)),
        game_dir=window.session.game_dir,
        studiomdl_executable=params.get("studiomdl_executable"),
        imported_defs=window.project_controller.state.mprefab_definitions,
        compile_runner=compile_runner,
    )
    if not outcome.ok or outcome.item is None or outcome.bundle_path is None:
        return {
            "ok": False,
            "execution_mode": "live_gui",
            "error_code": outcome.error_code or "GLB_IMPORT_ERROR",
            "error": outcome.error or "Failed to import .glb",
            "issues": list(outcome.issues),
        }

    defn = outcome.item.definition
    ctrl = window.project_controller
    already = any(d.asset_id == defn.asset_id for d in ctrl.state.mprefab_definitions)
    if already and hasattr(ctrl, "refresh_mprefab_definition"):
        ctrl.refresh_mprefab_definition(defn)
    else:
        ctrl.register_mprefab_definition(defn)
    invalidate_mprefab_scale_status(outcome.bundle_path)
    window._on_mprefab_definition_reloaded(defn.asset_id)
    window._refresh()

    out: dict[str, Any] = {
        "ok": True,
        "execution_mode": "live_gui",
        "action": "hot_reloaded" if already else "imported",
        "asset_id": defn.asset_id,
        "bundle_path": str(outcome.bundle_path),
        "model_path": defn.model_path,
        "source_format": defn.effective_source_format,
        "source_glb_path": defn.source_glb_path or str(glb_path),
        "source_glb_sha256": defn.source_glb_sha256,
        "collision_mode": defn.collision_mode,
        "collision_solid_count": int(defn.collision_solid_count),
        "collision_audit": outcome.collision_summary,
        "warnings": list(outcome.warnings),
        "size_hu": [round(float(v), 2) for v in defn.size_hu],
        "materials": list(defn.materials),
        "cache_hit": bool(outcome.cache_hit),
        "compile_seconds": round(float(outcome.compile_seconds), 4),
        "invalidated_scale_entries": int(outcome.invalidated_scale_entries),
    }

    should_place = bool(params.get("place", False)) or (
        params.get("place") is None and params.get("x") is not None and params.get("y") is not None
    )
    if should_place:
        place_params = {
            "mprefab_path": str(outcome.bundle_path),
            "x": float(params.get("x", 0.0)),
            "y": float(params.get("y", 0.0)),
            "yaw": float(params.get("yaw", 0.0)),
            "z_offset_hu": float(params.get("z_offset_hu", 0.0)),
            "scale": float(params.get("scale", 1.0)),
            "skin": int(params.get("skin", 0)),
            "carve_pocket": bool(params.get("carve_pocket", True)),
            "mirror": bool(params.get("mirror", True)),
            "instance_id": params.get("instance_id"),
        }
        out["placement"] = live_place_or_hot_reload_mprefab(window, place_params)
    return out


def live_place_or_hot_reload_mprefab(window: MainWindow, params: Mapping[str, Any]) -> dict[str, Any]:
    """Place or hot-reload an ``.mprefab`` (or direct ``.glb``) live inside Studio (procedural or VMF mode)."""

    resolved = Path(str(params["mprefab_path"])).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f".mprefab/.glb asset not found: {resolved}")
    if resolved.suffix.lower() == ".glb":
        glb_res = live_import_glb(
            window,
            {
                "glb_path": str(resolved),
                "asset_id": params.get("asset_id"),
                "scale_preset": params.get("scale_preset", DEFAULT_GLB_SCALE_PRESET),
                "collision_mode": params.get("collision_mode", "auto"),
                "surfaceprop": params.get("surfaceprop", "concrete"),
                "cache_root": params.get("cache_root"),
                "studiomdl_executable": params.get("studiomdl_executable"),
                "place": False,
            },
        )
        if not glb_res.get("ok"):
            return glb_res
        resolved = Path(str(glb_res["bundle_path"])).resolve()
    x, y = float(params["x"]), float(params["y"])
    yaw = float(params.get("yaw", 0.0)) % 360.0
    z_off = float(params.get("z_offset_hu", 0.0))
    try:
        scale = validate_mprefab_scale(params.get("scale", 1.0), strict_grid=True)
    except ValueError as exc:
        raise BatchValidationError(0, "place_or_hot_reload_mprefab", "INVALID_MPREFAB_SCALE", str(exc)) from exc
    skin = int(params.get("skin", 0))
    mirror = bool(params.get("mirror", True))
    carve_pocket = bool(params.get("carve_pocket", True))
    instance_id = params.get("instance_id")

    item = window._mprefab_service.load_bundle_item(resolved, imported_defs=window.project_controller.state.mprefab_definitions)
    defn = item.definition
    ctrl = window.project_controller
    if ctrl.terrain_result is None and not window.session.is_vmf_overlay_mode:
        ctrl.replace_terrain(generate_terrain(ctrl.state))

    ctrl.register_mprefab_definition(defn)
    eff_sym = (
        (ctrl.state.symmetry_mode if ctrl.state.symmetry_mode is not SymmetryMode.OFF else SymmetryMode.POINT_180)
        if mirror
        else SymmetryMode.OFF
    )
    existing = next((m for m in ctrl.state.mprefab_instances if instance_id and m.instance_id == instance_id), None)
    if existing is None:
        existing = next((m for m in ctrl.state.mprefab_instances if m.asset_id == defn.asset_id and math.hypot(m.x - x, m.y - y) <= 32.0), None)
    if existing is not None:
        action, primary_id = "hot_reloaded", existing.instance_id
        ctrl.update_mprefab_instance(
            replace(existing, x=x, y=y, yaw_degrees=yaw, z_offset_hu=z_off, scale=scale, skin=skin),
            symmetry_mode=eff_sym,
        )
    else:
        action = "placed"
        primary_id = ctrl.add_mprefab_instance(
            defn.asset_id, x, y, yaw_degrees=yaw, z_offset_hu=z_off, scale=scale, skin=skin, symmetry_mode=eff_sym
        ).instance_id
    carved = ctrl.carve_mprefab_cliff_pocket(primary_id, symmetry_mode=eff_sym) if (carve_pocket and ctrl.terrain_result is not None) else 0
    window._mprefab_prefetcher.prefetch_definition(
        defn, force_reload=True, canvas=window.viewport_3d.canvas if window.viewport_3d is not None else None
    )
    if not is_identity_scale(scale):
        window._mprefab_prefetcher.prewarm_scaled_mprefab(resolved, scale, game_dir=window.session.game_dir)
    window._refresh()

    field = ctrl.terrain_result.heightfield if ctrl.terrain_result is not None else None
    gz = resolve_mprefab_ground_z(field, x, y, z_off) if field is not None else z_off
    vis_boxes = resolve_mprefab_world_vis_blockers(defn.vis_blockers, (x, y, gz), yaw, grid_hu=16.0, scale=scale)
    in_env = max(abs(x), abs(y), abs(gz)) <= MPREFAB_SAFE_COORD_LIMIT_HU
    def _clamped_sample(px: float, py: float) -> float:
        assert field is not None
        return float(
            field.sample_world(
                max(float(field.min_x_hu) + 1e-3, min(float(field.max_x_hu) - 1e-3, float(px))),
                max(float(field.min_y_hu) + 1e-3, min(float(field.max_y_hu) - 1e-3, float(py))),
            )
        )

    obbs, clips = (
        collect_mprefab_build_obstacles(ctrl.state.mprefab_definitions, ctrl.state.mprefab_instances, _clamped_sample)
        if field is not None
        else ((), ())
    )
    return {
        "ok": True,
        "execution_mode": "live_gui",
        "action": action,
        "bundle_path": str(resolved),
        "asset_id": defn.asset_id,
        "source_format": defn.effective_source_format,
        "collision_mode": defn.collision_mode,
        "primary_instance_id": primary_id,
        "scale": scale,
        "size_hu": [round(float(v) * scale, 2) for v in defn.size_hu],
        "bake_cache_status": get_mprefab_bake_status(resolved, scale),
        "symmetry_used": eff_sym.value,
        "carved_pocket_strokes": carved,
        "build_check": {
            "ok": bool(len(vis_boxes) == len(defn.vis_blockers) and in_env and not item.missing_pak_files),
            "all_inscribed_vis_valid": len(vis_boxes) == len(defn.vis_blockers),
            "all_in_safe_coord_envelope": in_env,
            "registered_mprefab_obbs": len(obbs),
            "registered_blocking_zones": len(clips),
        },
    }


def live_render_visual_sheet(window: MainWindow, params: Mapping[str, Any]) -> dict[str, Any]:
    """Render a 2x2 visual contact sheet from the live Studio viewport into ``output_png``."""

    out_png = Path(str(params["output_png"])).expanduser().resolve()
    pw = max(320, int(params.get("panel_width", 800)))
    ph = max(200, int(params.get("panel_height", 450)))
    cams = list(params.get("cameras") or ())
    if not cams:
        cams = [
            {"label": "1. Panorama Overview", "target": [0.0, 0.0, 400.0], "yaw_deg": -35.0, "pitch_deg": 32.0, "distance_hu": 18000.0},
            {"label": "2. Mid Angle", "target": [0.0, 0.0, 400.0], "yaw_deg": 45.0, "pitch_deg": 24.0, "distance_hu": 9000.0},
            {"label": "3. Closeup", "target": [0.0, 0.0, 300.0], "yaw_deg": 135.0, "pitch_deg": 22.0, "distance_hu": 2600.0},
            {"label": "4. Top-Down", "target": [0.0, 0.0, 400.0], "yaw_deg": 0.0, "pitch_deg": 86.0, "distance_hu": 22000.0},
        ]
    cap = capture_live_studio_views(window, include_current_view=False, cameras=cams[:4], width=pw, height=ph)
    panels: list[tuple[str, Image.Image]] = []
    try:
        for v in cap["views"][:4]:
            with Image.open(v["png_path"]) as im:
                panels.append((v["label"], im.convert("RGB").copy()))
    finally:
        if cap.get("output_dir"):
            shutil.rmtree(cap["output_dir"], ignore_errors=True)
    while len(panels) < 4:
        panels.append(("View", Image.new("RGB", (pw, ph), (18, 22, 28))))

    hdr = 34
    sheet = Image.new("RGB", (pw * 2, ph * 2 + hdr), (15, 20, 28))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 10), f"MAPIRE LIVE STUDIO SHEET | {window.project_controller.state.map_name} | {cap['renderer']}", fill=(235, 241, 247))
    for (lbl, pimg), (ox, oy) in zip(panels, ((0, hdr), (pw, hdr), (0, hdr + ph), (pw, hdr + ph))):
        sheet.paste(pimg, (ox, oy))
        draw.rectangle((ox, oy, ox + pw - 1, oy + ph - 1), outline=(56, 68, 84), width=1)
        draw.text((ox + 12, oy + 10), lbl, fill=(242, 246, 250))
    buf = io.BytesIO()
    sheet.save(buf, format="PNG", optimize=False, compress_level=6)
    atomic_write_bytes(out_png, buf.getvalue())
    return {
        "ok": True,
        "execution_mode": "live_gui",
        "output_png": str(out_png),
        "size_px": [sheet.width, sheet.height],
        "renderer": cap["renderer"],
        "cameras_used": [lbl for lbl, _ in panels],
        "total_seconds": cap["total_seconds"],
    }


def live_export_blockout_glb(window: MainWindow, params: Mapping[str, Any]) -> dict[str, Any]:
    """Export ``1..N`` selected ConvexBrush solids from live Studio to a reference ``.glb``."""
    raw_ids = params.get("brush_ids")
    if raw_ids is None:
        raw_ids = params.get("brush_id")
    ids = [str(x).strip() for x in (raw_ids if isinstance(raw_ids, (list, tuple)) else ([raw_ids] if raw_ids else [])) if str(x).strip()]
    out_raw = str(params.get("output_path") or "").strip()
    if not ids:
        return {"ok": False, "execution_mode": "live_gui", "error_code": "MISSING_BRUSH_IDS", "error": "brush_ids is required."}
    if not out_raw:
        return {"ok": False, "execution_mode": "live_gui", "error_code": "MISSING_OUTPUT_PATH", "error": "output_path is required."}

    is_vmf = window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None
    brushes = (
        window.scene_controller.vmf_backend.overlay.convex_brushes
        if is_vmf
        else window.project_controller.state.convex_brushes
    )
    by_id = {b.brush_id: b for b in brushes}
    selected = [by_id[k] for k in dict.fromkeys(ids) if k in by_id]
    if not selected:
        return {
            "ok": False,
            "execution_mode": "live_gui",
            "error_code": "BRUSHES_NOT_FOUND",
            "error": f"No matching ConvexBrush IDs found: {ids!r}",
        }
    res = BlockoutGlbService().export_brushes_to_glb(
        selected,
        Path(out_raw).expanduser().resolve(),
        scale_preset=params.get("scale_preset", DEFAULT_GLB_SCALE_PRESET),
        include_collision_hulls=bool(params.get("include_collision_hulls", True)),
        write_sidecar=bool(params.get("write_sidecar", True)),
    )
    payload = res.to_dict()
    payload.update({"ok": True, "execution_mode": "live_gui", "workflow": "vmf_overlay" if is_vmf else "procedural"})
    return payload


__all__ = [
    "apply_camera_pose_to_viewport",
    "capture_live_studio_views",
    "live_export_blockout_glb",
    "live_get_scene_and_pockets",
    "live_import_glb",
    "live_load_or_generate",
    "live_place_or_hot_reload_mprefab",
    "live_render_visual_sheet",
    "read_live_camera_dict",
    "read_window_gl_renderer",
    "toggle_collision_ghost_on_viewport",
]
