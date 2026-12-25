"""Persistent offscreen OpenGL 3.3 FBO contact-sheet renderer for Mapire MCP.

Behavior-neutral structural extraction from ``tools/mapire_mcp.py`` (Etappe 1.0).
"""

from __future__ import annotations

from dataclasses import replace
import io
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from core import MinimapSettings, ProjectState, render_minimap
from tools.map_visual_probe import COLORS as PROBE_COLORS, _atomic_write_bytes, _font
from tools.mcp_hot_reload import resolve_mcp_prop_placements
from ui.map_overlay import terrain_shade_rgb
from ui.mprefab_service import MPREFAB_GL_SCOPE, MprefabLibraryService


def compute_effective_vmf_bounds(backend: Any) -> tuple[float, float, float, float, float, float]:
    """Compute non-degenerate ``(min_x, min_y, min_z, max_x, max_y, max_z)`` covering base VMF + overlay."""
    b = backend.surface.bounds
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    if (b.max_x - b.min_x) > 1.0 or (b.max_y - b.min_y) > 1.0:
        xs.extend((float(b.min_x), float(b.max_x)))
        ys.extend((float(b.min_y), float(b.max_y)))
        zs.extend((float(b.min_z), float(b.max_z)))
    ov = getattr(backend, "overlay", None)
    if ov is not None:
        for br in getattr(ov, "convex_brushes", ()):
            bmin, bmax = br.bounds_min, br.bounds_max
            xs.extend((float(bmin[0]), float(bmax[0])))
            ys.extend((float(bmin[1]), float(bmax[1])))
            zs.extend((float(bmin[2]), float(bmax[2])))
        for ent in getattr(ov, "added_entities", ()):
            xs.append(float(ent.origin[0]))
            ys.append(float(ent.origin[1]))
            zs.append(float(ent.origin[2]))
    if not xs:
        return (-2048.0, -2048.0, 0.0, 2048.0, 2048.0, 512.0)
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)
    if max_x - min_x < 256.0:
        cx = 0.5 * (min_x + max_x)
        min_x, max_x = cx - 256.0, cx + 256.0
    if max_y - min_y < 256.0:
        cy = 0.5 * (min_y + max_y)
        min_y, max_y = cy - 256.0, cy + 256.0
    if max_z - min_z < 64.0:
        max_z = min_z + 256.0
    return (min_x, min_y, min_z, max_x, max_y, max_z)


def default_vmf_cameras(backend: Any) -> list[dict[str, Any]]:
    """Build 4 deterministic VMF overview/closeup/top-down camera specs for headless visual sheets."""
    min_x, min_y, min_z, max_x, max_y, max_z = compute_effective_vmf_bounds(backend)
    cx, cy, cz = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y), 0.5 * (min_z + max_z)
    span = max(512.0, max(max_x - min_x, max_y - min_y))

    focus_pt = [round(cx, 1), round(cy, 1), round(cz, 1)]
    ov = getattr(backend, "overlay", None)
    if ov is not None:
        if getattr(ov, "convex_brushes", ()):
            br0 = ov.convex_brushes[0]
            focus_pt = [round(float(v), 1) for v in br0.center_xyz]
        elif getattr(ov, "added_entities", ()):
            e0 = ov.added_entities[0]
            focus_pt = [round(float(v), 1) for v in e0.origin]

    return [
        {
            "label": "1. VMF Panorama Overview",
            "target": [round(cx, 1), round(cy, 1), round(cz, 1)],
            "yaw_deg": -35.0,
            "pitch_deg": 32.0,
            "distance_hu": round(max(1200.0, span * 0.92), 1),
            "fov_deg": 55.0,
        },
        {
            "label": "2. VMF Mid Angle",
            "target": [round(cx, 1), round(cy, 1), round(cz, 1)],
            "yaw_deg": 45.0,
            "pitch_deg": 24.0,
            "distance_hu": round(max(800.0, span * 0.55), 1),
            "fov_deg": 55.0,
        },
        {
            "label": "3. VMF Detail Closeup",
            "target": focus_pt,
            "yaw_deg": 135.0,
            "pitch_deg": 22.0,
            "distance_hu": round(max(480.0, min(2800.0, span * 0.28)), 1),
            "fov_deg": 52.0,
        },
        {
            "label": "4. VMF Top-Down + Minimap",
            "target": [round(cx, 1), round(cy, 1), round(cz, 1)],
            "yaw_deg": 0.0,
            "pitch_deg": 86.0,
            "distance_hu": round(max(1400.0, span * 1.05), 1),
            "fov_deg": 55.0,
        },
    ]


class WarmVisualRenderer:
    """Persistent offscreen OpenGL 3.3 FBO contact-sheet renderer with software fallback."""

    def __init__(self, *, panel_width: int = 800, panel_height: int = 450) -> None:
        self._panel_w, self._panel_h = int(panel_width), int(panel_height)
        self._app: Any = None
        self._canvas: Any = None
        self._gl_checked = self._gl_available = False
        self._scene_dirty = "full"  # clean | mprefab | sculpt | full
        self._vmf_scene_key: tuple[object, ...] | None = None
        self._staged_mtimes: dict[str, float] = {}

    def mark_dirty(self, level: str) -> None:
        rank = {"clean": 0, "mprefab": 1, "sculpt": 2, "full": 3}
        if rank.get(level, 3) >= rank.get(self._scene_dirty, 0):
            self._scene_dirty = level

    def stage_mprefab_model(
        self,
        bundle_path: Path,
        model_path: str,
        *,
        skin: int = 0,
        mprefab_service: MprefabLibraryService,
        force: bool = False,
    ) -> bool:
        if self._canvas is None or not self._gl_available:
            return False
        key = f"{bundle_path.resolve()}::{skin}"
        mtime = float(bundle_path.stat().st_mtime) if bundle_path.exists() else 0.0
        if not force and self._staged_mtimes.get(key) == mtime:
            return True
        parsed = mprefab_service.load_parsed_model(bundle_path, model_path=model_path, skin=skin, max_texture_px=512)
        if parsed is None:
            return False
        self._canvas.stage_parsed_prop_model(model_path, parsed, skin=skin, scope=MPREFAB_GL_SCOPE, force_replace=True)
        self._staged_mtimes[key] = mtime
        return True

    def _ensure_gl(self, game_dir: Path | None) -> bool:
        if self._gl_checked:
            return self._gl_available
        self._gl_checked = True
        try:
            from PySide6.QtWidgets import QApplication
            from ui.viewport_3d import _GLCanvas3D

            self._app = QApplication.instance() or QApplication(["mapire-mcp"])
            if self._app.platformName().lower() == "offscreen":
                return False
            canvas = _GLCanvas3D()
            canvas.resize(self._panel_w, self._panel_h)
            if game_dir is not None:
                canvas.set_game_dir(game_dir)
            self._canvas = canvas
            self._gl_available = bool(canvas._ensure_gl())
            if not self._gl_available:
                self.dispose()
            return self._gl_available
        except Exception:
            self._gl_available, self._canvas = False, None
            return False

    def _sync_gl_scene(self, state: ProjectState, terrain: Any, game_dir: Path | None, msvc: MprefabLibraryService) -> float:
        t0 = time.perf_counter()
        from ui.map_layers import MapOverlayFlags

        flags, canvas = MapOverlayFlags(skybox=False, vis_blockers=False, props=True), self._canvas
        if game_dir is not None and canvas._game_dir != game_dir.resolve():
            canvas.set_game_dir(game_dir)
        for defn in state.mprefab_definitions:
            if defn.bundle_path and Path(defn.bundle_path).exists():
                self.stage_mprefab_model(Path(defn.bundle_path), defn.model_path, mprefab_service=msvc)
        if self._scene_dirty == "full":
            canvas.set_scene(
                state,
                terrain,
                None,
                flags,
                state.manual_props,
                reset_camera=True,
                prop_placements=resolve_mcp_prop_placements(state, terrain.heightfield),
            )
            canvas._shutdown_horizon_workers()
        elif self._scene_dirty == "sculpt":
            canvas.apply_sculpt_fast_update(
                state,
                terrain,
                flags,
                state.manual_props,
                prop_placements=resolve_mcp_prop_placements(state, terrain.heightfield),
                affected_aabb=None,
                border_changed=False,
            )
            canvas.refresh_mprefab_render()
        elif self._scene_dirty == "mprefab":
            canvas._scene_state = replace(state, terrain_result=terrain)
            canvas.refresh_mprefab_render()
        self._scene_dirty = "clean"
        self._vmf_scene_key = None
        return time.perf_counter() - t0

    def _sync_gl_vmf_scene(self, backend: Any, game_dir: Path | None, msvc: MprefabLibraryService) -> float:
        t0 = time.perf_counter()
        canvas = self._canvas
        if game_dir is not None and canvas._game_dir != game_dir.resolve():
            canvas.set_game_dir(game_dir)
        key = (
            id(backend),
            int(getattr(backend, "overlay_revision", 0)),
            int(getattr(backend, "displacement_revision", 0)),
            str(game_dir.resolve()) if game_dir is not None else "",
        )
        if self._vmf_scene_key != key:
            canvas.set_scene_backend(backend, reset_camera=False, preview_package=None)
            self._vmf_scene_key = key
            self._scene_dirty = "full"
        return time.perf_counter() - t0

    def _grab_gl_panel(self, cam: dict[str, Any], w: int, h: int) -> Image.Image:
        from PySide6.QtGui import QImage

        canvas = self._canvas
        if canvas.width() != w or canvas.height() != h:
            canvas.resize(w, h)
        tgt = cam.get("target", [0.0, 0.0, 300.0])
        tx, ty, tz, fov = float(tgt[0]), float(tgt[1]), float(tgt[2]), float(cam.get("fov_deg", 55.0))
        if "eye" in cam and "target" in cam:
            dx, dy, dz = tx - float(cam["eye"][0]), ty - float(cam["eye"][1]), tz - float(cam["eye"][2])
            dist = max(160.0, math.sqrt(dx * dx + dy * dy + dz * dz))
            yaw = math.degrees(math.atan2(dx, dy)) % 360.0
            pitch = max(-80.0, min(88.0, math.degrees(math.atan2(-dz, max(1e-6, math.hypot(dx, dy))))))
        else:
            yaw = float(cam.get("yaw_deg", 0.0))
            pitch = float(cam.get("pitch_deg", 38.0))
            dist = float(cam.get("distance_hu", 18000.0))
        canvas.camera.set_target(tx, ty, tz)
        canvas.camera.yaw_deg, canvas.camera.pitch_deg, canvas.camera.fov_deg = yaw, pitch, fov
        canvas.camera.distance_hu = max(canvas.camera.MIN_DISTANCE_HU, min(canvas.camera.MAX_DISTANCE_HU, dist))
        qimg = canvas.grabFramebuffer().convertToFormat(QImage.Format.Format_RGBA8888)
        qw, qh = int(qimg.width()), int(qimg.height())
        pil = Image.frombytes("RGBA", (qw, qh), bytes(qimg.constBits())).convert("RGB")
        return pil.resize((w, h), Image.Resampling.LANCZOS) if (qw, qh) != (w, h) else pil

    @staticmethod
    def _minimap_panel(state: ProjectState, terrain: Any, pockets: Sequence[dict[str, Any]], w: int, h: int) -> Image.Image:
        mini = render_minimap(state, terrain, MinimapSettings(output_width_px=w, output_height_px=h))
        img = Image.fromarray(mini.image, mode="RGB")
        draw, tf = ImageDraw.Draw(img), mini.transform
        for pkt in pockets:
            px = tf.world_to_pixel(pkt["origin_hu"]["x"], pkt["origin_hu"]["y"])
            x, y = int(round(px.x)), int(round(px.y))
            draw.rectangle((x - 5, y - 5, x + 5, y + 5), outline=(255, 206, 68), width=2)
        for m in state.mprefab_instances:
            px = tf.world_to_pixel(m.x, m.y)
            x, y = int(round(px.x)), int(round(px.y))
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(64, 232, 245), outline=(14, 20, 28), width=2)
        return img

    def render_contact_sheet(
        self,
        state: ProjectState,
        terrain: Any,
        pockets: Sequence[dict[str, Any]],
        cameras: Sequence[dict[str, Any]],
        output_png: Path,
        *,
        game_dir: Path | None,
        mprefab_service: MprefabLibraryService,
        panel_width: int = 800,
        panel_height: int = 450,
    ) -> dict[str, Any]:
        pw, ph, t0 = max(320, int(panel_width)), max(200, int(panel_height)), time.perf_counter()
        use_gl = self._ensure_gl(game_dir)
        sync_s = self._sync_gl_scene(state, terrain, game_dir, mprefab_service) if use_gl else 0.0
        t_ren = time.perf_counter()
        mini_img = self._minimap_panel(state, terrain, pockets, pw, ph)
        panels: list[tuple[str, Image.Image]] = []
        hw, hh_w = max(state.map_width_hu * 0.5, 1.0), max(state.map_height_hu * 0.5, 1.0)
        for idx, cam in enumerate(cameras[:4]):
            label = str(cam.get("label") or f"Camera {idx + 1}")
            if use_gl:
                img = self._grab_gl_panel(cam, pw, ph)
            else:
                img = mini_img.copy()
                d, tgt = ImageDraw.Draw(img), cam.get("target", [0.0, 0.0, 256.0])
                tx = int(round((float(tgt[0]) + hw) / (2.0 * hw) * (pw - 1)))
                ty = int(round((hh_w - float(tgt[1])) / (2.0 * hh_w) * (ph - 1)))
                d.ellipse((tx - 9, ty - 9, tx + 9, ty + 9), outline=(255, 120, 96), width=2)
                d.line((tx - 14, ty, tx + 14, ty), fill=(255, 120, 96), width=1)
                d.line((tx, ty - 14, tx, ty + 14), fill=(255, 120, 96), width=1)
            if idx == 3:
                ih = max(140, int(ph * 0.44))
                iw = min(pw // 2, max(140, int(round(ih * (state.map_width_hu / max(state.map_height_hu, 1.0))))))
                x0, y0 = pw - iw - 10, ph - ih - 10
                img.paste(mini_img.resize((iw, ih), Image.Resampling.LANCZOS), (x0, y0))
                din = ImageDraw.Draw(img)
                din.rectangle((x0 - 2, y0 - 2, x0 + iw + 1, y0 + ih + 1), outline=(220, 232, 244), width=2)
                din.rectangle((x0, y0, x0 + 82, y0 + 18), fill=(15, 20, 28))
                din.text((x0 + 6, y0 + 2), "MINIMAP", font=_font(12), fill=(235, 241, 247))
            panels.append((label, img))
        while len(panels) < 4:
            panels.append(("Minimap", mini_img.copy()))

        hdr = 34
        sheet = Image.new("RGB", (pw * 2, ph * 2 + hdr), PROBE_COLORS["background"])
        draw, lfont = ImageDraw.Draw(sheet), _font(14)
        draw.text(
            (12, 8),
            f"MAPIRE VISUAL SHEET | {state.map_name} ({state.terrain_settings.style.value}) | seed={state.seed} | "
            f"mprefabs={len(state.mprefab_instances)} | {'OpenGL 3.3 FBO' if use_gl else 'Software Fallback'}",
            font=_font(15),
            fill=PROBE_COLORS["text"],
        )
        for (label, pimg), (ox, oy) in zip(panels, ((0, hdr), (pw, hdr), (0, hdr + ph), (pw, hdr + ph))):
            sheet.paste(pimg, (ox, oy))
            draw.rectangle((ox, oy, ox + pw - 1, oy + ph - 1), outline=PROBE_COLORS["border"], width=1)
            draw.rectangle((ox + 8, oy + 8, ox + min(pw - 16, 16 + len(label) * 9), oy + 32), fill=(14, 20, 28))
            draw.text((ox + 14, oy + 12), label, font=lfont, fill=PROBE_COLORS["text"])

        buf = io.BytesIO()
        sheet.save(buf, format="PNG", optimize=False, compress_level=6)
        _atomic_write_bytes(output_png, buf.getvalue(), overwrite=True)
        return {
            "ok": True,
            "output_png": str(output_png.resolve()),
            "size_px": [sheet.width, sheet.height],
            "renderer": "opengl_fbo" if use_gl else "software_fallback",
            "scene_sync_seconds": round(sync_s, 4),
            "render_seconds": round(time.perf_counter() - t_ren, 4),
            "total_seconds": round(time.perf_counter() - t0, 4),
            "cameras_used": [lbl for lbl, _ in panels],
            "mprefab_count": len(state.mprefab_instances),
        }

    @staticmethod
    def vmf_software_panel(
        backend: Any,
        cam: Mapping[str, Any] | None,
        w: int,
        h: int,
        *,
        cutaway_z: float | None = None,
    ) -> Image.Image:
        """Pure-CPU PIL/NumPy VMF overview panel for offscreen / non-GL headless rendering."""
        min_x, min_y, _min_z, max_x, max_y, _max_z = compute_effective_vmf_bounds(backend)
        span_x = max(1.0, max_x - min_x)
        span_y = max(1.0, max_y - min_y)

        # Base relief from VMF primary_heightfield when present and non-flat, else dark studio grid.
        field = getattr(getattr(backend, "surface", None), "primary_heightfield", None)
        heights = np.asarray(getattr(field, "values", ()), dtype=np.float64) if field is not None else np.empty((0, 0))
        if heights.ndim == 2 and heights.shape[0] >= 2 and heights.shape[1] >= 2:
            if cutaway_z is not None:
                masked = np.where(heights <= float(cutaway_z), heights, float(cutaway_z))
                rgb = np.array(terrain_shade_rgb(masked), dtype=np.uint8, copy=True)
            else:
                rgb = np.array(terrain_shade_rgb(heights), dtype=np.uint8, copy=True)
            img = Image.fromarray(rgb, mode="RGB").resize((w, h), Image.Resampling.BILINEAR)
        else:
            img = Image.new("RGB", (w, h), (22, 28, 36))
            d_grid = ImageDraw.Draw(img)
            for gx in range(0, w, max(32, w // 12)):
                d_grid.line((gx, 0, gx, h), fill=(32, 40, 52), width=1)
            for gy in range(0, h, max(32, h // 8)):
                d_grid.line((0, gy, w, gy), fill=(32, 40, 52), width=1)

        draw = ImageDraw.Draw(img)

        def _w2p(wx: float, wy: float) -> tuple[int, int]:
            px = int(round((wx - min_x) / span_x * (w - 1)))
            py = int(round((max_y - wy) / span_y * (h - 1)))
            return (max(-16, min(w + 16, px)), max(-16, min(h + 16, py)))

        ov = getattr(backend, "overlay", None)
        if ov is not None:
            for br in getattr(ov, "convex_brushes", ()):
                bmin, bmax = br.bounds_min, br.bounds_max
                if cutaway_z is not None and float(bmin[2]) > float(cutaway_z):
                    continue
                x0, y1 = _w2p(float(bmin[0]), float(bmin[1]))
                x1, y0 = _w2p(float(bmax[0]), float(bmax[1]))
                lx, rx = min(x0, x1), max(x0, x1)
                ty, by = min(y0, y1), max(y0, y1)
                if getattr(br, "brush_entity_id", None):
                    fill_col, out_col = (128, 86, 178), (212, 168, 255)
                elif bool(getattr(br, "is_detail", False)):
                    fill_col, out_col = (168, 122, 56), (242, 198, 112)
                else:
                    fill_col, out_col = (74, 116, 158), (156, 206, 248)
                draw.rectangle((lx, ty, max(lx + 2, rx), max(ty + 2, by)), fill=fill_col, outline=out_col, width=1)

            raw_vols = getattr(ov, "block_volumes", ())
            vols = raw_vols() if callable(raw_vols) else raw_vols
            for vol in vols or ():
                pts = getattr(vol, "points_xy", ()) or ()
                if len(pts) >= 3:
                    poly = [_w2p(float(px), float(py)) for px, py in pts]
                    draw.polygon(poly, outline=(255, 184, 72))

            for rt in getattr(ov, "routes", ()):
                wps = getattr(rt, "waypoints", ()) or ()
                if len(wps) >= 2:
                    line = [_w2p(float(wp[0]), float(wp[1])) for wp in wps]
                    draw.line(line, fill=(244, 214, 118), width=2)

            raw_mps = getattr(ov, "mprefab_instances", ())
            mps = raw_mps() if callable(raw_mps) else raw_mps
            for mp in mps or ():
                px, py = _w2p(float(mp.x), float(mp.y))
                draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=(64, 232, 245), outline=(14, 20, 28), width=2)

        objs = getattr(backend, "objects", None)
        if objs is not None and hasattr(objs, "active_objects"):
            for obj in objs.active_objects()[:300]:
                ox, oy, oz = float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2])
                if cutaway_z is not None and oz > float(cutaway_z):
                    continue
                px, py = _w2p(ox, oy)
                cn = str(getattr(obj, "classname", "") or "").lower()
                if "spawn" in cn or "comm" in cn:
                    col = (84, 224, 132)
                elif "light" in cn:
                    col = (255, 236, 128)
                elif "prop_" in cn:
                    col = (128, 204, 255)
                else:
                    col = (232, 148, 92)
                draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=col, outline=(14, 20, 28), width=1)

        if isinstance(cam, Mapping) and isinstance(cam.get("target"), (list, tuple)) and len(cam["target"]) >= 2:
            tx, ty = _w2p(float(cam["target"][0]), float(cam["target"][1]))
            draw.ellipse((tx - 8, ty - 8, tx + 8, ty + 8), outline=(255, 120, 96), width=2)
            draw.line((tx - 13, ty, tx + 13, ty), fill=(255, 120, 96), width=1)
            draw.line((tx, ty - 13, tx, ty + 13), fill=(255, 120, 96), width=1)
        return img

    def render_vmf_view_image(
        self,
        backend: Any,
        cam: Mapping[str, Any],
        pw: int,
        ph: int,
        *,
        game_dir: Path | None,
        mprefab_service: MprefabLibraryService,
        cutaway_z: float | None = None,
    ) -> tuple[Image.Image, bool]:
        """Render a single VMF view via OpenGL 3.3 FBO when available, or CPU VMF fallback."""
        use_gl = self._ensure_gl(game_dir)
        if use_gl:
            self._sync_gl_vmf_scene(backend, game_dir, mprefab_service)
            if cutaway_z is not None and hasattr(self._canvas, "set_z_cutaway"):
                self._canvas.set_z_cutaway(True, float(cutaway_z))
            try:
                img = self._grab_gl_panel(dict(cam), pw, ph)
            finally:
                if cutaway_z is not None and hasattr(self._canvas, "set_z_cutaway"):
                    self._canvas.set_z_cutaway(False, float(cutaway_z))
            return img, True
        return self.vmf_software_panel(backend, cam, pw, ph, cutaway_z=cutaway_z), False

    def render_vmf_contact_sheet(
        self,
        backend: Any,
        cameras: Sequence[dict[str, Any]],
        output_png: Path,
        *,
        game_dir: Path | None,
        mprefab_service: MprefabLibraryService,
        panel_width: int = 800,
        panel_height: int = 450,
    ) -> dict[str, Any]:
        """Render a 2x2 VMF visual contact sheet via OpenGL 3.3 FBO or CPU VMF overview fallback."""
        pw, ph, t0 = max(320, int(panel_width)), max(200, int(panel_height)), time.perf_counter()
        use_gl = self._ensure_gl(game_dir)
        sync_s = self._sync_gl_vmf_scene(backend, game_dir, mprefab_service) if use_gl else 0.0
        t_ren = time.perf_counter()
        eff_cams = list(cameras[:4]) if cameras else default_vmf_cameras(backend)
        mini_img = self.vmf_software_panel(backend, None, pw, ph)
        panels: list[tuple[str, Image.Image]] = []
        for idx, cam in enumerate(eff_cams[:4]):
            label = str(cam.get("label") or f"Camera {idx + 1}")
            if use_gl:
                img = self._grab_gl_panel(cam, pw, ph)
            else:
                img = self.vmf_software_panel(backend, cam, pw, ph)
            if idx == 3:
                ih = max(140, int(ph * 0.44))
                iw = min(pw // 2, max(140, int(round(ih * 1.25))))
                x0, y0 = pw - iw - 10, ph - ih - 10
                img.paste(mini_img.resize((iw, ih), Image.Resampling.LANCZOS), (x0, y0))
                din = ImageDraw.Draw(img)
                din.rectangle((x0 - 2, y0 - 2, x0 + iw + 1, y0 + ih + 1), outline=(220, 232, 244), width=2)
                din.rectangle((x0, y0, x0 + 96, y0 + 18), fill=(15, 20, 28))
                din.text((x0 + 6, y0 + 2), "VMF MAP", font=_font(12), fill=(235, 241, 247))
            panels.append((label, img))
        while len(panels) < 4:
            panels.append(("VMF Overview", mini_img.copy()))

        ov = getattr(backend, "overlay", None)
        brush_cnt = len(getattr(ov, "convex_brushes", ())) if ov is not None else 0
        ent_cnt = len(backend.objects.active_objects()) if hasattr(getattr(backend, "objects", None), "active_objects") else 0
        hdr = 34
        sheet = Image.new("RGB", (pw * 2, ph * 2 + hdr), PROBE_COLORS["background"])
        draw, lfont = ImageDraw.Draw(sheet), _font(14)
        draw.text(
            (12, 8),
            f"MAPIRE VMF VISUAL SHEET | {backend.base_data.scene_name} | brushes={brush_cnt} ents={ent_cnt} | "
            f"{'OpenGL 3.3 FBO' if use_gl else 'Software Fallback'}",
            font=_font(15),
            fill=PROBE_COLORS["text"],
        )
        for (label, pimg), (ox, oy) in zip(panels, ((0, hdr), (pw, hdr), (0, hdr + ph), (pw, hdr + ph))):
            sheet.paste(pimg, (ox, oy))
            draw.rectangle((ox, oy, ox + pw - 1, oy + ph - 1), outline=PROBE_COLORS["border"], width=1)
            draw.rectangle((ox + 8, oy + 8, ox + min(pw - 16, 16 + len(label) * 9), oy + 32), fill=(14, 20, 28))
            draw.text((ox + 14, oy + 12), label, font=lfont, fill=PROBE_COLORS["text"])

        buf = io.BytesIO()
        sheet.save(buf, format="PNG", optimize=False, compress_level=6)
        _atomic_write_bytes(output_png, buf.getvalue(), overwrite=True)
        return {
            "ok": True,
            "workflow": "vmf_overlay",
            "scene_name": str(backend.base_data.scene_name),
            "output_png": str(output_png.resolve()),
            "size_px": [sheet.width, sheet.height],
            "renderer": "opengl_fbo" if use_gl else "software_fallback",
            "scene_sync_seconds": round(sync_s, 4),
            "render_seconds": round(time.perf_counter() - t_ren, 4),
            "total_seconds": round(time.perf_counter() - t0, 4),
            "cameras_used": [lbl for lbl, _ in panels],
            "brush_count": brush_cnt,
            "entity_count": ent_cnt,
        }

    def dispose(self) -> None:
        if self._canvas is not None:
            try:
                self._canvas._shutdown_horizon_workers()
                self._canvas._cleanup_gl()
                self._canvas.deleteLater()
            except Exception:
                pass
            self._canvas = None


__all__ = ["WarmVisualRenderer", "compute_effective_vmf_bounds", "default_vmf_cameras"]
