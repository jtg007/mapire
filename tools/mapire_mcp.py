#!/usr/bin/env python3
"""Native persistent-RAM Model Context Protocol (MCP) server for Mapire.

Exposes Mapire's headless services (``WorkspaceCoordinator``, ``EditorSession``,
``MprefabLibraryService``, ``ExportAndCompileService``, ``core.render_minimap``,
and a persistent warm OpenGL 3.3 Core offscreen FBO) over standard JSON-RPC 2.0
``stdio`` (zero external MCP SDKs, zero Docker).
"""

from __future__ import annotations

from dataclasses import replace
import io, json, math, sys, tempfile, time, traceback
from pathlib import Path
from typing import Any, BinaryIO, Sequence

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core import (  # noqa: E402
    Base, Faction, MinimapSettings, Point2D, ProjectState, Resource, SculptKind,
    SymmetryMode, TerrainSettings, TerrainStyle, WallShape, analyze_terrain,
    ensure_valid, generate_terrain, implicit_biome_preset, landscape_profile,
    measure_symmetry, plan_mountain_fortress_layout, render_minimap,
)
from core.empires_build_catalog import BuildingKind  # noqa: E402
from core.empires_build_rules import EmpiresBuildContext, evaluate_placement_point  # noqa: E402
from core.mprefab_geometry import (  # noqa: E402
    MPREFAB_SAFE_COORD_LIMIT_HU, collect_mprefab_build_obstacles, resolve_mprefab_world_vis_blockers,
)
from core.skybox_settings import parse_rgb  # noqa: E402
from core.terrain.alpine_fortress_layout import build_mountain_fortress_default_state  # noqa: E402
from core.terrain.prefab_pocket import pocket_spec_from_stroke  # noqa: E402
from source.bsp_budget import DEFAULT_MAP_LIMIT_PROFILE, estimate_generated_usage, measure_bsp  # noqa: E402
from source.compiler import CompileProfile  # noqa: E402
from source.export import plan_preview_vis_optimization  # noqa: E402
from source.mprefab_bundle import find_asset_forge_dist_dir  # noqa: E402
from source.size_budget import MapSizeBudgetProfile, calculate_aligned_map_size_budget  # noqa: E402
from source.skybox_assets import gui_starter_profile  # noqa: E402
from source.terrain_appearance import game_texture_source, sun_vector  # noqa: E402
from tools.map_visual_probe import COLORS as PROBE_COLORS, _atomic_write_bytes, _font  # noqa: E402
from tools.mcp_hot_reload import ModuleFreshnessTracker, populate_default_fortress_scene, resolve_mcp_prop_placements  # noqa: E402
from ui.mprefab_service import MPREFAB_GL_SCOPE, MprefabLibraryService, resolve_mprefab_ground_z  # noqa: E402
from ui.workspace_coordinator import WorkspaceCoordinator  # noqa: E402

SERVER_NAME, SERVER_VERSION, DEFAULT_PROTOCOL_VERSION = "mapire-mcp", "1.0.0", "2024-11-05"
_ARCHETYPES = {s.value.lower(): s for s in TerrainStyle}
_SYMMETRIES = {
    "off": SymmetryMode.OFF, "none": SymmetryMode.OFF, "point_180": SymmetryMode.POINT_180,
    "point": SymmetryMode.POINT_180, "mirror_x": SymmetryMode.MIRROR_X,
    "mirror_y": SymmetryMode.MIRROR_Y, "quad_xy": SymmetryMode.QUAD_XY, "quad": SymmetryMode.QUAD_XY,
}
_PROFILES = {
    "fast_hdr": CompileProfile.QUICK_HDR, "quick_hdr": CompileProfile.QUICK_HDR,
    "fast_draft": CompileProfile.FAST_DRAFT, "final_hdr": CompileProfile.FINAL_HDR,
}
_FALLBACK_PALETTES = {
    "alpine_snow": ((214, 224, 234), (82, 90, 100), (138, 146, 154)),
    "canyon_grass": ((104, 126, 76), (118, 108, 96), (126, 112, 88)),
    "coastal_sand_grass": ((176, 162, 126), (108, 112, 114), (154, 140, 110)),
    "tropical_archipelago": ((188, 174, 134), (88, 92, 96), (148, 138, 106)),
    "colorado_cliff": ((172, 134, 98), (136, 86, 66), (150, 116, 86)),
    "arid_sand_rock": ((196, 172, 132), (138, 114, 92), (168, 144, 108)),
}


def _origin(x: float, y: float, z: float) -> dict[str, float]:
    return {"x": round(float(x), 2), "y": round(float(y), 2), "z": round(float(z), 2)}

def _swatch(label: str, rgb: tuple[int, int, int]) -> dict[str, Any]:
    r, g, b = (max(0, min(255, int(c))) for c in rgb)
    return {"label": label, "rgb_255": [r, g, b], "rgb_01": [round(r / 255.0, 4), round(g / 255.0, 4), round(b / 255.0, 4)], "hex": f"#{r:02x}{g:02x}{b:02x}"}

def _lookup(raw: str | None, table: dict[str, Any], default: str, kind: str) -> Any:
    key = (raw or default).strip().lower().replace("-", "_").replace(" ", "_")
    if key not in table:
        raise ValueError(f"Unsupported {kind} {raw!r}; expected one of {sorted(table)}")
    return table[key]

def _sample_z(field: Any, x: float, y: float) -> float:
    hw, hh = float(field.world_width_hu) * 0.5, float(field.world_height_hu) * 0.5
    return float(field.sample_world(max(-hw, min(hw, float(x))), max(-hh, min(hh, float(y)))))


class WarmVisualRenderer:
    """Persistent offscreen OpenGL 3.3 FBO contact-sheet renderer with software fallback."""

    def __init__(self, *, panel_width: int = 800, panel_height: int = 450) -> None:
        self._panel_w, self._panel_h = int(panel_width), int(panel_height)
        self._app: Any = None
        self._canvas: Any = None
        self._gl_checked = self._gl_available = False
        self._scene_dirty = "full"  # clean | mprefab | sculpt | full
        self._staged_mtimes: dict[str, float] = {}

    def mark_dirty(self, level: str) -> None:
        rank = {"clean": 0, "mprefab": 1, "sculpt": 2, "full": 3}
        if rank.get(level, 3) >= rank.get(self._scene_dirty, 0):
            self._scene_dirty = level

    def stage_mprefab_model(
        self, bundle_path: Path, model_path: str, *, skin: int = 0,
        mprefab_service: MprefabLibraryService, force: bool = False,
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
            canvas.set_scene(state, terrain, None, flags, state.manual_props, reset_camera=True, prop_placements=resolve_mcp_prop_placements(state, terrain.heightfield))
            canvas._shutdown_horizon_workers()
        elif self._scene_dirty == "sculpt":
            canvas.apply_sculpt_fast_update(state, terrain, flags, state.manual_props, prop_placements=resolve_mcp_prop_placements(state, terrain.heightfield), affected_aabb=None, border_changed=False)
            canvas.refresh_mprefab_render()
        elif self._scene_dirty == "mprefab":
            canvas._scene_state = replace(state, terrain_result=terrain)
            canvas.refresh_mprefab_render()
        self._scene_dirty = "clean"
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
            yaw, pitch = math.degrees(math.atan2(dx, dy)) % 360.0, max(-80.0, min(88.0, math.degrees(math.atan2(-dz, max(1e-6, math.hypot(dx, dy))))))
        else:
            yaw, pitch, dist = float(cam.get("yaw_deg", 0.0)), float(cam.get("pitch_deg", 38.0)), float(cam.get("distance_hu", 18000.0))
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
        self, state: ProjectState, terrain: Any, pockets: Sequence[dict[str, Any]], cameras: Sequence[dict[str, Any]],
        output_png: Path, *, game_dir: Path | None, mprefab_service: MprefabLibraryService,
        panel_width: int = 800, panel_height: int = 450,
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
                tx, ty = int(round((float(tgt[0]) + hw) / (2.0 * hw) * (pw - 1))), int(round((hh_w - float(tgt[1])) / (2.0 * hh_w) * (ph - 1)))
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
        draw.text((12, 8), f"MAPIRE VISUAL SHEET | {state.map_name} ({state.terrain_settings.style.value}) | seed={state.seed} | mprefabs={len(state.mprefab_instances)} | {'OpenGL 3.3 FBO' if use_gl else 'Software Fallback'}", font=_font(15), fill=PROBE_COLORS["text"])
        for (label, pimg), (ox, oy) in zip(panels, ((0, hdr), (pw, hdr), (0, hdr + ph), (pw, hdr + ph))):
            sheet.paste(pimg, (ox, oy))
            draw.rectangle((ox, oy, ox + pw - 1, oy + ph - 1), outline=PROBE_COLORS["border"], width=1)
            draw.rectangle((ox + 8, oy + 8, ox + min(pw - 16, 16 + len(label) * 9), oy + 32), fill=(14, 20, 28))
            draw.text((ox + 14, oy + 12), label, font=lfont, fill=PROBE_COLORS["text"])

        buf = io.BytesIO()
        sheet.save(buf, format="PNG", optimize=False, compress_level=6)
        _atomic_write_bytes(output_png, buf.getvalue(), overwrite=True)
        return {
            "ok": True, "output_png": str(output_png.resolve()), "size_px": [sheet.width, sheet.height],
            "renderer": "opengl_fbo" if use_gl else "software_fallback",
            "scene_sync_seconds": round(sync_s, 4), "render_seconds": round(time.perf_counter() - t_ren, 4),
            "total_seconds": round(time.perf_counter() - t0, 4),
            "cameras_used": [lbl for lbl, _ in panels], "mprefab_count": len(state.mprefab_instances),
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


class WarmMapireSession:
    """Persistent in-RAM Mapire session backing all 5 MCP tools."""

    def __init__(self, *, repo_root: Path = REPO_ROOT, game_dir: str | Path | None = None) -> None:
        self._repo_root = Path(repo_root).resolve()
        self._coordinator = WorkspaceCoordinator(game_dir=game_dir)
        if self._coordinator.session.game_dir is None and (det := self._coordinator.detect_game_dir()) is not None:
            self._coordinator.set_game_dir(det)
        self._mprefab_service = MprefabLibraryService(repo_root=self._repo_root)
        self._renderer = WarmVisualRenderer()
        self._freshness = ModuleFreshnessTracker(self._repo_root)
        self._vpk_warm = False
        self._last_placed_id: str | None = None
        self._prewarm_vpk()

    def _prewarm_vpk(self) -> None:
        if (gd := self._coordinator.session.game_dir) is None:
            return
        try:
            game_texture_source(str(gd))
            self._vpk_warm = True
        except Exception:
            self._vpk_warm = False

    def dispose(self) -> None:
        self._renderer.dispose()
        self._coordinator.dispose()

    def _require_scene(self) -> tuple[ProjectState, Any]:
        ctrl = self._coordinator.project_controller
        if ctrl.terrain_result is None:
            ctrl.replace_terrain(generate_terrain(ctrl.state))
            self._renderer.mark_dirty("full")
        return ctrl.state, ctrl.terrain_result

    def _sync_hot_code(self, *, regenerate_if_stale: bool = False) -> list[str]:
        rep = self._freshness.sync(mcp_globals=globals())
        if not rep.any_reloaded:
            return []
        if rep.gl_shaders_changed:
            pw, ph = self._renderer._panel_w, self._renderer._panel_h
            self._renderer.dispose()
            self._renderer = WarmVisualRenderer(panel_width=pw, panel_height=ph)
        elif rep.visual_changed:
            self._renderer.mark_dirty("full")
        if regenerate_if_stale and rep.terrain_changed:
            ctrl = self._coordinator.project_controller
            if ctrl.terrain_result is not None:
                ctrl.replace_terrain(generate_terrain(ctrl.state))
                self._renderer.mark_dirty("full")
        return list(rep.reloaded_modules)

    def load_or_generate(
        self, *, project_path: str | None = None, archetype: str | None = None, seed: int = 42,
        symmetry_mode: str = "point_180", width_hu: float = 24576.0, height_hu: float = 24576.0,
        map_name: str | None = None, game_dir: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        reloaded = self._sync_hot_code(regenerate_if_stale=False)
        if game_dir:
            self._coordinator.set_game_dir(Path(game_dir))
            self._prewarm_vpk()
        ctrl = self._coordinator.project_controller
        if project_path:
            p = Path(project_path).expanduser()
            self._coordinator.open_project(p.resolve() if p.is_absolute() else (self._repo_root / p).resolve())
            if ctrl.terrain_result is None:
                ctrl.replace_terrain(generate_terrain(ctrl.state))
            mode = "loaded"
        else:
            style = _lookup(archetype, _ARCHETYPES, "mountain_fortress", "archetype")
            sym = _lookup(symmetry_mode, _SYMMETRIES, "point_180", "symmetry_mode")
            w, h = float(width_hu), float(height_hu)
            if style is TerrainStyle.MOUNTAIN_FORTRESS:
                state = ensure_valid(build_mountain_fortress_default_state(seed=int(seed), width_hu=w, height_hu=h, symmetry_mode=sym, map_name=map_name))
            else:
                ts = TerrainSettings(style=style, wall_shape=WallShape.CLIFF, terrain_height_hu=1536.0, wall_roughness_hu=520.0, wall_erosion_hu=220.0, wall_terrace_hu=280.0, edge_ridge_hu=760.0, floor_hills_hu=110.0, floor_relief_hu=224.0, floor_relief_wavelength_hu=4096.0, smoothing_sigma_hu=120.0, base_pad_radius_hu=2048.0, resource_pad_radius_hu=512.0, ground_patch_strength=0.18)
                state = ensure_valid(ProjectState(map_name=map_name or f"emp_{style.value.lower()}_s{int(seed)}", seed=int(seed), map_width_hu=w, map_height_hu=h, be_base=Base(Faction.BE, -w * 0.36, 0.0, radius_hu=2048.0), nf_base=Base(Faction.NF, w * 0.36, 0.0, radius_hu=2048.0), resources=(Resource("res_be_1", -w * 0.28, h * 0.16, radius_hu=512.0), Resource("res_nf_1", w * 0.28, -h * 0.16, radius_hu=512.0)), symmetry_mode=sym, terrain_settings=ts))
            self._coordinator.new_project(populate_default_fortress_scene(state, generate_terrain(state)))
            mode = "generated"
        self._last_placed_id = None
        self._renderer.mark_dirty("full")
        state, terrain = self._require_scene()
        field = terrain.heightfield
        return {
            "ok": True, "mode": mode, "map_name": state.map_name, "archetype": state.terrain_settings.style.value.lower(),
            "seed": int(state.seed), "symmetry_mode": state.symmetry_mode.value,
            "map_size_hu": [float(state.map_width_hu), float(state.map_height_hu)],
            "height_range_hu": [round(float(field.values.min()), 2), round(float(field.values.max()), 2)],
            "pocket_count": len(self._collect_pockets(state, field)), "mprefab_count": len(state.mprefab_instances),
            "game_dir": str(self._coordinator.session.game_dir) if self._coordinator.session.game_dir else None,
            "vpk_warm": self._vpk_warm, "hot_reloaded_modules": reloaded, "elapsed_seconds": round(time.perf_counter() - t0, 4),
        }

    def _collect_pockets(self, state: ProjectState, field: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS:
            plan = plan_mountain_fortress_layout(
                state.map_width_hu, state.map_height_hu,
                base_points=tuple(Point2D(b.x, b.y) for b in state.bases),
                relief_scale_hu=max(float(state.terrain_settings.terrain_height_hu), 1536.0),
            )
            for s in plan.pocket_slots:
                out.append(self._measure_pocket(state, field, s.slot_id, "archetype_precarved", s.x, s.y, s.yaw_degrees, s.width_hu, s.depth_hu, s.floor_z_hu))
        for idx, st in enumerate(state.terrain_settings.sculpt_strokes):
            if st.kind is SculptKind.POCKET and (sp := pocket_spec_from_stroke(st, field.values, field.world_width_hu, field.world_height_hu)) is not None:
                out.append(self._measure_pocket(state, field, f"sculpt_pocket_{idx + 1}", "sculpt_pocket", sp.center_x, sp.center_y, sp.yaw_degrees, sp.half_width_hu * 2.0, sp.half_length_hu * 2.0, sp.floor_z_hu))
        return out

    @staticmethod
    def _measure_pocket(
        state: ProjectState, field: Any, slot_id: str, source: str,
        x: float, y: float, yaw_deg: float, width_hu: float, depth_hu: float, nominal_z: float,
    ) -> dict[str, Any]:
        c, s = math.cos(math.radians(float(yaw_deg) % 360.0)), math.sin(math.radians(float(yaw_deg) % 360.0))
        fz, hd, hw = _sample_z(field, x, y), depth_hu * 0.5, width_hu * 0.5
        probes = ((-(hd + 220.0), 0.0), (-(hd + 360.0), 0.0), (-(hd + 220.0), -hw * 0.75), (-(hd + 220.0), hw * 0.75), (0.0, -(hw + 260.0)), (0.0, hw + 260.0))
        bz = max(_sample_z(field, x + lx * c - ly * s, y + lx * s + ly * c) for lx, ly in probes)
        frz = _sample_z(field, x + (hd + 320.0) * c, y + (hd + 320.0) * s)
        occ = [m.instance_id for m in state.mprefab_instances if math.hypot(m.x - x, m.y - y) <= max(width_hu, depth_hu) * 0.75]
        return {
            "slot_id": slot_id, "source": source, "origin_hu": _origin(x, y, fz),
            "yaw_degrees": round(float(yaw_deg) % 360.0, 2),
            "dimensions_hu": {"width": round(float(width_hu), 2), "depth": round(float(depth_hu), 2), "wall_height": round(max(0.0, bz - fz), 2)},
            "floor_z_hu": round(fz, 2), "nominal_floor_z_hu": round(float(nominal_z), 2),
            "back_cliff_z_hu": round(bz, 2), "front_apron_z_hu": round(frz, 2), "occupied_by": occ,
        }

    def _sample_palette(self, state: ProjectState, profile: Any) -> dict[str, Any]:
        preset = implicit_biome_preset(state.terrain_settings.style, state.textures)
        pkey = (state.textures.preset_key if state.textures else None) or (preset.key if preset else landscape_profile(state.terrain_settings.style).default_texture_preset) or "canyon_grass"
        slots = state.textures.slots if (state.textures and not state.textures.slots.is_default()) else (preset.slots if preset else None)
        main_m = (slots.main_material if slots and slots.main_material else profile.terrain_material)
        path_m = (slots.path_material if slots and slots.path_material else profile.path_material)
        border_m = (slots.border_material if slots and slots.border_material else "common/terrain/terrain_rock_02")
        floor_rgb, rock_rgb, path_rgb = _FALLBACK_PALETTES.get(pkey, _FALLBACK_PALETTES["canyon_grass"])
        sampled_vpk = False
        if (gd := self._coordinator.session.game_dir) is not None:
            try:
                src = game_texture_source(str(gd))
                def _med(name: str | None) -> tuple[int, int, int] | None:
                    tex = src.texture(name, 64) if name else None
                    if tex is None:
                        return None
                    m = np.median(tex.rgba[..., :3].reshape(-1, 3), axis=0) * 255.0
                    return (int(round(m[0])), int(round(m[1])), int(round(m[2])))
                if (mat := src.material(main_m)) is not None:
                    if (r1 := _med(mat.base)) is not None:
                        floor_rgb, sampled_vpk = r1, True
                    if (r2 := _med(mat.base2)) is not None:
                        rock_rgb, sampled_vpk = r2, True
                if (pm := src.material(path_m)) is not None and (rp := _med(pm.base)) is not None:
                    path_rgb, sampled_vpk = rp, True
            except Exception:
                pass
        return {
            "preset_key": pkey, "ecology": landscape_profile(state.terrain_settings.style).ecology,
            "main_material": main_m, "path_material": path_m, "border_material": border_m, "sampled_from_vpk": sampled_vpk,
            "floor_primary": _swatch("floor_snow_or_ground", floor_rgb),
            "cliff_rock": _swatch("cliff_rock", rock_rgb), "path_ground": _swatch("path_ground", path_rgb),
            "rock_shadow": _swatch("rock_shadow", tuple(max(0, int(round(c * 0.62))) for c in rock_rgb)),
            "snow_accent": _swatch("snow_or_highlight", tuple(min(255, int(round(c * 1.08 + 12))) for c in floor_rgb)),
        }

    def get_scene_and_pockets(self) -> dict[str, Any]:
        state, terrain = self._require_scene()
        field, profile = terrain.heightfield, gui_starter_profile(state)
        s_parts, a_parts = profile.sun_light.split(), profile.ambient_light.split()
        s_rgb, s_br = list(parse_rgb(profile.sun_light)), (int(s_parts[3]) if len(s_parts) >= 4 else 450)
        a_rgb, a_br = list(parse_rgb(profile.ambient_light)), (int(a_parts[3]) if len(a_parts) >= 4 else 170)
        dmap, ts = {d.asset_id: d for d in state.mprefab_definitions}, state.terrain_settings
        return {
            "ok": True,
            "scene": {
                "map_name": state.map_name, "archetype": ts.style.value.lower(), "seed": int(state.seed),
                "symmetry_mode": state.symmetry_mode.value, "map_size_hu": [float(state.map_width_hu), float(state.map_height_hu)],
                "height_range_hu": [round(float(field.values.min()), 2), round(float(field.values.max()), 2)],
                "export_z_offset_hu": float(state.export_z_offset_hu),
                "placed_mprefabs": [{
                    "instance_id": m.instance_id, "asset_id": m.asset_id,
                    "origin_hu": _origin(m.x, m.y, resolve_mprefab_ground_z(field, m.x, m.y, m.z_offset_hu)),
                    "yaw_degrees": round(m.yaw_degrees, 2),
                    "size_hu": [round(float(v), 2) for v in dmap[m.asset_id].size_hu] if m.asset_id in dmap else None,
                } for m in state.mprefab_instances],
            },
            "pockets": self._collect_pockets(state, field),
            "build_sites": {
                "bases": [{"faction": b.faction.value, "origin_hu": _origin(b.x, b.y, _sample_z(field, b.x, b.y)), "radius_hu": float(b.radius_hu if b.radius_hu is not None else ts.base_pad_radius_hu)} for b in state.bases],
                "resources": [{"resource_id": r.resource_id, "origin_hu": _origin(r.x, r.y, _sample_z(field, r.x, r.y)), "radius_hu": float(r.radius_hu if r.radius_hu is not None else ts.resource_pad_radius_hu)} for r in state.resources],
                "build_plots": [{"plot_id": p.plot_id, "origin_hu": _origin(p.x, p.y, _sample_z(field, p.x, p.y)), "radius_hu": float(p.radius_hu)} for p in state.build_plots],
            },
            "lighting": {
                "skyname": profile.skyname, "pitch": float(profile.sun_pitch_degrees), "yaw": float(profile.sun_yaw_degrees),
                "direction_xyz": [round(float(v), 5) for v in sun_vector(profile)],
                "light_rgb": s_rgb, "light_rgb_01": [round(c / 255.0, 4) for c in s_rgb], "light_brightness": s_br,
                "ambient_rgb": a_rgb, "ambient_rgb_01": [round(c / 255.0, 4) for c in a_rgb], "ambient_brightness": a_br,
                "fog_rgb": list(parse_rgb(profile.fog_color)), "fog_start_hu": float(profile.fog_start_hu), "fog_end_hu": float(profile.fog_end_hu),
            },
            "palette": self._sample_palette(state, profile),
            "blender_coordinate_contract": {
                "units": "Hammer Units (1 Blender m = 39.37 HU; Z-up; +X open pocket mouth at yaw_degrees)",
                "anchor": "Align prefab origin to pocket origin_hu (floor_z_hu) and rotate Z by yaw_degrees.",
            },
        }

    def _resolve_mprefab(self, raw: str) -> Path:
        p = Path(raw).expanduser()
        if p.is_absolute() and p.exists():
            return p.resolve()
        for base in (self._repo_root, find_asset_forge_dist_dir(self._repo_root)):
            if base is not None and (cand := (base / p).resolve()).exists():
                return cand
        raise FileNotFoundError(f".mprefab bundle not found: {raw}")

    def place_or_hot_reload_mprefab(
        self, *, mprefab_path: str, x: float, y: float, yaw: float = 0.0,
        carve_pocket: bool = True, mirror: bool = True, z_offset_hu: float = 0.0,
        skin: int = 0, instance_id: str | None = None,
    ) -> dict[str, Any]:
        state, _ = self._require_scene()
        resolved = self._resolve_mprefab(mprefab_path)
        item = self._mprefab_service.load_bundle_item(resolved, imported_defs=state.mprefab_definitions)
        defn, ctrl = item.definition, self._coordinator.project_controller
        ctrl.register_mprefab_definition(defn)
        eff_sym = (ctrl.state.symmetry_mode if ctrl.state.symmetry_mode is not SymmetryMode.OFF else SymmetryMode.POINT_180) if mirror else SymmetryMode.OFF
        before_ids = {m.instance_id for m in ctrl.state.mprefab_instances}

        existing = next((m for m in ctrl.state.mprefab_instances if instance_id and m.instance_id == instance_id), None)
        if existing is None:
            existing = next((m for m in ctrl.state.mprefab_instances if m.asset_id == defn.asset_id and math.hypot(m.x - float(x), m.y - float(y)) <= 32.0), None)

        if existing is not None:
            action, primary_id = "hot_reloaded", existing.instance_id
            ctrl.update_mprefab_instance(replace(existing, x=float(x), y=float(y), yaw_degrees=float(yaw) % 360.0, z_offset_hu=float(z_offset_hu), skin=int(skin)), symmetry_mode=eff_sym)
            affected_ids = [primary_id]
            if eff_sym is not SymmetryMode.OFF:
                from core.symmetry import find_symmetric_mprefabs
                affected_ids.extend(p.instance_id for p, _ in find_symmetric_mprefabs(ctrl.state.mprefab_instances, ctrl.state.mprefab_definitions, primary_id, eff_sym))
        else:
            action = "placed"
            primary_id = ctrl.add_mprefab_instance(defn.asset_id, float(x), float(y), yaw_degrees=float(yaw), z_offset_hu=float(z_offset_hu), skin=int(skin), symmetry_mode=eff_sym).instance_id
            affected_ids = sorted(m.instance_id for m in ctrl.state.mprefab_instances if m.instance_id not in before_ids) or [primary_id]

        carved = ctrl.carve_mprefab_cliff_pocket(primary_id, symmetry_mode=eff_sym) if (carve_pocket and ctrl.terrain_result is not None) else 0
        self._last_placed_id = primary_id
        self._renderer.stage_mprefab_model(resolved, defn.model_path, skin=int(skin), mprefab_service=self._mprefab_service, force=True)
        self._renderer.mark_dirty("sculpt" if carved > 0 else "mprefab")

        state, terrain = self._require_scene()
        field = terrain.heightfield
        by_id, dmap = {m.instance_id: m for m in state.mprefab_instances}, {d.asset_id: d for d in state.mprefab_definitions}
        ctx = EmpiresBuildContext(state, field, water_level_hu=terrain.water_level_hu)
        obbs, clips = collect_mprefab_build_obstacles(state.mprefab_definitions, state.mprefab_instances, lambda px, py: _sample_z(field, px, py))

        def _build_entry(inst: Any) -> dict[str, Any]:
            idef = dmap[inst.asset_id]
            gz = resolve_mprefab_ground_z(field, inst.x, inst.y, inst.z_offset_hu)
            vis_boxes = resolve_mprefab_world_vis_blockers(idef.vis_blockers, (inst.x, inst.y, gz), inst.yaw_degrees, grid_hu=16.0)
            vnames = {n for n, _ in vis_boxes}
            collapsed = [vb.name for vb in idef.vis_blockers if vb.name not in vnames]
            vis_ok, in_env = not collapsed, max(abs(inst.x), abs(inst.y), abs(gz)) <= MPREFAB_SAFE_COORD_LIMIT_HU
            probe = evaluate_placement_point(ctx, Faction.NF, BuildingKind.BARRACKS, inst.x, inst.y, inst.yaw_degrees)
            return {
                "instance_id": inst.instance_id, "asset_id": inst.asset_id, "origin_hu": _origin(inst.x, inst.y, gz),
                "yaw_degrees": round(inst.yaw_degrees, 2), "in_safe_coord_envelope": in_env,
                "inscribed_world_vis_aabb": {"declared_count": len(idef.vis_blockers), "valid_count": len(vis_boxes), "all_valid": vis_ok, "collapsed_blockers": collapsed, "boxes": [{"name": n, **b.to_dict()} for n, b in vis_boxes]},
                "build_check_probe": {"blocks_building_inside": not probe.fits, "blocking_issues": [i.kind.value for i in probe.issues if i.blocking]},
            }

        reports = [_build_entry(by_id[iid]) for iid in affected_ids if iid in by_id]
        all_vis_ok = all(r["inscribed_world_vis_aabb"]["all_valid"] for r in reports)
        all_in_env = all(r["in_safe_coord_envelope"] for r in reports)
        base_checks = {b.faction.value: {"buildable": bool(ev.fits), "blocking_issues": [i.kind.value for i in ev.issues if i.blocking]} for b in state.bases for ev in (evaluate_placement_point(ctx, b.faction, BuildingKind.BARRACKS, b.x, b.y + 1152.0, 0.0),)}
        return {
            "ok": True, "action": action, "bundle_path": str(resolved), "asset_id": defn.asset_id, "model_path": defn.model_path,
            "size_hu": [round(float(v), 2) for v in defn.size_hu], "symmetry_used": eff_sym.value, "carved_pocket_strokes": carved,
            "missing_pak_files": list(item.missing_pak_files), "instances": reports,
            "build_check": {"ok": bool(all_vis_ok and all_in_env and not item.missing_pak_files), "all_inscribed_vis_valid": all_vis_ok, "all_in_safe_coord_envelope": all_in_env, "registered_mprefab_obbs": len(obbs), "registered_blocking_zones": len(clips), "base_checks": base_checks},
        }

    def _default_cameras(self, state: ProjectState, field: Any, pockets: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        w, h = float(state.map_width_hu), float(state.map_height_hu)
        span, mz = max(w, h, 4096.0), float(np.median(field.values))
        cam_pano = {"label": "1. Panorama Overview", "target": [0.0, 0.0, mz], "yaw_deg": -35.0, "pitch_deg": 32.0, "distance_hu": min(85000.0, span * 0.78), "fov_deg": 55.0}
        px, py = 0.0, h * 0.24
        if state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS:
            plan = plan_mountain_fortress_layout(w, h, base_points=tuple(Point2D(b.x, b.y) for b in state.bases))
            mid = plan.north_pass_points[len(plan.north_pass_points) // 2]
            px, py = float(mid.x), float(mid.y)
            pz = _sample_z(field, px, py)
            cam_pass = {"label": "2. Outer Pass / Abyss Edge", "eye": [px - 2600.0, py - 300.0, pz + 420.0], "target": [px + 2200.0, py + 2200.0, pz - 420.0], "fov_deg": 60.0}
        else:
            pz = _sample_z(field, px, py)
            cam_pass = {"label": "2. Pass / Horizon", "eye": [px - 2400.0, py, pz + 280.0], "target": [px + 2600.0, py * 0.72, pz + 360.0], "fov_deg": 58.0}

        focus = next((m for m in state.mprefab_instances if m.instance_id == self._last_placed_id), state.mprefab_instances[-1] if state.mprefab_instances else None)
        if focus is not None:
            fx, fy, fz = float(focus.x), float(focus.y), resolve_mprefab_ground_z(field, focus.x, focus.y, focus.z_offset_hu) + 96.0
            rad = math.radians((float(focus.yaw_degrees) + 32.0) % 360.0)
            cam_close = {"label": f"3. Closeup ({focus.asset_id})", "eye": [fx + math.cos(rad) * 860.0, fy + math.sin(rad) * 860.0, fz + 300.0], "target": [fx, fy, fz], "fov_deg": 50.0}
        elif pockets:
            p0 = pockets[0]
            fx, fy, fz = p0["origin_hu"]["x"], p0["origin_hu"]["y"], p0["origin_hu"]["z"] + 96.0
            rad = math.radians((float(p0["yaw_degrees"]) + 28.0) % 360.0)
            cam_close = {"label": f"3. Cliff Pocket ({p0['slot_id']})", "eye": [fx + math.cos(rad) * 1100.0, fy + math.sin(rad) * 1100.0, fz + 360.0], "target": [fx, fy, fz], "fov_deg": 50.0}
        else:
            cam_close = {"label": "3. Valley Closeup", "target": [0.0, 0.0, mz + 64.0], "yaw_deg": 45.0, "pitch_deg": 24.0, "distance_hu": 2200.0, "fov_deg": 50.0}

        cam_top = {"label": "4. Commander Top-Down + Minimap", "target": [0.0, 0.0, mz], "yaw_deg": 0.0, "pitch_deg": 86.0, "distance_hu": min(90000.0, span * 0.96), "fov_deg": 52.0}
        return [cam_pano, cam_pass, cam_close, cam_top]

    def render_visual_sheet(
        self, *, output_png: str, cameras: Sequence[dict[str, Any]] | None = None,
        panel_width: int = 800, panel_height: int = 450,
    ) -> dict[str, Any]:
        reloaded = self._sync_hot_code(regenerate_if_stale=True)
        state, terrain = self._require_scene()
        pockets = self._collect_pockets(state, terrain.heightfield)
        cams = list(cameras) if cameras else self._default_cameras(state, terrain.heightfield, pockets)
        out = Path(output_png).expanduser()
        res = self._renderer.render_contact_sheet(
            state, terrain, pockets, cams, out.resolve() if out.is_absolute() else (self._repo_root / out).resolve(),
            game_dir=self._coordinator.session.game_dir, mprefab_service=self._mprefab_service,
            panel_width=panel_width, panel_height=panel_height,
        )
        res["hot_reloaded_modules"] = reloaded
        return res

    def audit_and_compile(
        self, *, profile: str = "FAST_HDR", capture_ingame: bool = False,
        run_compile: bool = False, output_dir: str | None = None,
    ) -> dict[str, Any]:
        state, terrain = self._require_scene()
        field, cprof = terrain.heightfield, _lookup(profile, _PROFILES, "FAST_HDR", "profile")
        self._coordinator.set_compile_profile(cprof)

        budget = calculate_aligned_map_size_budget(state, MapSizeBudgetProfile(), (field.grid_width, field.grid_height), (2, 3, 4))
        est = estimate_generated_usage(
            displacement_count=budget.displacement_count, vertices_per_displacement=budget.vertices_per_displacement,
            power=budget.power, entity_count=32 + len(state.resources) * 2 + len(state.manual_props) + len(state.mprefab_instances) * 2,
            profile=DEFAULT_MAP_LIMIT_PROFILE,
        )
        eff_sym = state.symmetry_mode if state.symmetry_mode is not SymmetryMode.OFF else SymmetryMode.POINT_180
        sym, vis, ta = measure_symmetry(state, eff_sym), plan_preview_vis_optimization(state, terrain), analyze_terrain(state, terrain)
        dmap = {d.asset_id: d for d in state.mprefab_definitions}
        mp_decl = sum(len(dmap[m.asset_id].vis_blockers) for m in state.mprefab_instances if m.asset_id in dmap)
        mp_valid = sum(len(resolve_mprefab_world_vis_blockers(dmap[m.asset_id].vis_blockers, (m.x, m.y, resolve_mprefab_ground_z(field, m.x, m.y, m.z_offset_hu)), m.yaw_degrees)) for m in state.mprefab_instances if m.asset_id in dmap)
        trav, conn = ta.traversability, ta.terrain_connectivity
        result: dict[str, Any] = {
            "ok": True, "profile_requested": profile, "compile_profile": cprof.value,
            "budget_audit": {"ok": bool(est.ok), "displacement_count": budget.displacement_count, "tiles": [budget.tiles_x, budget.tiles_y], "power": budget.power, "shared_vertex_count": budget.shared_vertex_count, "warnings": list(est.warnings())},
            "symmetry_audit": {
                "mode": sym.mode.value, "base_error_hu": round(float(sym.base_error_hu), 3),
                "max_resource_error_hu": round(float(sym.max_resource_error_hu), 3),
                "max_mprefab_error_hu": round(float(sym.max_mprefab_error_hu), 3),
                "max_mprefab_yaw_error_deg": round(float(sym.max_mprefab_yaw_error_deg), 3),
                "unmatched_mprefabs": int(sym.unmatched_mprefabs), "mprefab_counterpart_mismatches": int(sym.mprefab_counterpart_mismatches),
            },
            "vis_audit": {
                "terrain_vis_blockers": len(vis.blockers), "terrain_visclusters": len(vis.visclusters),
                "terrain_hint_plane_z_hu": vis.hint_plane_z_hu, "blocker_tiles_covered": int(vis.blocker_tiles_covered),
                "total_tiles": int(vis.total_tiles), "mprefab_vis_declared": mp_decl,
                "mprefab_vis_inscribed_valid": mp_valid, "status_text": self._coordinator.vis_status_text(), "warnings": list(vis.warnings),
            },
            "terrain_audit": {
                "passable_area_fraction": round(float(trav.passable_area_fraction), 4) if trav is not None else None,
                "mean_slope_degrees": round(float(ta.slope_statistics.mean_slope_degrees), 2),
                "max_slope_degrees": round(float(ta.slope_statistics.max_slope_degrees), 2),
                "bases_connected": bool(conn.connected_under_slope_threshold) if conn is not None else None,
            },
            "compile": {"executed": False}, "ingame_capture": {"executed": False},
        }
        if not (run_compile or capture_ingame):
            return result
        gd = self._coordinator.session.game_dir
        vbsp = self._coordinator.find_vbsp_executable(gd)
        if gd is None or vbsp is None:
            result["compile"] = {"executed": False, "error": "Empires game directory or VBSP compiler executable not found."}
            return result
        stage = Path(output_dir).expanduser().resolve() if output_dir else Path(tempfile.mkdtemp(prefix="mapire_mcp_compile_"))
        stage.mkdir(parents=True, exist_ok=True)
        prep = self._coordinator.prepare_compile(starter=True, compiler_executable=vbsp, game_dir=gd, staging_base_dir=stage)
        if not prep.success or prep.job is None:
            result["compile"] = {"executed": False, "error_code": prep.error_code, "error": prep.error_message}
            return result
        executed, summary = self._coordinator.execute_compile_job(prep.job)
        bsp = executed.compile_result.output_bsp_path
        bsp_m = None
        if summary.succeeded and bsp is not None and bsp.is_file():
            rep = measure_bsp(bsp)
            bsp_m = {"ok": rep.ok, "warnings": list(rep.warnings()), "usages": {u.name: {"used": u.used, "limit": u.limit, "share": round(u.share, 4)} for u in rep.usages}}
        result["compile"] = {"executed": True, "succeeded": bool(summary.succeeded), "staging_dir": str(stage), "bsp_path": str(bsp) if bsp else None, "status_message": summary.status_message, "error_headline": summary.error_headline, "bsp_budget": bsp_m}
        if capture_ingame and summary.succeeded and bsp is not None and bsp.is_file():
            try:
                from tools import capture_map_views as cmv
                proj = stage / f"{state.map_name}.json"
                self._coordinator.project_controller.save(proj)
                shots = cmv.capture(gd.parent, [bsp], {bsp.stem: cmv.default_views(proj)}, stage / "ingame_shots", timeout=150.0)
                result["ingame_capture"] = {"executed": True, "succeeded": True, "screenshots": [str(p) for p in shots]}
            except Exception as exc:
                result["ingame_capture"] = {"executed": True, "succeeded": False, "error": str(exc)}
        return result


def _tool(name: str, desc: str, props: dict[str, Any], required: Sequence[str] = ()) -> dict[str, Any]:
    return {"name": name, "description": desc, "inputSchema": {"type": "object", "properties": props, **({"required": list(required)} if required else {})}}


TOOL_DEFINITIONS: tuple[dict[str, Any], ...] = (
    _tool("mapire_load_or_generate", "Load a Mapire project JSON or generate an archetype (e.g. mountain_fortress) into warm RAM.", {"project_path": {"type": ["string", "null"]}, "archetype": {"type": "string", "default": "mountain_fortress"}, "seed": {"type": "integer", "default": 42}, "symmetry_mode": {"type": "string", "default": "point_180"}, "width_hu": {"type": "number", "default": 24576.0}, "height_hu": {"type": "number", "default": 24576.0}, "map_name": {"type": ["string", "null"]}, "game_dir": {"type": ["string", "null"]}}),
    _tool("mapire_get_scene_and_pockets", "Return compact JSON blueprint for blender-mcp: U-cliff pockets/build sites (XYZ, width/depth/wall_height HU, yaw), sun/moon lighting (pitch, yaw, light_rgb, ambient_rgb), and active rock/snow palette.", {}),
    _tool("mapire_place_or_hot_reload_mprefab", "Import/hot-reload a .mprefab (e.g. from ../mapire-asset-forge/dist), place/update it (optional cliff pocket carve & symmetry mirror), and validate Build Check + inscribed_world_vis_aabb.", {"mprefab_path": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"}, "yaw": {"type": "number", "default": 0.0}, "carve_pocket": {"type": "boolean", "default": True}, "mirror": {"type": "boolean", "default": True}, "z_offset_hu": {"type": "number", "default": 0.0}, "skin": {"type": "integer", "default": 0}, "instance_id": {"type": ["string", "null"]}}, required=("mprefab_path", "x", "y")),
    _tool("mapire_render_visual_sheet", "Render a 4-camera contact sheet (Panorama, Pass/Horizon, Cliff-Pocket Closeup, Commander Top-Down + Minimap) via persistent warm OpenGL 3.3 FBO in ~1s.", {"output_png": {"type": "string"}, "cameras": {"type": ["array", "null"], "items": {"type": "object"}}, "panel_width": {"type": "integer", "default": 800}, "panel_height": {"type": "integer", "default": 450}}, required=("output_png",)),
    _tool("mapire_audit_and_compile", "Run Budget, Symmetry, and VIS audits plus optional isolated compile (FAST_HDR | FINAL_HDR) and in-game screenshot capture.", {"profile": {"type": "string", "enum": ["FAST_HDR", "FINAL_HDR", "FAST_DRAFT"], "default": "FAST_HDR"}, "capture_ingame": {"type": "boolean", "default": False}, "run_compile": {"type": "boolean", "default": False}, "output_dir": {"type": ["string", "null"]}}),
)


class MapireMcpServer:
    """Standard JSON-RPC 2.0 MCP server dispatching to one warm :class:`WarmMapireSession`."""

    def __init__(self, session: WarmMapireSession | None = None) -> None:
        self._session = session or WarmMapireSession()

    @property
    def session(self) -> WarmMapireSession:
        return self._session

    def dispose(self) -> None:
        self._session.dispose()

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        rid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
        if not isinstance(method, str):
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32600, "message": "Invalid Request: missing string 'method'"}}
        if method.startswith("notifications/"):
            return None
        if method == "initialize":
            proto = params.get("protocolVersion")
            res = {"protocolVersion": proto if isinstance(proto, str) and proto else DEFAULT_PROTOCOL_VERSION, "capabilities": {"tools": {"listChanged": False}}, "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION}}
            return {"jsonrpc": "2.0", "id": rid, "result": res}
        if method == "ping":
            return {"jsonrpc": "2.0", "id": rid, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": rid, "result": {"tools": list(TOOL_DEFINITIONS)}}
        if method in ("resources/list", "prompts/list"):
            return {"jsonrpc": "2.0", "id": rid, "result": {method.split("/")[0]: []}}
        if method == "tools/call":
            return self._call_tool(rid, params)
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def _call_tool(self, rid: Any, params: dict[str, Any]) -> dict[str, Any]:
        name, args = params.get("name"), params.get("arguments") or {}
        if not isinstance(name, str) or not isinstance(args, dict):
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "Invalid params: expected string 'name' and object 'arguments'"}}
        dispatch = {
            "mapire_load_or_generate": self._session.load_or_generate,
            "mapire_get_scene_and_pockets": self._session.get_scene_and_pockets,
            "mapire_place_or_hot_reload_mprefab": self._session.place_or_hot_reload_mprefab,
            "mapire_render_visual_sheet": self._session.render_visual_sheet,
            "mapire_audit_and_compile": self._session.audit_and_compile,
        }
        if (fn := dispatch.get(name)) is None:
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": f"Unknown tool: {name}"}}
        try:
            data = fn(**args)
            return {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": json.dumps(data, indent=2, ensure_ascii=False)}], "structuredContent": data, "isError": False}}
        except Exception as exc:
            err = {"ok": False, "tool": name, "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc(limit=6)}
            return {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": json.dumps(err, indent=2, ensure_ascii=False)}], "structuredContent": err, "isError": True}}


def _read_msg(stream: BinaryIO) -> tuple[dict[str, Any] | None, str]:
    while (line := stream.readline()):
        if not (stripped := line.strip()):
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while (hdr := stream.readline()) and hdr not in (b"\r\n", b"\n"):
                pass
            body = stream.read(length)
            return (json.loads(body.decode("utf-8")) if body else None), "lsp"
        return json.loads(stripped.decode("utf-8")), "jsonl"
    return None, "jsonl"


def _write_msg(stream: BinaryIO, payload: dict[str, Any], framing: str) -> None:
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    stream.write((f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw) if framing == "lsp" else (raw + b"\n"))
    stream.flush()


def serve_stdio(stdin: BinaryIO | None = None, stdout: BinaryIO | None = None) -> int:
    in_s, out_s, prev_stdout = stdin or sys.stdin.buffer, stdout or sys.stdout.buffer, sys.stdout
    sys.stdout = sys.stderr
    server = MapireMcpServer()
    try:
        while True:
            try:
                msg, framing = _read_msg(in_s)
            except json.JSONDecodeError as exc:
                _write_msg(out_s, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}, "jsonl")
                continue
            if msg is None:
                break
            if (resp := server.handle_message(msg)) is not None:
                _write_msg(out_s, resp, framing)
    finally:
        server.dispose()
        sys.stdout = prev_stdout
    return 0


def main() -> int:
    return serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
