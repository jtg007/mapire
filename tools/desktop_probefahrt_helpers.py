"""Acyclic GPU, framebuffer, staging, toolchain & Cordon audit helpers for ``tools/desktop_probefahrt.py``.

Behavior-neutral structural extraction (Etappe 4b.0) keeping ``tools/desktop_probefahrt.py``
well under its line-count ratchet with strictly acyclic imports (never imports
:mod:`tools.desktop_probefahrt`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np

_FORBIDDEN_QPA_PLATFORMS = frozenset({"offscreen", "minimal", "minimalegl", "vnc"})
_GL_NO_ERROR, _GL_VENDOR, _GL_RENDERER, _GL_VERSION = 0x0000, 0x1F00, 0x1F01, 0x1F02


class LiveDesktopEnvironmentError(RuntimeError):
    """Raised when no real desktop display is available or offscreen mode is forced."""


@dataclass(frozen=True)
class GLHardwareInfo:
    """Real OpenGL context identity read directly from the active 3D viewport."""

    platform: str
    vendor: str
    renderer: str
    version: str
    gl_error: int = 0

    def summary_line(self) -> str:
        return f"{self.vendor} | {self.renderer} | {self.version} (Qt={self.platform}, glError={self.gl_error})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "vendor": self.vendor,
            "renderer": self.renderer,
            "version": self.version,
            "gl_error": int(self.gl_error),
        }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _qimage_to_rgb(qimg: Any) -> np.ndarray:
    from PySide6.QtGui import QImage

    rgb_img = qimg.convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = int(rgb_img.width()), int(rgb_img.height()), int(rgb_img.bytesPerLine())
    if w <= 0 or h <= 0:
        raise RuntimeError(f"Ungültige Framebuffer-Dimensionen: {w}x{h}")
    raw = np.frombuffer(bytes(rgb_img.constBits()[: h * bpl]), dtype=np.uint8).reshape(h, bpl)
    return np.ascontiguousarray(raw[:, : w * 3].reshape(h, w, 3))


def _image_non_uniform_stats(rgb: np.ndarray) -> tuple[float, float, int]:
    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    q = (rgb[::4, ::4, :] >> 3).reshape(-1, 3)
    packed = (q[:, 0].astype(np.int32) << 10) | (q[:, 1].astype(np.int32) << 5) | q[:, 2].astype(np.int32)
    return float(np.mean(luma)), float(np.std(luma)), int(np.unique(packed).size)


def _image_diff_metrics(rgb_a: np.ndarray, rgb_b: np.ndarray) -> tuple[float, float, float]:
    h, w = min(rgb_a.shape[0], rgb_b.shape[0]), min(rgb_a.shape[1], rgb_b.shape[1])
    a, b = rgb_a[:h, :w, :].astype(np.float32), rgb_b[:h, :w, :].astype(np.float32)
    diff = np.abs(b - a)
    mean_abs = float(np.mean(diff))
    changed_pct = float(np.mean(np.max(diff, axis=2) >= 4.0) * 100.0)
    luma_delta = float(
        np.mean(0.2126 * (b[:, :, 0] - a[:, :, 0]) + 0.7152 * (b[:, :, 1] - a[:, :, 1]) + 0.0722 * (b[:, :, 2] - a[:, :, 2]))
    )
    return mean_abs, changed_pct, luma_delta


def _pump(app: Any, duration_ms: int = 35) -> None:
    deadline = time.monotonic() + max(0.0, float(duration_ms) / 1000.0)
    app.processEvents()
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.008)
    app.processEvents()


def _read_gl_hardware_info(canvas: Any, app: Any) -> GLHardwareInfo:
    plat = str(app.platformName() or "")
    if plat.lower() in _FORBIDDEN_QPA_PLATFORMS:
        raise LiveDesktopEnvironmentError(f"QApplication läuft auf verbotener Plattform {plat!r}")
    if not getattr(canvas, "_gl_ready", False) or getattr(canvas, "_gl_error", None):
        raise RuntimeError(f"3D-OpenGL-Kontext nicht bereit: {getattr(canvas, '_gl_error', 'uninitialized')}")
    ctx, surf, funcs = getattr(canvas, "_gl_ctx", None), getattr(canvas, "_gl_surface", None), getattr(canvas, "_gl_funcs", None)
    if ctx is None or surf is None or funcs is None or not ctx.makeCurrent(surf):
        raise RuntimeError("Aktiver 3D-OpenGL-Kontext konnte nicht aktiviert werden")
    try:
        vendor = str(funcs.glGetString(_GL_VENDOR) or "").strip()
        renderer = str(funcs.glGetString(_GL_RENDERER) or "").strip()
        version = str(funcs.glGetString(_GL_VERSION) or "").strip()
        err = int(funcs.glGetError())
    finally:
        ctx.doneCurrent()
    if not (vendor and renderer and version):
        raise RuntimeError(f"Unvollständige OpenGL-Strings: {vendor!r} / {renderer!r} / {version!r}")
    if err != _GL_NO_ERROR:
        raise RuntimeError(f"OpenGL-Fehlerstatus: glGetError()=0x{err:04X}")
    return GLHardwareInfo(platform=plat, vendor=vendor, renderer=renderer, version=version, gl_error=err)


def _discover_local_vbsp_toolchain() -> tuple[Path | None, Path | None, str]:
    from PySide6.QtCore import QSettings

    from source.export_and_compile_service import ExportAndCompileService
    from source.game_paths import find_empires_game_dir, find_vbsp_executable, is_empires_game_dir

    svc = ExportAndCompileService()
    user_settings = QSettings("TerrainGeneratorV2", "editor")
    saved_gd = str(user_settings.value("paths/game_dir", "", type=str) or "").strip()
    saved_vbsp = str(user_settings.value("paths/vbsp_executable", "", type=str) or "").strip()
    game_dir = next(
        (c for c in (Path(saved_gd) if saved_gd else None, find_empires_game_dir()) if c is not None and is_empires_game_dir(c)),
        None,
    )
    vbsp = find_vbsp_executable(game_dir) if game_dir is not None else None
    if vbsp is None and saved_vbsp and Path(saved_vbsp).is_file():
        vbsp = Path(saved_vbsp)
    if game_dir is None or vbsp is None:
        return game_dir, vbsp, "vbsp/game_dir nicht gefunden"
    res, err_code, err_msg = svc.validate_compile_toolchain(vbsp, game_dir)
    if err_code is not None:
        return game_dir, None, f"{err_code}: {err_msg or ''}".strip()
    return game_dir, vbsp, res.display_text


def _load_test_mprefab_definition(tmp_root: Path) -> tuple[Any, str]:
    import zipfile

    from source.mprefab_bundle import discover_mprefab_bundles, find_asset_forge_dist_dir, load_mprefab_bundle

    dist_dir = find_asset_forge_dist_dir()
    if dist_dir is not None and dist_dir.is_dir():
        pref = dist_dir / "nf_wall_large_01.mprefab"
        if pref.is_file():
            try:
                return load_mprefab_bundle(pref).definition, f"real:{pref.name}"
            except Exception:
                pass
        for bundle in discover_mprefab_bundles((dist_dir,)):
            return bundle.definition, f"real:{bundle.bundle_path.name}"

    asset_id = "probefahrt_bunker_01"
    model_rel = f"models/mapire_custom/{asset_id}/{asset_id}.mdl"
    vmt_rel = f"materials/models/mapire_custom/{asset_id}/{asset_id}.vmt"
    bundle_path = tmp_root / f"{asset_id}.mprefab"
    manifest = {
        "schema_version": 1,
        "asset_id": asset_id,
        "kind": "prefab",
        "model_path": model_rel,
        "bounds_hu": {"min": [-128.0, -96.0, 0.0], "max": [128.0, 96.0, 160.0]},
        "collision": {"solid_count": 1},
        "materials": [vmt_rel],
        "pak_files": sorted([model_rel, vmt_rel]),
        "vis_blockers": [{"name": "vis_core", "min_hu": [-112.0, -80.0, 0.0], "max_hu": [112.0, 80.0, 144.0]}],
        "zones": [{"name": "nobuild", "zone_type": "comm_restrict", "min_hu": [-128.0, -96.0, 0.0], "max_hu": [128.0, 96.0, 160.0]}],
    }
    vmt_body = f'"VertexLitGeneric"\n{{\n\t"$basetexture" "models/mapire_custom/{asset_id}/{asset_id}"\n}}\n'
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        zf.writestr(f"game/{model_rel}", b"IDST" + b"\x00" * 240)
        zf.writestr(f"game/{vmt_rel}", vmt_body.encode("utf-8"))
    return load_mprefab_bundle(bundle_path).definition, f"fixture:{asset_id}"


def _audit_sealed_cordon_vmf(cordon_vmf_path: Path, cordon_box: Any) -> str:
    from source.compiler.lighting import DEFAULT_SAFE_FARZ_HU
    from source.vmf_scene import parse_vmf_file

    parsed = parse_vmf_file(cordon_vmf_path)
    sky_solids = [s for s in parsed.brushes if s.sides and all(sd.mat.upper() == "TOOLS/TOOLSSKYBOX" for sd in s.sides)]
    if len(sky_solids) != 6:
        raise RuntimeError(f"Cordon-Versiegelung fehlerhaft: {len(sky_solids)} != 6 Skybox-Slabs")
    boxes = [s.get_bbox() for s in sky_solids]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a0, a1 = boxes[i]
            b0, b1 = boxes[j]
            if (
                min(a1.x, b1.x) - max(a0.x, b0.x) > 0.5
                and min(a1.y, b1.y) - max(a0.y, b0.y) > 0.5
                and min(a1.z, b1.z) - max(a0.z, b0.z) > 0.5
            ):
                raise RuntimeError(f"Überlappende Cordon-Skybox-Slabs {i} & {j}")
    be_sp, nf_sp, outside = 0, 0, 0
    fog_ent = sky_cam = None
    for ent in parsed.entities:
        cls = str(ent.get("classname", "")).lower()
        be_sp += int(cls in ("emp_info_player_imp", "emp_imp_commander"))
        nf_sp += int(cls in ("emp_info_player_nf", "emp_nf_commander"))
        if cls == "env_fog_controller":
            fog_ent = ent
        elif cls == "sky_camera":
            sky_cam = ent
        if not ent.solids and "origin" in ent:
            pts = [float(v) for v in str(ent["origin"]).split()[:3]]
            if len(pts) == 3 and not cordon_box.contains_point((pts[0], pts[1], pts[2]), pad_hu=16.0):
                outside += 1
    if outside > 0:
        raise RuntimeError(f"{outside} Punkt-Entity(s) außerhalb der versiegelten Cordon-Box")
    if be_sp < 1 or nf_sp < 1:
        raise RuntimeError(f"Cordon-Test-Spawns fehlen (BE={be_sp}, NF={nf_sp})")
    if fog_ent is not None:
        if str(fog_ent.get("fogenable")) != "1" or (int(fog_ent.get("spawnflags", "0")) & 1) != 1:
            raise RuntimeError("Hard Source Rule verletzt: env_fog_controller ohne Master/fogenable")
        if float(fog_ent.get("farz", "-1")) < float(DEFAULT_SAFE_FARZ_HU):
            raise RuntimeError(f"Hard Source Rule verletzt: farz={fog_ent.get('farz')}")
        if sky_cam is not None and (
            str(sky_cam.get("fogstart")) != str(fog_ent.get("fogstart"))
            or str(sky_cam.get("fogend")) != str(fog_ent.get("fogend"))
        ):
            raise RuntimeError("Hard Source Rule verletzt: sky_camera Fog-Distanzen != env_fog_controller")
    return f"6/6 Skybox-Slabs dicht (0 Overlaps), 0 Leaks, Spawns BE={be_sp}/NF={nf_sp}"


def _stage_isolated_vmf(source_vmf: Path, tmp_root: Path) -> tuple[Path, str]:
    if not source_vmf.is_file():
        raise FileNotFoundError(f"Quell-VMF nicht gefunden: {source_vmf}")
    orig_sha = _sha256(source_vmf)
    ws = tmp_root / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    staged_vmf = ws / source_vmf.name
    shutil.copy2(source_vmf, staged_vmf)
    sibling_assets = source_vmf.parent / f"{source_vmf.stem}_assets"
    if sibling_assets.is_dir():
        shutil.copytree(sibling_assets, ws / sibling_assets.name)
    return staged_vmf, orig_sha


@dataclass
class _ProbefahrtRuntime:
    """Runtime adapter passed to the live step functions in Probefahrt step modules."""

    app: Any
    win: Any
    source_vmf: Path
    staged_vmf: Path
    orig_vmf_sha: str
    tmp_root: Path
    sessions_dir: Path
    game_dir: Path | None
    vbsp_path: Path | None
    toolchain_label: str
    artifacts_dir: Path | None
    cordon_timeout: float
    be: Any = None
    vp: Any = None
    ground_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gl_info: GLHardwareInfo | None = None
    window_closed: bool = False

    def pump(self, duration_ms: int = 35) -> None:
        _pump(self.app, duration_ms)

    def grab(self, artifact_name: str | None = None, arts: list[str] | None = None) -> np.ndarray:
        self.vp.canvas._frame_dirty = True
        self.vp.canvas.update()
        self.app.processEvents()
        qimg = self.vp.canvas.grabFramebuffer()
        if qimg.isNull() or qimg.width() < 64 or qimg.height() < 64:
            raise RuntimeError(f"grabFramebuffer() lieferte ungültiges Bild ({qimg.width()}x{qimg.height()})")
        rgb = _qimage_to_rgb(qimg)
        if self.artifacts_dir is not None and artifact_name:
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.artifacts_dir / artifact_name
            qimg.save(str(out_path))
            if arts is not None:
                arts.append(out_path.name)
        return rgb

    def diff(self, rgb_a: np.ndarray, rgb_b: np.ndarray) -> tuple[float, float, float]:
        return _image_diff_metrics(rgb_a, rgb_b)

    def non_uniform(self, rgb: np.ndarray) -> tuple[float, float, int]:
        return _image_non_uniform_stats(rgb)

    def read_gl_info(self) -> GLHardwareInfo:
        return _read_gl_hardware_info(self.vp.canvas, self.app)

    def assert_gl_ok(self, label: str = "") -> None:
        if self.vp is None or self.window_closed or not getattr(self.vp.canvas, "_gl_ready", False):
            return
        info = _read_gl_hardware_info(self.vp.canvas, self.app)
        if info.gl_error != _GL_NO_ERROR:
            raise RuntimeError(f"OpenGL-Fehler nach {label}: glGetError()=0x{info.gl_error:04X}")

    def load_mprefab(self) -> tuple[Any, str]:
        return _load_test_mprefab_definition(self.tmp_root)

    def audit_cordon(self, cordon_vmf_path: Path, cordon_box: Any) -> str:
        return _audit_sealed_cordon_vmf(cordon_vmf_path, cordon_box)

    def verify_source_untouched(self) -> None:
        if _sha256(self.source_vmf) != self.orig_vmf_sha:
            raise RuntimeError(f"Original-VMF {self.source_vmf} wurde während der Probefahrt verändert!")


__all__ = [
    "GLHardwareInfo",
    "LiveDesktopEnvironmentError",
    "_FORBIDDEN_QPA_PLATFORMS",
    "_GL_NO_ERROR",
    "_ProbefahrtRuntime",
    "_audit_sealed_cordon_vmf",
    "_discover_local_vbsp_toolchain",
    "_image_diff_metrics",
    "_image_non_uniform_stats",
    "_load_test_mprefab_definition",
    "_pump",
    "_qimage_to_rgb",
    "_read_gl_hardware_info",
    "_sha256",
    "_stage_isolated_vmf",
]
