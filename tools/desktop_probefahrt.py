"""Dedicated live-desktop & real-GPU acceptance test runner for Mapire Studio.

Automates the full 7-step 5-minute Probefahrt inside a REAL visible desktop
``MainWindow`` (Wayland / X11 / Windows, strictly forbidding
``QT_QPA_PLATFORM=offscreen``) on the real OpenGL 3.3 hardware GPU using genuine
Qt events (``QTest.keyClick`` / ``QTest.keyClicks``) and real GPU framebuffer
pixel proofs (``grabFramebuffer()``).

All file, sidecar, settings, and Cordon-compile operations execute exclusively
inside an isolated ``tempfile.TemporaryDirectory(prefix="mapire_probefahrt_")``
so ``saves/``, ``.cache/``, user ``QSettings``, and Empires ``maps/`` remain
100% untouched. The 7 live verification steps live in
:mod:`tools.desktop_probefahrt_steps`.

Usage::

    .venv/bin/python -m tools.desktop_probefahrt
    .venv/bin/python -m tools.desktop_probefahrt --watch --step-ms 250
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.desktop_probefahrt_steps import (  # noqa: E402
    STATUS_EXPORT_SEALED_OK,
    STATUS_FAIL,
    STATUS_PASS,
    step1_unified_open_and_gl_render,
    step2_zero_px_layout_stability,
    step3_quick_hide_entity_and_mprefab,
    step4_command_palette_live_jumps,
    step5_qwertz_altgr_bookmark_guard,
    step6_cutaway_spotlight_and_undo,
    step7_fast_region_cordon_compile,
)

DEFAULT_VMF_REL_PATH = Path("saves") / "emp_cyclopean_decompiled.vmf"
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


@dataclass(frozen=True)
class StepResult:
    """Structured outcome for one automated live verification step."""

    index: int
    name: str
    passed: bool
    status: str
    duration_ms: float
    detail: str
    artifacts: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": int(self.index),
            "name": self.name,
            "passed": bool(self.passed),
            "status": self.status,
            "duration_ms": round(float(self.duration_ms), 1),
            "detail": self.detail,
            "artifacts": list(self.artifacts),
        }


@dataclass(frozen=True)
class ProbefahrtReport:
    """Complete live desktop & GPU Probefahrt summary."""

    vmf_source: Path
    gl_info: GLHardwareInfo | None
    steps: tuple[StepResult, ...]
    total_ms: float

    @property
    def passed(self) -> bool:
        return len(self.steps) == 7 and all(s.passed for s in self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "vmf_source": str(self.vmf_source),
            "gl_info": self.gl_info.to_dict() if self.gl_info is not None else None,
            "total_ms": round(float(self.total_ms), 1),
            "steps": [s.to_dict() for s in self.steps],
        }

    def format_text(self) -> str:
        lines: list[str] = [
            "=== Mapire Live Desktop & GPU Probefahrt ===",
            f"VMF-Quelle: {self.vmf_source}",
            f"OpenGL-GPU: {self.gl_info.summary_line() if self.gl_info is not None else '<nicht initialisiert>'}",
            "-" * 72,
        ]
        for step in self.steps:
            badge = f"[{step.status}]"
            lines.append(f"Schritt {step.index}/7 {badge:<12} {step.duration_ms:7.1f} ms | {step.name}")
            if step.detail:
                lines.append(f"            -> {step.detail}")
            if step.artifacts:
                lines.append(f"            -> Screenshots: {', '.join(step.artifacts)}")
        lines.append("-" * 72)
        verdict = STATUS_PASS if self.passed else STATUS_FAIL
        passed_cnt = sum(1 for s in self.steps if s.passed)
        lines.append(f"GESAMT: [{verdict}] ({passed_cnt}/{len(self.steps)} Schritte) in {self.total_ms:.1f} ms")
        return "\n".join(lines)


def validate_live_desktop_environment(
    env: Mapping[str, str] | None = None,
    platform_name: str | None = None,
) -> str:
    """Enforce a real desktop display session and strictly reject offscreen QPA."""

    active_env = os.environ if env is None else env
    plat = (sys.platform if platform_name is None else platform_name).lower()
    raw_qpa = str(active_env.get("QT_QPA_PLATFORM", "") or "").strip()
    if raw_qpa:
        tokens = {tok.strip().lower() for tok in raw_qpa.replace(";", ",").split(",") if tok.strip()}
        forbidden = sorted(tokens & _FORBIDDEN_QPA_PLATFORMS)
        if forbidden:
            raise LiveDesktopEnvironmentError(
                f"QT_QPA_PLATFORM={raw_qpa!r} ist für tools.desktop_probefahrt verboten "
                f"(Headless-Plattform: {', '.join(forbidden)}). "
                "Bitte QT_QPA_PLATFORM entfernen und auf einer echten Desktop-Session ausführen."
            )
    if plat.startswith("linux"):
        wayland = str(active_env.get("WAYLAND_DISPLAY", "") or "").strip()
        x11 = str(active_env.get("DISPLAY", "") or "").strip()
        if not wayland and not x11:
            raise LiveDesktopEnvironmentError(
                "Kein echtes Desktop-Display gefunden (weder WAYLAND_DISPLAY noch DISPLAY gesetzt). "
                "tools.desktop_probefahrt fällt niemals still auf QT_QPA_PLATFORM=offscreen zurück."
            )
        return f"wayland:{wayland}" if wayland else f"x11:{x11}"
    return plat


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.desktop_probefahrt",
        description="Live-Desktop- & Echt-GPU-Abnahmewerkzeug für alle 7 Probefahrt-Prüfschritte.",
    )
    parser.add_argument(
        "--vmf",
        type=Path,
        default=PROJECT_ROOT / DEFAULT_VMF_REL_PATH,
        help=f"Pfad zur Quell-VMF (wird isoliert nach /tmp kopiert; Standard: {DEFAULT_VMF_REL_PATH.as_posix()}).",
    )
    parser.add_argument("--watch", action="store_true", help="Visuelle Pause nach jedem Schritt zum Live-Zusehen.")
    parser.add_argument("--step-ms", type=int, default=250, help="Pause in ms pro Schritt bei --watch (Standard: 250).")
    parser.add_argument("--artifacts-dir", type=Path, default=None, help="Optionales Ziel für PNG-Screenshots & report.json.")
    parser.add_argument("--cordon-timeout", type=float, default=120.0, help="Timeout (s) für echten Cordon-Compile.")
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    args.step_ms = max(0, int(args.step_ms))
    args.cordon_timeout = max(10.0, float(args.cordon_timeout))
    return args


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
    """Runtime adapter passed to the 7 live step functions in ``desktop_probefahrt_steps``."""

    app: Any
    win: Any
    source_vmf: Path
    staged_vmf: Path
    orig_vmf_sha: str
    tmp_root: Path
    game_dir: Path | None
    vbsp_path: Path | None
    toolchain_label: str
    artifacts_dir: Path | None
    cordon_timeout: float
    be: Any = None
    vp: Any = None
    ground_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gl_info: GLHardwareInfo | None = None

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

    def load_mprefab(self) -> tuple[Any, str]:
        return _load_test_mprefab_definition(self.tmp_root)

    def audit_cordon(self, cordon_vmf_path: Path, cordon_box: Any) -> str:
        return _audit_sealed_cordon_vmf(cordon_vmf_path, cordon_box)

    def verify_source_untouched(self) -> None:
        if _sha256(self.source_vmf) != self.orig_vmf_sha:
            raise RuntimeError(f"Original-VMF {self.source_vmf} wurde während der Probefahrt verändert!")


def run_desktop_probefahrt(
    *,
    vmf_path: Path = PROJECT_ROOT / DEFAULT_VMF_REL_PATH,
    watch: bool = False,
    step_ms: int = 250,
    artifacts_dir: Path | None = None,
    cordon_timeout: float = 120.0,
) -> ProbefahrtReport:
    """Execute all 7 live desktop & real GPU verification steps in an isolated /tmp workspace."""

    t_total_start = time.perf_counter()
    validate_live_desktop_environment()

    from PySide6.QtCore import QSettings
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from ui.app import _configure_desktop_opengl, _configure_linux_qt_logging
    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController, new_project_state
    from ui.theme import apply_theme

    source_vmf = vmf_path.resolve()
    game_dir, vbsp_path, toolchain_label = _discover_local_vbsp_toolchain()

    _configure_desktop_opengl()
    _configure_linux_qt_logging()
    app = QApplication.instance() or QApplication([sys.argv[0]])
    assert isinstance(app, QApplication)
    apply_theme(app)
    if app.platformName().lower() in _FORBIDDEN_QPA_PLATFORMS:
        raise LiveDesktopEnvironmentError(f"QApplication lief unerlaubt auf {app.platformName()!r}")

    steps: list[StepResult] = []
    gl_info: GLHardwareInfo | None = None
    win: MainWindow | None = None

    with tempfile.TemporaryDirectory(prefix="mapire_probefahrt_") as tmp_name:
        tmp_root = Path(tmp_name).resolve()
        staged_vmf, orig_vmf_sha = _stage_isolated_vmf(source_vmf, tmp_root)
        iso_settings = QSettings(str(tmp_root / "probefahrt_settings.ini"), QSettings.Format.IniFormat)
        win = MainWindow(ProjectController(new_project_state(map_name="emp_probefahrt")), settings=iso_settings, game_dir=game_dir)
        win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
        win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]

        ctx = _ProbefahrtRuntime(
            app=app,
            win=win,
            source_vmf=source_vmf,
            staged_vmf=staged_vmf,
            orig_vmf_sha=orig_vmf_sha,
            tmp_root=tmp_root,
            game_dir=game_dir,
            vbsp_path=vbsp_path,
            toolchain_label=toolchain_label,
            artifacts_dir=artifacts_dir,
            cordon_timeout=float(cordon_timeout),
        )

        def _run_step(idx: int, name: str, fn: Callable[[Any, list[str]], tuple[str, str]]) -> bool:
            t0 = time.perf_counter()
            step_arts: list[str] = []
            try:
                tag, detail = fn(ctx, step_arts)
                steps.append(StepResult(idx, name, True, tag, (time.perf_counter() - t0) * 1000.0, detail, tuple(step_arts)))
                if watch and step_ms > 0:
                    _pump(app, step_ms)
                return True
            except Exception as exc:
                if artifacts_dir is not None and ctx.vp is not None:
                    try:
                        ctx.grab(f"step{idx}_FAIL.png", step_arts)
                    except Exception:
                        pass
                steps.append(
                    StepResult(idx, name, False, STATUS_FAIL, (time.perf_counter() - t0) * 1000.0, f"{type(exc).__name__}: {exc}", tuple(step_arts))
                )
                return False

        try:
            win.resize(1360, 840)
            win.show()
            win.raise_()
            win.activateWindow()
            if not QTest.qWaitForWindowExposed(win, 5000):
                raise RuntimeError("MainWindow wurde nicht innerhalb von 5s vom Window-Manager exponiert")
            _pump(app, 120)

            step1_ok = _run_step(1, "Unified-Open & Hardware-GL-Render", step1_unified_open_and_gl_render)
            gl_info = ctx.gl_info
            if not step1_ok:
                raise RuntimeError("Abbruch nach Fehler in Schritt 1")

            for idx, title, fn in (
                (2, "0-px-Layoutruhe über alle 4 Tabs & Drawers", step2_zero_px_layout_stability),
                (3, "H / Shift+H / Alt+H auf Entity & .mprefab (GPU-Diff)", step3_quick_hide_entity_and_mprefab),
                (4, "Ctrl+K Command-Palette Live-Sprung (Sektor + #HammerID)", step4_command_palette_live_jumps),
                (5, "QWERTZ-AltGr-Härtetest gegen Kamera-Bookmarks", step5_qwertz_altgr_bookmark_guard),
                (6, "Z-Cutaway + Live-Spotlight-Slider + Ctrl+Z (GPU-Pixel-Beweis)", step6_cutaway_spotlight_and_undo),
                (7, "Fast Region Compile (Cordon)", step7_fast_region_cordon_compile),
            ):
                _run_step(idx, title, fn)

            ctx.verify_source_untouched()
        finally:
            if win is not None:
                win.close()
                win.deleteLater()
                _pump(app, 50)

    report = ProbefahrtReport(source_vmf, gl_info, tuple(steps), (time.perf_counter() - t_total_start) * 1000.0)
    if artifacts_dir is not None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        (artifacts_dir / "report.json").write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = run_desktop_probefahrt(
            vmf_path=args.vmf,
            watch=bool(args.watch),
            step_ms=int(args.step_ms),
            artifacts_dir=args.artifacts_dir,
            cordon_timeout=float(args.cordon_timeout),
        )
    except (LiveDesktopEnvironmentError, FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        print(f"[FAIL] Live Desktop Probefahrt abgebrochen: {exc}", file=sys.stderr)
        return 1
    print(report.format_text())
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
