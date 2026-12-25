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
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.desktop_probefahrt_helpers import (  # noqa: E402
    GLHardwareInfo,
    LiveDesktopEnvironmentError,
    _FORBIDDEN_QPA_PLATFORMS,
    _GL_NO_ERROR,
    _ProbefahrtRuntime,
    _audit_sealed_cordon_vmf,
    _discover_local_vbsp_toolchain,
    _image_diff_metrics,
    _image_non_uniform_stats,
    _load_test_mprefab_definition,
    _pump,
    _qimage_to_rgb,
    _read_gl_hardware_info,
    _sha256,
    _stage_isolated_vmf,
)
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
from tools.probefahrt_etappe1_3_steps import (  # noqa: E402
    step8_live_mcp_bridge_and_drag_guard,
    step9_true_scale_gpu_matrix_and_esc_cancel,
    step10_direct_glb_pbr_gl_render,
    step11_brushwork_ortho_and_vmf_thaw_gpu,
    step12_idle_worker_and_gl_hygiene,
)
from tools.probefahrt_etappe4_steps import (  # noqa: E402
    step13_etappe4b_guardians_gpu_proof,
    step14_etappe4c_source_details_gpu_proof,
)

TOTAL_PROBEFAHRT_STEPS = 14

DEFAULT_VMF_REL_PATH = Path("saves") / "emp_cyclopean_decompiled.vmf"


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
        return len(self.steps) == TOTAL_PROBEFAHRT_STEPS and all(s.passed for s in self.steps)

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
        total_n = max(TOTAL_PROBEFAHRT_STEPS, len(self.steps))
        for step in self.steps:
            badge = f"[{step.status}]"
            lines.append(f"Schritt {step.index}/{total_n} {badge:<12} {step.duration_ms:7.1f} ms | {step.name}")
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

    from core.live_bridge_protocol import SESSIONS_DIR_ENV_VAR

    with tempfile.TemporaryDirectory(prefix="mapire_probefahrt_") as tmp_name:
        tmp_root = Path(tmp_name).resolve()
        sessions_dir = tmp_root / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        prev_sessions_env = os.environ.get(SESSIONS_DIR_ENV_VAR)
        os.environ[SESSIONS_DIR_ENV_VAR] = str(sessions_dir)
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
            sessions_dir=sessions_dir,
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
                ctx.assert_gl_ok(f"Schritt {idx} ({name})")
                steps.append(StepResult(idx, name, True, tag, (time.perf_counter() - t0) * 1000.0, detail, tuple(step_arts)))
                if watch and step_ms > 0:
                    _pump(app, step_ms)
                return True
            except Exception as exc:
                if artifacts_dir is not None and ctx.vp is not None and not ctx.window_closed:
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
                (5, "QWERTZ-AltGr- & Brush-Grid-Härtetest (0.000 HU Drift)", step5_qwertz_altgr_bookmark_guard),
                (6, "Z-Cutaway + Live-Spotlight-Slider + Ctrl+Z (GPU-Pixel-Beweis)", step6_cutaway_spotlight_and_undo),
                (7, "Fast Region Compile (Cordon)", step7_fast_region_cordon_compile),
                (8, "Live-MCP-GUI-Bridge & Drag-Guard (TCP + GPU-Diff + Ctrl+Z)", step8_live_mcp_bridge_and_drag_guard),
                (9, "Echt-Skalierung GPU-Matrix (1.00->1.45×) & Esc-Cancel", step9_true_scale_gpu_matrix_and_esc_cancel),
                (10, "Direct-.glb PBR-VTF im OpenGL-3.3-Viewport", step10_direct_glb_pbr_gl_render),
                (11, "3D-Brushwork, Ortho-Snap (F6/F7/F8) & VMF-Thaw auf GPU", step11_brushwork_ortho_and_vmf_thaw_gpu),
                (12, "Etappe 4b: Live-Leak-Radar, VIS-Fix & Panzer-Gauge (GPU)", step13_etappe4b_guardians_gpu_proof),
                (13, "Etappe 4c: Seile, Tracktrain (+X), 4-Ecken-Overlay & 180°-Gewölbe (GPU)", step14_etappe4c_source_details_gpu_proof),
                (14, "0-%-Idle-, Worker-, GL-Ressourcen- & Session-Hygiene", step12_idle_worker_and_gl_hygiene),
            ):
                _run_step(idx, title, fn)

            ctx.verify_source_untouched()
        finally:
            if win is not None and not ctx.window_closed:
                win.close()
                _pump(app, 50)
            if win is not None:
                win.deleteLater()
                _pump(app, 30)
            if prev_sessions_env is None:
                os.environ.pop(SESSIONS_DIR_ENV_VAR, None)
            else:
                os.environ[SESSIONS_DIR_ENV_VAR] = prev_sessions_env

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
