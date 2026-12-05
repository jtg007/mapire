"""Typed artifact state and its read-only Qt presentation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QPlainTextEdit, QVBoxLayout, QWidget

from source.compiler import CompileResult, VBSPLaunchResolution

from .inspector_ui import inspector_section


@dataclass(frozen=True)
class ArtifactState:
    project_path: Path | None = None
    minimap_path: Path | None = None
    terrain_vmf_path: Path | None = None
    compile_input_vmf_path: Path | None = None
    bsp_path: Path | None = None
    compile_result: CompileResult | None = None
    launch_resolution: VBSPLaunchResolution | None = None
    starter_vmf_path: Path | None = None
    starter_compile_input_vmf_path: Path | None = None
    starter_bsp_path: Path | None = None
    deployed_bsp_path: Path | None = None
    deployed_minimap_path: Path | None = None
    starter_compile_result: CompileResult | None = None
    compile_target: str | None = None
    compile_profile_label: str | None = None

    def with_project_path(self, path: Path | None) -> "ArtifactState":
        return replace(self, project_path=path)


def _path_line(label: str, path: Path | None, *, stale: bool = False) -> str:
    if stale:
        label = f"{label} (stale — generate again)"
    return f"{label}: {path}" if path is not None else f"{label}: —"


def _launch_resolution_text(resolution: VBSPLaunchResolution | None) -> str:
    if resolution is None:
        return "Auto — select a VBSP executable to resolve the launch method."
    if resolution.available:
        return resolution.display_text
    return f"Unavailable — {resolution.diagnostic_message or 'launch method is unavailable'}"


class ArtifactsPanel(QFrame):
    """Show current files and bounded compile diagnostics."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        paths_sec, paths_layout = inspector_section(self, "ARTIFACTS", divider=True)
        self._paths = QLabel(paths_sec)
        self._paths.setWordWrap(True)
        self._paths.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        paths_layout.addWidget(self._paths)

        log_sec, log_layout = inspector_section(self, "BUILD & COMPILE RESULT", divider=False)
        self._details = QPlainTextEdit(log_sec)
        self._details.setObjectName("inspectorReadout")
        self._details.setReadOnly(True)
        self._details.setPlaceholderText("Export or compile an artifact to see its path and result.")
        log_layout.addWidget(self._details, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(paths_sec, 0)
        layout.addWidget(log_sec, 1)
        self.set_state(ArtifactState())

    @property
    def paths_text(self) -> str:
        return self._paths.text()

    @property
    def details_text(self) -> str:
        return self._details.toPlainText()

    def set_state(self, state: ArtifactState, *, terrain_stale: bool = False) -> None:
        self._paths.setText(
            "\n".join(
                (
                    _path_line("Project", state.project_path),
                    _path_line("Minimap", state.minimap_path, stale=terrain_stale),
                    _path_line("Terrain VMF (user export)", state.terrain_vmf_path, stale=terrain_stale),
                    _path_line("Terrain compile VMF (generated smoke wrapper)", state.compile_input_vmf_path, stale=terrain_stale),
                    _path_line("BSP (last successful compile)", state.bsp_path, stale=terrain_stale),
                    _path_line("Empires starter candidate VMF", state.starter_vmf_path, stale=terrain_stale),
                    _path_line("Starter compile VMF", state.starter_compile_input_vmf_path, stale=terrain_stale),
                    _path_line("Starter BSP (last successful compile)", state.starter_bsp_path, stale=terrain_stale),
                    _path_line("Empires playable BSP (maps/)", state.deployed_bsp_path, stale=terrain_stale),
                    _path_line("Empires minimap descriptor (resource/maps/)", state.deployed_minimap_path, stale=terrain_stale),
                )
            )
        )
        result = state.starter_compile_result if state.compile_target == "starter" else state.compile_result
        if result is None:
            self._details.setPlainText(f"Compiler execution: {_launch_resolution_text(state.launch_resolution)}")
            return
        input_path = (
            state.starter_compile_input_vmf_path
            if state.compile_target == "starter"
            else state.compile_input_vmf_path
        )
        target_label = "Starter candidate" if state.compile_target == "starter" else "Terrain VMF"
        diagnostics = "\n".join(
            f"{item.severity.value}: {item.code}: {item.message}" for item in result.diagnostics
        ) or "none"
        stdout = result.stdout[-12000:]
        stderr = result.stderr[-12000:]
        profile_lines = (
            (f"Compile profile: {state.compile_profile_label}",)
            if state.compile_profile_label
            else ()
        )
        self._details.setPlainText(
            "\n".join(
                (
                    f"Compile {'succeeded' if result.success else 'failed'} ({target_label})",
                    *profile_lines,
                    f"Compiler execution: {_launch_resolution_text(state.launch_resolution)}",
                    f"Stage: {result.stage.value}",
                    f"Return code: {result.return_code}",
                    f"Input VMF: {input_path or '—'}",
                    f"BSP: {result.output_bsp_path or '—'}",
                    "Diagnostics:",
                    diagnostics,
                    "Captured stdout (last 12000 characters):",
                    stdout,
                    "Captured stderr (last 12000 characters):",
                    stderr,
                )
            )
        )


__all__ = ["ArtifactState", "ArtifactsPanel"]
