"""Typed artifact state, map-config editor, and read-only Qt compile presentation."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QSettings, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .collapsible_drawer import CollapsibleAdvancedSection
from .editor_session import ArtifactState
from .inspector_ui import inspector_section
from .map_config_widget import MapConfigWidget

if TYPE_CHECKING:
    from source.compiler import VBSPLaunchResolution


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
    """Show current files, Empires map config editor, post-compile tools, and compile logs."""

    map_config_changed = Signal(str)
    launch_options_requested = Signal()
    build_cubemaps_requested = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        settings: QSettings | None = None,
        show_launch_options: bool = True,
    ):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        tools_sec, tools_layout = inspector_section(self, "CUBEMAPS & POST-BUILD", divider=True)
        tools_row = QHBoxLayout()
        tools_row.setContentsMargins(0, 0, 0, 0)
        tools_row.setSpacing(6)
        self.launch_options_button = QPushButton("Launch Options…", tools_sec)
        self.launch_options_button.setToolTip(
            "Configure how Empires launches (Steam vs direct, Windowed/Borderless/Fullscreen, resolution, extra flags)."
        )
        self.launch_options_button.clicked.connect(self.launch_options_requested)
        self.launch_options_button.setVisible(bool(show_launch_options))
        self.build_cubemaps_button = QPushButton("Build Cubemaps (DX9)…", tools_sec)
        self.build_cubemaps_button.setToolTip(
            "Optional post-compile pass: runs Empires DX9 client to bake real HDR+LDR env_cubemap reflections into the BSP. "
            "Offline sky/horizon fallback cubemaps are already packed automatically."
        )
        self.build_cubemaps_button.setEnabled(False)
        self.build_cubemaps_button.clicked.connect(self.build_cubemaps_requested)
        if show_launch_options:
            tools_row.addWidget(self.launch_options_button, 1)
        tools_row.addWidget(self.build_cubemaps_button, 1)
        tools_layout.addLayout(tools_row)

        self.cubemap_status_label = QLabel(
            "Cubemaps: offline HDR/LDR fallback packed automatically on compile.",
            tools_sec,
        )
        self.cubemap_status_label.setObjectName("hintLabel")
        self.cubemap_status_label.setWordWrap(True)
        tools_layout.addWidget(self.cubemap_status_label)

        cfg_sec, cfg_layout = inspector_section(self, "MAP CONFIG (cfg/maps/<mapname>.cfg)", divider=True)
        self.map_config_widget = MapConfigWidget(parent=cfg_sec)
        self.map_config_widget.config_changed.connect(self.map_config_changed)
        cfg_layout.addWidget(self.map_config_widget)

        self.details_drawer = CollapsibleAdvancedSection(
            "File Paths && Compiler Log",
            self,
            settings=settings,
            settings_key="studio/adv_build_logs",
            subtitle="Output VMF/BSP paths & VBSP/VVIS/VRAD compile log",
            badge="Logs",
        )
        paths_sec, paths_layout = inspector_section(self.details_drawer.body_widget, "ARTIFACTS", divider=True)
        self._paths = QLabel(paths_sec)
        self._paths.setWordWrap(True)
        self._paths.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        paths_layout.addWidget(self._paths)

        log_sec, log_layout = inspector_section(self.details_drawer.body_widget, "BUILD & COMPILE RESULT", divider=False)
        self._details = QPlainTextEdit(log_sec)
        self._details.setObjectName("inspectorReadout")
        self._details.setReadOnly(True)
        self._details.setMinimumHeight(180)
        self._details.setPlaceholderText("Export or compile an artifact to see its path and result.")
        log_layout.addWidget(self._details, 1)
        self.details_drawer.add_widget(paths_sec)
        self.details_drawer.add_widget(log_sec)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(tools_sec, 0)
        layout.addWidget(cfg_sec, 0)
        layout.addWidget(self.details_drawer, 0)
        layout.addStretch(1)
        self.set_state(ArtifactState())

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(0, super().minimumSizeHint().height()))

    def set_expert_mode(self, expert: bool) -> None:
        self.details_drawer.set_expanded(bool(expert), persist=False)

    @property
    def paths_text(self) -> str:
        return self._paths.text()

    @property
    def details_text(self) -> str:
        return self._details.toPlainText()

    def set_map_config(self, map_name: str, config_text: str) -> None:
        """Synchronize the embedded map-config editor with ``ProjectState`` without emitting feedback."""

        self.map_config_widget.set_map_name(map_name)
        self.map_config_widget.set_config_text(config_text)

    def set_cubemap_action_state(
        self,
        available: bool,
        tooltip: str = "",
        *,
        busy: bool = False,
        status_text: str | None = None,
    ) -> None:
        self.build_cubemaps_button.setEnabled(bool(available) and not busy)
        self.build_cubemaps_button.setText("Building Cubemaps…" if busy else "Build Cubemaps (DX9)…")
        if tooltip:
            self.build_cubemaps_button.setToolTip(tooltip)
        if status_text is not None:
            self.cubemap_status_label.setText(status_text)

    def set_state(self, state: ArtifactState, *, terrain_stale: bool = False) -> None:
        lines = [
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
            _path_line("Empires map config (cfg/maps/)", state.deployed_map_cfg_path, stale=terrain_stale),
        ]
        if state.vis_summary_text:
            lines.append(f"VIS optimization: {state.vis_summary_text}")
        result = state.starter_compile_result if state.compile_target == "starter" else state.compile_result
        perf_report = getattr(result, "performance_report", None) if result is not None else None
        if perf_report is not None:
            lines.append(f"Compile performance: {perf_report.format_headline()}")
        self._paths.setText("\n".join(lines))
        if state.cubemap_status_text:
            self.cubemap_status_label.setText(state.cubemap_status_text)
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
        perf_lines = (perf_report.format_summary(),) if perf_report is not None else ()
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
                    *perf_lines,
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
