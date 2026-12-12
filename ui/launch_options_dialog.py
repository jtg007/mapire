"""Standalone PySide6 dialog for configuring Empires map launch options.

Provides display mode, resolution presets / custom width x height, Steam-first toggle,
extra launch flags with live sanitization feedback, and a live command-line preview.
Designed for clean Phase 1.2 integration into ``ui/main_window.py`` and
``ui/artifacts_panel.py`` via :meth:`LaunchOptionsDialog.options`.
"""

from __future__ import annotations

from pathlib import Path
import shlex

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from source.compiler.game_launch import (
    DISPLAY_MODE_BORDERLESS,
    DISPLAY_MODE_FULLSCREEN,
    DISPLAY_MODE_STEAM_DEFAULT,
    DISPLAY_MODE_WINDOWED,
    EMPIRES_STEAM_APP_ID,
    EMPIRES_STEAM_DEFAULT_FLAGS,
    EMPIRES_STEAM_GAME_ARG,
    MAX_LAUNCH_RESOLUTION,
    MIN_LAUNCH_RESOLUTION,
    GameLaunchOptions,
    resolve_empires_launch_plan,
    validate_extra_launch_args,
)

DISPLAY_MODE_ITEMS: tuple[tuple[str, str], ...] = (
    ("Steam / Game Default", DISPLAY_MODE_STEAM_DEFAULT),
    ("Windowed (-windowed)", DISPLAY_MODE_WINDOWED),
    ("Borderless Windowed (-windowed -noborder)", DISPLAY_MODE_BORDERLESS),
    ("Fullscreen (-fullscreen)", DISPLAY_MODE_FULLSCREEN),
)

RESOLUTION_PRESETS: tuple[tuple[str, tuple[int, int] | None], ...] = (
    ("Game / Steam Default", None),
    ("1280 × 720 (HD)", (1280, 720)),
    ("1600 × 900", (1600, 900)),
    ("1920 × 1080 (Full HD)", (1920, 1080)),
    ("2560 × 1440 (QHD)", (2560, 1440)),
    ("3840 × 2160 (4K UHD)", (3840, 2160)),
)

_CUSTOM_RES_DATA = "custom"


def _format_command_preview(argv: tuple[str, ...]) -> str:
    return " ".join(shlex.quote(arg) if (" " in arg or not arg) else arg for arg in argv)


class LaunchOptionsDialog(QDialog):
    """Configure display mode, resolution, Steam preference, and extra flags for Empires launch."""

    def __init__(
        self,
        initial_options: GameLaunchOptions | None = None,
        *,
        map_name: str = "emp_map",
        game_dir: Path | None = None,
        host_platform: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._map_name = (map_name or "emp_map").strip().lower() or "emp_map"
        self._game_dir = Path(game_dir) if game_dir is not None else None
        self._host_platform = host_platform

        self.setWindowTitle("Empires Launch Options")
        self.setMinimumWidth(460)

        root = QVBoxLayout(self)

        hint = QLabel(
            "Configure how Mapire launches Empires when opening a compiled map. "
            "Leave Display mode and Resolution on Steam / Game Default to launch identically to Steam "
            "(using your Steam launch options and Empires' saved video settings — no resolution needed).",
            self,
        )
        hint.setWordWrap(True)
        root.addWidget(hint)

        form = QFormLayout()

        self.display_mode_combo = QComboBox(self)
        for label, value in DISPLAY_MODE_ITEMS:
            self.display_mode_combo.addItem(label, value)
        form.addRow("Display mode:", self.display_mode_combo)

        self.resolution_combo = QComboBox(self)
        for label, dims in RESOLUTION_PRESETS:
            self.resolution_combo.addItem(label, dims)
        self.resolution_combo.addItem("Custom…", _CUSTOM_RES_DATA)
        form.addRow("Resolution:", self.resolution_combo)

        res_row = QHBoxLayout()
        self.width_spin = QSpinBox(self)
        self.width_spin.setRange(MIN_LAUNCH_RESOLUTION, MAX_LAUNCH_RESOLUTION)
        self.width_spin.setSingleStep(16)
        self.width_spin.setValue(1920)
        self.width_spin.setSuffix(" px")

        self.height_spin = QSpinBox(self)
        self.height_spin.setRange(MIN_LAUNCH_RESOLUTION, MAX_LAUNCH_RESOLUTION)
        self.height_spin.setSingleStep(16)
        self.height_spin.setValue(1080)
        self.height_spin.setSuffix(" px")

        res_row.addWidget(self.width_spin, 1)
        res_row.addWidget(QLabel("×", self))
        res_row.addWidget(self.height_spin, 1)
        form.addRow("Custom size:", res_row)

        self.prefer_steam_checkbox = QCheckBox(
            "Prefer Steam launcher (recommended — uses your Steam launch options & saved video settings)",
            self,
        )
        self.prefer_steam_checkbox.setChecked(True)
        form.addRow("Launcher:", self.prefer_steam_checkbox)

        self.extra_args_edit = QLineEdit(self)
        self.extra_args_edit.setPlaceholderText("e.g. -high -threads 4 +sv_cheats 1")
        form.addRow("Extra flags:", self.extra_args_edit)

        root.addLayout(form)

        self.validation_label = QLabel("", self)
        self.validation_label.setWordWrap(True)
        self.validation_label.setStyleSheet("color: #c62828;")
        self.validation_label.setVisible(False)
        root.addWidget(self.validation_label)

        preview_label = QLabel("Command-line preview:", self)
        root.addWidget(preview_label)

        self.preview_edit = QPlainTextEdit(self)
        self.preview_edit.setReadOnly(True)
        fixed_font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.preview_edit.setFont(fixed_font)
        line_height = self.preview_edit.fontMetrics().lineSpacing()
        self.preview_edit.setMinimumHeight(max(64, line_height * 3 + 16))
        self.preview_edit.setMaximumHeight(max(96, line_height * 5 + 16))
        root.addWidget(self.preview_edit)

        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.RestoreDefaults
            | QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        restore_btn = self.button_box.button(QDialogButtonBox.StandardButton.RestoreDefaults)
        if restore_btn is not None:
            restore_btn.clicked.connect(lambda: self.set_options(GameLaunchOptions()))
        root.addWidget(self.button_box)

        self.display_mode_combo.currentIndexChanged.connect(self._update_preview)
        self.resolution_combo.currentIndexChanged.connect(self._on_resolution_preset_changed)
        self.width_spin.valueChanged.connect(self._update_preview)
        self.height_spin.valueChanged.connect(self._update_preview)
        self.prefer_steam_checkbox.toggled.connect(self._update_preview)
        self.extra_args_edit.textChanged.connect(self._update_preview)

        self.set_options(initial_options if initial_options is not None else GameLaunchOptions())

    def set_options(self, options: GameLaunchOptions) -> None:
        """Populate all dialog controls from ``options`` and refresh the preview."""

        mode_idx = self.display_mode_combo.findData(options.display_mode)
        self.display_mode_combo.setCurrentIndex(mode_idx if mode_idx >= 0 else 0)

        if options.width is not None and options.height is not None:
            dims = (options.width, options.height)
            preset_idx = self.resolution_combo.findData(dims)
            if preset_idx >= 0:
                self.resolution_combo.setCurrentIndex(preset_idx)
            else:
                custom_idx = self.resolution_combo.findData(_CUSTOM_RES_DATA)
                self.resolution_combo.setCurrentIndex(custom_idx if custom_idx >= 0 else 0)
            self.width_spin.setValue(options.width)
            self.height_spin.setValue(options.height)
        else:
            self.resolution_combo.setCurrentIndex(0)

        self.prefer_steam_checkbox.setChecked(bool(options.prefer_steam))
        self.extra_args_edit.setText(options.extra_args)
        self._sync_custom_resolution_enabled()
        self._update_preview()

    def _sync_custom_resolution_enabled(self) -> None:
        is_custom = self.resolution_combo.currentData() == _CUSTOM_RES_DATA
        self.width_spin.setEnabled(is_custom)
        self.height_spin.setEnabled(is_custom)

    def _on_resolution_preset_changed(self) -> None:
        data = self.resolution_combo.currentData()
        if isinstance(data, tuple) and len(data) == 2:
            self.width_spin.blockSignals(True)
            self.height_spin.blockSignals(True)
            self.width_spin.setValue(int(data[0]))
            self.height_spin.setValue(int(data[1]))
            self.width_spin.blockSignals(False)
            self.height_spin.blockSignals(False)
        self._sync_custom_resolution_enabled()
        self._update_preview()

    def options(self) -> GameLaunchOptions:
        """Return the currently configured ``GameLaunchOptions``."""

        mode = str(self.display_mode_combo.currentData() or DISPLAY_MODE_STEAM_DEFAULT)
        res_data = self.resolution_combo.currentData()
        width: int | None = None
        height: int | None = None
        if res_data == _CUSTOM_RES_DATA:
            width = int(self.width_spin.value())
            height = int(self.height_spin.value())
        elif isinstance(res_data, tuple) and len(res_data) == 2:
            width = int(res_data[0])
            height = int(res_data[1])

        return GameLaunchOptions(
            display_mode=mode,
            width=width,
            height=height,
            extra_args=self.extra_args_edit.text().strip(),
            prefer_steam=self.prefer_steam_checkbox.isChecked(),
        )

    def preview_command_text(self) -> str:
        """Return the rendered command-line preview currently shown in the dialog."""

        return self.preview_edit.toPlainText()

    def _build_preview_command(self, opts: GameLaunchOptions) -> str:
        if self._game_dir is not None:
            plan = resolve_empires_launch_plan(
                self._game_dir,
                self._map_name,
                host_platform=self._host_platform,
                options=opts,
            )
            if plan.available and plan.command:
                return _format_command_preview(plan.command)

        cli_args = opts.to_cli_args()
        lower_cli = {arg.lower() for arg in cli_args}
        base_flags = tuple(flag for flag in ("-console", "-novid") if flag not in lower_cli)
        map_args = (*base_flags, *cli_args, "+map", self._map_name)
        if opts.prefer_steam:
            argv = ("steam", "-applaunch", EMPIRES_STEAM_APP_ID, *map_args)
        else:
            argv = ("hl2.exe", "-game", EMPIRES_STEAM_GAME_ARG, *EMPIRES_STEAM_DEFAULT_FLAGS, "-hijack", *map_args)
        return _format_command_preview(argv)

    def _update_preview(self) -> None:
        raw_extra = self.extra_args_edit.text()
        valid, err = validate_extra_launch_args(raw_extra)
        ok_btn = self.button_box.button(QDialogButtonBox.StandardButton.Ok)
        if not valid:
            self.validation_label.setText(err)
            self.validation_label.setVisible(True)
            if ok_btn is not None:
                ok_btn.setEnabled(False)
            self.preview_edit.setPlainText(f"Invalid launch flags: {err}")
            return

        self.validation_label.setText("")
        self.validation_label.setVisible(False)
        if ok_btn is not None:
            ok_btn.setEnabled(True)
        opts = self.options()
        self.preview_edit.setPlainText(self._build_preview_command(opts))


__all__ = [
    "DISPLAY_MODE_ITEMS",
    "LaunchOptionsDialog",
    "RESOLUTION_PRESETS",
]
