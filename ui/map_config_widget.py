"""Standalone Qt widget for editing Empires map config files (``cfg/maps/<mapname>.cfg``).

Designed as a self-contained widget so Phase 1.2 can embed it cleanly inside
``ui/artifacts_panel.py``, ``ui/terrain_panel.py``, or ``ui/main_window.py`` via its
signal/method API without coupling to main-window internals.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from source.map_config import (
    COMMON_EMPIRES_CVARS,
    default_map_config_template,
    format_cvar_snippet,
    is_map_config_blank,
    map_config_relative_path,
    render_map_config_preset,
    sanitize_map_name,
    validate_map_config_text,
)


class MapConfigWidget(QWidget):
    """Monospace editor and quick-insert toolbar for ``cfg/maps/<mapname>.cfg``."""

    config_changed = Signal(str)

    def __init__(self, map_name: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._map_name: str = sanitize_map_name(map_name) if str(map_name or "").strip() else "mapire_map"
        self._suppress_signal: bool = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        # Live target path preview (cfg/maps/<mapname>.cfg) + active/empty status.
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(6)

        self.target_path_label = QLabel(self)
        self.target_path_label.setObjectName("mapConfigTargetPath")
        self.target_path_label.setWordWrap(True)
        self.target_path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.target_path_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        header_row.addWidget(self.target_path_label, 1)

        self.status_label = QLabel(self)
        self.status_label.setObjectName("modePill")
        self.status_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        header_row.addWidget(self.status_label, 0)
        layout.addLayout(header_row)

        # Row 1: Template & Clear actions.
        actions_row = QHBoxLayout()
        actions_row.setContentsMargins(0, 0, 0, 0)
        actions_row.setSpacing(6)

        self.insert_template_button = QPushButton("Insert Empires Template", self)
        self.insert_template_button.setObjectName("mapConfigInsertTemplateButton")
        self.insert_template_button.setToolTip(
            "Insert a documented Empires map config template with common server ConVars."
        )
        self.insert_template_button.clicked.connect(self.insert_template)
        actions_row.addWidget(self.insert_template_button, 1)

        self.clear_button = QPushButton("Clear", self)
        self.clear_button.setObjectName("mapConfigClearButton")
        self.clear_button.setToolTip(
            "Clear custom map config text (no cfg/maps/<mapname>.cfg will be written when blank)."
        )
        self.clear_button.clicked.connect(self.clear_config)
        actions_row.addWidget(self.clear_button, 0)
        layout.addLayout(actions_row)

        # Row 2: Quick-insert dropdown for common Empires ConVars.
        cvar_row = QHBoxLayout()
        cvar_row.setContentsMargins(0, 0, 0, 0)
        cvar_row.setSpacing(6)

        self.cvar_combo = QComboBox(self)
        self.cvar_combo.setObjectName("mapConfigCvarCombo")
        self.cvar_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.cvar_combo.setMinimumContentsLength(16)
        self.cvar_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        for index, cvar in enumerate(COMMON_EMPIRES_CVARS):
            self.cvar_combo.addItem(f"{cvar.name} {cvar.default_value}", cvar.name)
            self.cvar_combo.setItemData(index, cvar.description, Qt.ItemDataRole.ToolTipRole)
        self.cvar_combo.currentIndexChanged.connect(self._sync_combo_tooltip)
        cvar_row.addWidget(self.cvar_combo, 1)

        self.insert_cvar_button = QPushButton("Insert ConVar", self)
        self.insert_cvar_button.setObjectName("mapConfigInsertCvarButton")
        self.insert_cvar_button.setToolTip("Append the selected Empires ConVar snippet to the map config.")
        self.insert_cvar_button.clicked.connect(self._insert_selected_cvar)
        cvar_row.addWidget(self.insert_cvar_button, 0)
        layout.addLayout(cvar_row)

        # Monospace editor using the OS system fixed font (portable across Windows & Linux DPI).
        self.editor = QPlainTextEdit(self)
        self.editor.setObjectName("mapConfigEditor")
        self.editor.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.editor.setTabStopDistance(28.0)
        self.editor.setMinimumHeight(140)
        self.editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.editor.textChanged.connect(self._on_editor_text_changed)
        layout.addWidget(self.editor, 1)

        # Inline validation label (visible only when input has issues).
        self.validation_label = QLabel(self)
        self.validation_label.setObjectName("mapConfigValidationLabel")
        self.validation_label.setWordWrap(True)
        self.validation_label.setVisible(False)
        layout.addWidget(self.validation_label)

        self._sync_combo_tooltip()
        self._refresh_target_preview()
        self._refresh_status_and_validation()

    def map_name(self) -> str:
        """Return the sanitized Source map name currently shown in the path preview."""

        return self._map_name

    def target_relative_path(self) -> str:
        """Return the POSIX-formatted relative game path ``cfg/maps/<mapname>.cfg``."""

        return map_config_relative_path(self._map_name).as_posix()

    def set_map_name(self, map_name: str) -> None:
        """Update the live ``cfg/maps/<mapname>.cfg`` target path preview."""

        self._map_name = sanitize_map_name(map_name)
        self._refresh_target_preview()

    def config_text(self) -> str:
        """Return the current editor text normalized to ``\\n`` line endings."""

        return self.editor.toPlainText().replace("\r\n", "\n").replace("\r", "\n")

    def set_config_text(self, text: str) -> None:
        """Programmatically set the editor text without emitting ``config_changed``."""

        normalized = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
        if normalized == self.config_text():
            self._refresh_status_and_validation()
            return
        self._suppress_signal = True
        try:
            self.editor.setPlainText(normalized)
        finally:
            self._suppress_signal = False
        self._refresh_status_and_validation()

    def insert_template(self, *, commented: bool = False) -> None:
        """Insert the documented Empires ConVar template (replaces when blank, appends otherwise)."""

        template = default_map_config_template(self._map_name, commented=commented)
        self._apply_snippet(template, replace_when_blank=True)

    def insert_preset(self, preset_id: str) -> None:
        """Insert a named preset from :data:`source.map_config.MAP_CONFIG_PRESETS`."""

        snippet = render_map_config_preset(preset_id, self._map_name)
        self._apply_snippet(snippet, replace_when_blank=True)

    def insert_cvar(
        self,
        cvar_name: str,
        value: str | None = None,
        *,
        include_comment: bool = True,
    ) -> None:
        """Append one documented Empires ConVar snippet to the editor and emit ``config_changed``."""

        snippet = format_cvar_snippet(cvar_name, value, include_comment=include_comment) + "\n"
        self._apply_snippet(snippet, replace_when_blank=True)

    def clear_config(self) -> None:
        """Clear the editor text and emit ``config_changed`` when content actually changed."""

        if not self.config_text():
            return
        self.editor.clear()

    def _insert_selected_cvar(self) -> None:
        cvar_name = self.cvar_combo.currentData()
        if isinstance(cvar_name, str) and cvar_name.strip():
            self.insert_cvar(cvar_name)

    def _apply_snippet(self, snippet: str, *, replace_when_blank: bool = True) -> None:
        current = self.config_text()
        if replace_when_blank and is_map_config_blank(current):
            updated = snippet
        else:
            base = current.rstrip("\n")
            updated = f"{base}\n\n{snippet}" if base else snippet
        self.editor.setPlainText(updated)
        cursor = self.editor.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.editor.setTextCursor(cursor)

    def _sync_combo_tooltip(self) -> None:
        index = self.cvar_combo.currentIndex()
        tip = self.cvar_combo.itemData(index, Qt.ItemDataRole.ToolTipRole)
        self.cvar_combo.setToolTip(str(tip or "Select an Empires ConVar to insert."))

    def _refresh_target_preview(self) -> None:
        rel_path = self.target_relative_path()
        self.target_path_label.setText(f"Target: {rel_path}")
        self.editor.setPlaceholderText(
            f"// Optional Empires map config ({rel_path})\n"
            "// Example:\n"
            "// ef_baseswap 0\n"
            "// emp_sv_refinery_multiplier 1.0"
        )

    def _refresh_status_and_validation(self) -> None:
        text = self.config_text()
        if is_map_config_blank(text):
            self.status_label.setText("Empty (skipped)")
            self.clear_button.setEnabled(False)
        else:
            line_count = len([line for line in text.splitlines() if line.strip()])
            unit = "line" if line_count == 1 else "lines"
            self.status_label.setText(f"{line_count} {unit}")
            self.clear_button.setEnabled(True)

        errors = validate_map_config_text(text)
        if errors:
            self.validation_label.setText(" ".join(errors))
            self.validation_label.setVisible(True)
        else:
            self.validation_label.clear()
            self.validation_label.setVisible(False)

    def _on_editor_text_changed(self) -> None:
        self._refresh_status_and_validation()
        if not self._suppress_signal:
            self.config_changed.emit(self.config_text())


__all__ = ["MapConfigWidget"]
