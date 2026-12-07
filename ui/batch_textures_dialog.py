"""Modal Batch Textures dialog: single-project & multi-project search/replace with mandatory Dry-Run."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core import (
    CoreError,
    ProjectBatchPreview,
    TextureBatchZone,
    TextureReplaceRule,
    apply_batch_projects,
    apply_texture_batch_to_state,
    preview_batch_projects,
)
from source.material_catalog import MaterialCatalog, MaterialCatalogEntry
from source.material_thumbnails import MaterialThumbnailCache

from .material_picker_dialog import MaterialPickerDialog
from .project_controller import ProjectController

_ZONE_LABELS: tuple[tuple[TextureBatchZone, str], ...] = (
    (TextureBatchZone.ALL, "All zones"),
    (TextureBatchZone.MAIN_TERRAIN, "Main terrain"),
    (TextureBatchZone.PATHS_AND_BASES, "Paths & bases"),
    (TextureBatchZone.SKYBOX_3D, "3D Skybox"),
    (TextureBatchZone.TRACK_OVERLAY, "Track overlay"),
    (TextureBatchZone.BORDER, "Border rim"),
    (TextureBatchZone.DECALS, "Base decals"),
)


class BatchTexturesDialog(QDialog):
    """Modal search/replace dialog with strict Dry-Run preview before applying."""

    def __init__(
        self,
        controller: ProjectController,
        *,
        catalog: MaterialCatalog | None = None,
        thumbnail_cache: MaterialThumbnailCache | None = None,
        entries: tuple[MaterialCatalogEntry, ...] = (),
        game_dir: str | Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.controller = controller
        self._catalog = catalog
        self._thumb_cache = thumbnail_cache
        self._entries = entries
        self._game_dir = Path(game_dir) if game_dir is not None else (catalog.game_dir if catalog is not None else None)
        self._project_files: list[Path] = []
        self._last_preview: tuple[ProjectBatchPreview, ...] = ()
        self._preview_valid = False

        self.setWindowTitle("Batch Textures — Search & Replace")
        self.resize(760, 560)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 10)
        outer.setSpacing(10)

        # ---- Scope ----
        scope_box = QGroupBox("Target scope", self)
        sc_layout = QVBoxLayout(scope_box)
        radio_row = QHBoxLayout()
        self.current_radio = QRadioButton("Current open project (undoable with Ctrl+Z)", scope_box)
        self.multi_radio = QRadioButton("Multiple Mapire project files (.json) on disk", scope_box)
        self.current_radio.setChecked(True)
        group = QButtonGroup(self)
        group.addButton(self.current_radio)
        group.addButton(self.multi_radio)
        radio_row.addWidget(self.current_radio)
        radio_row.addWidget(self.multi_radio)
        radio_row.addStretch(1)
        sc_layout.addLayout(radio_row)

        self.files_container = QWidget(scope_box)
        fl_layout = QHBoxLayout(self.files_container)
        fl_layout.setContentsMargins(0, 0, 0, 0)
        self.files_list = QListWidget(self.files_container)
        self.files_list.setMaximumHeight(92)
        btn_col = QVBoxLayout()
        self.add_files_button = QPushButton("Add files…", self.files_container)
        self.remove_file_button = QPushButton("Remove", self.files_container)
        self.clear_files_button = QPushButton("Clear", self.files_container)
        btn_col.addWidget(self.add_files_button)
        btn_col.addWidget(self.remove_file_button)
        btn_col.addWidget(self.clear_files_button)
        btn_col.addStretch(1)
        fl_layout.addWidget(self.files_list, 1)
        fl_layout.addLayout(btn_col)
        self.files_container.setVisible(False)
        sc_layout.addWidget(self.files_container)
        outer.addWidget(scope_box)

        # ---- Rule ----
        rule_box = QGroupBox("Replacement rule", self)
        form = QFormLayout(rule_box)
        self.zone_combo = QComboBox(rule_box)
        for zone, label in _ZONE_LABELS:
            self.zone_combo.addItem(label, zone.value)
        form.addRow("Zone:", self.zone_combo)

        find_row = QHBoxLayout()
        self.find_edit = QLineEdit("*", rule_box)
        self.find_edit.setPlaceholderText("* matches any material in the zone, or enter an exact material name")
        self.find_pick_button = QPushButton("Pick…", rule_box)
        find_row.addWidget(self.find_edit, 1)
        find_row.addWidget(self.find_pick_button, 0)
        form.addRow("Find:", find_row)

        replace_row = QHBoxLayout()
        self.replace_edit = QLineEdit("", rule_box)
        self.replace_edit.setPlaceholderText("New material path (leave empty to reset matched slots to Auto)")
        self.replace_pick_button = QPushButton("Pick…", rule_box)
        replace_row.addWidget(self.replace_edit, 1)
        replace_row.addWidget(self.replace_pick_button, 0)
        form.addRow("Replace with:", replace_row)
        outer.addWidget(rule_box)

        # ---- Dry-Run Preview Table ----
        self.preview_summary = QLabel("Run Dry-Run Preview before applying changes.", self)
        self.preview_summary.setObjectName("hintLabel")
        outer.addWidget(self.preview_summary)

        self.preview_table = QTableWidget(0, 5, self)
        self.preview_table.setHorizontalHeaderLabels(["Project", "Zone / Field", "Current", "New", "Status"])
        header = self.preview_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.preview_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        outer.addWidget(self.preview_table, 1)

        # ---- Footer buttons ----
        footer = QHBoxLayout()
        self.dry_run_button = QPushButton("Dry-Run Preview", self)
        self.apply_button = QPushButton("Apply Changes", self)
        self.apply_button.setEnabled(False)
        self.close_button = QPushButton("Close", self)
        footer.addWidget(self.dry_run_button)
        footer.addStretch(1)
        footer.addWidget(self.apply_button)
        footer.addWidget(self.close_button)
        outer.addLayout(footer)

        # Wiring
        self.current_radio.toggled.connect(self._on_scope_changed)
        self.add_files_button.clicked.connect(self._add_files)
        self.remove_file_button.clicked.connect(self._remove_selected_file)
        self.clear_files_button.clicked.connect(self._clear_files)
        self.find_pick_button.clicked.connect(lambda: self._pick_into(self.find_edit))
        self.replace_pick_button.clicked.connect(lambda: self._pick_into(self.replace_edit))
        self.zone_combo.currentIndexChanged.connect(self._invalidate_preview)
        self.find_edit.textChanged.connect(self._invalidate_preview)
        self.replace_edit.textChanged.connect(self._invalidate_preview)
        self.dry_run_button.clicked.connect(self.run_dry_run)
        self.apply_button.clicked.connect(self.apply_changes)
        self.close_button.clicked.connect(self.accept)

    # ------------------------------------------------------------------ helpers
    def add_project_paths(self, paths: list[str | Path]) -> None:
        existing = {p.resolve() for p in self._project_files}
        for raw in paths:
            path = Path(raw)
            if path.resolve() not in existing:
                self._project_files.append(path)
                existing.add(path.resolve())
                self.files_list.addItem(str(path))
        self._invalidate_preview()

    def _on_scope_changed(self) -> None:
        self.files_container.setVisible(self.multi_radio.isChecked())
        self._invalidate_preview()

    def _invalidate_preview(self) -> None:
        self._preview_valid = False
        self._last_preview = ()
        self.apply_button.setEnabled(False)

    def _add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Mapire project files for batch texture replacement",
            "",
            "Mapire Projects (*.tgv2.json *.project.json *.json);;All files (*)",
        )
        if paths:
            self.add_project_paths(paths)

    def _remove_selected_file(self) -> None:
        row = self.files_list.currentRow()
        if 0 <= row < len(self._project_files):
            del self._project_files[row]
            self.files_list.takeItem(row)
            self._invalidate_preview()

    def _clear_files(self) -> None:
        self._project_files.clear()
        self.files_list.clear()
        self._invalidate_preview()

    def _current_zone(self) -> TextureBatchZone:
        return TextureBatchZone(str(self.zone_combo.currentData()))

    def _pick_into(self, target_edit: QLineEdit) -> None:
        dialog = MaterialPickerDialog(
            current_material=None if target_edit.text().strip() in ("", "*") else target_edit.text().strip(),
            catalog=self._catalog,
            thumbnail_cache=self._thumb_cache,
            entries=self._entries if self._entries else None,
            game_dir=self._game_dir,
            prefer_blends=self._current_zone()
            in (TextureBatchZone.MAIN_TERRAIN, TextureBatchZone.PATHS_AND_BASES, TextureBatchZone.SKYBOX_3D),
            parent=self,
        )
        if dialog.exec() == MaterialPickerDialog.DialogCode.Accepted and dialog.selected_material is not None:
            target_edit.setText(dialog.selected_material)

    def _build_rule(self) -> TextureReplaceRule | None:
        zone = self._current_zone()
        find_text = self.find_edit.text().strip() or "*"
        replace_text = self.replace_edit.text().strip() or None
        try:
            return TextureReplaceRule(find_material=find_text, replace_material=replace_text, zone=zone)
        except CoreError as error:
            QMessageBox.warning(self, "Invalid rule", str(error))
            return None

    def _populate_table(self, previews: tuple[ProjectBatchPreview, ...], *, applied: bool = False) -> int:
        self.preview_table.setRowCount(0)
        total_changes = 0
        for item in previews:
            proj_label = item.path.name if item.path is not None else f"{item.map_name} (current)"
            if item.error is not None:
                row = self.preview_table.rowCount()
                self.preview_table.insertRow(row)
                self.preview_table.setItem(row, 0, QTableWidgetItem(proj_label))
                self.preview_table.setItem(row, 1, QTableWidgetItem("—"))
                self.preview_table.setItem(row, 2, QTableWidgetItem("—"))
                self.preview_table.setItem(row, 3, QTableWidgetItem("—"))
                self.preview_table.setItem(row, 4, QTableWidgetItem(f"Error: {item.error}"))
                continue
            if not item.changes:
                row = self.preview_table.rowCount()
                self.preview_table.insertRow(row)
                self.preview_table.setItem(row, 0, QTableWidgetItem(proj_label))
                self.preview_table.setItem(row, 1, QTableWidgetItem("—"))
                self.preview_table.setItem(row, 2, QTableWidgetItem("No match"))
                self.preview_table.setItem(row, 3, QTableWidgetItem("—"))
                self.preview_table.setItem(row, 4, QTableWidgetItem("Unchanged"))
                continue
            for change in item.changes:
                total_changes += 1
                row = self.preview_table.rowCount()
                self.preview_table.insertRow(row)
                self.preview_table.setItem(row, 0, QTableWidgetItem(proj_label))
                self.preview_table.setItem(row, 1, QTableWidgetItem(change.field_label))
                self.preview_table.setItem(row, 2, QTableWidgetItem(change.old_material or "Auto"))
                self.preview_table.setItem(row, 3, QTableWidgetItem(change.new_material or "Auto"))
                status = "Applied" if (applied and item.written) else ("Dry-Run" if not applied else "Unchanged")
                self.preview_table.setItem(row, 4, QTableWidgetItem(status))
        return total_changes

    # ------------------------------------------------------------------ Dry-Run & Apply
    def run_dry_run(self) -> tuple[ProjectBatchPreview, ...]:
        rule = self._build_rule()
        if rule is None:
            return ()
        if self.current_radio.isChecked():
            state = self.controller.state
            _new_state, changes = apply_texture_batch_to_state(state, rule)
            previews = (
                ProjectBatchPreview(
                    path=None,
                    map_name=state.map_name or "untitled",
                    changes=changes,
                ),
            )
        else:
            if not self._project_files:
                self.preview_summary.setText("Add one or more .project.json files first.")
                self._invalidate_preview()
                return ()
            previews = preview_batch_projects(self._project_files, rule)
        self._last_preview = previews
        total = self._populate_table(previews, applied=False)
        errors = sum(1 for p in previews if p.error is not None)
        self._preview_valid = total > 0
        self.apply_button.setEnabled(self._preview_valid)
        self.preview_summary.setText(
            f"Dry-Run: {total} change(s) across {len(previews)} project(s)"
            + (f" · {errors} error(s)" if errors else "")
            + (" — click Apply Changes to commit." if total > 0 else " — nothing to change.")
        )
        return previews

    def apply_changes(self) -> tuple[ProjectBatchPreview, ...]:
        if not self._preview_valid:
            return ()
        rule = self._build_rule()
        if rule is None:
            return ()
        if self.current_radio.isChecked():
            state = self.controller.state
            new_state, changes = apply_texture_batch_to_state(state, rule)
            if changes:
                self.controller.set_textures(new_state.textures)
            previews = (
                ProjectBatchPreview(
                    path=None,
                    map_name=state.map_name or "untitled",
                    changes=changes,
                    written=bool(changes),
                ),
            )
        else:
            previews = apply_batch_projects(self._project_files, rule)
        total = self._populate_table(previews, applied=True)
        written_files = sum(1 for p in previews if p.written)
        errors = sum(1 for p in previews if p.error is not None)
        self._invalidate_preview()
        self.preview_summary.setText(
            f"Applied {total} change(s) to {written_files} project(s)"
            + (f" · {errors} error(s)" if errors else "")
            + "."
        )
        return previews


__all__ = ["BatchTexturesDialog"]
