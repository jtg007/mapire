"""Lean modal VPK material browser with strict shader filtering and lazy disk-cached thumbnails."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core import is_valid_material_name, normalize_material_name
from source.material_catalog import MaterialCatalog, MaterialCatalogEntry, MaterialCatalogError
from source.material_thumbnails import MaterialThumbnailCache


def _placeholder_icon(is_blend: bool, size: int = 48) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(QColor("#24262b") if is_blend else QColor("#2d3036"))
    return QIcon(pix)


class MaterialPickerDialog(QDialog):
    """Modal material picker reading usable world shaders from the Empires VPK catalog."""

    _THUMB_BATCH = 16

    def __init__(
        self,
        *,
        current_material: str | None = None,
        catalog: MaterialCatalog | None = None,
        thumbnail_cache: MaterialThumbnailCache | None = None,
        entries: tuple[MaterialCatalogEntry, ...] | None = None,
        prefer_blends: bool = True,
        title: str = "Choose Source Material",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(620, 520)
        self._catalog = catalog
        self._thumb_cache = thumbnail_cache
        self._entries: tuple[MaterialCatalogEntry, ...] = (
            entries if entries is not None else (catalog.list_usable_materials() if catalog is not None else ())
        )
        self._selected_material: str | None = normalize_material_name(current_material) if current_material else None
        self._thumb_queue: list[tuple[int, str]] = []
        self._thumb_timer = QTimer(self)
        self._thumb_timer.setInterval(10)
        self._thumb_timer.timeout.connect(self._load_next_thumbnail_batch)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 10)
        outer.setSpacing(8)

        # Search + shader filter row
        filter_row = QHBoxLayout()
        self.search_edit = QLineEdit(self)
        self.search_edit.setPlaceholderText("Filter materials (e.g. grass, rock, sand, snow, dirt)…")
        self.shader_combo = QComboBox(self)
        self.shader_combo.addItem("Blends (WorldVertexTransition)", "blend")
        self.shader_combo.addItem("Single (LightmappedGeneric)", "single")
        self.shader_combo.addItem("All usable shaders", "all")
        self.shader_combo.setCurrentIndex(0 if prefer_blends else 2)
        filter_row.addWidget(self.search_edit, 1)
        filter_row.addWidget(self.shader_combo, 0)
        outer.addLayout(filter_row)

        self.status_label = QLabel(self)
        self.status_label.setObjectName("hintLabel")
        outer.addWidget(self.status_label)

        # Material list with lazy thumbnails
        self.list_widget = QListWidget(self)
        self.list_widget.setIconSize(QSize(48, 48))
        self.list_widget.setUniformItemSizes(True)
        self.list_widget.setSpacing(2)
        outer.addWidget(self.list_widget, 1)

        # Manual path entry (always works even without game_dir)
        manual_row = QHBoxLayout()
        manual_row.addWidget(QLabel("Material path:", self))
        self.path_edit = QLineEdit(self)
        self.path_edit.setPlaceholderText("e.g. common/terrain/blend_sand02a_rock01a")
        if self._selected_material:
            self.path_edit.setText(self._selected_material)
        manual_row.addWidget(self.path_edit, 1)
        outer.addLayout(manual_row)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        self.buttons.accepted.connect(self._accept_selection)
        self.buttons.rejected.connect(self.reject)
        outer.addWidget(self.buttons)

        self.search_edit.textChanged.connect(self._rebuild_list)
        self.shader_combo.currentIndexChanged.connect(self._rebuild_list)
        self.list_widget.currentItemChanged.connect(self._on_item_selected)
        self.list_widget.itemDoubleClicked.connect(lambda _item: self._accept_selection())

        self._rebuild_list()

    @property
    def selected_material(self) -> str | None:
        return self._selected_material

    def _filtered_entries(self) -> list[MaterialCatalogEntry]:
        needle = self.search_edit.text().strip().lower()
        mode = self.shader_combo.currentData()
        out: list[MaterialCatalogEntry] = []
        for entry in self._entries:
            if mode == "blend" and not entry.is_blend:
                continue
            if mode == "single" and entry.is_blend:
                continue
            if needle:
                haystack = f"{entry.name} {entry.basetexture or ''} {entry.basetexture2 or ''}".lower()
                if needle not in haystack:
                    continue
            out.append(entry)
        return out

    def _rebuild_list(self) -> None:
        self._thumb_timer.stop()
        self._thumb_queue.clear()
        self.list_widget.clear()
        filtered = self._filtered_entries()
        if not self._entries:
            self.status_label.setText(
                "Empires game folder not set — enter a material path manually or set View → Empires Game Folder…."
            )
            return
        self.status_label.setText(
            f"Showing {len(filtered)} of {len(self._entries)} usable world materials "
            "(WorldVertexTransition & LightmappedGeneric; prop/model shaders excluded)."
        )
        blend_icon = _placeholder_icon(True)
        single_icon = _placeholder_icon(False)
        selected_row = -1
        for row, entry in enumerate(filtered):
            flags: list[str] = ["Blend" if entry.is_blend else "Single"]
            if entry.has_seamless_scale:
                flags.append("$seamless")
            if entry.has_detailtype:
                flags.append("%detailtype")
            label = f"{entry.name}\n{' · '.join(flags)}"
            item = QListWidgetItem(blend_icon if entry.is_blend else single_icon, label)
            item.setData(Qt.ItemDataRole.UserRole, entry.name)
            self.list_widget.addItem(item)
            if self._selected_material and entry.name == self._selected_material:
                selected_row = row
            if self._thumb_cache is not None:
                self._thumb_queue.append((row, entry.name))
        if selected_row >= 0:
            self.list_widget.setCurrentRow(selected_row)
        if self._thumb_queue:
            self._thumb_timer.start()

    def _load_next_thumbnail_batch(self) -> None:
        if not self._thumb_queue or self._thumb_cache is None:
            self._thumb_timer.stop()
            return
        batch = self._thumb_queue[: self._THUMB_BATCH]
        del self._thumb_queue[: self._THUMB_BATCH]
        for row, mat_name in batch:
            item = self.list_widget.item(row)
            if item is None or item.data(Qt.ItemDataRole.UserRole) != mat_name:
                continue
            png_path = self._thumb_cache.get_thumbnail_path(mat_name)
            if png_path is not None and png_path.is_file():
                pix = QPixmap(str(png_path))
                if not pix.isNull():
                    item.setIcon(QIcon(pix))
        if not self._thumb_queue:
            self._thumb_timer.stop()

    def _on_item_selected(self, current: QListWidgetItem | None, _previous: QListWidgetItem | None) -> None:
        if current is None:
            return
        mat = current.data(Qt.ItemDataRole.UserRole)
        if isinstance(mat, str):
            self.path_edit.setText(mat)

    def _accept_selection(self) -> None:
        raw = self.path_edit.text().strip()
        if not raw:
            self._selected_material = None
            self.accept()
            return
        if not is_valid_material_name(raw):
            self.status_label.setText(f"Invalid Source material path: {raw!r}")
            return
        self._selected_material = normalize_material_name(raw)
        self.accept()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._thumb_timer.stop()
        super().closeEvent(event)


def load_catalog_and_cache(
    game_dir: str | Path | None,
    *,
    cache_root: str | Path | None = None,
) -> tuple[MaterialCatalog | None, MaterialThumbnailCache | None]:
    """Open a ``MaterialCatalog`` and lazy ``MaterialThumbnailCache`` if ``game_dir`` is valid."""

    if not game_dir:
        return None, None
    try:
        catalog = MaterialCatalog(game_dir)
    except MaterialCatalogError:
        return None, None
    return catalog, MaterialThumbnailCache(catalog, cache_root=cache_root)


__all__ = ["MaterialPickerDialog", "load_catalog_and_cache"]
