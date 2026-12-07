"""Lean modal VPK material browser with strict shader filtering and lazy disk-cached thumbnails."""

from __future__ import annotations

from pathlib import Path
from threading import Event

from PySide6.QtCore import QSize, Qt, QThread, QTimer, Slot
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QApplication,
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

from .vpk_asset_worker import (
    MaterialCatalogLoadRequest,
    MaterialCatalogLoadResult,
    MaterialCatalogWorker,
)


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
        game_dir: str | Path | None = None,
        thumbnail_cache_root: str | Path | None = None,
        prefer_blends: bool = True,
        title: str = "Choose Source Material",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(620, 520)
        self._catalog = catalog
        self._thumb_cache = thumbnail_cache
        self._game_dir = Path(game_dir) if game_dir is not None else (catalog.game_dir if catalog is not None else None)
        self._thumbnail_cache_root = Path(thumbnail_cache_root) if thumbnail_cache_root is not None else None
        self._entries: tuple[MaterialCatalogEntry, ...] = entries if entries is not None else ()
        self._catalog_loading: bool = entries is None and (self._catalog is not None or self._game_dir is not None)
        self._selected_material: str | None = normalize_material_name(current_material) if current_material else None
        self._thumb_queue: list[tuple[int, str]] = []
        self._thumb_timer = QTimer(self)
        self._thumb_timer.setInterval(10)
        self._thumb_timer.timeout.connect(self._load_next_thumbnail_batch)

        self._worker_job_id: int = 0
        self._worker_thread: QThread | None = None
        self._worker: MaterialCatalogWorker | None = None
        self._pending_warm_materials: tuple[str, ...] = ()
        self._closing: bool = False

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
        if self._catalog_loading and self._game_dir is not None:
            self._start_catalog_worker(include_entries=True, warm_materials=())

        def _on_destroyed(*_args: object, dlg: MaterialPickerDialog = self) -> None:
            dlg.shutdown_workers()

        self.destroyed.connect(_on_destroyed, Qt.ConnectionType.DirectConnection)

    @property
    def catalog_loading(self) -> bool:
        return self._worker_thread is not None

    def wait_for_workers(self) -> None:
        while self._worker_thread is not None:
            if isinstance(self._worker_thread, QThread):
                self._worker_thread.wait()
            QApplication.processEvents()

    def shutdown_workers(self) -> None:
        self._closing = True
        self._thumb_timer.stop()
        self._pending_warm_materials = ()
        self._worker_job_id += 1
        if self._worker is not None:
            self._worker.cancel()
        if self._worker_thread is not None and self._worker_thread.isRunning():
            self._worker_thread.quit()
            self._worker_thread.wait()

    def _start_catalog_worker(self, *, include_entries: bool, warm_materials: tuple[str, ...]) -> None:
        if self._closing or self._game_dir is None:
            return
        if self._worker_thread is not None:
            if warm_materials:
                merged = list(self._pending_warm_materials)
                for m in warm_materials:
                    if m not in merged:
                        merged.append(m)
                self._pending_warm_materials = tuple(merged)
            return
        self._worker_job_id += 1
        req = MaterialCatalogLoadRequest(
            job_id=self._worker_job_id,
            game_dir=self._game_dir,
            cache_root=self._thumbnail_cache_root,
            warm_materials=warm_materials,
            include_entries=include_entries,
            existing_catalog=self._catalog,
            existing_thumb_cache=self._thumb_cache,
            cancel_event=Event(),
        )
        worker = MaterialCatalogWorker(req)
        thread = QThread(self)
        worker.moveToThread(thread)
        worker.completed.connect(self._on_worker_completed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_worker_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._worker = worker
        self._worker_thread = thread
        thread.start()

    @Slot(object)
    def _on_worker_completed(self, result: MaterialCatalogLoadResult) -> None:
        if self._closing or result.request.job_id != self._worker_job_id:
            return
        if result.catalog is not None:
            self._catalog = result.catalog
        if result.thumb_cache is not None:
            self._thumb_cache = result.thumb_cache
        if result.request.include_entries:
            self._catalog_loading = False
            if result.error_message is not None and not result.entries:
                self.status_label.setText(f"Could not read VPK material catalog: {result.error_message}")
                return
            self._entries = result.entries
            self._rebuild_list()
            return
        if result.warmed_thumbnails:
            by_name = dict(result.warmed_thumbnails)
            for row in range(self.list_widget.count()):
                item = self.list_widget.item(row)
                if item is None:
                    continue
                mat_name = item.data(Qt.ItemDataRole.UserRole)
                png_path = by_name.get(mat_name)
                if png_path is not None and png_path.is_file():
                    pix = QPixmap(str(png_path))
                    if not pix.isNull():
                        item.setIcon(QIcon(pix))

    @Slot()
    def _on_worker_finished(self) -> None:
        thread = self._worker_thread
        self._worker = None
        self._worker_thread = None
        if thread is not None and isinstance(thread, QThread):
            thread.deleteLater()
        if not self._closing and self._pending_warm_materials and self._thumb_cache is not None:
            pending = self._pending_warm_materials
            self._pending_warm_materials = ()
            self._start_catalog_worker(include_entries=False, warm_materials=pending)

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
        if self._catalog_loading:
            self.status_label.setText("Loading usable world materials from Empires VPKs…")
            return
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
        uncached: list[str] = []
        for row, mat_name in batch:
            item = self.list_widget.item(row)
            if item is None or item.data(Qt.ItemDataRole.UserRole) != mat_name:
                continue
            png_path = self._thumb_cache.thumbnail_path(mat_name)
            if png_path.is_file():
                pix = QPixmap(str(png_path))
                if not pix.isNull():
                    item.setIcon(QIcon(pix))
            else:
                uncached.append(mat_name)
        if uncached:
            self._start_catalog_worker(include_entries=False, warm_materials=tuple(uncached))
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

    def done(self, result: int) -> None:  # noqa: N802 - Qt API
        self.shutdown_workers()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.shutdown_workers()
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
