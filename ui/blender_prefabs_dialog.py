"""Calm Studio-UI Blender Prefab Library dialog (``.mprefab`` import, preview, hot-reload & placement).

Displays imported and discovered ``.mprefab`` bundles with transparent ``256×256`` ``preview.png``
tiles, Hammer-unit / Soldier (72 HU) / Tank (160 HU) scale comparisons, convex solid / VIS blocker /
zone counts, optional ``BE ↔ NF`` symmetry counterpart binding, asynchronous ``.blend`` hot-reload
via sibling ``mapire-asset-forge``, and one-click placement into the 2D & 3D viewports.

Zero synchronous disk I/O on the Qt main thread and zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Sequence

from PySide6.QtCore import QSize, Qt, Signal, Slot
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core import MprefabDefinition

from .glb_import_dialog import GlbImportDialog
from .glb_import_worker import GlbImportRunner
from .mprefab_service import (
    DEFAULT_GLB_SCALE_PRESET,
    GlbImportOutcome,
    MprefabBuildOutcome,
    MprefabCatalogItem,
    MprefabLibraryService,
)
from .mprefab_worker import MprefabForgeBuildRunner, MprefabScanRunner

PREVIEW_TILE_PX = 128
PREVIEW_DETAIL_PX = 256


def render_transparent_preview_pixmap(
    png_bytes: bytes | None,
    *,
    size_px: int = PREVIEW_DETAIL_PX,
    fallback_label: str = "",
) -> QPixmap:
    """Render ``preview.png`` with alpha composited onto a calm dark studio tile."""

    px = max(32, int(size_px))
    canvas = QPixmap(px, px)
    canvas.fill(Qt.GlobalColor.transparent)
    painter = QPainter(canvas)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

    # Subtle dark studio transparency checkerboard so transparent previews read crisply.
    tile = max(8, px // 16)
    c0, c1 = QColor(24, 28, 34, 235), QColor(31, 36, 44, 235)
    for y in range(0, px, tile):
        for x in range(0, px, tile):
            painter.fillRect(x, y, tile, tile, c0 if ((x // tile + y // tile) % 2 == 0) else c1)

    drawn_img = False
    if png_bytes:
        img = QImage.fromData(png_bytes)
        if not img.isNull():
            scaled = img.scaled(
                px - 8,
                px - 8,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            ox = (px - scaled.width()) // 2
            oy = (px - scaled.height()) // 2
            painter.drawImage(ox, oy, scaled)
            drawn_img = True
    if not drawn_img:
        painter.setPen(QPen(QColor("#64748b"), 1.2, Qt.PenStyle.DashLine))
        painter.drawRoundedRect(10, 10, px - 20, px - 20, 8, 8)
        painter.setPen(QColor("#94a3b8"))
        painter.drawText(
            canvas.rect().adjusted(8, 8, -8, -8),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            fallback_label or "No Preview",
        )
    painter.setPen(QPen(QColor(255, 255, 255, 26), 1.0))
    painter.drawRoundedRect(0, 0, px - 1, px - 1, 6, 6)
    painter.end()
    return canvas


class BlenderPrefabsDialog(QDialog):
    """Studio library dialog for importing, inspecting, hot-reloading, and placing ``.mprefab`` assets."""

    place_requested = Signal(str)  # asset_id
    definition_reloaded = Signal(str)  # asset_id
    message = Signal(str)

    def __init__(
        self,
        controller: Any,
        *,
        service: MprefabLibraryService | None = None,
        project_dir_provider: Callable[[], Path | None] | None = None,
        game_dir_provider: Callable[[], Path | None] | None = None,
        extra_scan_dirs: Sequence[Path] = (),
        subprocess_runner: Callable[..., Any] | None = None,
        glb_compile_runner: Callable[..., Any] | None = None,
        auto_scan: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._service = service or MprefabLibraryService()
        self._project_dir_provider = project_dir_provider
        self._game_dir_provider = game_dir_provider
        self._custom_scan_dirs: list[Path] = [Path(d) for d in extra_scan_dirs]
        self._items_by_id: dict[str, MprefabCatalogItem] = {}
        self._selected_asset_id: str | None = None
        self._syncing_counterpart = False
        self._closed = False

        self._scan_runner = MprefabScanRunner(self._service, self)
        self._scan_runner.scan_completed.connect(self._on_scan_completed)
        self._scan_runner.import_completed.connect(self._on_import_completed)

        self._build_runner = MprefabForgeBuildRunner(
            self._service,
            self,
            subprocess_runner=subprocess_runner,
        )
        self._build_runner.build_completed.connect(self._on_build_completed)

        self._glb_runner = GlbImportRunner(
            self._service,
            self,
            compile_runner=glb_compile_runner,
        )
        self._glb_runner.status_changed.connect(self._on_glb_status_changed)
        self._glb_runner.compile_completed.connect(self._on_glb_compile_completed)

        self.setWindowTitle("Blender Prefabs (.mprefab)")
        self.setMinimumSize(820, 520)
        self.resize(920, 580)
        self._build_ui()
        self._refresh_forge_status()
        if auto_scan:
            self.trigger_scan()

    # ------------------------------------------------------------------ UI Assembly

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        # Top studio action strip
        top = QHBoxLayout()
        top.setSpacing(8)

        self.import_button = QPushButton("Import .mprefab…", self)
        self.import_button.setObjectName("toolOptionPrimary")
        self.import_button.setFixedHeight(28)
        self.import_button.setToolTip("Import a compiled .mprefab archive or unpacked prefab folder into this project.")
        self.import_button.clicked.connect(self._choose_import_file)

        self.import_glb_button = QPushButton("Import .glb…", self)
        self.import_glb_button.setObjectName("toolOptionPrimary")
        self.import_glb_button.setFixedHeight(28)
        self.import_glb_button.setToolTip(
            "Import a glTF 2.0 .glb model directly (native PBR->DX9 conversion + 3-way collision validation)."
        )
        self.import_glb_button.clicked.connect(self._choose_import_glb)

        self.scan_folder_button = QPushButton("Scan Folder…", self)
        self.scan_folder_button.setObjectName("toolOptionAction")
        self.scan_folder_button.setFixedHeight(28)
        self.scan_folder_button.setToolTip("Scan a folder for compiled .mprefab bundles.")
        self.scan_folder_button.clicked.connect(self._choose_scan_folder)

        self.compile_blend_button = QPushButton("Compile .blend…", self)
        self.compile_blend_button.setObjectName("toolOptionAction")
        self.compile_blend_button.setFixedHeight(28)
        self.compile_blend_button.clicked.connect(self._choose_compile_blend)

        self.refresh_button = QPushButton("Refresh", self)
        self.refresh_button.setObjectName("toolOptionChip")
        self.refresh_button.setFixedHeight(28)
        self.refresh_button.setToolTip("Re-scan project and discovered .mprefab directories asynchronously.")
        self.refresh_button.clicked.connect(self.trigger_scan)

        self.search_edit = QLineEdit(self)
        self.search_edit.setPlaceholderText("Filter prefabs by id, category, material…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setFixedHeight(28)
        self.search_edit.textChanged.connect(self._rebuild_tile_list)

        for w in (
            self.import_glb_button,
            self.import_button,
            self.scan_folder_button,
            self.compile_blend_button,
            self.refresh_button,
        ):
            top.addWidget(w)
        top.addWidget(self.search_edit, 1)
        root.addLayout(top)

        # Center splitter: left tile grid, right detail inspector
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setChildrenCollapsible(False)

        self.tile_list = QListWidget(splitter)
        self.tile_list.setViewMode(QListWidget.ViewMode.IconMode)
        self.tile_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.tile_list.setMovement(QListWidget.Movement.Static)
        self.tile_list.setWrapping(True)
        self.tile_list.setSpacing(10)
        self.tile_list.setIconSize(QSize(PREVIEW_TILE_PX, PREVIEW_TILE_PX))
        self.tile_list.setGridSize(QSize(PREVIEW_TILE_PX + 34, PREVIEW_TILE_PX + 46))
        self.tile_list.setUniformItemSizes(True)
        self.tile_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.tile_list.currentItemChanged.connect(self._on_tile_selected)
        self.tile_list.itemDoubleClicked.connect(lambda _it: self._place_selected())

        detail = QFrame(splitter)
        detail.setFrameShape(QFrame.Shape.StyledPanel)
        detail.setMinimumWidth(295)
        detail.setMaximumWidth(350)
        dl = QVBoxLayout(detail)
        dl.setContentsMargins(12, 12, 12, 12)
        dl.setSpacing(8)

        self.detail_preview_label = QLabel(detail)
        self.detail_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail_preview_label.setFixedSize(PREVIEW_DETAIL_PX, PREVIEW_DETAIL_PX)
        dl.addWidget(self.detail_preview_label, 0, Qt.AlignmentFlag.AlignHCenter)

        self.detail_title_label = QLabel("Select a prefab", detail)
        self.detail_title_label.setStyleSheet("font-size: 14px; font-weight: 600;")
        self.detail_title_label.setWordWrap(True)
        dl.addWidget(self.detail_title_label)

        self.detail_badge_label = QLabel("", detail)
        self.detail_badge_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.detail_badge_label.setWordWrap(True)
        dl.addWidget(self.detail_badge_label)

        self.detail_dims_label = QLabel("", detail)
        self.detail_dims_label.setWordWrap(True)
        dl.addWidget(self.detail_dims_label)

        self.detail_stats_label = QLabel("", detail)
        self.detail_stats_label.setStyleSheet("color: #cbd5e1;")
        self.detail_stats_label.setWordWrap(True)
        dl.addWidget(self.detail_stats_label)

        # BE <-> NF counterpart binding row
        cp_row = QHBoxLayout()
        cp_row.setSpacing(6)
        cp_lbl = QLabel("Symmetry pair:", detail)
        cp_lbl.setStyleSheet("color: #94a3b8;")
        self.counterpart_combo = QComboBox(detail)
        self.counterpart_combo.setToolTip(
            "Optional BE ↔ NF counterpart prefab placed automatically on the mirrored side."
        )
        self.counterpart_combo.currentIndexChanged.connect(self._on_counterpart_changed)
        cp_row.addWidget(cp_lbl)
        cp_row.addWidget(self.counterpart_combo, 1)
        dl.addLayout(cp_row)

        dl.addStretch(1)

        self.place_button = QPushButton("Place in Map (2D / 3D)", detail)
        self.place_button.setObjectName("toolOptionPrimary")
        self.place_button.setFixedHeight(32)
        self.place_button.setEnabled(False)
        self.place_button.clicked.connect(self._place_selected)
        dl.addWidget(self.place_button)

        row_actions = QHBoxLayout()
        row_actions.setSpacing(6)
        self.hot_reload_button = QPushButton("Hot-Reload", detail)
        self.hot_reload_button.setObjectName("toolOptionAction")
        self.hot_reload_button.setFixedHeight(28)
        self.hot_reload_button.setEnabled(False)
        self.hot_reload_button.setToolTip(
            "Reload .mprefab from disk, or recompile from linked .glb / .blend source."
        )
        self.hot_reload_button.clicked.connect(self._hot_reload_selected)

        self.remove_button = QPushButton("Remove", detail)
        self.remove_button.setObjectName("toolOptionDanger")
        self.remove_button.setFixedHeight(28)
        self.remove_button.setEnabled(False)
        self.remove_button.setToolTip("Remove this prefab definition from the project (1 Undo step).")
        self.remove_button.clicked.connect(self._remove_selected)

        row_actions.addWidget(self.hot_reload_button, 1)
        row_actions.addWidget(self.remove_button)
        dl.addLayout(row_actions)

        splitter.addWidget(self.tile_list)
        splitter.addWidget(detail)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, 1)

        # Bottom status strip
        footer = QHBoxLayout()
        self.status_label = QLabel("Ready.", self)
        self.status_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.status_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.close_button = QPushButton("Close", self)
        self.close_button.setFixedHeight(26)
        self.close_button.clicked.connect(self.close)
        footer.addWidget(self.status_label, 1)
        footer.addWidget(self.close_button)
        root.addLayout(footer)

        self._update_detail_pane(None)

    # ------------------------------------------------------------------ Public API

    def catalog_items(self) -> tuple[MprefabCatalogItem, ...]:
        return tuple(self._items_by_id.values())

    def selected_item(self) -> MprefabCatalogItem | None:
        if self._selected_asset_id is None:
            return None
        return self._items_by_id.get(self._selected_asset_id)

    def _effective_scan_dirs(self) -> tuple[Path, ...]:
        proj_dir = self._project_dir_provider() if self._project_dir_provider is not None else None
        base = list(self._service.default_scan_dirs(proj_dir))
        for d in self._custom_scan_dirs:
            if d.is_dir():
                base.append(d.resolve())
        deduped: list[Path] = []
        seen: set[str] = set()
        for p in base:
            key = str(p).lower()
            if key not in seen:
                seen.add(key)
                deduped.append(p)
        return tuple(deduped)

    def _imported_defs(self) -> tuple[MprefabDefinition, ...]:
        state = getattr(self._controller, "draft_state", None)
        return tuple(getattr(state, "mprefab_definitions", ()))

    def _refresh_forge_status(self) -> None:
        status = self._service.forge_status()
        self.compile_blend_button.setEnabled(status.available and not self._build_runner.is_running)
        self.compile_blend_button.setToolTip(
            "Compile a Blender .blend file via sibling mapire-asset-forge (forge build)."
            if status.available
            else status.message
        )
        self._forge_available = status.available

    def trigger_scan(self) -> None:
        """Scan project + default + custom directories asynchronously (0 main-thread I/O)."""

        if self._closed:
            return
        self.status_label.setText("Scanning .mprefab bundles…")
        self._scan_runner.scan_directories(
            self._effective_scan_dirs(),
            imported_defs=self._imported_defs(),
        )

    def import_bundle_async(self, bundle_path: str | Path) -> None:
        """Load and import a single ``.mprefab`` archive or folder asynchronously."""

        if self._closed:
            return
        self.status_label.setText(f"Loading {Path(bundle_path).name}…")
        self._scan_runner.load_single_bundle(
            bundle_path,
            imported_defs=self._imported_defs(),
        )

    def compile_blend_async(
        self,
        blend_path: str | Path,
        *,
        output_path: str | Path | None = None,
        asset_id: str | None = None,
    ) -> bool:
        """Compile or hot-reload a ``.blend`` file via ``forge build`` in a background worker."""

        if self._closed:
            return False
        if self._build_runner.is_running:
            self.status_label.setText("A forge build is already running…")
            return False
        self.compile_blend_button.setEnabled(False)
        self.hot_reload_button.setEnabled(False)
        self.status_label.setText(f"Compiling {Path(blend_path).name} via forge build…")
        return self._build_runner.start_build(
            blend_path,
            output_path=output_path,
            asset_id=asset_id,
            imported_defs=self._imported_defs(),
        )

    def import_glb_async(
        self,
        glb_path: str | Path,
        *,
        asset_id: str | None = None,
        output_path: str | Path | None = None,
        scale_preset: str | float = DEFAULT_GLB_SCALE_PRESET,
        collision_mode: str = "auto",
        surfaceprop: str = "concrete",
        hot_reload: bool = False,
    ) -> bool:
        """Import or hot-reload a ``.glb`` directly into a canonical ``.mprefab`` off the main thread."""

        if self._closed:
            return False
        if self._glb_runner.is_compiling:
            self.status_label.setText("A .glb import is already running…")
            return False
        self.import_glb_button.setEnabled(False)
        self.hot_reload_button.setEnabled(False)
        gdir = self._game_dir_provider() if self._game_dir_provider is not None else None
        return self._glb_runner.start_compile(
            glb_path,
            asset_id=asset_id,
            output_path=output_path,
            scale_preset=scale_preset,
            collision_mode=collision_mode,
            surfaceprop=surfaceprop,
            game_dir=gdir,
            imported_defs=self._imported_defs(),
            auto_place=False,
            hot_reload=hot_reload,
        )

    def wait_for_workers(self, timeout_ms: int = 5000) -> None:
        self._scan_runner.wait_for_idle(timeout_ms)
        self._build_runner.wait_for_idle(timeout_ms)
        self._glb_runner.wait_for_idle(timeout_ms)

    def shutdown(self) -> None:
        self._closed = True
        self._scan_runner.shutdown()
        self._build_runner.shutdown()
        self._glb_runner.shutdown()

    def done(self, result: int) -> None:  # noqa: N802 - Qt API name
        self.shutdown()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self.shutdown()
        super().closeEvent(event)

    # ------------------------------------------------------------------ Worker Callbacks

    @Slot(object, str)
    def _on_scan_completed(self, items: tuple[MprefabCatalogItem, ...], err: str) -> None:
        if self._closed:
            return
        self._items_by_id = {item.asset_id: item for item in items}
        self._rebuild_tile_list()
        if err:
            self.status_label.setText(f"Scan warning: {err}")
        else:
            imported_count = sum(1 for i in items if i.is_imported)
            self.status_label.setText(
                f"{len(items)} prefab{'s' if len(items) != 1 else ''} available ({imported_count} in project)."
            )

    @Slot(object, str)
    def _on_import_completed(self, item: MprefabCatalogItem | None, err: str) -> None:
        if self._closed:
            return
        if err or item is None:
            msg = err or "Failed to load .mprefab bundle."
            self.status_label.setText(f"Import failed: {msg}")
            self.message.emit(f"Prefab import failed: {msg}")
            return
        already_imported = any(d.asset_id == item.asset_id for d in self._imported_defs())
        self._register_item_in_project(item, emit_reload=True, hot_reload=already_imported)
        self.status_label.setText(f"Imported {item.asset_id} ({item.dimensions_summary()}).")
        self.message.emit(f"Imported Blender prefab {item.asset_id}.")

    @Slot(object)
    def _on_build_completed(self, outcome: MprefabBuildOutcome) -> None:
        if self._closed:
            return
        self._refresh_forge_status()
        if not outcome.ok or outcome.item is None:
            msg = outcome.error or "forge build failed."
            self.status_label.setText(f"Build failed: {msg}")
            self.message.emit(f"Blender prefab build failed: {msg}")
            self._update_detail_pane(self.selected_item())
            return
        self._register_item_in_project(outcome.item, emit_reload=True, hot_reload=True)
        self.status_label.setText(f"Built & reloaded {outcome.item.asset_id}.")
        self.message.emit(f"Built & reloaded Blender prefab {outcome.item.asset_id}.")

    @Slot(str)
    def _on_glb_status_changed(self, text: str) -> None:
        if not self._closed:
            self.status_label.setText(text)

    @Slot(object, bool, bool)
    def _on_glb_compile_completed(self, outcome: GlbImportOutcome, _auto_place: bool, hot_reload: bool) -> None:
        if self._closed:
            return
        self.import_glb_button.setEnabled(True)
        if not outcome.ok or outcome.item is None:
            msg = outcome.error or "Failed to import .glb model."
            self.status_label.setText(f".glb import rejected: {msg}")
            self.message.emit(f".glb import failed: {msg}")
            if self.isVisible():
                QMessageBox.warning(self, ".glb Import Failed", msg)
            self._update_detail_pane(self.selected_item())
            return
        already = hot_reload or any(d.asset_id == outcome.item.asset_id for d in self._imported_defs())
        self._register_item_in_project(outcome.item, emit_reload=True, hot_reload=already)
        warn_note = f" ({len(outcome.warnings)} collision warning)" if outcome.warnings else ""
        verb = "Hot-reloaded" if already else "Imported"
        self.status_label.setText(f"{verb} .glb -> {outcome.item.asset_id}{warn_note}.")
        self.message.emit(f"{verb} .glb prefab {outcome.item.asset_id}{warn_note}.")

    def _register_item_in_project(
        self,
        item: MprefabCatalogItem,
        *,
        emit_reload: bool = False,
        hot_reload: bool = False,
    ) -> None:
        refresh_fn = getattr(self._controller, "refresh_mprefab_definition", None)
        if hot_reload and callable(refresh_fn):
            refresh_fn(item.definition)
        else:
            self._controller.register_mprefab_definition(item.definition)
        updated = replace(item, is_imported=True, is_missing_on_disk=False)
        self._items_by_id[updated.asset_id] = updated
        self._selected_asset_id = updated.asset_id
        self._rebuild_tile_list()
        if emit_reload:
            self.definition_reloaded.emit(updated.asset_id)

    # ------------------------------------------------------------------ Tile Grid & Detail Pane

    def _rebuild_tile_list(self) -> None:
        query = self.search_edit.text().strip().lower()
        prev_id = self._selected_asset_id
        self.tile_list.blockSignals(True)
        self.tile_list.clear()
        select_row = -1
        ordered = sorted(
            self._items_by_id.values(),
            key=lambda it: (not it.is_imported, it.asset_id),
        )
        for item in ordered:
            hay = " ".join(
                (item.asset_id, item.definition.kind, item.definition.surfaceprop, " ".join(item.definition.materials))
            ).lower()
            if query and query not in hay:
                continue
            pix = render_transparent_preview_pixmap(
                item.preview_png_bytes,
                size_px=PREVIEW_TILE_PX,
                fallback_label=item.asset_id,
            )
            tag = "● " if item.is_imported else ""
            label = f"{tag}{item.asset_id}"
            lwi = QListWidgetItem(QIcon(pix), label)
            lwi.setData(Qt.ItemDataRole.UserRole, item.asset_id)
            lwi.setToolTip(f"{item.asset_id}\n{item.dimensions_summary()}\n{item.breakdown_summary()}")
            self.tile_list.addItem(lwi)
            if item.asset_id == prev_id:
                select_row = self.tile_list.count() - 1
        self.tile_list.blockSignals(False)
        if select_row >= 0:
            self.tile_list.setCurrentRow(select_row)
            self._update_detail_pane(self._items_by_id.get(prev_id or ""))
        elif self.tile_list.count() > 0:
            self.tile_list.setCurrentRow(0)
            first_id = str(self.tile_list.item(0).data(Qt.ItemDataRole.UserRole) or "")
            self._selected_asset_id = first_id or None
            self._update_detail_pane(self._items_by_id.get(first_id))
        else:
            self._selected_asset_id = None
            self._update_detail_pane(None)

    def _on_tile_selected(self, current: QListWidgetItem | None, _previous: QListWidgetItem | None) -> None:
        aid = str(current.data(Qt.ItemDataRole.UserRole) or "") if current is not None else ""
        self._selected_asset_id = aid or None
        self._update_detail_pane(self._items_by_id.get(aid))

    def _update_detail_pane(self, item: MprefabCatalogItem | None) -> None:
        if item is None:
            self.detail_preview_label.setPixmap(
                render_transparent_preview_pixmap(None, size_px=PREVIEW_DETAIL_PX, fallback_label="No Prefab")
            )
            self.detail_title_label.setText("Select a prefab")
            self.detail_badge_label.setText("Import a .mprefab archive or scan a prefab directory.")
            self.detail_dims_label.setText("")
            self.detail_stats_label.setText("")
            self.counterpart_combo.setEnabled(False)
            self.place_button.setEnabled(False)
            self.hot_reload_button.setEnabled(False)
            self.remove_button.setEnabled(False)
            return

        self.detail_preview_label.setPixmap(
            render_transparent_preview_pixmap(
                item.preview_png_bytes,
                size_px=PREVIEW_DETAIL_PX,
                fallback_label=item.asset_id,
            )
        )
        self.detail_title_label.setText(item.asset_id)
        status_tag = "In Project" if item.is_imported else "Discovered (not yet imported)"
        if item.is_missing_on_disk:
            status_tag = "Missing bundle on disk"
        src_tag = item.source_format.upper()
        self.detail_badge_label.setText(
            f"{item.definition.kind.upper()} · {src_tag} · {item.definition.surfaceprop} · "
            f"Collision: {item.definition.collision_mode} · {status_tag}"
        )
        self.detail_dims_label.setText(item.dimensions_summary())
        self.detail_stats_label.setText(
            f"{item.breakdown_summary()}\n"
            f"Triangles: {item.definition.triangle_count:,} · Materials: {item.definition.material_count}"
        )

        self._syncing_counterpart = True
        try:
            self.counterpart_combo.clear()
            self.counterpart_combo.addItem("Auto (BE ↔ NF name match)", "")
            for other_id in sorted(self._items_by_id):
                if other_id != item.asset_id:
                    self.counterpart_combo.addItem(other_id, other_id)
            idx = self.counterpart_combo.findData(item.counterpart_asset_id)
            self.counterpart_combo.setCurrentIndex(idx if idx >= 0 else 0)
            self.counterpart_combo.setEnabled(True)
        finally:
            self._syncing_counterpart = False

        self.place_button.setEnabled(not item.is_missing_on_disk)
        can_reload = (not self._build_runner.is_running) and (not self._glb_runner.is_compiling) and (
            (item.bundle_path is not None and item.bundle_path.exists())
            or (bool(item.source_glb_path) and Path(item.source_glb_path).is_file())
            or (bool(item.source_blend_path) and self._forge_available)
        )
        self.hot_reload_button.setEnabled(can_reload)
        self.remove_button.setEnabled(item.is_imported)

    # ------------------------------------------------------------------ Actions

    def _choose_import_glb(self) -> None:
        start_dir = str(self._effective_scan_dirs()[0]) if self._effective_scan_dirs() else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import 3D Model (.glb)",
            start_dir,
            "glTF 2.0 Binary (*.glb);;All files (*)",
        )
        if not path:
            return
        dlg = GlbImportDialog(Path(path), service=self._service, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            opts = dlg.selected_options()
            self.import_glb_async(
                opts.glb_path,
                asset_id=opts.asset_id,
                scale_preset=opts.scale_preset,
                collision_mode=opts.collision_mode,
                surfaceprop=opts.surfaceprop,
            )

    def _choose_import_file(self) -> None:
        start_dir = str(self._effective_scan_dirs()[0]) if self._effective_scan_dirs() else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Blender Prefab (.mprefab)",
            start_dir,
            "Mapire Prefab (*.mprefab);;All files (*)",
        )
        if path:
            self.import_bundle_async(Path(path))

    def _choose_scan_folder(self) -> None:
        start_dir = str(self._effective_scan_dirs()[0]) if self._effective_scan_dirs() else ""
        folder = QFileDialog.getExistingDirectory(self, "Scan Folder for .mprefab Bundles", start_dir)
        if folder:
            p = Path(folder).resolve()
            if p not in self._custom_scan_dirs:
                self._custom_scan_dirs.append(p)
            self.trigger_scan()

    def _choose_compile_blend(self) -> None:
        start_dir = str(self._effective_scan_dirs()[0]) if self._effective_scan_dirs() else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Compile Blender Scene (.blend) via forge build",
            start_dir,
            "Blender Scene (*.blend);;All files (*)",
        )
        if path:
            self.compile_blend_async(Path(path))

    def _on_counterpart_changed(self, _index: int) -> None:
        if self._syncing_counterpart:
            return
        item = self.selected_item()
        if item is None:
            return
        cp_id = str(self.counterpart_combo.currentData() or "")
        if cp_id == item.definition.counterpart_asset_id:
            return
        new_def = replace(item.definition, counterpart_asset_id=cp_id)
        updated = replace(item, definition=new_def)
        self._items_by_id[item.asset_id] = updated
        if item.is_imported:
            self._controller.register_mprefab_definition(new_def)
            self.message.emit(
                f"Updated symmetry counterpart for {item.asset_id} -> {cp_id or 'Auto'}."
            )

    def _place_selected(self) -> None:
        item = self.selected_item()
        if item is None or item.is_missing_on_disk:
            return
        if not item.is_imported:
            self._register_item_in_project(item, emit_reload=True)
        # Also auto-import a discovered BE <-> NF counterpart if present so mirrored previews show real models!
        cp_id = item.counterpart_asset_id
        if not cp_id:
            if item.asset_id.startswith("nf_"):
                cp_id = f"be_{item.asset_id[3:]}"
            elif item.asset_id.startswith("be_"):
                cp_id = f"nf_{item.asset_id[3:]}"
        if cp_id and cp_id in self._items_by_id and not self._items_by_id[cp_id].is_imported:
            self._register_item_in_project(self._items_by_id[cp_id], emit_reload=True)
        self.place_requested.emit(item.asset_id)
        self.accept()

    def _hot_reload_selected(self) -> None:
        item = self.selected_item()
        if item is None:
            return
        if item.source_glb_path and Path(item.source_glb_path).is_file():
            self.import_glb_async(
                Path(item.source_glb_path),
                asset_id=item.asset_id,
                output_path=item.bundle_path,
                scale_preset=item.definition.scale_mode,
                collision_mode=item.definition.collision_mode if item.definition.collision_mode == "nonsolid" else "auto",
                surfaceprop=item.definition.surfaceprop,
                hot_reload=True,
            )
            return
        if item.source_blend_path and Path(item.source_blend_path).is_file() and self._forge_available:
            self.compile_blend_async(
                Path(item.source_blend_path),
                output_path=item.bundle_path,
                asset_id=item.asset_id,
            )
            return
        if item.bundle_path is not None and item.bundle_path.exists():
            self.import_bundle_async(item.bundle_path)

    def _remove_selected(self) -> None:
        item = self.selected_item()
        if item is None or not item.is_imported:
            return
        state = getattr(self._controller, "draft_state", None)
        placed_count = sum(
            1 for inst in getattr(state, "mprefab_instances", ()) if inst.asset_id == item.asset_id
        )
        if placed_count > 0:
            ans = QMessageBox.question(
                self,
                "Remove Blender Prefab",
                f"{item.asset_id} is currently placed {placed_count} time(s) on the map.\n"
                "Remove both the prefab definition and its placed instances? (Ctrl+Z undoes.)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        self._controller.remove_mprefab_definition(item.asset_id, remove_instances=True)
        if item.bundle_path is not None and item.bundle_path.exists():
            self._items_by_id[item.asset_id] = replace(item, is_imported=False)
        else:
            self._items_by_id.pop(item.asset_id, None)
        self._rebuild_tile_list()
        self.status_label.setText(f"Removed {item.asset_id} from project.")
        self.message.emit(f"Removed Blender prefab {item.asset_id} (Ctrl+Z undoes).")


__all__ = [
    "BlenderPrefabsDialog",
    "PREVIEW_DETAIL_PX",
    "PREVIEW_TILE_PX",
    "render_transparent_preview_pixmap",
]
