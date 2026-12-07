"""Dialog for configuring project-wide automatic prop model lists per category (AP-4).

Analogous to custom terrain texture selection, lets the user pick audited 3D VPK models
(via :class:`PropPickerDialog`) for each of the 5 automatic prop categories:
- Small Trees (``tree_small``)
- Large Trees (``tree``)
- Small Rocks (``rock_medium``)
- Large Rocks & Cliffs (``rock_large`` / ``cliff_rock``)
- Bushes (``bush``)

Empty category lists inherit the active biome ecology's audited catalog defaults.
Banned/broken models and ``rockcliff_cluster*`` skin 0 are strictly rejected.
"""

from __future__ import annotations

from pathlib import Path
from threading import Event

from PySide6.QtCore import Qt, QThread, Slot
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.layout import PROP_CATEGORY_KEYS, PropCategoryModels
from core.source_paths import normalize_model_path
from source.prop_catalog import (
    AuditedPropEntry,
    audited_prop_catalog_entries,
    default_category_models_for_ecology,
    is_banned_prop_model,
    resolve_prop_model,
)

from .prop_picker_dialog import PropModelPreview3DWidget, PropPickerDialog
from .vpk_asset_worker import (
    VpkModelPreviewRequest,
    VpkModelPreviewResult,
    VpkModelPreviewWorker,
)

PROP_CATEGORY_META: dict[str, tuple[str, str]] = {
    "tree_small": ("Small Trees", "Mid-height / understory conifers, poplars & palms."),
    "tree": ("Large Trees", "Tall canopy trees & primary woodland anchors."),
    "rock_medium": ("Small Rocks", "Medium scree boulders & wall-foot scatter rocks."),
    "rock_large": ("Large Rocks & Cliffs", "Large boulders and cliff-wall outcrops (rock_large & cliff_rock)."),
    "bush": ("Bushes", "Non-solid shrubs, ferns & ground undergrowth."),
}


def summarize_prop_category_models(models: PropCategoryModels) -> str:
    """Short human-readable summary for the Terrain / Simple panel button."""

    custom_count = sum(1 for key in PROP_CATEGORY_KEYS if getattr(models, key))
    if custom_count == 0:
        return "Biome defaults"
    if custom_count == 1:
        active = next(key for key in PROP_CATEGORY_KEYS if getattr(models, key))
        count = len(getattr(models, active))
        return f"{PROP_CATEGORY_META[active][0]}: {count} custom"
    return f"{custom_count}/5 categories custom"


class PropCategoriesDialog(QDialog):
    """Manage project-wide per-category automatic prop model lists with live 3D preview."""

    def __init__(
        self,
        models: PropCategoryModels,
        *,
        ecology: str = "temperate_canyon",
        game_dir: str | Path | None = None,
        entries: tuple[AuditedPropEntry, ...] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Automatic Prop Models by Category")
        self.resize(860, 520)

        self._ecology = str(ecology or "temperate_canyon")
        self._game_dir = Path(game_dir) if game_dir is not None else None
        self._entries = entries if entries is not None else audited_prop_catalog_entries()
        self._entries_by_path: dict[str, AuditedPropEntry] = {}
        for entry in self._entries:
            self._entries_by_path.setdefault(entry.model_path.lower(), entry)
        self._defaults = default_category_models_for_ecology(self._ecology)
        self._lists: dict[str, list[str]] = {
            key: list(getattr(models, key)) for key in PROP_CATEGORY_KEYS
        }
        self._active_category: str = PROP_CATEGORY_KEYS[0]
        self._closing: bool = False
        self._preview_job_id: int = 0
        self._preview_entry: AuditedPropEntry | None = None
        self._preview_thread: QThread | None = None
        self._preview_worker: VpkModelPreviewWorker | None = None
        self._pending_preview_request: VpkModelPreviewRequest | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 10)
        outer.setSpacing(8)

        intro = QLabel(
            f"Configure which verified Empires static-prop models are spawned automatically for each category "
            f"(active biome: <b>{self._ecology}</b>). Leave a category empty to inherit biome defaults. "
            f"Banned broken models and <code>rockcliff_cluster*</code> skin 0 remain blocked.",
            self,
        )
        intro.setWordWrap(True)
        intro.setObjectName("hintLabel")
        outer.addWidget(intro)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)

        # Left column: 5 categories
        left = QWidget(splitter)
        left_l = QVBoxLayout(left)
        left_l.setContentsMargins(0, 0, 4, 0)
        left_l.setSpacing(4)
        cat_lbl = QLabel("Categories", left)
        cat_lbl.setObjectName("inspectorFieldLabel")
        left_l.addWidget(cat_lbl)
        self.category_list = QListWidget(left)
        self.category_list.setSpacing(2)
        for key in PROP_CATEGORY_KEYS:
            item = QListWidgetItem(left_text := PROP_CATEGORY_META[key][0])
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setToolTip(PROP_CATEGORY_META[key][1])
            self.category_list.addItem(item)
        left_l.addWidget(self.category_list, 1)

        # Middle column: models in active category + controls
        mid = QWidget(splitter)
        mid_l = QVBoxLayout(mid)
        mid_l.setContentsMargins(4, 0, 4, 0)
        mid_l.setSpacing(6)
        self.category_title_label = QLabel("", mid)
        self.category_title_label.setStyleSheet("font-weight: 600;")
        self.category_mode_label = QLabel("", mid)
        self.category_mode_label.setObjectName("hintLabel")
        self.category_mode_label.setWordWrap(True)
        mid_l.addWidget(self.category_title_label)
        mid_l.addWidget(self.category_mode_label)

        self.model_list = QListWidget(mid)
        self.model_list.setSpacing(2)
        self.model_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.model_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        mid_l.addWidget(self.model_list, 1)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)
        self.add_button = QPushButton("Add Model…", mid)
        self.add_button.setToolTip("Open the 3D VPK Prop Picker to add verified static-prop model(s) to this category.")
        self.remove_button = QPushButton("Remove", mid)
        self.remove_button.setToolTip("Remove the selected custom model from this category.")
        self.move_up_button = QPushButton("↑", mid)
        self.move_up_button.setMaximumWidth(32)
        self.move_up_button.setToolTip("Move selected model earlier in deterministic variant order.")
        self.move_down_button = QPushButton("↓", mid)
        self.move_down_button.setMaximumWidth(32)
        self.move_down_button.setToolTip("Move selected model later in deterministic variant order.")
        self.reset_category_button = QPushButton("Reset Category", mid)
        self.reset_category_button.setToolTip("Clear custom models for this category and inherit biome defaults.")
        for b in (
            self.add_button,
            self.remove_button,
            self.move_up_button,
            self.move_down_button,
            self.reset_category_button,
        ):
            btn_row.addWidget(b)
        mid_l.addLayout(btn_row)

        # Right column: live 3D preview
        right = QWidget(splitter)
        right_l = QVBoxLayout(right)
        right_l.setContentsMargins(4, 0, 0, 0)
        right_l.setSpacing(6)
        self.preview_3d = PropModelPreview3DWidget(right)
        right_l.addWidget(self.preview_3d, 1)
        self.details_label = QLabel("", right)
        self.details_label.setObjectName("hintLabel")
        self.details_label.setWordWrap(True)
        right_l.addWidget(self.details_label, 0)

        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 4)
        splitter.setStretchFactor(2, 3)
        outer.addWidget(splitter, 1)

        footer = QHBoxLayout()
        self.reset_all_button = QPushButton("Reset All to Biome Defaults", self)
        self.reset_all_button.setToolTip("Clear overrides across all 5 categories.")
        footer.addWidget(self.reset_all_button, 0)
        footer.addStretch(1)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        footer.addWidget(self.buttons, 0)
        outer.addLayout(footer)

        self.category_list.currentRowChanged.connect(self._on_category_row_changed)
        self.model_list.currentRowChanged.connect(self._on_model_row_changed)
        self.add_button.clicked.connect(self._on_add_clicked)
        self.remove_button.clicked.connect(self._on_remove_clicked)
        self.move_up_button.clicked.connect(lambda: self._move_selected(-1))
        self.move_down_button.clicked.connect(lambda: self._move_selected(1))
        self.reset_category_button.clicked.connect(self._on_reset_category)
        self.reset_all_button.clicked.connect(self._on_reset_all)

        self._refresh_category_labels()
        self.category_list.setCurrentRow(0)

        def _on_destroyed(*_args: object, dlg: PropCategoriesDialog = self) -> None:
            dlg.shutdown_workers()

        self.destroyed.connect(_on_destroyed, Qt.ConnectionType.DirectConnection)

    @property
    def preview_loading(self) -> bool:
        return self._preview_thread is not None

    def wait_for_workers(self) -> None:
        while self._preview_thread is not None or self._pending_preview_request is not None:
            if isinstance(self._preview_thread, QThread):
                self._preview_thread.wait()
            QApplication.processEvents()

    def shutdown_workers(self) -> None:
        self._closing = True
        self.preview_3d._turntable.stop()
        self._pending_preview_request = None
        self._preview_job_id += 1
        if self._preview_worker is not None:
            self._preview_worker.cancel()
        if self._preview_thread is not None and self._preview_thread.isRunning():
            self._preview_thread.quit()
            self._preview_thread.wait()

    def done(self, result: int) -> None:  # noqa: N802 - Qt API
        self.shutdown_workers()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.shutdown_workers()
        super().closeEvent(event)

    def result_models(self) -> PropCategoryModels:
        return PropCategoryModels(
            tree_small=tuple(self._lists["tree_small"]),
            tree=tuple(self._lists["tree"]),
            rock_medium=tuple(self._lists["rock_medium"]),
            rock_large=tuple(self._lists["rock_large"]),
            bush=tuple(self._lists["bush"]),
        )

    def add_models_to_category(self, category: str, model_paths: tuple[str, ...] | list[str]) -> int:
        """Add validated non-banned model paths to ``category`` (deduplicated)."""

        if category not in self._lists:
            return 0
        target = self._lists[category]
        added = 0
        for raw in model_paths:
            norm = normalize_model_path(str(raw))
            if not norm or not norm.endswith(".mdl"):
                continue
            safe_skin = 2 if "rockcliff_cluster" in norm else 0
            if is_banned_prop_model(norm, skin=safe_skin):
                continue
            if norm not in target:
                target.append(norm)
                added += 1
        if added:
            self._refresh_category_labels()
            if category == self._active_category:
                self._rebuild_model_list(select_row=len(target) - 1)
        return added

    def _refresh_category_labels(self) -> None:
        for row, key in enumerate(PROP_CATEGORY_KEYS):
            item = self.category_list.item(row)
            if item is None:
                continue
            title = PROP_CATEGORY_META[key][0]
            custom = self._lists[key]
            suffix = f" ({len(custom)} custom)" if custom else " (default)"
            item.setText(f"{title}{suffix}")
        self.reset_all_button.setEnabled(any(bool(v) for v in self._lists.values()))

    def _on_category_row_changed(self, row: int) -> None:
        if not (0 <= row < len(PROP_CATEGORY_KEYS)):
            return
        self._active_category = PROP_CATEGORY_KEYS[row]
        self._rebuild_model_list(select_row=0)

    def _rebuild_model_list(self, *, select_row: int = 0) -> None:
        key = self._active_category
        title, desc = PROP_CATEGORY_META[key]
        custom = self._lists[key]
        defaults = self._defaults.get(key, ())
        is_custom = bool(custom)
        shown = custom if is_custom else list(defaults)

        self.category_title_label.setText(f"{title}  ({key})")
        if is_custom:
            self.category_mode_label.setText(
                f"Custom list ({len(custom)} model{'s' if len(custom) != 1 else ''}) — {desc}"
            )
        else:
            self.category_mode_label.setText(
                f"Inheriting {self._ecology} defaults ({len(defaults)} models) — click 'Add Model…' to customize."
            )

        self.model_list.clear()
        for path in shown:
            entry = self._entries_by_path.get(path)
            label = entry.display_name if entry is not None else path.rsplit("/", 1)[-1]
            prefix = "" if is_custom else "[Default] "
            item = QListWidgetItem(f"{prefix}{label}\n{path}")
            item.setData(Qt.ItemDataRole.UserRole, path)
            self.model_list.addItem(item)

        self.reset_category_button.setEnabled(is_custom)
        if shown:
            row = max(0, min(len(shown) - 1, select_row))
            self.model_list.setCurrentRow(row)
        else:
            self._update_preview_for_path(None)
        self._update_action_buttons()

    def _update_action_buttons(self) -> None:
        custom = self._lists[self._active_category]
        row = self.model_list.currentRow()
        is_custom = bool(custom)
        self.remove_button.setEnabled(is_custom and 0 <= row < len(custom))
        self.move_up_button.setEnabled(is_custom and row > 0)
        self.move_down_button.setEnabled(is_custom and 0 <= row < len(custom) - 1)

    def _on_model_row_changed(self, row: int) -> None:
        self._update_action_buttons()
        item = self.model_list.item(row) if row >= 0 else None
        path = str(item.data(Qt.ItemDataRole.UserRole)) if item is not None else None
        self._update_preview_for_path(path)

    def _update_preview_for_path(self, model_path: str | None) -> None:
        if not model_path:
            self._preview_job_id += 1
            self._pending_preview_request = None
            self._preview_entry = None
            self.preview_3d.set_model(None, None)
            self.details_label.setText("No model selected.")
            return
        resolved = resolve_prop_model(
            self._active_category,
            0,
            ecology=self._ecology,
            model_path=model_path,
        )
        entry = self._entries_by_path.get(model_path.lower())
        if entry is None:
            entry = AuditedPropEntry(
                model_path=resolved.model,
                display_name=resolved.model.rsplit("/", 1)[-1],
                kind_id=self._active_category,
                ecologies=(self._ecology,),
                skin=int(resolved.skin),
                z_offset_hu=float(resolved.z_offset_hu),
                fade_min_hu=float(resolved.fade_min_hu),
                fade_max_hu=float(resolved.fade_max_hu),
                no_shadow=bool(resolved.no_shadow),
                footprint_radius_hu=160.0,
                collides=self._active_category != "bush",
                is_foliage=self._active_category in ("tree", "tree_small", "bush"),
                kind_ids=(self._active_category,),
            )
        self._preview_entry = entry
        self.preview_3d.set_model(entry, None)
        self.details_label.setText(
            f"<b>{entry.display_name}</b><br>"
            f"<code>{resolved.model}</code><br>"
            f"Category: {PROP_CATEGORY_META[self._active_category][0]} · Skin: {resolved.skin}"
        )
        if self._closing or self._game_dir is None:
            return
        self._preview_job_id += 1
        req = VpkModelPreviewRequest(
            job_id=self._preview_job_id,
            game_dir=self._game_dir,
            model_path=resolved.model,
            skin=int(resolved.skin),
            max_texture_px=256,
            cancel_event=Event(),
        )
        if self._preview_thread is not None:
            if self._preview_worker is not None:
                self._preview_worker.cancel()
            self._pending_preview_request = req
            return
        self._start_preview_worker(req)

    def _start_preview_worker(self, req: VpkModelPreviewRequest) -> None:
        worker = VpkModelPreviewWorker(req)
        thread = QThread(self)
        worker.moveToThread(thread)
        worker.completed.connect(self._on_preview_completed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_preview_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._preview_worker = worker
        self._preview_thread = thread
        thread.start()

    @Slot(object)
    def _on_preview_completed(self, result: VpkModelPreviewResult) -> None:
        if self._closing or result.request.job_id != self._preview_job_id:
            return
        if self._preview_entry is None:
            return
        self.preview_3d.set_model(self._preview_entry, result.parsed_model)

    @Slot()
    def _on_preview_finished(self) -> None:
        thread = self._preview_thread
        self._preview_worker = None
        self._preview_thread = None
        if thread is not None and isinstance(thread, QThread):
            thread.deleteLater()
        next_req = self._pending_preview_request
        self._pending_preview_request = None
        if not self._closing and next_req is not None and next_req.job_id == self._preview_job_id:
            self._start_preview_worker(next_req)

    def _on_add_clicked(self) -> None:
        picker = PropPickerDialog(
            current_kind_id=self._active_category,
            game_dir=self._game_dir,
            entries=self._entries,
            multi_select=True,
            allow_auto_button=False,
            include_cliff_with_large_rock=(self._active_category == "rock_large"),
            parent=self,
        )
        if picker.exec() == QDialog.DialogCode.Accepted:
            self.add_models_to_category(self._active_category, picker.selected_model_paths)

    def _on_remove_clicked(self) -> None:
        custom = self._lists[self._active_category]
        row = self.model_list.currentRow()
        if not custom or not (0 <= row < len(custom)):
            return
        del custom[row]
        self._refresh_category_labels()
        self._rebuild_model_list(select_row=min(row, max(0, len(custom) - 1)))

    def _move_selected(self, delta: int) -> None:
        custom = self._lists[self._active_category]
        row = self.model_list.currentRow()
        target = row + delta
        if not custom or not (0 <= row < len(custom)) or not (0 <= target < len(custom)):
            return
        custom[row], custom[target] = custom[target], custom[row]
        self._rebuild_model_list(select_row=target)

    def _on_reset_category(self) -> None:
        if not self._lists[self._active_category]:
            return
        self._lists[self._active_category].clear()
        self._refresh_category_labels()
        self._rebuild_model_list(select_row=0)

    def _on_reset_all(self) -> None:
        changed = False
        for key in PROP_CATEGORY_KEYS:
            if self._lists[key]:
                self._lists[key].clear()
                changed = True
        if changed:
            self._refresh_category_labels()
            self._rebuild_model_list(select_row=0)


__all__ = [
    "PROP_CATEGORY_META",
    "PropCategoriesDialog",
    "summarize_prop_category_models",
]
