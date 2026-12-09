"""Searchable VMF Entity Outliner & Overlay Diff / Trash panel (VMF 1b).

Strictly free of ``source.*`` and ``tools.*`` imports.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.scene.vmf_backend import VmfOverlaySceneBackend
from core.scene.vmf_query import (
    VmfOutlinerFilter,
    VmfOutlinerItem,
    VmfOverlayDiffEntry,
    compute_vmf_overlay_diff,
    query_vmf_entities,
)

_ROLE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("all", "All Roles"),
    ("logical", "Logical / Invisible"),
    ("prop", "Props"),
    ("building", "Buildings"),
    ("commander", "Commanders"),
    ("spawn", "Spawns"),
    ("resource", "Resources"),
    ("cap_point", "Cap Points"),
    ("light", "Lights & Fog"),
    ("overview", "Overview / Params"),
    ("crate", "Crates"),
    ("instance", "Instances"),
    ("entity", "Other Entities"),
)

_FACTION_OPTIONS: tuple[tuple[str, str], ...] = (
    ("all", "All Teams"),
    ("BE", "BE"),
    ("NF", "NF"),
    ("neutral", "Neutral"),
)

_LAYER_OPTIONS: tuple[tuple[str, str], ...] = (
    ("all", "All Layers"),
    ("base", "Base"),
    ("override", "Override"),
    ("added", "Added"),
    ("procedural_zone", "Proc Zone"),
)

_DIFF_FILTER_OPTIONS: tuple[tuple[str, str], ...] = (
    ("all", "All Changes"),
    ("deleted", "Deleted (Trash)"),
    ("moved", "Moved"),
    ("kv_edited", "KV Edited"),
    ("added", "Added"),
)

_LAYER_TAG: dict[str, str] = {
    "base": "BASE",
    "override": "OVR",
    "added": "ADD",
    "procedural_zone": "PROC",
}

_DIFF_TAG: dict[str, tuple[str, QColor]] = {
    "deleted": ("DEL", QColor("#f87171")),
    "moved": ("MOV", QColor("#38bdf8")),
    "kv_edited": ("KV", QColor("#fbbf24")),
    "moved_and_kv": ("M+KV", QColor("#67e8f9")),
    "added": ("ADD", QColor("#86efac")),
}


class VmfOutlinerPanel(QWidget):
    """Tabbed VMF Entity Outliner (live search/filter/multi-select) + Overlay Diff / Trash viewer."""

    selection_changed = Signal(object)           # tuple[str, ...]
    focus_object_requested = Signal(str)         # object_id
    focus_position_requested = Signal(float, float, float)  # (x, y, z)
    select_same_model_requested = Signal()
    select_same_class_requested = Signal()
    restore_base_requested = Signal(int)         # hammer_id
    delete_added_requested = Signal(str)         # entity_id

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._backend: VmfOverlaySceneBackend | None = None
        self._selected_ids: tuple[str, ...] = ()
        self._outliner_items: tuple[VmfOutlinerItem, ...] = ()
        self._diff_entries: tuple[VmfOverlayDiffEntry, ...] = ()
        self._syncing_selection = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        self.tabs = QTabWidget(self)
        self.tabs.setDocumentMode(True)

        # ---- Tab 1: Searchable Entity Outliner
        outliner_page = QWidget(self.tabs)
        ol_layout = QVBoxLayout(outliner_page)
        ol_layout.setContentsMargins(0, 4, 0, 0)
        ol_layout.setSpacing(5)

        self.search_edit = QLineEdit(outliner_page)
        self.search_edit.setPlaceholderText("Search classname, targetname, model, #id…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._refresh_outliner_list)
        ol_layout.addWidget(self.search_edit)

        filter_row = QHBoxLayout()
        filter_row.setContentsMargins(0, 0, 0, 0)
        filter_row.setSpacing(4)
        self.role_combo = QComboBox(outliner_page)
        for key, lbl in _ROLE_OPTIONS:
            self.role_combo.addItem(lbl, key)
        self.role_combo.currentIndexChanged.connect(self._refresh_outliner_list)

        self.faction_combo = QComboBox(outliner_page)
        for key, lbl in _FACTION_OPTIONS:
            self.faction_combo.addItem(lbl, key)
        self.faction_combo.currentIndexChanged.connect(self._refresh_outliner_list)

        self.layer_combo = QComboBox(outliner_page)
        for key, lbl in _LAYER_OPTIONS:
            self.layer_combo.addItem(lbl, key)
        self.layer_combo.currentIndexChanged.connect(self._refresh_outliner_list)

        filter_row.addWidget(self.role_combo, 2)
        filter_row.addWidget(self.faction_combo, 1)
        filter_row.addWidget(self.layer_combo, 1)
        ol_layout.addLayout(filter_row)

        self.outliner_count_label = QLabel("0 entities", outliner_page)
        self.outliner_count_label.setObjectName("hintLabel")
        ol_layout.addWidget(self.outliner_count_label)

        self.entity_list = QListWidget(outliner_page)
        self.entity_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.entity_list.setMinimumHeight(140)
        self.entity_list.setMaximumHeight(220)
        self.entity_list.itemSelectionChanged.connect(self._on_outliner_selection_changed)
        self.entity_list.itemDoubleClicked.connect(self._on_outliner_double_clicked)
        ol_layout.addWidget(self.entity_list)

        ol_btns = QHBoxLayout()
        ol_btns.setContentsMargins(0, 0, 0, 0)
        ol_btns.setSpacing(5)
        self.same_model_btn = QPushButton("Same Model", outliner_page)
        self.same_model_btn.setToolTip("Select all editable entities using the same .mdl model.")
        self.same_model_btn.clicked.connect(self.select_same_model_requested.emit)
        self.same_class_btn = QPushButton("Same Class", outliner_page)
        self.same_class_btn.setToolTip("Select all editable entities sharing the same classname.")
        self.same_class_btn.clicked.connect(self.select_same_class_requested.emit)
        self.focus_btn = QPushButton("Focus", outliner_page)
        self.focus_btn.setToolTip("Focus 2D/3D camera on the selected entity (or double-click an item).")
        self.focus_btn.clicked.connect(self._emit_focus_selected)
        ol_btns.addWidget(self.same_model_btn, 1)
        ol_btns.addWidget(self.same_class_btn, 1)
        ol_btns.addWidget(self.focus_btn)
        ol_layout.addLayout(ol_btns)

        self.tabs.addTab(outliner_page, "Outliner (0)")

        # ---- Tab 2: Overlay Diff & Deleted Entities (Trash)
        diff_page = QWidget(self.tabs)
        df_layout = QVBoxLayout(diff_page)
        df_layout.setContentsMargins(0, 4, 0, 0)
        df_layout.setSpacing(5)

        diff_top = QHBoxLayout()
        diff_top.setContentsMargins(0, 0, 0, 0)
        diff_top.setSpacing(5)
        self.diff_filter_combo = QComboBox(diff_page)
        for key, lbl in _DIFF_FILTER_OPTIONS:
            self.diff_filter_combo.addItem(lbl, key)
        self.diff_filter_combo.currentIndexChanged.connect(self._refresh_diff_list)
        self.diff_summary_label = QLabel("No overlay changes", diff_page)
        self.diff_summary_label.setObjectName("hintLabel")
        diff_top.addWidget(self.diff_filter_combo, 1)
        diff_top.addWidget(self.diff_summary_label, 1)
        df_layout.addLayout(diff_top)

        self.diff_list = QListWidget(diff_page)
        self.diff_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.diff_list.setMinimumHeight(140)
        self.diff_list.setMaximumHeight(220)
        self.diff_list.currentRowChanged.connect(self._update_diff_buttons)
        self.diff_list.itemDoubleClicked.connect(self._on_diff_double_clicked)
        df_layout.addWidget(self.diff_list)

        df_btns = QHBoxLayout()
        df_btns.setContentsMargins(0, 0, 0, 0)
        df_btns.setSpacing(5)
        self.diff_jump_btn = QPushButton("Jump / Focus", diff_page)
        self.diff_jump_btn.clicked.connect(self._emit_diff_jump)
        self.diff_restore_btn = QPushButton("Restore / Revert", diff_page)
        self.diff_restore_btn.setToolTip("Restore a deleted base entity or revert overlay edits back to base VMF.")
        self.diff_restore_btn.clicked.connect(self._emit_diff_restore)
        df_btns.addWidget(self.diff_jump_btn, 1)
        df_btns.addWidget(self.diff_restore_btn, 1)
        df_layout.addLayout(df_btns)

        self.tabs.addTab(diff_page, "Diff & Trash (0)")
        root.addWidget(self.tabs)

        self._update_outliner_buttons()
        self._update_diff_buttons()

    # ------------------------------------------------------------------ Public API

    def current_filter(self) -> VmfOutlinerFilter:
        return VmfOutlinerFilter(
            search_text=self.search_edit.text(),
            role=str(self.role_combo.currentData() or "all"),
            faction=str(self.faction_combo.currentData() or "all"),
            layer=str(self.layer_combo.currentData() or "all"),
        )

    def visible_outliner_items(self) -> tuple[VmfOutlinerItem, ...]:
        return self._outliner_items

    def visible_diff_entries(self) -> tuple[VmfOverlayDiffEntry, ...]:
        return self._diff_entries

    def set_scene(
        self,
        backend: VmfOverlaySceneBackend | None,
        *,
        selected_ids: Sequence[str] = (),
    ) -> None:
        self._backend = backend
        self._selected_ids = tuple(selected_ids)
        self._refresh_outliner_list()
        self._refresh_diff_list()

    def set_selected_ids(self, selected_ids: Sequence[str]) -> None:
        self._selected_ids = tuple(selected_ids)
        self._apply_selection_to_list()
        self._update_outliner_buttons()

    # ------------------------------------------------------------------ Refresh helpers

    def _refresh_outliner_list(self) -> None:
        if self._backend is None:
            self._outliner_items = ()
            self.entity_list.clear()
            self.outliner_count_label.setText("No VMF scene loaded.")
            self.tabs.setTabText(0, "Outliner (0)")
            self._update_outliner_buttons()
            return

        items = query_vmf_entities(self._backend, self.current_filter())
        total_active = len(self._backend.objects.active_objects())
        self._outliner_items = items

        self._syncing_selection = True
        try:
            self.entity_list.clear()
            selected_set = set(self._selected_ids)
            for entry in items:
                tag = _LAYER_TAG.get(entry.origin_layer, entry.origin_layer.upper())
                id_part = f"#{entry.hammer_id}" if entry.hammer_id is not None else entry.object_id
                fac_part = f" [{entry.faction}]" if entry.faction else ""
                log_part = " [logic]" if entry.is_logical else ""
                text = f"[{tag}]{fac_part}{log_part} {entry.display_title} ({id_part})"
                li = QListWidgetItem(text)
                li.setData(Qt.ItemDataRole.UserRole, entry.object_id)
                if entry.origin_layer == "override":
                    li.setForeground(QBrush(QColor("#67e8f9")))
                elif entry.origin_layer == "added":
                    li.setForeground(QBrush(QColor("#86efac")))
                elif entry.origin_layer == "procedural_zone":
                    li.setForeground(QBrush(QColor("#94a3b8")))
                tip = f"{entry.classname} · {id_part}\nOrigin: ({entry.origin[0]:.0f}, {entry.origin[1]:.0f}, {entry.origin[2]:.0f})"
                if entry.model:
                    tip += f"\nModel: {entry.model}"
                li.setToolTip(tip)
                self.entity_list.addItem(li)
                if entry.object_id in selected_set:
                    li.setSelected(True)
        finally:
            self._syncing_selection = False

        self.outliner_count_label.setText(f"Showing {len(items):,} / {total_active:,} active entities")
        self.tabs.setTabText(0, f"Outliner ({len(items)})")
        self._update_outliner_buttons()

    def _apply_selection_to_list(self) -> None:
        self._syncing_selection = True
        try:
            selected_set = set(self._selected_ids)
            for idx in range(self.entity_list.count()):
                item = self.entity_list.item(idx)
                oid = item.data(Qt.ItemDataRole.UserRole)
                item.setSelected(oid in selected_set)
        finally:
            self._syncing_selection = False

    def _refresh_diff_list(self) -> None:
        if self._backend is None:
            self._diff_entries = ()
            self.diff_list.clear()
            self.diff_summary_label.setText("No overlay changes")
            self.tabs.setTabText(1, "Diff & Trash (0)")
            self._update_diff_buttons()
            return

        all_diff = compute_vmf_overlay_diff(self._backend)
        flt = str(self.diff_filter_combo.currentData() or "all")
        if flt == "moved":
            filtered = tuple(e for e in all_diff if e.diff_kind in ("moved", "moved_and_kv"))
        elif flt == "kv_edited":
            filtered = tuple(e for e in all_diff if e.diff_kind in ("kv_edited", "moved_and_kv"))
        elif flt == "deleted":
            filtered = tuple(e for e in all_diff if e.diff_kind == "deleted")
        elif flt == "added":
            filtered = tuple(e for e in all_diff if e.diff_kind == "added")
        else:
            filtered = all_diff

        self._diff_entries = filtered
        deleted_cnt = sum(1 for e in all_diff if e.diff_kind == "deleted")

        self.diff_list.blockSignals(True)
        try:
            self.diff_list.clear()
            for entry in filtered:
                tag, color = _DIFF_TAG.get(entry.diff_kind, (entry.diff_kind.upper(), QColor("#d6dce6")))
                id_part = f"#{entry.hammer_id}" if entry.hammer_id is not None else entry.object_id
                li = QListWidgetItem(f"[{tag}] {entry.classname} ({id_part}) — {entry.summary}")
                li.setForeground(QBrush(color))
                li.setToolTip(
                    f"{entry.classname} ({id_part})\n"
                    f"Origin: ({entry.origin[0]:.0f}, {entry.origin[1]:.0f}, {entry.origin[2]:.0f})\n"
                    f"{entry.summary}"
                )
                self.diff_list.addItem(li)
        finally:
            self.diff_list.blockSignals(False)

        self.diff_summary_label.setText(f"{len(all_diff)} total · {deleted_cnt} deleted")
        self.tabs.setTabText(1, f"Diff & Trash ({len(all_diff)})")
        self._update_diff_buttons()

    # ------------------------------------------------------------------ Interaction handlers

    def _update_outliner_buttons(self) -> None:
        has_sel = bool(self._selected_ids) and self._backend is not None
        self.same_model_btn.setEnabled(has_sel)
        self.same_class_btn.setEnabled(has_sel)
        self.focus_btn.setEnabled(has_sel)

    def _update_diff_buttons(self) -> None:
        row = self.diff_list.currentRow()
        entry = self._diff_entries[row] if 0 <= row < len(self._diff_entries) else None
        self.diff_jump_btn.setEnabled(entry is not None)
        if entry is None:
            self.diff_restore_btn.setEnabled(False)
            self.diff_restore_btn.setText("Restore / Revert")
        elif entry.can_restore_base:
            self.diff_restore_btn.setEnabled(True)
            self.diff_restore_btn.setText("Restore Deleted" if entry.diff_kind == "deleted" else "Revert to Base")
        else:
            self.diff_restore_btn.setEnabled(True)
            self.diff_restore_btn.setText("Remove Added")

    def _on_outliner_selection_changed(self) -> None:
        if self._syncing_selection:
            return
        ids = tuple(
            str(item.data(Qt.ItemDataRole.UserRole))
            for item in self.entity_list.selectedItems()
            if item.data(Qt.ItemDataRole.UserRole)
        )
        self._selected_ids = ids
        self._update_outliner_buttons()
        self.selection_changed.emit(ids)

    def _on_outliner_double_clicked(self, item: QListWidgetItem) -> None:
        oid = item.data(Qt.ItemDataRole.UserRole)
        if oid:
            self.focus_object_requested.emit(str(oid))

    def _emit_focus_selected(self) -> None:
        if self._selected_ids:
            self.focus_object_requested.emit(self._selected_ids[0])

    def _selected_diff_entry(self) -> VmfOverlayDiffEntry | None:
        row = self.diff_list.currentRow()
        if 0 <= row < len(self._diff_entries):
            return self._diff_entries[row]
        return None

    def _on_diff_double_clicked(self, _item: QListWidgetItem) -> None:
        self._emit_diff_jump()

    def _emit_diff_jump(self) -> None:
        entry = self._selected_diff_entry()
        if entry is None:
            return
        if entry.diff_kind != "deleted":
            self.selection_changed.emit((entry.object_id,))
            self.focus_object_requested.emit(entry.object_id)
        else:
            ox, oy, oz = entry.origin
            self.focus_position_requested.emit(float(ox), float(oy), float(oz))

    def _emit_diff_restore(self) -> None:
        entry = self._selected_diff_entry()
        if entry is None:
            return
        if entry.can_restore_base and entry.hammer_id is not None:
            self.restore_base_requested.emit(int(entry.hammer_id))
        elif entry.diff_kind == "added":
            self.delete_added_requested.emit(entry.object_id)


__all__ = ["VmfOutlinerPanel"]
