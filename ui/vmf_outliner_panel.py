"""Searchable VMF Entity Outliner & Overlay Diff / Trash panel (VMF 1b, virtualized in Wave 2.4).

Uses ``QAbstractListModel`` + ``QListView(uniformItemSizes=True)`` for O(1)/O(k) selection sync
via ``QItemSelectionModel``, revision-keyed model updates, and lazy rebuilds while hidden.
Strictly free of ``source.*`` and ``tools.*`` imports.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import (
    QAbstractListModel,
    QItemSelection,
    QItemSelectionModel,
    QModelIndex,
    QPersistentModelIndex,
    Qt,
    Signal,
)
from PySide6.QtGui import QBrush, QColor, QShowEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QToolButton,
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

_QUICK_ROLE_CHIPS: tuple[tuple[str, str], ...] = (
    ("all", "All"),
    ("prop", "Props"),
    ("building", "Buildings"),
    ("spawn", "Spawns"),
    ("light", "Lights"),
    ("logical", "Logic"),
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

_DIFF_TAG: dict[str, tuple[str, QColor]] = {
    "deleted": ("DEL", QColor("#f87171")),
    "moved": ("MOV", QColor("#38bdf8")),
    "kv_edited": ("KV", QColor("#fbbf24")),
    "moved_and_kv": ("M+KV", QColor("#67e8f9")),
    "added": ("ADD", QColor("#86efac")),
}

_BRUSH_OVERRIDE = QBrush(QColor("#7dd3fc"))
_BRUSH_ADDED = QBrush(QColor("#86efac"))
_BRUSH_PROC = QBrush(QColor("#a5b4fc"))
_BRUSH_LOGICAL = QBrush(QColor("#c4b5fd"))


def _configure_compact_combo(cb: QComboBox) -> None:
    cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    cb.setMinimumContentsLength(5)
    cb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)


def _format_outliner_label(entry: VmfOutlinerItem) -> str:
    id_part = f"#{entry.hammer_id}" if entry.hammer_id is not None else entry.object_id
    fac_part = f"[{entry.faction}] " if entry.faction else ""
    log_part = "◈ " if entry.is_logical else "• "
    layer_prefix = ""
    if entry.origin_layer == "override":
        layer_prefix = "✎ "
    elif entry.origin_layer == "added":
        layer_prefix = "+ "
    elif entry.origin_layer == "procedural_zone":
        layer_prefix = "❖ "
    return f"{layer_prefix}{log_part}{fac_part}{entry.display_title}  ({id_part})"


def _format_outliner_tooltip(entry: VmfOutlinerItem) -> str:
    id_part = f"#{entry.hammer_id}" if entry.hammer_id is not None else entry.object_id
    tip = (
        f"{entry.classname} · {id_part}\n"
        f"Origin: ({entry.origin[0]:.0f}, {entry.origin[1]:.0f}, {entry.origin[2]:.0f})"
    )
    if entry.model:
        tip += f"\nModel: {entry.model}"
    return tip


class VmfOutlinerListModel(QAbstractListModel):
    """Virtual list model backing ``VmfOutlinerPanel`` with lazy row formatting and O(1) ID lookup."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._items: tuple[VmfOutlinerItem, ...] = ()
        self._row_by_oid: dict[str, int] = {}

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._items)

    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = int(Qt.ItemDataRole.DisplayRole),
    ) -> object:
        if not index.isValid():
            return None
        row = index.row()
        if row < 0 or row >= len(self._items):
            return None
        entry = self._items[row]
        if role == int(Qt.ItemDataRole.DisplayRole):
            return _format_outliner_label(entry)
        if role == int(Qt.ItemDataRole.UserRole):
            return entry.object_id
        if role == int(Qt.ItemDataRole.ForegroundRole):
            if entry.origin_layer == "override":
                return _BRUSH_OVERRIDE
            if entry.origin_layer == "added":
                return _BRUSH_ADDED
            if entry.origin_layer == "procedural_zone":
                return _BRUSH_PROC
            if entry.is_logical:
                return _BRUSH_LOGICAL
            return None
        if role == int(Qt.ItemDataRole.ToolTipRole):
            return _format_outliner_tooltip(entry)
        return None

    def set_items(self, items: tuple[VmfOutlinerItem, ...]) -> None:
        if items == self._items:
            return
        self.beginResetModel()
        self._items = items
        self._row_by_oid = {entry.object_id: idx for idx, entry in enumerate(items)}
        self.endResetModel()

    def clear(self) -> None:
        if not self._items:
            return
        self.set_items(())

    def row_for_id(self, object_id: str) -> int | None:
        return self._row_by_oid.get(object_id)

    def object_id_at(self, row: int) -> str | None:
        if 0 <= row < len(self._items):
            return self._items[row].object_id
        return None

    def item_by_id(self, object_id: str) -> VmfOutlinerItem | None:
        row = self._row_by_oid.get(object_id)
        if row is not None and 0 <= row < len(self._items):
            return self._items[row]
        return None


class _VirtualOutlinerListView(QListView):
    """Virtual ``QListView`` with ``uniformItemSizes=True`` and ``QListWidget`` ``.count()`` parity."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        ensure_fresh: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._ensure_fresh = ensure_fresh
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setAlternatingRowColors(True)
        self.setUniformItemSizes(True)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

    def count(self) -> int:
        if self._ensure_fresh is not None:
            self._ensure_fresh()
        model = self.model()
        return model.rowCount() if model is not None else 0


class VmfOutlinerPanel(QWidget):
    """Searchable VMF Entity Outliner (virtualized QListView + QAbstractListModel) & Overlay Diff / Trash."""

    selection_changed = Signal(object)           # tuple[str, ...]
    focus_object_requested = Signal(str)         # object_id
    focus_position_requested = Signal(float, float, float)  # (x, y, z)
    entity_context_menu_requested = Signal(object)  # QPoint global_pos
    select_same_model_requested = Signal()
    select_same_class_requested = Signal()
    restore_base_requested = Signal(int)         # hammer_id
    delete_added_requested = Signal(str)         # entity_id
    inspect_selected_requested = Signal()
    counts_changed = Signal(int, int)            # (visible_outliner_count, total_diff_count)

    def __init__(self, parent: QWidget | None = None, *, show_tab_bar: bool = True) -> None:
        super().__init__(parent)
        self._backend: VmfOverlaySceneBackend | None = None
        self._selected_ids: tuple[str, ...] = ()
        self._outliner_items: tuple[VmfOutlinerItem, ...] = ()
        self._diff_entries: tuple[VmfOverlayDiffEntry, ...] = ()
        self._syncing_selection = False
        self._syncing_chips = False
        self._total_diff_count = 0
        self._outliner_dirty = False
        self._diff_dirty = False
        self._synced_outliner_key: tuple[object, ...] | None = None
        self._synced_diff_key: tuple[object, ...] | None = None
        self._outliner_model_rebuild_count = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        self.tabs = QTabWidget(self)
        self.tabs.setDocumentMode(True)
        if not show_tab_bar:
            self.tabs.tabBar().hide()
        self.tabs.currentChanged.connect(self._on_subtab_changed)

        # ---- Page 0: Searchable Entity Outliner
        outliner_page = QWidget(self.tabs)
        ol_layout = QVBoxLayout(outliner_page)
        ol_layout.setContentsMargins(0, 2, 0, 0)
        ol_layout.setSpacing(6)

        self.search_edit = QLineEdit(outliner_page)
        self.search_edit.setPlaceholderText("⌕  Search name, classname, model, #id…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._on_outliner_filter_changed)
        ol_layout.addWidget(self.search_edit, 0)

        # Single-click quick role chips
        chip_row = QHBoxLayout()
        chip_row.setContentsMargins(0, 0, 0, 0)
        chip_row.setSpacing(4)
        self._role_chip_group = QButtonGroup(self)
        self._role_chip_group.setExclusive(True)
        self.role_chips: dict[str, QToolButton] = {}
        for role_key, chip_label in _QUICK_ROLE_CHIPS:
            chip = QToolButton(outliner_page)
            chip.setObjectName("studioFilterChip")
            chip.setText(chip_label)
            chip.setCheckable(True)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            chip.clicked.connect(lambda _checked=False, rk=role_key: self._on_role_chip_clicked(rk))
            self._role_chip_group.addButton(chip)
            chip_row.addWidget(chip, 1)
            self.role_chips[role_key] = chip
        self.role_chips["all"].setChecked(True)
        ol_layout.addLayout(chip_row)

        filter_row = QHBoxLayout()
        filter_row.setContentsMargins(0, 0, 0, 0)
        filter_row.setSpacing(5)
        self.role_combo = QComboBox(outliner_page)
        _configure_compact_combo(self.role_combo)
        for key, lbl in _ROLE_OPTIONS:
            self.role_combo.addItem(lbl, key)
        self.role_combo.currentIndexChanged.connect(self._on_role_combo_changed)

        self.faction_combo = QComboBox(outliner_page)
        _configure_compact_combo(self.faction_combo)
        for key, lbl in _FACTION_OPTIONS:
            self.faction_combo.addItem(lbl, key)
        self.faction_combo.currentIndexChanged.connect(self._on_outliner_filter_changed)

        self.layer_combo = QComboBox(outliner_page)
        _configure_compact_combo(self.layer_combo)
        for key, lbl in _LAYER_OPTIONS:
            self.layer_combo.addItem(lbl, key)
        self.layer_combo.currentIndexChanged.connect(self._on_outliner_filter_changed)

        filter_row.addWidget(self.role_combo, 2)
        filter_row.addWidget(self.faction_combo, 1)
        filter_row.addWidget(self.layer_combo, 1)
        ol_layout.addLayout(filter_row)

        self.outliner_count_label = QLabel("0 entities", outliner_page)
        self.outliner_count_label.setObjectName("hintLabel")
        self.outliner_count_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        ol_layout.addWidget(self.outliner_count_label, 0)

        self._outliner_model = VmfOutlinerListModel(outliner_page)
        self.entity_list = _VirtualOutlinerListView(
            outliner_page,
            ensure_fresh=self._ensure_outliner_fresh,
        )
        self.entity_list.setModel(self._outliner_model)
        self.entity_list.setMinimumHeight(240)
        self.entity_list.setMaximumHeight(460)
        self.entity_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.entity_list.customContextMenuRequested.connect(self._on_entity_context_menu)
        self.entity_list.doubleClicked.connect(self._on_outliner_double_clicked)
        sel_model = self.entity_list.selectionModel()
        if sel_model is not None:
            sel_model.selectionChanged.connect(self._on_outliner_selection_changed)
        ol_layout.addWidget(self.entity_list, 1)

        # Sleek selection summary + quick Inspect jump bar
        self.quick_inspect_bar = QFrame(outliner_page)
        self.quick_inspect_bar.setObjectName("outlinerQuickBar")
        self.quick_inspect_bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.quick_inspect_bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        qb_row = QHBoxLayout(self.quick_inspect_bar)
        qb_row.setContentsMargins(8, 5, 6, 5)
        qb_row.setSpacing(6)
        self.quick_inspect_label = QLabel("Nothing selected", self.quick_inspect_bar)
        self.quick_inspect_label.setObjectName("hintLabel")
        self.quick_inspect_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.inspect_selected_btn = QPushButton("Inspect →", self.quick_inspect_bar)
        self.inspect_selected_btn.setObjectName("primaryButton")
        self.inspect_selected_btn.setToolTip("Open the selected entity's Transform, KeyValues & I/O in Inspector.")
        self.inspect_selected_btn.clicked.connect(self.inspect_selected_requested.emit)
        qb_row.addWidget(self.quick_inspect_label, 1)
        qb_row.addWidget(self.inspect_selected_btn, 0)
        self.quick_inspect_bar.setVisible(False)
        ol_layout.addWidget(self.quick_inspect_bar, 0)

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

        # ---- Page 1: Overlay Diff & Deleted Entities (Trash)
        diff_page = QWidget(self.tabs)
        df_layout = QVBoxLayout(diff_page)
        df_layout.setContentsMargins(0, 2, 0, 0)
        df_layout.setSpacing(6)

        diff_top = QHBoxLayout()
        diff_top.setContentsMargins(0, 0, 0, 0)
        diff_top.setSpacing(6)
        self.diff_filter_combo = QComboBox(diff_page)
        _configure_compact_combo(self.diff_filter_combo)
        for key, lbl in _DIFF_FILTER_OPTIONS:
            self.diff_filter_combo.addItem(lbl, key)
        self.diff_filter_combo.currentIndexChanged.connect(self._on_diff_filter_changed)
        self.diff_summary_label = QLabel("No overlay changes", diff_page)
        self.diff_summary_label.setObjectName("hintLabel")
        self.diff_summary_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        diff_top.addWidget(self.diff_filter_combo, 1)
        diff_top.addWidget(self.diff_summary_label, 1)
        df_layout.addLayout(diff_top)

        self.diff_list = QListWidget(diff_page)
        self.diff_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.diff_list.setAlternatingRowColors(True)
        self.diff_list.setUniformItemSizes(True)
        self.diff_list.setMinimumHeight(240)
        self.diff_list.setMaximumHeight(460)
        self.diff_list.currentRowChanged.connect(self._update_diff_buttons)
        self.diff_list.itemDoubleClicked.connect(self._on_diff_double_clicked)
        df_layout.addWidget(self.diff_list, 1)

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

    @property
    def outliner_model(self) -> VmfOutlinerListModel:
        return self._outliner_model

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._flush_active_subtab()

    def set_active_subtab(self, index: int) -> None:
        idx = 1 if int(index) == 1 else 0
        if self.tabs.currentIndex() != idx:
            self.tabs.setCurrentIndex(idx)
        self._flush_active_subtab()

    def current_filter(self) -> VmfOutlinerFilter:
        return VmfOutlinerFilter(
            search_text=self.search_edit.text(),
            role=str(self.role_combo.currentData() or "all"),
            faction=str(self.faction_combo.currentData() or "all"),
            layer=str(self.layer_combo.currentData() or "all"),
        )

    def visible_outliner_items(self) -> tuple[VmfOutlinerItem, ...]:
        self._ensure_outliner_fresh()
        return self._outliner_items

    def visible_diff_entries(self) -> tuple[VmfOverlayDiffEntry, ...]:
        self._ensure_diff_fresh()
        return self._diff_entries

    def _compute_outliner_key(self) -> tuple[object, ...] | None:
        be = self._backend
        if be is None:
            return None
        return (
            id(be),
            int(be.objects.overlay_revision),
            int(getattr(be, "visgroup_revision", 0)),
            self.current_filter(),
        )

    def _compute_diff_key(self) -> tuple[object, ...] | None:
        be = self._backend
        if be is None:
            return None
        return (
            id(be),
            int(be.objects.overlay_revision),
            str(self.diff_filter_combo.currentData() or "all"),
        )

    def _estimate_lightweight_counts(self) -> tuple[int, int]:
        be = self._backend
        if be is None:
            return 0, 0
        ov = be.overlay
        touched_hids = {ov_item.hammer_id for ov_item in ov.entity_overrides}
        diff_cnt = len(touched_hids) + len(ov.added_entities)
        ol_cnt = len(self._outliner_items) if not self._outliner_dirty else len(be.objects.active_objects())
        return ol_cnt, diff_cnt

    def set_scene(
        self,
        backend: VmfOverlaySceneBackend | None,
        *,
        selected_ids: Sequence[str] = (),
    ) -> None:
        self._backend = backend
        self._selected_ids = tuple(selected_ids)
        if backend is None:
            self._outliner_dirty = False
            self._diff_dirty = False
            self._synced_outliner_key = None
            self._synced_diff_key = None
            self._refresh_outliner_list()
            self._refresh_diff_list()
            return

        ol_key = self._compute_outliner_key()
        df_key = self._compute_diff_key()
        ol_changed = ol_key != self._synced_outliner_key
        df_changed = df_key != self._synced_diff_key

        if not ol_changed and not df_changed and not self._outliner_dirty and not self._diff_dirty:
            # Pure selection change on unchanged scene/filter: O(k) selection sync only!
            self._apply_selection_to_list()
            self._update_outliner_buttons()
            return

        if ol_changed:
            self._outliner_dirty = True
        if df_changed:
            self._diff_dirty = True

        if self.isVisible():
            self._flush_active_subtab()
        else:
            # Lazy while hidden (e.g. Inspector subview active): zero model rebuilds!
            ol_cnt, diff_cnt = self._estimate_lightweight_counts()
            self._total_diff_count = diff_cnt
            self._update_outliner_buttons()
            self.counts_changed.emit(ol_cnt, diff_cnt)

    def set_selected_ids(self, selected_ids: Sequence[str]) -> None:
        self._selected_ids = tuple(selected_ids)
        if not self._outliner_dirty:
            self._apply_selection_to_list()
        self._update_outliner_buttons()

    # ------------------------------------------------------------------ Filter chip sync

    def _on_subtab_changed(self, _index: int) -> None:
        self._flush_active_subtab()

    def _flush_active_subtab(self) -> None:
        if self._backend is None:
            return
        if self.tabs.currentIndex() == 1:
            self._ensure_diff_fresh()
        else:
            self._ensure_outliner_fresh()

    def _ensure_outliner_fresh(self) -> None:
        if self._backend is None:
            return
        if self._outliner_dirty or self._compute_outliner_key() != self._synced_outliner_key:
            self._refresh_outliner_list()

    def _ensure_diff_fresh(self) -> None:
        if self._backend is None:
            return
        if self._diff_dirty or self._compute_diff_key() != self._synced_diff_key:
            self._refresh_diff_list()

    def _on_outliner_filter_changed(self) -> None:
        self._outliner_dirty = True
        if self.isVisible() and self.tabs.currentIndex() == 0:
            self._refresh_outliner_list()

    def _on_diff_filter_changed(self) -> None:
        self._diff_dirty = True
        if self.isVisible() and self.tabs.currentIndex() == 1:
            self._refresh_diff_list()

    def _on_role_chip_clicked(self, role_key: str) -> None:
        if self._syncing_chips:
            return
        self._syncing_chips = True
        try:
            idx = self.role_combo.findData(role_key)
            if idx >= 0 and self.role_combo.currentIndex() != idx:
                self.role_combo.setCurrentIndex(idx)
        finally:
            self._syncing_chips = False
        self._on_outliner_filter_changed()

    def _on_role_combo_changed(self) -> None:
        if not self._syncing_chips:
            self._syncing_chips = True
            try:
                cur_key = str(self.role_combo.currentData() or "all")
                matched = self.role_chips.get(cur_key)
                self._role_chip_group.setExclusive(False)
                for _rk, btn in self.role_chips.items():
                    btn.setChecked(btn is matched)
                self._role_chip_group.setExclusive(True)
            finally:
                self._syncing_chips = False
        self._on_outliner_filter_changed()

    # ------------------------------------------------------------------ Refresh helpers

    def _refresh_outliner_list(self) -> None:
        if self._backend is None:
            self._outliner_items = ()
            self._outliner_dirty = False
            self._synced_outliner_key = None
            self._outliner_model.clear()
            self.outliner_count_label.setText("No VMF scene loaded.")
            self.tabs.setTabText(0, "Outliner (0)")
            self._update_outliner_buttons()
            self.counts_changed.emit(0, self._total_diff_count)
            return

        ol_key = self._compute_outliner_key()
        items = query_vmf_entities(self._backend, self.current_filter())
        total_active = len(self._backend.objects.active_objects())
        self._outliner_items = items
        self._outliner_dirty = False
        self._synced_outliner_key = ol_key
        self._outliner_model_rebuild_count += 1

        self._syncing_selection = True
        try:
            self._outliner_model.set_items(items)
            self._apply_selection_to_list()
        finally:
            self._syncing_selection = False

        if self._diff_dirty:
            _, self._total_diff_count = self._estimate_lightweight_counts()
        self.outliner_count_label.setText(f"Showing {len(items):,} of {total_active:,} active entities")
        self.tabs.setTabText(0, f"Outliner ({len(items)})")
        self._update_outliner_buttons()
        self.counts_changed.emit(len(items), self._total_diff_count)

    def _apply_selection_to_list(self) -> None:
        sel_model = self.entity_list.selectionModel()
        if sel_model is None:
            return
        prev_syncing = self._syncing_selection
        self._syncing_selection = True
        try:
            if not self._selected_ids:
                sel_model.clearSelection()
                return
            rows = sorted(
                row
                for oid in self._selected_ids
                if (row := self._outliner_model.row_for_id(oid)) is not None
            )
            if not rows:
                sel_model.clearSelection()
                return
            qsel = QItemSelection()
            start = prev = rows[0]
            for r in rows[1:]:
                if r == prev + 1:
                    prev = r
                else:
                    qsel.select(self._outliner_model.index(start, 0), self._outliner_model.index(prev, 0))
                    start = prev = r
            qsel.select(self._outliner_model.index(start, 0), self._outliner_model.index(prev, 0))
            sel_model.select(qsel, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        finally:
            self._syncing_selection = prev_syncing

    def _refresh_diff_list(self) -> None:
        if self._backend is None:
            self._diff_entries = ()
            self._total_diff_count = 0
            self._diff_dirty = False
            self._synced_diff_key = None
            self.diff_list.clear()
            self.diff_summary_label.setText("No overlay changes")
            self.tabs.setTabText(1, "Diff & Trash (0)")
            self._update_diff_buttons()
            self.counts_changed.emit(len(self._outliner_items), 0)
            return

        df_key = self._compute_diff_key()
        all_diff = compute_vmf_overlay_diff(self._backend)
        self._total_diff_count = len(all_diff)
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
        self._diff_dirty = False
        self._synced_diff_key = df_key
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
        ol_cnt = len(self._outliner_items) if not self._outliner_dirty else len(self._backend.objects.active_objects())
        self.counts_changed.emit(ol_cnt, self._total_diff_count)

    # ------------------------------------------------------------------ Interaction handlers

    def _update_outliner_buttons(self) -> None:
        has_sel = bool(self._selected_ids) and self._backend is not None
        self.same_model_btn.setEnabled(has_sel)
        self.same_class_btn.setEnabled(has_sel)
        self.focus_btn.setEnabled(has_sel)
        if has_sel:
            n = len(self._selected_ids)
            if n == 1:
                oid = self._selected_ids[0]
                match = self._outliner_model.item_by_id(oid) if not self._outliner_dirty else None
                if match is not None:
                    lbl = match.display_title
                elif self._backend is not None:
                    obj = self._backend.objects.get(oid)
                    lbl = (obj.label or obj.classname) if obj is not None else oid
                else:
                    lbl = oid
                self.quick_inspect_label.setText(f"<b style='color:#e6ecf5;'>{lbl}</b>")
            else:
                self.quick_inspect_label.setText(f"<b style='color:#e6ecf5;'>{n} entities selected</b>")
            self.quick_inspect_bar.setVisible(True)
        else:
            self.quick_inspect_bar.setVisible(False)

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

    def _on_outliner_selection_changed(self, *_args: object) -> None:
        if self._syncing_selection:
            return
        sel_model = self.entity_list.selectionModel()
        if sel_model is None:
            return
        ids = tuple(
            oid
            for idx in sel_model.selectedRows(0)
            if (oid := self._outliner_model.object_id_at(idx.row())) is not None
        )
        self._selected_ids = ids
        self._update_outliner_buttons()
        self.selection_changed.emit(ids)

    def _on_outliner_double_clicked(self, index: QModelIndex) -> None:
        if not index.isValid():
            return
        oid = self._outliner_model.object_id_at(index.row())
        if oid:
            self.focus_object_requested.emit(oid)

    def _on_entity_context_menu(self, pos) -> None:
        idx = self.entity_list.indexAt(pos)
        sel_model = self.entity_list.selectionModel()
        if idx.isValid() and sel_model is not None and not sel_model.isSelected(idx):
            sel_model.select(idx, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        self.entity_context_menu_requested.emit(self.entity_list.viewport().mapToGlobal(pos))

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


__all__ = ["VmfOutlinerListModel", "VmfOutlinerPanel"]
