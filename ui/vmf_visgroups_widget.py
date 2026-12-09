"""Hierarchical Base-VMF Hammer Visgroups tree widget for 2D/3D viewport filtering (VMF 6a).

Zero ``source.*`` or ``tools.*`` imports. Operates strictly on pure-core
:class:`core.scene.VmfBaseVisgroupIndex` DTOs; toggling or isolating visgroups is view-only
and never modifies the original base VMF or exported Hammer visgroups.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.scene import VmfBaseVisgroupIndex, VmfVisgroupNode

_ROLE_VG_ID = int(Qt.ItemDataRole.UserRole) + 1


def _color_swatch_icon(rgb: tuple[int, int, int]) -> QIcon:
    pm = QPixmap(12, 12)
    pm.fill(QColor(int(rgb[0]), int(rgb[1]), int(rgb[2])))
    return QIcon(pm)


class VmfVisgroupsWidget(QWidget):
    """Compact hierarchical visgroup visibility & isolation widget for ``VmfInspectorPanel``."""

    # Emits (hidden_ids: frozenset[int], isolated_id: int | None)
    visgroup_filter_changed = Signal(object, object)
    visgroups_reset_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._index: VmfBaseVisgroupIndex | None = None
        self._hidden_ids: frozenset[int] = frozenset()
        self._isolated_id: int | None = None
        self._updating: bool = False
        self._items_by_id: dict[int, QTreeWidgetItem] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        self.status_label = QLabel("No base VMF visgroups.", self)
        self.status_label.setObjectName("hintLabel")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        self.tree = QTreeWidget(self)
        self.tree.setHeaderHidden(True)
        self.tree.setMinimumHeight(92)
        self.tree.setMaximumHeight(168)
        self.tree.setIndentation(14)
        self.tree.itemChanged.connect(self._on_item_changed)
        self.tree.currentItemChanged.connect(lambda _cur, _prev: self._update_buttons())
        root.addWidget(self.tree)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)
        self.isolate_btn = QPushButton("Isolate", self)
        self.isolate_btn.setCheckable(True)
        self.isolate_btn.setToolTip(
            "Show only solids & entities belonging to the selected visgroup (and its child groups)."
        )
        self.isolate_btn.clicked.connect(self._on_isolate_clicked)
        self.show_all_btn = QPushButton("Show All", self)
        self.show_all_btn.setToolTip("Clear visgroup isolation and show all base-VMF visgroups.")
        self.show_all_btn.clicked.connect(self._on_show_all_clicked)
        btn_row.addWidget(self.isolate_btn, 1)
        btn_row.addWidget(self.show_all_btn, 1)
        root.addLayout(btn_row)
        self._update_buttons()

    def set_visgroups(
        self,
        index: VmfBaseVisgroupIndex | None,
        *,
        hidden_ids: frozenset[int] = frozenset(),
        isolated_id: int | None = None,
    ) -> None:
        self._hidden_ids = frozenset(int(v) for v in hidden_ids)
        self._isolated_id = int(isolated_id) if isolated_id is not None else None
        rebuild_tree = index != self._index
        self._index = index

        self._updating = True
        try:
            if rebuild_tree:
                self.tree.clear()
                self._items_by_id.clear()
                if index is not None and not index.is_empty:
                    by_id = index.nodes_by_id()

                    def _add_node(node: VmfVisgroupNode, parent_item: QTreeWidgetItem | None) -> None:
                        tot_sol, tot_ent = index.subtree_counts(node.visgroup_id)
                        label = f"{node.name} ({tot_sol}S / {tot_ent}E)"
                        item = (
                            QTreeWidgetItem(self.tree, [label])
                            if parent_item is None
                            else QTreeWidgetItem(parent_item, [label])
                        )
                        item.setData(0, _ROLE_VG_ID, int(node.visgroup_id))
                        item.setIcon(0, _color_swatch_icon(node.color_rgb))
                        item.setFlags(
                            item.flags()
                            | Qt.ItemFlag.ItemIsUserCheckable
                            | Qt.ItemFlag.ItemIsSelectable
                            | Qt.ItemFlag.ItemIsEnabled
                        )
                        self._items_by_id[node.visgroup_id] = item
                        for cid in node.child_ids:
                            ch = by_id.get(cid)
                            if ch is not None and cid not in self._items_by_id:
                                _add_node(ch, item)

                    for root_id in index.root_ids:
                        rnode = by_id.get(root_id)
                        if rnode is not None:
                            _add_node(rnode, None)
                    self.tree.expandAll()

            # Sync check states from hidden_ids
            for vid, item in self._items_by_id.items():
                checked = Qt.CheckState.Unchecked if vid in self._hidden_ids else Qt.CheckState.Checked
                if item.checkState(0) != checked:
                    item.setCheckState(0, checked)
        finally:
            self._updating = False

        self._update_status_and_buttons()

    def selected_visgroup_id(self) -> int | None:
        cur = self.tree.currentItem()
        if cur is None:
            return None
        val = cur.data(0, _ROLE_VG_ID)
        return int(val) if val is not None else None

    def _update_status_and_buttons(self) -> None:
        if self._index is None or self._index.is_empty:
            self.status_label.setText("No Hammer visgroups in base VMF.")
            self.tree.setEnabled(False)
        else:
            self.tree.setEnabled(True)
            total = len(self._index.nodes)
            if self._isolated_id is not None:
                node = self._index.nodes_by_id().get(self._isolated_id)
                name = node.name if node is not None else f"#{self._isolated_id}"
                self.status_label.setText(f"Isolated: {name} (view-only · export unchanged)")
            elif self._hidden_ids:
                self.status_label.setText(f"{len(self._hidden_ids)} of {total} visgroup(s) hidden (view-only)")
            else:
                self.status_label.setText(f"{total} base visgroup(s) · all visible")
        self._update_buttons()

    def _update_buttons(self) -> None:
        has_vgs = self._index is not None and not self._index.is_empty
        sel_id = self.selected_visgroup_id()
        self.isolate_btn.setEnabled(has_vgs and (sel_id is not None or self._isolated_id is not None))
        is_iso = self._isolated_id is not None
        self.isolate_btn.blockSignals(True)
        self.isolate_btn.setChecked(is_iso)
        self.isolate_btn.setText("Un-Isolate" if is_iso else "Isolate")
        self.isolate_btn.blockSignals(False)
        self.show_all_btn.setEnabled(has_vgs and (bool(self._hidden_ids) or is_iso))

    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._updating or column != 0 or self._index is None:
            return
        vid = item.data(0, _ROLE_VG_ID)
        if vid is None:
            return
        cur_hidden = set(self._hidden_ids)
        if item.checkState(0) == Qt.CheckState.Unchecked:
            cur_hidden.add(int(vid))
        else:
            cur_hidden.discard(int(vid))
        self._hidden_ids = frozenset(cur_hidden)
        self._update_status_and_buttons()
        self.visgroup_filter_changed.emit(self._hidden_ids, self._isolated_id)

    def _on_isolate_clicked(self) -> None:
        if self._index is None or self._index.is_empty:
            return
        sel = self.selected_visgroup_id()
        if self._isolated_id is not None and (sel is None or sel == self._isolated_id):
            self._isolated_id = None
        elif sel is not None:
            self._isolated_id = sel
        else:
            self._isolated_id = None
        self._update_status_and_buttons()
        self.visgroup_filter_changed.emit(self._hidden_ids, self._isolated_id)

    def _on_show_all_clicked(self) -> None:
        if self._index is None or self._index.is_empty:
            return
        self._hidden_ids = frozenset()
        self._isolated_id = None
        self.set_visgroups(self._index, hidden_ids=frozenset(), isolated_id=None)
        self.visgroups_reset_requested.emit()


__all__ = ["VmfVisgroupsWidget"]
