"""Compact, collapsible per-map Allowed Spawn Models selector for generator props.

Pure Qt + ``core.layout`` (zero ``source.*`` imports); receives the active biome's
``{kind_id: ((model_id, friendly_label), ...)}`` catalog options from
:meth:`ui.project_controller.ProjectController.spawn_model_options_for_state`.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.layout import ALLOWED_SPAWN_PROP_KINDS, AllowedSpawnModels


SPAWN_GROUPS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("rocks", "Rocks", ("cliff_rock", "rock_large", "rock_medium")),
    ("trees", "Trees", ("tree", "tree_small")),
    ("bushes", "Bushes", ("bush",)),
)

SUBKIND_TITLES: dict[str, str] = {
    "cliff_rock": "Cliff Rocks",
    "rock_large": "Large Boulders",
    "rock_medium": "Small Boulders",
    "tree": "Large Trees",
    "tree_small": "Small Trees",
    "bush": "Bushes & Ferns",
}


def _checked_set_for_kind(
    allowed: AllowedSpawnModels,
    kind_id: str,
    options: tuple[tuple[str, str], ...],
) -> set[str]:
    entries = allowed.models_for_kind(kind_id)
    if entries is None:
        return {mid for mid, _label in options}
    return set(entries)


def summarize_allowed_spawn_models(
    allowed: AllowedSpawnModels,
    options: dict[str, tuple[tuple[str, str], ...]],
) -> str:
    """Return a concise single-line summary for the collapsed header button."""

    if allowed.is_default():
        return "All default"
    changed_groups: list[tuple[str, int, int]] = []
    for _gkey, gtitle, kinds in SPAWN_GROUPS:
        if not any(allowed.models_for_kind(k) is not None for k in kinds):
            continue
        total = 0
        enabled = 0
        for k in kinds:
            opts = options.get(k, ())
            total += len(opts)
            checked = _checked_set_for_kind(allowed, k, opts)
            enabled += sum(1 for mid, _lbl in opts if mid in checked)
        changed_groups.append((gtitle, enabled, total))
    if not changed_groups:
        return "All default"
    if len(changed_groups) == 1:
        gtitle, enabled, total = changed_groups[0]
        if enabled == 0:
            return f"{gtitle}: Off"
        return f"{gtitle}: {enabled}/{total}"
    return f"{len(changed_groups)}/3 groups filtered"


class AllowedSpawnModelsWidget(QWidget):
    """Collapsible, compact checkbox selector for per-map procedural prop spawn models."""

    allowed_models_changed = Signal(object)  # AllowedSpawnModels

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._allowed: AllowedSpawnModels = AllowedSpawnModels()
        self._options: dict[str, tuple[tuple[str, str], ...]] = {k: () for k in ALLOWED_SPAWN_PROP_KINDS}
        self._expanded: bool = False
        self._active_group: str = "rocks"
        self._syncing: bool = False
        self._checkboxes: dict[str, dict[str, QCheckBox]] = {k: {} for k in ALLOWED_SPAWN_PROP_KINDS}
        self._kind_containers: dict[str, QVBoxLayout] = {}
        self._kind_all_buttons: dict[str, QPushButton] = {}
        self._kind_none_buttons: dict[str, QPushButton] = {}
        self._group_tab_buttons: dict[str, QPushButton] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 2, 0, 0)
        outer.setSpacing(4)

        self.toggle_button = QPushButton(self)
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(False)
        self.toggle_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.toggle_button.setStyleSheet("QPushButton { text-align: left; padding: 4px 8px; }")
        self.toggle_button.setToolTip(
            "Choose exactly which prop models the generator may spawn on this map "
            "(e.g. Cliff Rocks only without Boulders). Non-destructive: terrain and manual props stay intact."
        )
        self.toggle_button.toggled.connect(self.set_expanded)
        outer.addWidget(self.toggle_button)

        self.body_frame = QFrame(self)
        self.body_frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.body_frame.setVisible(False)
        body_layout = QVBoxLayout(self.body_frame)
        body_layout.setContentsMargins(8, 6, 8, 6)
        body_layout.setSpacing(6)

        # Compact group switcher row: Rocks | Trees | Bushes
        tabs_row = QHBoxLayout()
        tabs_row.setContentsMargins(0, 0, 0, 0)
        tabs_row.setSpacing(4)
        for idx, (gkey, gtitle, _kinds) in enumerate(SPAWN_GROUPS):
            btn = QPushButton(gtitle, self.body_frame)
            btn.setCheckable(True)
            btn.setChecked(idx == 0)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.clicked.connect(lambda _checked=False, k=gkey: self.set_active_group(k))
            self._group_tab_buttons[gkey] = btn
            tabs_row.addWidget(btn)
        body_layout.addLayout(tabs_row)

        # Quick group-wide All / None / Reset row
        actions_row = QHBoxLayout()
        actions_row.setContentsMargins(0, 0, 0, 0)
        actions_row.setSpacing(4)
        self.group_all_button = QPushButton("All", self.body_frame)
        self.group_all_button.setToolTip("Enable every model in the active category.")
        self.group_all_button.clicked.connect(lambda: self.set_group_all(self._active_group, True))
        self.group_none_button = QPushButton("None", self.body_frame)
        self.group_none_button.setToolTip("Disable all generated props in the active category (spawns 0).")
        self.group_none_button.clicked.connect(lambda: self.set_group_all(self._active_group, False))
        self.reset_all_button = QPushButton("Reset", self.body_frame)
        self.reset_all_button.setToolTip("Restore biome defaults across Rocks, Trees, and Bushes.")
        self.reset_all_button.clicked.connect(self.reset_all)
        for btn in (self.group_all_button, self.group_none_button, self.reset_all_button):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            actions_row.addWidget(btn)
        actions_row.addStretch(1)
        body_layout.addLayout(actions_row)

        # Stacked per-group pages so only the active category's checkboxes take vertical space
        self._stack = QStackedWidget(self.body_frame)
        self._group_page_index: dict[str, int] = {}
        for gkey, _gtitle, kinds in SPAWN_GROUPS:
            page = QWidget(self._stack)
            page_layout = QVBoxLayout(page)
            page_layout.setContentsMargins(0, 2, 0, 2)
            page_layout.setSpacing(6)
            for kind_id in kinds:
                hdr_row = QHBoxLayout()
                hdr_row.setContentsMargins(0, 0, 0, 0)
                hdr_row.setSpacing(4)
                lbl = QLabel(SUBKIND_TITLES[kind_id], page)
                lbl.setStyleSheet("font-weight: 600;")
                hdr_row.addWidget(lbl, 1)
                k_all = QPushButton("All", page)
                k_none = QPushButton("None", page)
                for b in (k_all, k_none):
                    b.setFlat(True)
                    b.setCursor(Qt.CursorShape.PointingHandCursor)
                    b.setStyleSheet("QPushButton { padding: 1px 5px; font-size: 11px; }")
                k_all.setToolTip(f"Enable all {SUBKIND_TITLES[kind_id]}.")
                k_none.setToolTip(f"Disable all {SUBKIND_TITLES[kind_id]} (spawns 0).")
                k_all.clicked.connect(lambda _c=False, k=kind_id: self.set_kind_all(k, True))
                k_none.clicked.connect(lambda _c=False, k=kind_id: self.set_kind_all(k, False))
                self._kind_all_buttons[kind_id] = k_all
                self._kind_none_buttons[kind_id] = k_none
                hdr_row.addWidget(k_all, 0)
                hdr_row.addWidget(k_none, 0)
                page_layout.addLayout(hdr_row)

                box_col = QVBoxLayout()
                box_col.setContentsMargins(8, 0, 0, 0)
                box_col.setSpacing(2)
                page_layout.addLayout(box_col)
                self._kind_containers[kind_id] = box_col
            page_layout.addStretch(1)
            self._group_page_index[gkey] = self._stack.addWidget(page)
        body_layout.addWidget(self._stack)

        hint = QLabel("Affects generated props only — terrain & manual props stay intact.", self.body_frame)
        hint.setObjectName("hintLabel")
        hint.setWordWrap(True)
        body_layout.addWidget(hint)

        outer.addWidget(self.body_frame)
        self._update_header_and_tabs()

    # ------------------------------------------------------------------ public API
    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        flag = bool(expanded)
        self._expanded = flag
        self.body_frame.setVisible(flag)
        if self.toggle_button.isChecked() != flag:
            self.toggle_button.blockSignals(True)
            self.toggle_button.setChecked(flag)
            self.toggle_button.blockSignals(False)
        self._update_header_and_tabs()

    def set_active_group(self, group_key: str) -> None:
        if group_key not in self._group_page_index:
            return
        self._active_group = group_key
        self._stack.setCurrentIndex(self._group_page_index[group_key])
        for gkey, btn in self._group_tab_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(gkey == group_key)
            btn.blockSignals(False)

    def checkbox_for(self, kind_id: str, model_id: str) -> QCheckBox | None:
        return self._checkboxes.get(kind_id, {}).get(model_id)

    def set_state(
        self,
        allowed: AllowedSpawnModels,
        options: dict[str, tuple[tuple[str, str], ...]],
    ) -> None:
        """Synchronize displayed checkboxes with ``allowed`` and active biome ``options``."""

        merged_options: dict[str, tuple[tuple[str, str], ...]] = {}
        for kind_id in ALLOWED_SPAWN_PROP_KINDS:
            base_opts = list(options.get(kind_id, ()))
            known = {mid for mid, _lbl in base_opts}
            extra_saved = allowed.models_for_kind(kind_id)
            if extra_saved:
                for mid in extra_saved:
                    if mid not in known:
                        known.add(mid)
                        stem = mid.rsplit("/", 1)[-1].replace("_", " ").title()
                        base_opts.append((mid, stem))
            merged_options[kind_id] = tuple(base_opts)

        options_changed = merged_options != self._options
        self._allowed = allowed
        self._options = merged_options

        self._syncing = True
        try:
            if options_changed:
                self._rebuild_checkboxes()
            for kind_id in ALLOWED_SPAWN_PROP_KINDS:
                checked = _checked_set_for_kind(self._allowed, kind_id, self._options[kind_id])
                for mid, cb in self._checkboxes[kind_id].items():
                    cb.setChecked(mid in checked)
            self._update_header_and_tabs()
        finally:
            self._syncing = False

    def current_allowed_models(self) -> AllowedSpawnModels:
        """Build an :class:`AllowedSpawnModels` snapshot from current checkbox states."""

        kwargs: dict[str, tuple[str, ...] | None] = {}
        for kind_id in ALLOWED_SPAWN_PROP_KINDS:
            opts = self._options.get(kind_id, ())
            boxes = self._checkboxes.get(kind_id, {})
            if not opts:
                kwargs[kind_id] = self._allowed.models_for_kind(kind_id)
                continue
            checked_ids = tuple(mid for mid, _lbl in opts if boxes.get(mid) is not None and boxes[mid].isChecked())
            if len(checked_ids) == len(opts):
                kwargs[kind_id] = None
            else:
                kwargs[kind_id] = checked_ids
        return AllowedSpawnModels(**kwargs)

    def set_kind_all(self, kind_id: str, enabled: bool) -> None:
        if kind_id not in self._checkboxes:
            return
        self._syncing = True
        try:
            for cb in self._checkboxes[kind_id].values():
                cb.setChecked(bool(enabled))
        finally:
            self._syncing = False
        self._commit_from_checkboxes()

    def set_group_all(self, group_key: str, enabled: bool) -> None:
        kinds = next((ks for gk, _gt, ks in SPAWN_GROUPS if gk == group_key), ())
        if not kinds:
            return
        self._syncing = True
        try:
            for kind_id in kinds:
                for cb in self._checkboxes[kind_id].values():
                    cb.setChecked(bool(enabled))
        finally:
            self._syncing = False
        self._commit_from_checkboxes()

    def reset_all(self) -> None:
        if self._allowed.is_default():
            return
        self._syncing = True
        try:
            for kind_id in ALLOWED_SPAWN_PROP_KINDS:
                for cb in self._checkboxes[kind_id].values():
                    cb.setChecked(True)
        finally:
            self._syncing = False
        self._allowed = AllowedSpawnModels()
        self._update_header_and_tabs()
        self.allowed_models_changed.emit(self._allowed)

    # ------------------------------------------------------------------ internals
    def _rebuild_checkboxes(self) -> None:
        for kind_id in ALLOWED_SPAWN_PROP_KINDS:
            layout = self._kind_containers[kind_id]
            while layout.count():
                item = layout.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.deleteLater()
            self._checkboxes[kind_id] = {}
            for mid, label in self._options[kind_id]:
                cb = QCheckBox(label, self.body_frame)
                cb.setToolTip(f"{label}\nID: {mid}")
                cb.toggled.connect(self._on_checkbox_toggled)
                layout.addWidget(cb)
                self._checkboxes[kind_id][mid] = cb

    def _on_checkbox_toggled(self, _checked: bool) -> None:
        if self._syncing:
            return
        self._commit_from_checkboxes()

    def _commit_from_checkboxes(self) -> None:
        updated = self.current_allowed_models()
        if updated == self._allowed:
            return
        self._allowed = updated
        self._update_header_and_tabs()
        self.allowed_models_changed.emit(updated)

    def _update_header_and_tabs(self) -> None:
        arrow = "▾" if self._expanded else "▸"
        summary = summarize_allowed_spawn_models(self._allowed, self._options)
        self.toggle_button.setText(f"{arrow} Allowed Spawn Models  ·  {summary}")
        self.reset_all_button.setEnabled(not self._allowed.is_default())
        for gkey, gtitle, kinds in SPAWN_GROUPS:
            btn = self._group_tab_buttons[gkey]
            total = sum(len(self._options.get(k, ())) for k in kinds)
            enabled = sum(
                sum(1 for mid, _lbl in self._options.get(k, ()) if mid in _checked_set_for_kind(self._allowed, k, self._options.get(k, ())))
                for k in kinds
            )
            if total > 0 and enabled < total:
                suffix = " (Off)" if enabled == 0 else f" ({enabled}/{total})"
            else:
                suffix = ""
            btn.setText(f"{gtitle}{suffix}")


__all__ = [
    "AllowedSpawnModelsWidget",
    "SPAWN_GROUPS",
    "SUBKIND_TITLES",
    "summarize_allowed_spawn_models",
]
