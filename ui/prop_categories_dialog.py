"""Unified 3D Prop Models dialog for configuring per-map allowed spawn models across all 6 categories.

Combines per-model checkboxes, quick Rock presets (Cliff Rocks Only / Boulders Only / All Rocks),
custom VPK static-prop addition, and a live asynchronous 3D turntable preview (:class:`PropModelPreview3DWidget`)
in one clean dialog for all 6 procedural prop categories:
- Cliff Rocks (``cliff_rock``)
- Large Boulders (``rock_large``)
- Small Boulders (``rock_medium``)
- Large Trees (``tree``)
- Small Trees (``tree_small``)
- Bushes (``bush``)

Works identically before generating terrain on a brand-new project and after loading an existing map,
without invalidating terrain, routes, zones, or manually placed props.
Banned broken models and ``rockcliff_cluster*`` skin 0 remain strictly blocked.
"""

from __future__ import annotations

from dataclasses import dataclass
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

from core.layout import (
    ALLOWED_SPAWN_PROP_KINDS,
    PROP_CATEGORY_KEYS,
    AllowedSpawnModels,
    PropCategoryModels,
)
from core.source_paths import normalize_model_path
from source.prop_catalog import (
    AuditedPropEntry,
    audited_prop_catalog_entries,
    default_rockcliff_skin_for_ecology,
    friendly_prop_model_label,
    is_banned_prop_model,
    resolve_prop_model_by_id,
    spawn_model_catalog_for_ecology,
)

from .prop_picker_dialog import PropModelPreview3DWidget, PropPickerDialog
from .vpk_asset_worker import (
    VpkModelPreviewRequest,
    VpkModelPreviewResult,
    VpkModelPreviewWorker,
)

PROP_SPAWN_CATEGORIES: tuple[str, ...] = ALLOWED_SPAWN_PROP_KINDS
ROCK_CATEGORIES: tuple[str, ...] = ("cliff_rock", "rock_large", "rock_medium")

PROP_CATEGORY_META: dict[str, tuple[str, str]] = {
    "cliff_rock": ("Cliff Rocks", "Steep cliff-wall & cliff-foot rock slabs."),
    "rock_large": ("Large Boulders", "Large rounded boulders at wall feet & talus clusters."),
    "rock_medium": ("Small Boulders", "Medium scree & wall-foot scatter boulders."),
    "tree": ("Large Trees", "Tall canopy trees & primary woodland anchors."),
    "tree_small": ("Small Trees", "Mid-height understory conifers, poplars & palms."),
    "bush": ("Bushes", "Non-solid shrubs, ferns & ground undergrowth."),
}


@dataclass
class _CategoryModelItem:
    model_id: str
    label: str
    checked: bool
    is_default: bool


def summarize_prop_category_models(models: PropCategoryModels) -> str:
    """Short human-readable summary for legacy 5-category ``PropCategoryModels``."""

    custom_count = sum(1 for key in PROP_CATEGORY_KEYS if getattr(models, key))
    if custom_count == 0:
        return "Biome defaults"
    if custom_count == 1:
        active = next(key for key in PROP_CATEGORY_KEYS if getattr(models, key))
        count = len(getattr(models, active))
        return f"{PROP_CATEGORY_META[active][0]}: {count} custom"
    return f"{custom_count}/5 categories custom"


def summarize_prop_spawn_settings(
    allowed: AllowedSpawnModels,
    category_models: PropCategoryModels | None = None,
    options: dict[str, tuple[tuple[str, str], ...]] | None = None,
) -> str:
    """Short human-readable summary for the single ``Prop Models…`` inspector button."""

    if allowed.is_default():
        if category_models is not None and not category_models.is_empty():
            return summarize_prop_category_models(category_models)
        return "Biome defaults"

    foliage_default = all(allowed.models_for_kind(k) is None for k in ("tree", "tree_small", "bush"))
    if foliage_default:
        cliff_off = allowed.is_kind_disabled("cliff_rock")
        large_off = allowed.is_kind_disabled("rock_large")
        med_off = allowed.is_kind_disabled("rock_medium")
        if cliff_off and large_off and med_off:
            return "Rocks: Off"
        if large_off and med_off and not cliff_off:
            cliff_list = allowed.models_for_kind("cliff_rock")
            if cliff_list is None:
                return "Cliff rocks only"
            cliff_opts = (options or {}).get("cliff_rock", ())
            if cliff_opts and set(cliff_list) <= {mid for mid, _lbl in cliff_opts}:
                return f"Cliff rocks only ({len(cliff_list)}/{len(cliff_opts)})"
            return f"Cliff rocks only ({len(cliff_list)})"
        if cliff_off and allowed.models_for_kind("rock_large") is None and allowed.models_for_kind("rock_medium") is None:
            return "Boulders only"

    changed = [k for k in PROP_SPAWN_CATEGORIES if allowed.models_for_kind(k) is not None]
    if not changed:
        return "Biome defaults"
    if len(changed) == 1:
        key = changed[0]
        title = PROP_CATEGORY_META[key][0]
        entries = allowed.models_for_kind(key) or ()
        if not entries:
            return f"{title}: Off"
        opts = (options or {}).get(key, ())
        if opts and set(entries) <= {mid for mid, _lbl in opts}:
            return f"{title}: {len(entries)}/{len(opts)}"
        return f"{title}: {len(entries)} active"
    return f"{len(changed)}/{len(PROP_SPAWN_CATEGORIES)} categories filtered"


class PropCategoriesDialog(QDialog):
    """Unified 6-category allowed spawn models dialog with checkboxes and live 3D preview."""

    def __init__(
        self,
        models: PropCategoryModels | AllowedSpawnModels | None = None,
        *,
        allowed_models: AllowedSpawnModels | None = None,
        ecology: str = "temperate_canyon",
        game_dir: str | Path | None = None,
        entries: tuple[AuditedPropEntry, ...] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Prop Models — Allowed Spawn Models")
        self.resize(920, 560)

        if isinstance(models, AllowedSpawnModels):
            legacy_cat = PropCategoryModels()
            active_allowed = models
        else:
            legacy_cat = models if isinstance(models, PropCategoryModels) else PropCategoryModels()
            active_allowed = allowed_models if isinstance(allowed_models, AllowedSpawnModels) else AllowedSpawnModels()

        self._ecology = str(ecology or "temperate_canyon")
        self._game_dir = Path(game_dir) if game_dir is not None else None
        self._entries = entries if entries is not None else audited_prop_catalog_entries()
        self._entries_by_id: dict[str, AuditedPropEntry] = {}
        self._entries_by_path: dict[str, AuditedPropEntry] = {}
        for entry in self._entries:
            self._entries_by_id.setdefault(entry.model_id.lower(), entry)
            self._entries_by_path.setdefault(entry.model_path.lower(), entry)

        self._default_catalog = spawn_model_catalog_for_ecology(self._ecology)
        self._default_ids: dict[str, tuple[str, ...]] = {
            key: tuple(mid for mid, _lbl in self._default_catalog.get(key, ()))
            for key in PROP_SPAWN_CATEGORIES
        }
        self._items: dict[str, list[_CategoryModelItem]] = self._build_initial_items(active_allowed, legacy_cat)
        self._active_category: str = PROP_SPAWN_CATEGORIES[0]
        self._syncing_list: bool = False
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
            f"Choose which verified Empires 3D prop models may spawn on this map "
            f"(active biome: <b>{self._ecology}</b>). Uncheck individual models or an entire category "
            f"to prevent them from spawning — terrain, routes, zones, and manual props stay intact.",
            self,
        )
        intro.setWordWrap(True)
        intro.setObjectName("hintLabel")
        outer.addWidget(intro)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)

        # Left column: 6 distinct categories + quick rock presets
        left = QWidget(splitter)
        left_l = QVBoxLayout(left)
        left_l.setContentsMargins(0, 0, 4, 0)
        left_l.setSpacing(5)
        cat_lbl = QLabel("Categories", left)
        cat_lbl.setObjectName("inspectorFieldLabel")
        left_l.addWidget(cat_lbl)
        self.category_list = QListWidget(left)
        self.category_list.setSpacing(2)
        for key in PROP_SPAWN_CATEGORIES:
            item = QListWidgetItem(PROP_CATEGORY_META[key][0])
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setToolTip(PROP_CATEGORY_META[key][1])
            self.category_list.addItem(item)
        left_l.addWidget(self.category_list, 1)

        preset_lbl = QLabel("Quick Rock Presets", left)
        preset_lbl.setObjectName("inspectorFieldLabel")
        left_l.addWidget(preset_lbl)
        self.cliff_rocks_only_button = QPushButton("Cliff Rocks Only", left)
        self.cliff_rocks_only_button.setToolTip(
            "Enable genuine Cliff Rocks for this biome and disable all Large & Small Boulders."
        )
        self.boulders_only_button = QPushButton("Boulders Only", left)
        self.boulders_only_button.setToolTip(
            "Enable Large & Small Boulders and disable Cliff Rocks."
        )
        self.all_rocks_button = QPushButton("All Default Rocks", left)
        self.all_rocks_button.setToolTip(
            "Restore default Cliff Rocks, Large Boulders, and Small Boulders for this biome."
        )
        preset_row = QHBoxLayout()
        preset_row.setContentsMargins(0, 0, 0, 0)
        preset_row.setSpacing(4)
        preset_row.addWidget(self.cliff_rocks_only_button, 1)
        preset_row.addWidget(self.boulders_only_button, 1)
        left_l.addLayout(preset_row)
        left_l.addWidget(self.all_rocks_button)

        # Middle column: checkable models in active category + controls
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
        btn_row.setSpacing(5)
        self.select_all_button = QPushButton("All", mid)
        self.select_all_button.setToolTip("Enable every model in this category.")
        self.select_none_button = QPushButton("None", mid)
        self.select_none_button.setToolTip("Uncheck all models in this category (generator spawns 0).")
        self.add_button = QPushButton("Add Model…", mid)
        self.add_button.setToolTip("Open the 3D VPK Prop Picker to add verified static-prop model(s) to this category.")
        self.remove_button = QPushButton("Remove", mid)
        self.remove_button.setToolTip("Remove a custom added model (uncheck default models to disable them).")
        self.move_up_button = QPushButton("↑", mid)
        self.move_up_button.setMaximumWidth(30)
        self.move_up_button.setToolTip("Move selected model earlier in deterministic variant order.")
        self.move_down_button = QPushButton("↓", mid)
        self.move_down_button.setMaximumWidth(30)
        self.move_down_button.setToolTip("Move selected model later in deterministic variant order.")
        self.reset_category_button = QPushButton("Reset", mid)
        self.reset_category_button.setToolTip("Restore biome default models for this category.")
        for b in (
            self.select_all_button,
            self.select_none_button,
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
        self.reset_all_button.setToolTip("Restore biome defaults across all 6 categories.")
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
        self.model_list.itemChanged.connect(self._on_model_item_changed)
        self.select_all_button.clicked.connect(lambda: self.set_category_all(self._active_category, True))
        self.select_none_button.clicked.connect(lambda: self.set_category_all(self._active_category, False))
        self.cliff_rocks_only_button.clicked.connect(lambda: self.apply_rock_preset("cliff_only"))
        self.boulders_only_button.clicked.connect(lambda: self.apply_rock_preset("boulders_only"))
        self.all_rocks_button.clicked.connect(lambda: self.apply_rock_preset("all_rocks"))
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

    # ------------------------------------------------------------------ lifecycle & workers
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

    # ------------------------------------------------------------------ public API
    def result_allowed_models(self) -> AllowedSpawnModels:
        """Build the exact :class:`AllowedSpawnModels` snapshot from current checkboxes & order."""

        kwargs: dict[str, tuple[str, ...] | None] = {}
        for key in PROP_SPAWN_CATEGORIES:
            checked_ids = tuple(item.model_id for item in self._items[key] if item.checked)
            if checked_ids == self._default_ids[key]:
                kwargs[key] = None
            else:
                kwargs[key] = checked_ids
        return AllowedSpawnModels(**kwargs)

    def is_model_checked(self, category: str, model_id: str) -> bool:
        resolved = resolve_prop_model_by_id(model_id, ecology=self._ecology, kind_id=category)
        target_id = resolved.model_id if resolved is not None else model_id.strip().lower()
        for item in self._items.get(category, ()):
            if item.model_id == target_id:
                return item.checked
        return False

    def set_model_checked(self, category: str, model_id: str, checked: bool) -> bool:
        if category not in self._items:
            return False
        resolved = resolve_prop_model_by_id(model_id, ecology=self._ecology, kind_id=category)
        target_id = resolved.model_id if resolved is not None else model_id.strip().lower()
        for idx, item in enumerate(self._items[category]):
            if item.model_id == target_id:
                if item.checked == bool(checked):
                    return False
                item.checked = bool(checked)
                self._refresh_category_labels()
                if category == self._active_category:
                    self._sync_active_checkstates(select_row=idx)
                return True
        return False

    def set_category_all(self, category: str, enabled: bool) -> None:
        if category not in self._items:
            return
        flag = bool(enabled)
        changed = False
        for item in self._items[category]:
            if item.checked != flag:
                item.checked = flag
                changed = True
        if changed:
            self._refresh_category_labels()
            if category == self._active_category:
                self._sync_active_checkstates(select_row=max(0, self.model_list.currentRow()))

    def apply_rock_preset(self, preset: str) -> None:
        """Apply one-click Rock preset: ``cliff_only``, ``boulders_only``, or ``all_rocks``."""

        if preset == "cliff_only":
            self._reset_category_items("cliff_rock")
            for k in ("rock_large", "rock_medium"):
                for item in self._items[k]:
                    item.checked = False
            target_cat = "cliff_rock"
        elif preset == "boulders_only":
            for item in self._items["cliff_rock"]:
                item.checked = False
            for k in ("rock_large", "rock_medium"):
                self._reset_category_items(k)
            target_cat = "rock_large"
        elif preset == "all_rocks":
            for k in ROCK_CATEGORIES:
                self._reset_category_items(k)
            target_cat = self._active_category if self._active_category in ROCK_CATEGORIES else "cliff_rock"
        else:
            return

        self._refresh_category_labels()
        target_row = PROP_SPAWN_CATEGORIES.index(target_cat)
        if self.category_list.currentRow() != target_row:
            self.category_list.setCurrentRow(target_row)
        else:
            self._rebuild_model_list(select_row=0)

    def add_models_to_category(self, category: str, model_paths: tuple[str, ...] | list[str]) -> int:
        """Add or enable validated non-banned model paths/IDs in ``category`` (deduplicated)."""

        if category not in self._items:
            return 0
        target = self._items[category]
        by_id = {item.model_id: item for item in target}
        default_set = set(self._default_ids[category])
        added = 0
        last_index = max(0, len(target) - 1)
        safe_cliff_skin = default_rockcliff_skin_for_ecology(self._ecology)

        for raw in model_paths:
            raw_str = str(raw).strip()
            if not raw_str:
                continue
            if "@skin" not in raw_str.lower():
                norm = normalize_model_path(raw_str)
                if not norm or not norm.endswith(".mdl"):
                    continue
                check_skin = safe_cliff_skin if "rockcliff_cluster" in norm else 0
                if is_banned_prop_model(norm, skin=check_skin):
                    continue
                resolved = resolve_prop_model_by_id(norm, ecology=self._ecology, kind_id=category)
            else:
                resolved = resolve_prop_model_by_id(raw_str, ecology=self._ecology, kind_id=category)
            if resolved is None or is_banned_prop_model(resolved.model, skin=resolved.skin):
                continue
            existing = by_id.get(resolved.model_id)
            if existing is not None:
                if not existing.checked:
                    existing.checked = True
                    added += 1
                    last_index = target.index(existing)
                continue
            new_item = _CategoryModelItem(
                model_id=resolved.model_id,
                label=friendly_prop_model_label(resolved.model, resolved.skin),
                checked=True,
                is_default=(resolved.model_id in default_set),
            )
            target.append(new_item)
            by_id[new_item.model_id] = new_item
            last_index = len(target) - 1
            added += 1

        if added:
            self._refresh_category_labels()
            if category == self._active_category:
                self._rebuild_model_list(select_row=last_index)
        return added

    # ------------------------------------------------------------------ internals
    def _build_initial_items(
        self,
        allowed: AllowedSpawnModels,
        legacy_cat: PropCategoryModels,
    ) -> dict[str, list[_CategoryModelItem]]:
        items_by_cat: dict[str, list[_CategoryModelItem]] = {}
        for key in PROP_SPAWN_CATEGORIES:
            default_pairs = list(self._default_catalog.get(key, ()))
            default_map = dict(default_pairs)
            saved_allowed = allowed.models_for_kind(key)
            legacy_raw = legacy_cat.models_for_kind(key)

            cat_items: list[_CategoryModelItem] = []
            seen: set[str] = set()

            if saved_allowed is not None:
                for raw_id in saved_allowed:
                    resolved = resolve_prop_model_by_id(raw_id, ecology=self._ecology, kind_id=key)
                    if resolved is None or is_banned_prop_model(resolved.model, resolved.skin):
                        continue
                    mid = resolved.model_id
                    if mid in seen:
                        continue
                    seen.add(mid)
                    lbl = default_map.get(mid) or friendly_prop_model_label(resolved.model, resolved.skin)
                    cat_items.append(_CategoryModelItem(mid, lbl, True, mid in default_map))
                for def_id, def_lbl in default_pairs:
                    if def_id not in seen:
                        seen.add(def_id)
                        cat_items.append(_CategoryModelItem(def_id, def_lbl, False, True))
            elif legacy_raw:
                legacy_resolved: list[_CategoryModelItem] = []
                for raw_path in legacy_raw:
                    resolved = resolve_prop_model_by_id(raw_path, ecology=self._ecology, kind_id=key)
                    if resolved is None or is_banned_prop_model(resolved.model, resolved.skin):
                        continue
                    if key == "cliff_rock" and "rocklarge_" in resolved.model.lower():
                        continue
                    mid = resolved.model_id
                    if mid in seen:
                        continue
                    seen.add(mid)
                    lbl = default_map.get(mid) or friendly_prop_model_label(resolved.model, resolved.skin)
                    legacy_resolved.append(_CategoryModelItem(mid, lbl, True, mid in default_map))
                if legacy_resolved:
                    cat_items.extend(legacy_resolved)
                    for def_id, def_lbl in default_pairs:
                        if def_id not in seen:
                            seen.add(def_id)
                            cat_items.append(_CategoryModelItem(def_id, def_lbl, False, True))
                else:
                    for def_id, def_lbl in default_pairs:
                        cat_items.append(_CategoryModelItem(def_id, def_lbl, True, True))
            else:
                for def_id, def_lbl in default_pairs:
                    cat_items.append(_CategoryModelItem(def_id, def_lbl, True, True))

            items_by_cat[key] = cat_items
        return items_by_cat

    def _is_category_default(self, key: str) -> bool:
        cat_items = self._items[key]
        all_ids = tuple(item.model_id for item in cat_items)
        checked_ids = tuple(item.model_id for item in cat_items if item.checked)
        return all_ids == self._default_ids[key] and checked_ids == self._default_ids[key]

    def _reset_category_items(self, key: str) -> None:
        self._items[key] = [
            _CategoryModelItem(mid, lbl, True, True)
            for mid, lbl in self._default_catalog.get(key, ())
        ]

    def _refresh_category_labels(self) -> None:
        any_non_default = False
        for row, key in enumerate(PROP_SPAWN_CATEGORIES):
            list_item = self.category_list.item(row)
            if list_item is None:
                continue
            title = PROP_CATEGORY_META[key][0]
            cat_items = self._items[key]
            total = len(cat_items)
            enabled = sum(1 for it in cat_items if it.checked)
            is_def = self._is_category_default(key)
            if not is_def:
                any_non_default = True
            if enabled == 0:
                suffix = " (Off)"
            elif is_def:
                suffix = f" ({enabled})"
            else:
                suffix = f" ({enabled}/{total})"
            list_item.setText(f"{title}{suffix}")
        self.reset_all_button.setEnabled(any_non_default)
        self.all_rocks_button.setEnabled(any(not self._is_category_default(k) for k in ROCK_CATEGORIES))

    def _update_category_header(self) -> None:
        key = self._active_category
        title, desc = PROP_CATEGORY_META[key]
        cat_items = self._items[key]
        total = len(cat_items)
        enabled = sum(1 for it in cat_items if it.checked)
        self.category_title_label.setText(title)
        if enabled == 0:
            self.category_mode_label.setText(
                f"Disabled (0 of {total} enabled — generator spawns 0 {title.lower()})."
            )
        elif self._is_category_default(key):
            self.category_mode_label.setText(
                f"All {enabled} biome default models enabled — {desc}"
            )
        else:
            self.category_mode_label.setText(
                f"{enabled} of {total} models enabled — {desc}"
            )
        self.reset_category_button.setEnabled(not self._is_category_default(key))
        self.select_all_button.setEnabled(enabled < total)
        self.select_none_button.setEnabled(enabled > 0)

    def _on_category_row_changed(self, row: int) -> None:
        if not (0 <= row < len(PROP_SPAWN_CATEGORIES)):
            return
        self._active_category = PROP_SPAWN_CATEGORIES[row]
        self._rebuild_model_list(select_row=0)

    def _rebuild_model_list(self, *, select_row: int = 0) -> None:
        key = self._active_category
        cat_items = self._items[key]
        self._update_category_header()

        self._syncing_list = True
        try:
            self.model_list.clear()
            for entry_item in cat_items:
                resolved = resolve_prop_model_by_id(entry_item.model_id, ecology=self._ecology, kind_id=key)
                mdl_path = resolved.model if resolved is not None else entry_item.model_id
                skin = int(resolved.skin) if resolved is not None else 0
                skin_note = f"  (skin {skin})" if skin > 0 else ""
                tag = "" if entry_item.is_default else " [Custom]"
                list_item = QListWidgetItem(f"{entry_item.label}{tag}\n{mdl_path}{skin_note}")
                list_item.setFlags(list_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                list_item.setCheckState(
                    Qt.CheckState.Checked if entry_item.checked else Qt.CheckState.Unchecked
                )
                list_item.setData(Qt.ItemDataRole.UserRole, entry_item.model_id)
                self.model_list.addItem(list_item)
        finally:
            self._syncing_list = False

        if cat_items:
            row = max(0, min(len(cat_items) - 1, select_row))
            self.model_list.setCurrentRow(row)
        else:
            self._update_preview_for_model_id(None)
        self._update_action_buttons()

    def _sync_active_checkstates(self, *, select_row: int = 0) -> None:
        cat_items = self._items[self._active_category]
        if self.model_list.count() != len(cat_items):
            self._rebuild_model_list(select_row=select_row)
            return
        self._syncing_list = True
        try:
            for row, entry_item in enumerate(cat_items):
                lw_item = self.model_list.item(row)
                if lw_item is not None:
                    lw_item.setCheckState(
                        Qt.CheckState.Checked if entry_item.checked else Qt.CheckState.Unchecked
                    )
        finally:
            self._syncing_list = False
        self._update_category_header()
        self._update_action_buttons()
        if 0 <= select_row < self.model_list.count():
            if self.model_list.currentRow() != select_row:
                self.model_list.setCurrentRow(select_row)
            else:
                self._refresh_details_for_row(select_row)

    def _on_model_item_changed(self, item: QListWidgetItem) -> None:
        if self._syncing_list:
            return
        row = self.model_list.row(item)
        cat_items = self._items[self._active_category]
        if not (0 <= row < len(cat_items)):
            return
        cat_items[row].checked = item.checkState() == Qt.CheckState.Checked
        self._refresh_category_labels()
        self._update_category_header()
        self._update_action_buttons()
        if self.model_list.currentRow() != row:
            self.model_list.setCurrentRow(row)
        else:
            self._refresh_details_for_row(row)

    def _update_action_buttons(self) -> None:
        cat_items = self._items[self._active_category]
        row = self.model_list.currentRow()
        has_sel = 0 <= row < len(cat_items)
        self.remove_button.setEnabled(has_sel and not cat_items[row].is_default)
        self.move_up_button.setEnabled(has_sel and row > 0)
        self.move_down_button.setEnabled(has_sel and row < len(cat_items) - 1)

    def _on_model_row_changed(self, row: int) -> None:
        self._update_action_buttons()
        item = self.model_list.item(row) if row >= 0 else None
        model_id = str(item.data(Qt.ItemDataRole.UserRole)) if item is not None else None
        self._update_preview_for_model_id(model_id, row=row)

    def _refresh_details_for_row(self, row: int) -> None:
        cat_items = self._items[self._active_category]
        if not (0 <= row < len(cat_items)) or self._preview_entry is None:
            return
        status = "Enabled (allowed to spawn)" if cat_items[row].checked else "Disabled (will not spawn)"
        self.details_label.setText(
            f"<b>{cat_items[row].label}</b> · {status}<br>"
            f"<code>{self._preview_entry.model_path}</code><br>"
            f"Category: {PROP_CATEGORY_META[self._active_category][0]} · Skin: {self._preview_entry.skin}"
        )

    def _update_preview_for_model_id(self, model_id: str | None, *, row: int = -1) -> None:
        if not model_id:
            self._preview_job_id += 1
            self._pending_preview_request = None
            self._preview_entry = None
            self.preview_3d.set_model(None, None)
            self.details_label.setText("No model selected.")
            return
        resolved = resolve_prop_model_by_id(model_id, ecology=self._ecology, kind_id=self._active_category)
        if resolved is None:
            self.preview_3d.set_model(None, None)
            self.details_label.setText("Model unavailable.")
            return
        entry = self._entries_by_id.get(resolved.model_id.lower()) or self._entries_by_path.get(resolved.model.lower())
        if entry is None or int(entry.skin) != int(resolved.skin):
            entry = AuditedPropEntry(
                model_path=resolved.model,
                display_name=friendly_prop_model_label(resolved.model, resolved.skin),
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
                model_id=resolved.model_id,
            )
        self._preview_entry = entry
        self.preview_3d.set_model(entry, None)
        eff_row = row if row >= 0 else self.model_list.currentRow()
        if 0 <= eff_row < len(self._items[self._active_category]):
            self._refresh_details_for_row(eff_row)
        else:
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
            include_cliff_with_large_rock=False,
            parent=self,
        )
        if picker.exec() == QDialog.DialogCode.Accepted:
            self.add_models_to_category(self._active_category, picker.selected_model_paths)

    def _on_remove_clicked(self) -> None:
        cat_items = self._items[self._active_category]
        row = self.model_list.currentRow()
        if not (0 <= row < len(cat_items)) or cat_items[row].is_default:
            return
        del cat_items[row]
        self._refresh_category_labels()
        self._rebuild_model_list(select_row=min(row, max(0, len(cat_items) - 1)))

    def _move_selected(self, delta: int) -> None:
        cat_items = self._items[self._active_category]
        row = self.model_list.currentRow()
        target = row + delta
        if not (0 <= row < len(cat_items)) or not (0 <= target < len(cat_items)):
            return
        cat_items[row], cat_items[target] = cat_items[target], cat_items[row]
        self._refresh_category_labels()
        self._rebuild_model_list(select_row=target)

    def _on_reset_category(self) -> None:
        if self._is_category_default(self._active_category):
            return
        self._reset_category_items(self._active_category)
        self._refresh_category_labels()
        self._rebuild_model_list(select_row=0)

    def _on_reset_all(self) -> None:
        if all(self._is_category_default(k) for k in PROP_SPAWN_CATEGORIES):
            return
        for key in PROP_SPAWN_CATEGORIES:
            self._reset_category_items(key)
        self._refresh_category_labels()
        self._rebuild_model_list(select_row=0)


__all__ = [
    "PROP_CATEGORY_META",
    "PROP_SPAWN_CATEGORIES",
    "PropCategoriesDialog",
    "ROCK_CATEGORIES",
    "summarize_prop_category_models",
    "summarize_prop_spawn_settings",
]
