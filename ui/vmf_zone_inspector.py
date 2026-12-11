"""VMF Map-Zones (``VmfBlockVolume``) & Overlay-Routes (``VmfOverlayRoute``) inspector widget (VMF 3c).

Pure Qt view widget (< 1,000 lines, strictly zero ``source.*`` or ``tools.*`` imports).
Emits typed edit requests handled by :class:`ui.vmf_tools_presenter.VmfToolsPresenter`.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core import (
    DEFAULT_HURT_DAMAGE,
    MAP_ZONE_KIND_ORDER,
    MAP_ZONE_SPECS,
    MapZoneKind,
    VmfBlockVolume,
    map_zone_spec,
)
from core.scene import (
    COMMON_EMPIRES_NAV_TAGS,
    DEFAULT_OVERLAY_ROUTE_MATERIALS,
    VmfOverlayRoute,
    VmfOverlaySceneBackend,
    format_nav_tags,
    parse_nav_tags,
    route_midpoint_xy,
    toggle_nav_tag,
    volume_centroid_xyz,
    volume_polygon_xy,
)

from .inspector_ui import inspector_field_label
from .tool_option_icons import paint_swatch_icon

_QUICK_NAV_TAG_CHIPS: tuple[str, ...] = ("infantry", "tank", "apc", "artillery", "flank", "choke")
_NAV_TAG_KINDS: frozenset[MapZoneKind] = frozenset((MapZoneKind.NAV_AVOID, MapZoneKind.NAV_PREFER))


class VmfZoneInspectorWidget(QWidget):
    """Tabbed sidebar inspector for editing existing VMF Map-Zones and Overlay Routes."""

    # Map-Zone signals (zero-Apply live preview + coalesced 1-Undo commits)
    zone_selected = Signal(object)                              # str | None (volume_id)
    zone_updated = Signal(str, object, bool)                    # (volume_id, dict of kwargs, record_history)
    zone_vertex_inserted = Signal(str, int, float, float)       # (volume_id, after_edge_idx, x, y)
    zone_vertex_deleted = Signal(str, int)                      # (volume_id, vertex_idx)
    zone_deleted = Signal(str)                                  # volume_id

    # Overlay-Route signals
    route_selected = Signal(object)                             # str | None (route_id)
    route_updated = Signal(str, object, bool)                   # (route_id, dict of kwargs, record_history)
    route_deleted = Signal(str)                                 # route_id

    # Camera focus signal
    focus_position_requested = Signal(float, float, float)      # (x, y, z)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._backend: VmfOverlaySceneBackend | None = None
        self._selected_zone_id: str | None = None
        self._selected_route_id: str | None = None
        self._updating = False
        self._zone_live_dirty = False
        self._route_live_dirty = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        self.tabs = QTabWidget(self)
        self.tabs.setDocumentMode(True)
        root.addWidget(self.tabs)

        self._build_zones_tab()
        self._build_routes_tab()
        self._set_zone_controls_enabled(False)
        self._set_route_controls_enabled(False)

    # ------------------------------------------------------------------ Tab 1: Map Zones

    def _build_zones_tab(self) -> None:
        tab = QWidget(self.tabs)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(6)

        self.zones_list = QListWidget(tab)
        self.zones_list.setMaximumHeight(110)
        self.zones_list.currentRowChanged.connect(self._on_zone_row_changed)
        self.zones_list.itemDoubleClicked.connect(self._focus_selected_zone)
        layout.addWidget(self.zones_list)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(5)

        self.zone_kind_combo = QComboBox(tab)
        for zkind in MAP_ZONE_KIND_ORDER:
            spec = MAP_ZONE_SPECS[zkind]
            self.zone_kind_combo.addItem(paint_swatch_icon(spec.color_hex, 11), spec.label, zkind)
        self.zone_kind_combo.currentIndexChanged.connect(self._on_zone_kind_changed)

        self.zone_team_combo = QComboBox(tab)
        for team_val, team_lbl in (("ALL", "All Teams"), ("BE", "BE (Brenodi)"), ("NF", "NF (Northern Faction)")):
            self.zone_team_combo.addItem(team_lbl, team_val)
        self.zone_team_combo.currentIndexChanged.connect(
            lambda _idx: self._emit_zone_change(record_history=True)
        )

        self.zone_damage_spin = QSpinBox(tab)
        self.zone_damage_spin.setRange(1, 10000)
        self.zone_damage_spin.setSingleStep(50)
        self.zone_damage_spin.setValue(DEFAULT_HURT_DAMAGE)
        self.zone_damage_spin.setSuffix(" dmg")
        self.zone_damage_spin.valueChanged.connect(self._on_zone_spin_live_changed)
        self.zone_damage_spin.editingFinished.connect(self._on_zone_spin_editing_finished)

        self.zone_z_min_spin = QDoubleSpinBox(tab)
        self.zone_z_min_spin.setRange(-16288.0, 16256.0)
        self.zone_z_min_spin.setSingleStep(32.0)
        self.zone_z_min_spin.setDecimals(1)
        self.zone_z_min_spin.setSuffix(" HU")
        self.zone_z_min_spin.valueChanged.connect(self._on_zone_spin_live_changed)
        self.zone_z_min_spin.editingFinished.connect(self._on_zone_spin_editing_finished)

        self.zone_z_max_spin = QDoubleSpinBox(tab)
        self.zone_z_max_spin.setRange(-16256.0, 16288.0)
        self.zone_z_max_spin.setSingleStep(32.0)
        self.zone_z_max_spin.setDecimals(1)
        self.zone_z_max_spin.setSuffix(" HU")
        self.zone_z_max_spin.valueChanged.connect(self._on_zone_spin_live_changed)
        self.zone_z_max_spin.editingFinished.connect(self._on_zone_spin_editing_finished)

        grid.addWidget(inspector_field_label(tab, "Type", min_width=0), 0, 0)
        grid.addWidget(self.zone_kind_combo, 0, 1, 1, 3)
        grid.addWidget(inspector_field_label(tab, "Team", min_width=0), 1, 0)
        grid.addWidget(self.zone_team_combo, 1, 1)
        self.zone_damage_label = inspector_field_label(tab, "Damage", min_width=0)
        grid.addWidget(self.zone_damage_label, 1, 2)
        grid.addWidget(self.zone_damage_spin, 1, 3)
        grid.addWidget(inspector_field_label(tab, "Z-Min", min_width=0), 2, 0)
        grid.addWidget(self.zone_z_min_spin, 2, 1)
        grid.addWidget(inspector_field_label(tab, "Z-Max", min_width=0), 2, 2)
        grid.addWidget(self.zone_z_max_spin, 2, 3)
        layout.addLayout(grid)

        # Nav tags input + quick chips (func_nav_avoid / func_nav_prefer)
        self.nav_tags_container = QWidget(tab)
        nt_layout = QVBoxLayout(self.nav_tags_container)
        nt_layout.setContentsMargins(0, 0, 0, 0)
        nt_layout.setSpacing(4)

        nt_row = QHBoxLayout()
        nt_row.setContentsMargins(0, 0, 0, 0)
        nt_row.setSpacing(6)
        nt_row.addWidget(inspector_field_label(self.nav_tags_container, "Nav tags", min_width=0))
        self.zone_nav_tags_edit = QLineEdit(self.nav_tags_container)
        self.zone_nav_tags_edit.setPlaceholderText("e.g. tank artillery flank")
        self.zone_nav_tags_edit.setToolTip(
            "Optional space-separated Source 'tags' keyvalue for func_nav_avoid / func_nav_prefer."
        )
        self.zone_nav_tags_edit.textChanged.connect(self._sync_nav_tag_chip_states)
        self.zone_nav_tags_edit.editingFinished.connect(
            lambda: self._emit_zone_change(record_history=True)
        )
        nt_row.addWidget(self.zone_nav_tags_edit, 1)
        nt_layout.addLayout(nt_row)

        chip_row = QHBoxLayout()
        chip_row.setContentsMargins(0, 0, 0, 0)
        chip_row.setSpacing(4)
        self.nav_tag_chips: dict[str, QToolButton] = {}
        for tag in _QUICK_NAV_TAG_CHIPS:
            chip = QToolButton(self.nav_tags_container)
            chip.setObjectName("toolOptionChip")
            chip.setText(tag)
            chip.setCheckable(True)
            chip.setFixedHeight(22)
            chip.clicked.connect(lambda _c=False, t=tag: self._on_nav_tag_chip_clicked(t))
            chip_row.addWidget(chip)
            self.nav_tag_chips[tag] = chip
        chip_row.addStretch(1)
        nt_layout.addLayout(chip_row)
        layout.addWidget(self.nav_tags_container)

        # Polygon corners actions & info
        v_row = QHBoxLayout()
        v_row.setContentsMargins(0, 0, 0, 0)
        v_row.setSpacing(6)
        self.zone_vertices_label = QLabel("Corners: —", tab)
        self.zone_vertices_label.setObjectName("hintLabel")
        self.add_corner_btn = QPushButton("+ Corner", tab)
        self.add_corner_btn.setToolTip("Insert a new corner at the midpoint of the longest polygon edge.")
        self.add_corner_btn.clicked.connect(self._on_add_zone_corner)
        self.del_corner_btn = QPushButton("− Corner", tab)
        self.del_corner_btn.setToolTip("Remove the last polygon corner (keeps at least 3 corners).")
        self.del_corner_btn.clicked.connect(self._on_delete_zone_corner)
        v_row.addWidget(self.zone_vertices_label, 1)
        v_row.addWidget(self.add_corner_btn)
        v_row.addWidget(self.del_corner_btn)
        layout.addLayout(v_row)

        hint_lbl = QLabel(
            "2D Select: click zone · drag corners · click '+' edge dot to insert · Alt+click corner to delete",
            tab,
        )
        hint_lbl.setObjectName("hintLabel")
        hint_lbl.setWordWrap(True)
        layout.addWidget(hint_lbl)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)
        self.focus_zone_btn = QPushButton("Focus", tab)
        self.focus_zone_btn.clicked.connect(self._focus_selected_zone)
        self.delete_zone_btn = QPushButton("Delete", tab)
        self.delete_zone_btn.clicked.connect(self._emit_delete_zone)
        btn_row.addWidget(self.focus_zone_btn, 1)
        btn_row.addWidget(self.delete_zone_btn, 1)
        layout.addLayout(btn_row)

        self.tabs.addTab(tab, "Map Zones (0)")

    # ------------------------------------------------------------------ Tab 2: Overlay Routes

    def _build_routes_tab(self) -> None:
        tab = QWidget(self.tabs)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(6)

        self.routes_list = QListWidget(tab)
        self.routes_list.setMaximumHeight(110)
        self.routes_list.currentRowChanged.connect(self._on_route_row_changed)
        self.routes_list.itemDoubleClicked.connect(self._focus_selected_route)
        layout.addWidget(self.routes_list)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(5)

        self.route_width_spin = QDoubleSpinBox(tab)
        self.route_width_spin.setRange(32.0, 4096.0)
        self.route_width_spin.setSingleStep(32.0)
        self.route_width_spin.setDecimals(0)
        self.route_width_spin.setSuffix(" HU")
        self.route_width_spin.setValue(512.0)
        self.route_width_spin.valueChanged.connect(self._on_route_spin_live_changed)
        self.route_width_spin.editingFinished.connect(self._on_route_spin_editing_finished)

        self.route_material_combo = QComboBox(tab)
        self.route_material_combo.setEditable(True)
        self.route_material_combo.addItem("", "")
        for mat in DEFAULT_OVERLAY_ROUTE_MATERIALS:
            self.route_material_combo.addItem(mat, mat)
        if self.route_material_combo.lineEdit() is not None:
            self.route_material_combo.lineEdit().setPlaceholderText("Default (maps/emp_mvalley/road_overlay)")
            self.route_material_combo.lineEdit().editingFinished.connect(
                lambda: self._emit_route_change(repaint_alpha=False, record_history=True)
            )
        self.route_material_combo.activated.connect(
            lambda _idx: self._emit_route_change(repaint_alpha=False, record_history=True)
        )

        grid.addWidget(inspector_field_label(tab, "Width", min_width=0), 0, 0)
        grid.addWidget(self.route_width_spin, 0, 1)
        grid.addWidget(inspector_field_label(tab, "Overlay VMT", min_width=0), 1, 0)
        grid.addWidget(self.route_material_combo, 1, 1)
        layout.addLayout(grid)

        flags_row = QHBoxLayout()
        flags_row.setContentsMargins(0, 0, 0, 0)
        flags_row.setSpacing(8)
        self.route_decal_cb = QCheckBox("info_overlay Decal", tab)
        self.route_decal_cb.setChecked(True)
        self.route_decal_cb.toggled.connect(
            lambda _c: self._emit_route_change(repaint_alpha=False, record_history=True)
        )
        self.route_alpha_cb = QCheckBox("Blend Alpha", tab)
        self.route_alpha_cb.setChecked(True)
        self.route_alpha_cb.toggled.connect(
            lambda _c: self._emit_route_change(repaint_alpha=False, record_history=True)
        )
        flags_row.addWidget(self.route_decal_cb)
        flags_row.addWidget(self.route_alpha_cb)
        flags_row.addStretch(1)
        layout.addLayout(flags_row)

        hint_lbl = QLabel(
            "2D Select: click route · drag waypoints · click '+' midpoint to insert · Alt+click waypoint to delete",
            tab,
        )
        hint_lbl.setObjectName("hintLabel")
        hint_lbl.setWordWrap(True)
        layout.addWidget(hint_lbl)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)
        self.repaint_route_btn = QPushButton("Repaint Alpha", tab)
        self.repaint_route_btn.setToolTip("Repaint displacement blend alpha along the selected route path.")
        self.repaint_route_btn.clicked.connect(
            lambda: self._emit_route_change(repaint_alpha=True, record_history=True)
        )
        self.focus_route_btn = QPushButton("Focus", tab)
        self.focus_route_btn.clicked.connect(self._focus_selected_route)
        self.delete_route_btn = QPushButton("Delete", tab)
        self.delete_route_btn.clicked.connect(self._emit_delete_route)
        btn_row.addWidget(self.repaint_route_btn, 1)
        btn_row.addWidget(self.focus_route_btn)
        btn_row.addWidget(self.delete_route_btn)
        layout.addLayout(btn_row)

        self.tabs.addTab(tab, "Overlay Routes (0)")

    # ------------------------------------------------------------------ Public Sync API

    @property
    def selected_zone_id(self) -> str | None:
        return self._selected_zone_id

    @property
    def selected_route_id(self) -> str | None:
        return self._selected_route_id

    def set_scene(
        self,
        backend: VmfOverlaySceneBackend | None,
        *,
        selected_zone_id: str | None = None,
        selected_route_id: str | None = None,
    ) -> None:
        self._backend = backend
        if selected_zone_id is not None or backend is None:
            self._selected_zone_id = selected_zone_id
        if selected_route_id is not None or backend is None:
            self._selected_route_id = selected_route_id

        vols = backend.overlay.block_volumes() if backend is not None else ()
        routes = backend.overlay.routes if backend is not None else ()
        self.tabs.setTabText(0, f"Map Zones ({len(vols)})")
        self.tabs.setTabText(1, f"Overlay Routes ({len(routes)})")

        if self._selected_zone_id and not any(v.volume_id == self._selected_zone_id for v in vols):
            self._selected_zone_id = None
        if self._selected_route_id and not any(r.route_id == self._selected_route_id for r in routes):
            self._selected_route_id = None

        self._updating = True
        try:
            self.zones_list.clear()
            z_row = -1
            for idx, vol in enumerate(vols):
                pts = volume_polygon_xy(vol)
                tags_suffix = f" [{vol.nav_tags}]" if vol.nav_tags else ""
                item = QListWidgetItem(
                    f"{vol.volume_id} · {vol.label} (Z {vol.bounds_min[2]:.0f}→{vol.bounds_max[2]:.0f}, {len(pts)} pts){tags_suffix}"
                )
                item.setData(Qt.ItemDataRole.UserRole, vol.volume_id)
                self.zones_list.addItem(item)
                if vol.volume_id == self._selected_zone_id:
                    z_row = idx
            if z_row >= 0:
                self.zones_list.setCurrentRow(z_row)

            self.routes_list.clear()
            r_row = -1
            for idx, rt in enumerate(routes):
                flags = []
                if rt.add_decal:
                    flags.append("Decal")
                if rt.paint_blend_alpha:
                    flags.append("Alpha")
                ftxt = "+".join(flags) if flags else "Guide"
                item = QListWidgetItem(f"{rt.route_id} · {len(rt.points)} pts · {rt.width_hu:.0f} HU ({ftxt})")
                item.setData(Qt.ItemDataRole.UserRole, rt.route_id)
                self.routes_list.addItem(item)
                if rt.route_id == self._selected_route_id:
                    r_row = idx
            if r_row >= 0:
                self.routes_list.setCurrentRow(r_row)
        finally:
            self._updating = False

        self._populate_selected_zone(self._current_zone())
        self._populate_selected_route(self._current_route())

    def select_zone(self, volume_id: str | None) -> None:
        self._selected_zone_id = volume_id
        if volume_id is not None:
            self.tabs.setCurrentIndex(0)
        self._sync_list_selection(self.zones_list, volume_id)
        self._populate_selected_zone(self._current_zone())

    def select_route(self, route_id: str | None) -> None:
        self._selected_route_id = route_id
        if route_id is not None:
            self.tabs.setCurrentIndex(1)
        self._sync_list_selection(self.routes_list, route_id)
        self._populate_selected_route(self._current_route())

    # ------------------------------------------------------------------ Internal Helpers

    def _sync_list_selection(self, lst: QListWidget, target_id: str | None) -> None:
        self._updating = True
        try:
            if target_id is None:
                lst.setCurrentRow(-1)
                return
            for i in range(lst.count()):
                item = lst.item(i)
                if item is not None and item.data(Qt.ItemDataRole.UserRole) == target_id:
                    lst.setCurrentRow(i)
                    return
            lst.setCurrentRow(-1)
        finally:
            self._updating = False

    def _current_zone(self) -> VmfBlockVolume | None:
        if self._backend is None or not self._selected_zone_id:
            return None
        return next((v for v in self._backend.overlay.block_volumes() if v.volume_id == self._selected_zone_id), None)

    def _current_route(self) -> VmfOverlayRoute | None:
        if self._backend is None or not self._selected_route_id:
            return None
        return next((r for r in self._backend.overlay.routes if r.route_id == self._selected_route_id), None)

    def _set_zone_controls_enabled(self, enabled: bool) -> None:
        for w in (
            self.zone_kind_combo,
            self.zone_team_combo,
            self.zone_damage_spin,
            self.zone_z_min_spin,
            self.zone_z_max_spin,
            self.zone_nav_tags_edit,
            self.add_corner_btn,
            self.del_corner_btn,
            self.focus_zone_btn,
            self.delete_zone_btn,
            *self.nav_tag_chips.values(),
        ):
            w.setEnabled(enabled)

    def _set_route_controls_enabled(self, enabled: bool) -> None:
        has_disps = bool(self._backend is not None and self._backend.displacement_engine.has_displacements)
        for w in (
            self.route_width_spin,
            self.route_material_combo,
            self.route_decal_cb,
            self.route_alpha_cb,
            self.focus_route_btn,
            self.delete_route_btn,
        ):
            w.setEnabled(enabled)
        self.repaint_route_btn.setEnabled(enabled and has_disps)

    def _selected_zone_kind(self) -> MapZoneKind:
        data = self.zone_kind_combo.currentData()
        if isinstance(data, MapZoneKind):
            return data
        if isinstance(data, str):
            try:
                return MapZoneKind(data)
            except ValueError:
                pass
        return MapZoneKind.CLIP_ALL

    def _sync_zone_kind_fields(self) -> None:
        kind = self._selected_zone_kind()
        spec = map_zone_spec(kind)
        has_sel = self._current_zone() is not None
        self.zone_team_combo.setEnabled(has_sel and spec.supports_team)
        is_hurt = kind is MapZoneKind.TRIGGER_HURT
        self.zone_damage_label.setVisible(is_hurt)
        self.zone_damage_spin.setVisible(is_hurt)
        self.zone_damage_spin.setEnabled(has_sel and is_hurt)
        is_nav = kind in _NAV_TAG_KINDS
        self.nav_tags_container.setVisible(is_nav)

    def _sync_nav_tag_chip_states(self) -> None:
        active = set(parse_nav_tags(self.zone_nav_tags_edit.text()))
        for tag, chip in self.nav_tag_chips.items():
            was = chip.blockSignals(True)
            chip.setChecked(tag in active)
            chip.blockSignals(was)

    def _on_zone_kind_changed(self, _index: int) -> None:
        self._sync_zone_kind_fields()
        if not self._updating:
            self._emit_zone_change(record_history=True)

    def _on_nav_tag_chip_clicked(self, tag: str) -> None:
        updated = toggle_nav_tag(self.zone_nav_tags_edit.text(), tag)
        self.zone_nav_tags_edit.setText(updated)
        if not self._updating:
            self._emit_zone_change(record_history=True)

    def _populate_selected_zone(self, vol: VmfBlockVolume | None) -> None:
        self._zone_live_dirty = False
        self._set_zone_controls_enabled(vol is not None)
        if vol is None:
            self.zone_vertices_label.setText("Corners: —")
            self.nav_tags_container.setVisible(False)
            self.zone_damage_label.setVisible(False)
            self.zone_damage_spin.setVisible(False)
            return
        self._updating = True
        try:
            kind = vol.resolved_zone_kind
            k_idx = self.zone_kind_combo.findData(kind)
            if k_idx >= 0:
                self.zone_kind_combo.setCurrentIndex(k_idx)
            t_idx = self.zone_team_combo.findData(vol.team)
            if t_idx >= 0:
                self.zone_team_combo.setCurrentIndex(t_idx)
            self.zone_damage_spin.setValue(int(vol.damage))
            self.zone_z_min_spin.setValue(float(vol.bounds_min[2]))
            self.zone_z_max_spin.setValue(float(vol.bounds_max[2]))
            self.zone_nav_tags_edit.setText(vol.nav_tags)
            pts = volume_polygon_xy(vol)
            shape_lbl = "Polygon" if vol.points_xy else "Box (4 corners)"
            self.zone_vertices_label.setText(f"{shape_lbl}: {len(pts)} pts")
            self.del_corner_btn.setEnabled(len(pts) > 3)
        finally:
            self._updating = False
        self._sync_zone_kind_fields()
        self._sync_nav_tag_chip_states()

    def _populate_selected_route(self, route: VmfOverlayRoute | None) -> None:
        self._route_live_dirty = False
        self._set_route_controls_enabled(route is not None)
        if route is None:
            return
        self._updating = True
        try:
            self.route_width_spin.setValue(float(route.width_hu))
            self.route_material_combo.setCurrentText(route.overlay_material)
            self.route_decal_cb.setChecked(bool(route.add_decal))
            self.route_alpha_cb.setChecked(bool(route.paint_blend_alpha))
        finally:
            self._updating = False

    # ------------------------------------------------------------------ Signal Handlers

    def _on_zone_row_changed(self, row: int) -> None:
        if self._updating:
            return
        item = self.zones_list.item(row) if row >= 0 else None
        vid = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        self._selected_zone_id = str(vid) if vid else None
        self._populate_selected_zone(self._current_zone())
        self.zone_selected.emit(self._selected_zone_id)

    def _on_route_row_changed(self, row: int) -> None:
        if self._updating:
            return
        item = self.routes_list.item(row) if row >= 0 else None
        rid = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        self._selected_route_id = str(rid) if rid else None
        self._populate_selected_route(self._current_route())
        self.route_selected.emit(self._selected_route_id)

    def _on_zone_spin_live_changed(self, _value: object) -> None:
        if self._updating or self._current_zone() is None:
            return
        self._zone_live_dirty = True
        self._emit_zone_change(record_history=False)

    def _on_zone_spin_editing_finished(self) -> None:
        if self._updating or self._current_zone() is None or not self._zone_live_dirty:
            return
        self._zone_live_dirty = False
        self._emit_zone_change(record_history=True)

    def _emit_zone_change(self, *, record_history: bool) -> None:
        if self._updating:
            return
        vol = self._current_zone()
        if vol is None:
            return
        if record_history:
            self._zone_live_dirty = False
        kind = self._selected_zone_kind()
        payload = {
            "zone_kind": kind,
            "team": str(self.zone_team_combo.currentData() or "ALL"),
            "damage": int(self.zone_damage_spin.value()),
            "z_min": float(self.zone_z_min_spin.value()),
            "z_max": float(self.zone_z_max_spin.value()),
            "nav_tags": format_nav_tags(self.zone_nav_tags_edit.text()) if kind in _NAV_TAG_KINDS else "",
        }
        self.zone_updated.emit(vol.volume_id, payload, bool(record_history))

    def _on_add_zone_corner(self) -> None:
        vol = self._current_zone()
        if vol is None:
            return
        pts = volume_polygon_xy(vol)
        n = len(pts)
        if n < 3:
            return
        best_i = 0
        best_len = -1.0
        for i in range(n):
            ax, ay = pts[i]
            bx, by = pts[(i + 1) % n]
            d2 = (bx - ax) ** 2 + (by - ay) ** 2
            if d2 > best_len:
                best_len = d2
                best_i = i
        ax, ay = pts[best_i]
        bx, by = pts[(best_i + 1) % n]
        self.zone_vertex_inserted.emit(vol.volume_id, best_i, 0.5 * (ax + bx), 0.5 * (ay + by))

    def _on_delete_zone_corner(self) -> None:
        vol = self._current_zone()
        if vol is None:
            return
        pts = volume_polygon_xy(vol)
        if len(pts) <= 3:
            return
        self.zone_vertex_deleted.emit(vol.volume_id, len(pts) - 1)

    def _emit_delete_zone(self) -> None:
        vol = self._current_zone()
        if vol is not None:
            self.zone_deleted.emit(vol.volume_id)

    def _focus_selected_zone(self) -> None:
        vol = self._current_zone()
        if vol is None:
            return
        cx, cy, cz = volume_centroid_xyz(vol)
        self.focus_position_requested.emit(cx, cy, cz)

    def _on_route_spin_live_changed(self, _value: float) -> None:
        if self._updating or self._current_route() is None:
            return
        self._route_live_dirty = True
        self._emit_route_change(repaint_alpha=False, record_history=False)

    def _on_route_spin_editing_finished(self) -> None:
        if self._updating or self._current_route() is None or not self._route_live_dirty:
            return
        self._route_live_dirty = False
        self._emit_route_change(repaint_alpha=False, record_history=True)

    def _emit_route_change(self, *, repaint_alpha: bool = False, record_history: bool = True) -> None:
        if self._updating:
            return
        rt = self._current_route()
        if rt is None:
            return
        if record_history:
            self._route_live_dirty = False
        payload = {
            "width_hu": float(self.route_width_spin.value()),
            "overlay_material": self.route_material_combo.currentText().strip(),
            "add_decal": bool(self.route_decal_cb.isChecked()),
            "paint_blend_alpha": bool(self.route_alpha_cb.isChecked()),
            "repaint_alpha": bool(repaint_alpha),
        }
        self.route_updated.emit(rt.route_id, payload, bool(record_history))

    def _emit_delete_route(self) -> None:
        rt = self._current_route()
        if rt is not None:
            self.route_deleted.emit(rt.route_id)

    def _focus_selected_route(self) -> None:
        rt = self._current_route()
        if rt is None or self._backend is None:
            return
        mx, my = route_midpoint_xy(rt)
        hit = self._backend.surface.sample_ground(mx, my)
        mz = float(hit.z) if hit is not None else float(self._backend.surface.bounds.min_z)
        self.focus_position_requested.emit(mx, my, mz)


__all__ = ["COMMON_EMPIRES_NAV_TAGS", "VmfZoneInspectorWidget"]
