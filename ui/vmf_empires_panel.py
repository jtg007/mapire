"""Qt inspector widget for VMF 4 Empires Map Setup, Minimap/Config Export, Balance Audit & Mirror Axis.

Zero ``source.*`` or ``tools.*`` imports and zero main-thread disk I/O — all mutations and
asynchronous minimap/config exports are emitted as signals to :class:`ui.vmf_empires_presenter.VmfEmpiresPresenter`.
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
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.scene import (
    EMPIRES_ALLOWED_TEAMS_CHOICES,
    EMPIRES_ENG_RESTRICT_CHOICES,
    EMPIRES_MAP_THEME_CHOICES,
    EMPIRES_TURRET_RESTRICT_CHOICES,
    SPAWN_TARGET_PER_TEAM_32V32,
    VmfBalanceAuditReport,
    VmfEmpiresMapSetup,
    VmfEmpiresOverviewSpec,
    VmfEmpiresParams,
    VmfMirrorAxis,
)

from .inspector_ui import inspector_field_label

_MIRROR_MODE_CHOICES: tuple[tuple[str, str], ...] = (
    ("mirror_x", "Mirror X (West ↔ East)"),
    ("mirror_y", "Mirror Y (South ↔ North)"),
    ("point_180", "180° Point Symmetry"),
    ("custom_line", "Custom Axis Angle"),
)


class VmfEmpiresPanel(QWidget):
    """Composable Empires Gameplay Suite (Match Setup, Minimap/Config Export, Balance Audit & Mirror Axis)."""

    # 4a Signals (zero-Apply live preview + coalesced 1-Undo commits)
    empires_params_changed = Signal(object, bool)        # (VmfEmpiresParams, record_history)
    empires_overview_changed = Signal(object, bool)      # (VmfEmpiresOverviewSpec, record_history)
    auto_fit_overview_requested = Signal()
    export_minimap_config_requested = Signal(str, bool)  # (map_name, also_deploy_to_game_dir)

    # 4d Signals
    balance_audit_requested = Signal()
    unstick_spawns_requested = Signal()
    mirror_axis_changed = Signal(object)                 # VmfMirrorAxis
    auto_detect_mirror_axis_requested = Signal()
    mirror_selected_requested = Signal()
    focus_object_requested = Signal(str)                 # object_id
    focus_position_requested = Signal(float, float, float)

    def __init__(self, parent: QWidget | None = None, *, split_sections: bool = False) -> None:
        super().__init__(parent)
        self._updating = False
        self._params_dirty = False
        self._overview_dirty = False
        self._split_sections = bool(split_sections)
        self._current_setup: VmfEmpiresMapSetup | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        self.tabs = QTabWidget(self)
        self.tabs.setDocumentMode(True)
        root.addWidget(self.tabs)

        self._build_params_and_overview_widgets()
        self._build_balance_tab()
        self._build_mirror_tab()

    # ------------------------------------------------------------------ Composable Match Setup & Overview/Export Widgets

    def _build_params_and_overview_widgets(self) -> None:
        params_box = QWidget(self)
        p_lay = QVBoxLayout(params_box)
        p_lay.setContentsMargins(0, 2, 0, 2)
        p_lay.setSpacing(6)

        self.params_status_label = QLabel("No VMF scene loaded.", params_box)
        self.params_status_label.setObjectName("hintLabel")
        self.params_status_label.setWordWrap(True)
        p_lay.addWidget(self.params_status_label)

        pgrid = QGridLayout()
        pgrid.setContentsMargins(0, 0, 0, 0)
        pgrid.setHorizontalSpacing(6)
        pgrid.setVerticalSpacing(4)
        pgrid.setColumnStretch(1, 1)
        pgrid.setColumnStretch(3, 1)

        self.be_tickets_spin = QSpinBox(params_box)
        self.be_tickets_spin.setRange(0, 99999)
        self.be_tickets_spin.setValue(200)
        self.nf_tickets_spin = QSpinBox(params_box)
        self.nf_tickets_spin.setRange(0, 99999)
        self.nf_tickets_spin.setValue(200)
        self.be_res_spin = QSpinBox(params_box)
        self.be_res_spin.setRange(0, 99999)
        self.be_res_spin.setSingleStep(50)
        self.be_res_spin.setValue(400)
        self.nf_res_spin = QSpinBox(params_box)
        self.nf_res_spin.setRange(0, 99999)
        self.nf_res_spin.setSingleStep(50)
        self.nf_res_spin.setValue(400)
        self.timelimit_spin = QSpinBox(params_box)
        self.timelimit_spin.setRange(0, 360)
        self.timelimit_spin.setSuffix(" min")
        self.timelimit_spin.setSpecialValueText("No limit")

        self.allowed_teams_combo = QComboBox(params_box)
        for val, lbl in EMPIRES_ALLOWED_TEAMS_CHOICES:
            self.allowed_teams_combo.addItem(lbl, val)
        self.theme_combo = QComboBox(params_box)
        for val, lbl in EMPIRES_MAP_THEME_CHOICES:
            self.theme_combo.addItem(lbl, val)
        self.eng_be_combo = QComboBox(params_box)
        self.eng_nf_combo = QComboBox(params_box)
        for val, lbl in EMPIRES_ENG_RESTRICT_CHOICES:
            self.eng_be_combo.addItem(lbl, val)
            self.eng_nf_combo.addItem(lbl, val)
        self.turret_combo = QComboBox(params_box)
        for val, lbl in EMPIRES_TURRET_RESTRICT_CHOICES:
            self.turret_combo.addItem(lbl, val)
        for cb in (
            self.allowed_teams_combo,
            self.theme_combo,
            self.eng_be_combo,
            self.eng_nf_combo,
            self.turret_combo,
        ):
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(6)
            cb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.eng_be_combo.setToolTip("Restrict BE engineer buildables (emp_info_params).")
        self.eng_nf_combo.setToolTip("Restrict NF engineer buildables (emp_info_params).")

        pgrid.addWidget(inspector_field_label(params_box, "BE Tickets", min_width=0), 0, 0)
        pgrid.addWidget(self.be_tickets_spin, 0, 1)
        pgrid.addWidget(inspector_field_label(params_box, "NF Tickets", min_width=0), 0, 2)
        pgrid.addWidget(self.nf_tickets_spin, 0, 3)

        pgrid.addWidget(inspector_field_label(params_box, "BE Res", min_width=0), 1, 0)
        pgrid.addWidget(self.be_res_spin, 1, 1)
        pgrid.addWidget(inspector_field_label(params_box, "NF Res", min_width=0), 1, 2)
        pgrid.addWidget(self.nf_res_spin, 1, 3)

        pgrid.addWidget(inspector_field_label(params_box, "Teams", min_width=0), 2, 0)
        pgrid.addWidget(self.allowed_teams_combo, 2, 1, 1, 3)
        pgrid.addWidget(inspector_field_label(params_box, "Camo / Theme", min_width=0), 3, 0)
        pgrid.addWidget(self.theme_combo, 3, 1)
        pgrid.addWidget(inspector_field_label(params_box, "Time Limit", min_width=0), 3, 2)
        pgrid.addWidget(self.timelimit_spin, 3, 3)

        pgrid.addWidget(inspector_field_label(params_box, "Turrets", min_width=0), 4, 0)
        pgrid.addWidget(self.turret_combo, 4, 1, 1, 3)
        pgrid.addWidget(inspector_field_label(params_box, "BE Eng", min_width=0), 5, 0)
        pgrid.addWidget(self.eng_be_combo, 5, 1)
        pgrid.addWidget(inspector_field_label(params_box, "NF Eng", min_width=0), 5, 2)
        pgrid.addWidget(self.eng_nf_combo, 5, 3)
        p_lay.addLayout(pgrid)

        flags_row = QHBoxLayout()
        flags_row.setContentsMargins(0, 0, 0, 0)
        flags_row.setSpacing(8)
        self.commander_cb = QCheckBox("Commander Mode", params_box)
        self.commander_cb.setChecked(True)
        self.auto_research_cb = QCheckBox("Auto Research", params_box)
        flags_row.addWidget(self.commander_cb)
        flags_row.addWidget(self.auto_research_cb)
        flags_row.addStretch(1)
        p_lay.addLayout(flags_row)
        self.params_widget = params_box

        # Overview bounds & scale + Direct Minimap/Config Export
        ov_box = QWidget(self)
        o_lay = QVBoxLayout(ov_box)
        o_lay.setContentsMargins(0, 2, 0, 2)
        o_lay.setSpacing(6)

        ov_hdr = QLabel("<b>Overview Bounds (emp_info_map_overview)</b>", ov_box)
        o_lay.addWidget(ov_hdr)
        ogrid = QGridLayout()
        ogrid.setContentsMargins(0, 0, 0, 0)
        ogrid.setHorizontalSpacing(6)
        ogrid.setVerticalSpacing(4)

        self.ov_min_x_spin = self._bound_spin(ov_box)
        self.ov_max_x_spin = self._bound_spin(ov_box)
        self.ov_north_y_spin = self._bound_spin(ov_box)
        self.ov_south_y_spin = self._bound_spin(ov_box)
        self.ov_scale_spin = QDoubleSpinBox(ov_box)
        self.ov_scale_spin.setRange(0.25, 64.0)
        self.ov_scale_spin.setDecimals(3)
        self.ov_scale_spin.setSingleStep(0.5)
        self.ov_scale_spin.setValue(8.0)

        ogrid.addWidget(inspector_field_label(ov_box, "West X", min_width=0), 0, 0)
        ogrid.addWidget(self.ov_min_x_spin, 0, 1)
        ogrid.addWidget(inspector_field_label(ov_box, "East X", min_width=0), 0, 2)
        ogrid.addWidget(self.ov_max_x_spin, 0, 3)
        ogrid.addWidget(inspector_field_label(ov_box, "North Y", min_width=0), 1, 0)
        ogrid.addWidget(self.ov_north_y_spin, 1, 1)
        ogrid.addWidget(inspector_field_label(ov_box, "South Y", min_width=0), 1, 2)
        ogrid.addWidget(self.ov_south_y_spin, 1, 3)
        ogrid.addWidget(inspector_field_label(ov_box, "Scale", min_width=0), 2, 0)
        ogrid.addWidget(self.ov_scale_spin, 2, 1)
        self.auto_fit_ov_btn = QPushButton("Auto-Fit Bounds", ov_box)
        self.auto_fit_ov_btn.setToolTip("Compute square north-up overview bounds enclosing the VMF scene.")
        self.auto_fit_ov_btn.clicked.connect(self.auto_fit_overview_requested.emit)
        ogrid.addWidget(self.auto_fit_ov_btn, 2, 2, 1, 2)
        o_lay.addLayout(ogrid)

        exp_hdr = QLabel("<b>1-Click Minimap & Map Config Export</b>", ov_box)
        o_lay.addWidget(exp_hdr)
        exp_row = QHBoxLayout()
        exp_row.setContentsMargins(0, 0, 0, 0)
        exp_row.setSpacing(6)
        self.map_name_edit = QLineEdit(ov_box)
        self.map_name_edit.setPlaceholderText("emp_my_map")
        self.deploy_game_cb = QCheckBox("Also deploy to Empires", ov_box)
        self.deploy_game_cb.setToolTip("Write copies to the configured Empires game directory as well.")
        exp_row.addWidget(inspector_field_label(ov_box, "Map", min_width=0))
        exp_row.addWidget(self.map_name_edit, 1)
        o_lay.addLayout(exp_row)
        o_lay.addWidget(self.deploy_game_cb)

        self.export_minimap_btn = QPushButton("Export Minimap (.vtf/.txt) + Map Config (.cfg)…", ov_box)
        self.export_minimap_btn.setToolTip(
            "Asynchronously exports materials/vgui/maps/<map>.vtf, materials/maps/<map>.vtf/.vmt, "
            "resource/maps/<map>.txt, and cfg/maps/<map>.cfg off the main thread."
        )
        self.export_minimap_btn.clicked.connect(self._emit_export_minimap)
        o_lay.addWidget(self.export_minimap_btn)

        self.export_status_label = QLabel("", ov_box)
        self.export_status_label.setObjectName("hintLabel")
        self.export_status_label.setWordWrap(True)
        o_lay.addWidget(self.export_status_label)
        self.overview_export_widget = ov_box

        # Zero-Apply live preview + 1-Undo coalesced commit wiring
        for spin in (
            self.be_tickets_spin,
            self.nf_tickets_spin,
            self.be_res_spin,
            self.nf_res_spin,
            self.timelimit_spin,
        ):
            spin.valueChanged.connect(self._on_params_live_changed)
            spin.editingFinished.connect(self._on_params_editing_finished)
        for combo in (
            self.allowed_teams_combo,
            self.theme_combo,
            self.eng_be_combo,
            self.eng_nf_combo,
            self.turret_combo,
        ):
            combo.currentIndexChanged.connect(lambda _idx: self._emit_params(record_history=True))
        for cb in (self.commander_cb, self.auto_research_cb):
            cb.toggled.connect(lambda _checked: self._emit_params(record_history=True))
        for spin in (
            self.ov_min_x_spin,
            self.ov_max_x_spin,
            self.ov_north_y_spin,
            self.ov_south_y_spin,
            self.ov_scale_spin,
        ):
            spin.valueChanged.connect(self._on_overview_live_changed)
            spin.editingFinished.connect(self._on_overview_editing_finished)

        if not self._split_sections:
            tab = QWidget(self.tabs)
            lay = QVBoxLayout(tab)
            lay.setContentsMargins(4, 6, 4, 4)
            lay.setSpacing(6)
            lay.addWidget(self.params_widget)
            lay.addWidget(self.overview_export_widget)
            self.tabs.addTab(tab, "Map Setup")

    # ------------------------------------------------------------------ Tab 2: Spawn & Balance Audit (4d)

    def _build_balance_tab(self) -> None:
        tab = QWidget(self.tabs)
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(4, 6, 4, 4)
        lay.setSpacing(6)

        self.balance_summary_label = QLabel("Click 'Run Audit' to check 32v32 spawns & balance.", tab)
        self.balance_summary_label.setObjectName("hintLabel")
        self.balance_summary_label.setWordWrap(True)
        lay.addWidget(self.balance_summary_label)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)
        self.run_balance_btn = QPushButton("Run Balance Audit", tab)
        self.run_balance_btn.clicked.connect(self.balance_audit_requested.emit)
        self.unstick_spawns_btn = QPushButton("Auto-Unstick Spawns", tab)
        self.unstick_spawns_btn.setToolTip("Snap sunken or floating team spawns to ground + 8 HU (1 Undo).")
        self.unstick_spawns_btn.setEnabled(False)
        self.unstick_spawns_btn.clicked.connect(self.unstick_spawns_requested.emit)
        btn_row.addWidget(self.run_balance_btn, 1)
        btn_row.addWidget(self.unstick_spawns_btn, 1)
        lay.addLayout(btn_row)

        lay.addWidget(QLabel("<b>Spawn Clearance & Issues (double-click to focus)</b>", tab))
        self.spawn_issues_list = QListWidget(tab)
        self.spawn_issues_list.setMaximumHeight(110)
        self.spawn_issues_list.itemDoubleClicked.connect(self._on_audit_item_double_clicked)
        lay.addWidget(self.spawn_issues_list)

        lay.addWidget(QLabel("<b>BE vs. NF Objective Distances (Resources & Flags)</b>", tab))
        self.balance_rows_list = QListWidget(tab)
        self.balance_rows_list.setMaximumHeight(125)
        self.balance_rows_list.itemDoubleClicked.connect(self._on_audit_item_double_clicked)
        lay.addWidget(self.balance_rows_list)

        self.tabs.addTab(tab, "Balance Audit")

    # ------------------------------------------------------------------ Tab 3: Mirror Symmetry Placement (4d)

    def _build_mirror_tab(self) -> None:
        tab = QWidget(self.tabs)
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(4, 6, 4, 4)
        lay.setSpacing(6)

        self.mirror_enabled_cb = QCheckBox("Enable Mirror Placement in 2D / 3D", tab)
        self.mirror_enabled_cb.setToolTip(
            "When enabled, placing any prop, building, spawn, crate, capture point, or decal "
            "simultaneously places its mirrored counterpart in 1 Undo step."
        )
        self.mirror_enabled_cb.toggled.connect(self._emit_mirror_axis_changed)
        lay.addWidget(self.mirror_enabled_cb)

        mgrid = QGridLayout()
        mgrid.setContentsMargins(0, 0, 0, 0)
        mgrid.setHorizontalSpacing(6)
        mgrid.setVerticalSpacing(4)

        self.mirror_mode_combo = QComboBox(tab)
        for mid, lbl in _MIRROR_MODE_CHOICES:
            self.mirror_mode_combo.addItem(lbl, mid)
        self.mirror_mode_combo.currentIndexChanged.connect(self._emit_mirror_axis_changed)

        self.mirror_cx_spin = self._bound_spin(tab)
        self.mirror_cx_spin.valueChanged.connect(self._emit_mirror_axis_changed)
        self.mirror_cy_spin = self._bound_spin(tab)
        self.mirror_cy_spin.valueChanged.connect(self._emit_mirror_axis_changed)
        self.mirror_angle_spin = QDoubleSpinBox(tab)
        self.mirror_angle_spin.setRange(-180.0, 180.0)
        self.mirror_angle_spin.setDecimals(1)
        self.mirror_angle_spin.setSuffix("°")
        self.mirror_angle_spin.setValue(90.0)
        self.mirror_angle_spin.valueChanged.connect(self._emit_mirror_axis_changed)

        mgrid.addWidget(inspector_field_label(tab, "Mode", min_width=0), 0, 0)
        mgrid.addWidget(self.mirror_mode_combo, 0, 1, 1, 3)
        mgrid.addWidget(inspector_field_label(tab, "Center X", min_width=0), 1, 0)
        mgrid.addWidget(self.mirror_cx_spin, 1, 1)
        mgrid.addWidget(inspector_field_label(tab, "Center Y", min_width=0), 1, 2)
        mgrid.addWidget(self.mirror_cy_spin, 1, 3)
        mgrid.addWidget(inspector_field_label(tab, "Axis Angle", min_width=0), 2, 0)
        mgrid.addWidget(self.mirror_angle_spin, 2, 1)
        self.mirror_swap_faction_cb = QCheckBox("Swap BE ↔ NF", tab)
        self.mirror_swap_faction_cb.setChecked(True)
        self.mirror_swap_faction_cb.toggled.connect(self._emit_mirror_axis_changed)
        mgrid.addWidget(self.mirror_swap_faction_cb, 2, 2, 1, 2)
        lay.addLayout(mgrid)

        act_row = QHBoxLayout()
        act_row.setContentsMargins(0, 0, 0, 0)
        act_row.setSpacing(6)
        self.auto_detect_axis_btn = QPushButton("Auto-Detect Axis", tab)
        self.auto_detect_axis_btn.setToolTip("Compute symmetry midpoint & axis from BE/NF bases or scene bounds.")
        self.auto_detect_axis_btn.clicked.connect(self.auto_detect_mirror_axis_requested.emit)
        self.mirror_selected_btn = QPushButton("Mirror Selected (1 Undo)", tab)
        self.mirror_selected_btn.setToolTip("Duplicate & mirror currently selected entities across this axis.")
        self.mirror_selected_btn.clicked.connect(self.mirror_selected_requested.emit)
        act_row.addWidget(self.auto_detect_axis_btn, 1)
        act_row.addWidget(self.mirror_selected_btn, 1)
        lay.addLayout(act_row)
        lay.addStretch(1)

        self.tabs.addTab(tab, "Mirror Sym")

    @staticmethod
    def _bound_spin(parent: QWidget) -> QDoubleSpinBox:
        sp = QDoubleSpinBox(parent)
        sp.setRange(-32768.0, 32768.0)
        sp.setDecimals(1)
        sp.setSingleStep(128.0)
        return sp

    # ------------------------------------------------------------------ Public Sync API

    def set_map_setup(self, setup: VmfEmpiresMapSetup | None) -> None:
        self._current_setup = setup
        self._params_dirty = False
        self._overview_dirty = False
        self._updating = True
        try:
            enabled = setup is not None
            for w in (
                self.be_tickets_spin,
                self.nf_tickets_spin,
                self.be_res_spin,
                self.nf_res_spin,
                self.timelimit_spin,
                self.allowed_teams_combo,
                self.theme_combo,
                self.eng_be_combo,
                self.eng_nf_combo,
                self.turret_combo,
                self.commander_cb,
                self.auto_research_cb,
                self.ov_min_x_spin,
                self.ov_max_x_spin,
                self.ov_north_y_spin,
                self.ov_south_y_spin,
                self.ov_scale_spin,
                self.auto_fit_ov_btn,
                self.export_minimap_btn,
                self.run_balance_btn,
                self.auto_detect_axis_btn,
                self.mirror_selected_btn,
            ):
                w.setEnabled(enabled)
            if setup is None:
                self.params_status_label.setText("No VMF scene loaded.")
                self.spawn_issues_list.clear()
                self.balance_rows_list.clear()
                self.export_status_label.setText("")
                return

            p = setup.params
            ov = setup.overview
            ent_tag = f"<code>emp_info_params</code> ({p.object_id})" if p.has_entity else "<i>No emp_info_params (creates automatically on edit)</i>"
            self.params_status_label.setText(
                f"{ent_tag} · Commanders: BE={p.be_commander_count}, NF={p.nf_commander_count}"
            )
            self.be_tickets_spin.setValue(p.be_tickets)
            self.nf_tickets_spin.setValue(p.nf_tickets)
            self.be_res_spin.setValue(p.be_resources)
            self.nf_res_spin.setValue(p.nf_resources)
            self.timelimit_spin.setValue(p.time_limit_minutes)
            self.commander_cb.setChecked(p.commander_enabled)
            self.auto_research_cb.setChecked(p.auto_research)
            self._set_combo_data(self.allowed_teams_combo, p.allowed_teams)
            self._set_combo_data(self.theme_combo, p.map_theme)
            self._set_combo_data(self.eng_be_combo, p.eng_restrict_be)
            self._set_combo_data(self.eng_nf_combo, p.eng_restrict_nf)
            self._set_combo_data(self.turret_combo, p.turret_restrict)

            self.ov_min_x_spin.setValue(ov.min_bounds_x)
            self.ov_max_x_spin.setValue(ov.max_bounds_x)
            self.ov_north_y_spin.setValue(ov.min_bounds_y)
            self.ov_south_y_spin.setValue(ov.max_bounds_y)
            self.ov_scale_spin.setValue(ov.scale)

            if not self.map_name_edit.text().strip():
                self.map_name_edit.setText(setup.map_name)
        finally:
            self._updating = False

    def set_balance_report(self, report: VmfBalanceAuditReport | None) -> None:
        self.spawn_issues_list.clear()
        self.balance_rows_list.clear()
        if report is None:
            self.balance_summary_label.setText("No VMF scene loaded.")
            self.unstick_spawns_btn.setEnabled(False)
            return

        stuck = report.stuck_spawns
        fixable = sum(1 for s in stuck if s.status in ("stuck_in_geometry", "floating") and s.ground_z is not None)
        self.unstick_spawns_btn.setEnabled(fixable > 0)

        badge_col = "#4ee38a" if report.ready_32v32 else "#f5b041"
        asym_r = f"{report.resource_asymmetry_pct:.1f}%" if report.resource_asymmetry_pct is not None else "n/a"
        asym_f = f"{report.cap_asymmetry_pct:.1f}%" if report.cap_asymmetry_pct is not None else "n/a"
        self.balance_summary_label.setText(
            f"<b style='color:{badge_col};'>Spawns (32v32):</b> BE {report.be_spawn_count}/{SPAWN_TARGET_PER_TEAM_32V32} "
            f"· NF {report.nf_spawn_count}/{SPAWN_TARGET_PER_TEAM_32V32} · Issues: <b>{len(stuck)}</b><br>"
            f"Anchors: {report.be_anchor_source} vs {report.nf_anchor_source}<br>"
            f"Resources ({len(report.resource_rows)}): {report.be_closer_resources} BE / {report.contested_resources} = / "
            f"{report.nf_closer_resources} NF (Δ {asym_r}) · Flags ({len(report.cap_point_rows)}): "
            f"{report.be_closer_caps} BE / {report.contested_caps} = / {report.nf_closer_caps} NF (Δ {asym_f})"
        )

        if not stuck:
            self.spawn_issues_list.addItem(QListWidgetItem("[OK] All placed team spawns pass 3D BVH clearance checks."))
        else:
            for item in stuck:
                li = QListWidgetItem(f"[{item.status.upper()}] {item.faction} {item.object_id}: {item.detail}")
                li.setData(Qt.ItemDataRole.UserRole, ("object", item.object_id, item.origin))
                self.spawn_issues_list.addItem(li)

        all_rows = (*report.resource_rows, *report.cap_point_rows)
        if not all_rows:
            self.balance_rows_list.addItem(QListWidgetItem("No emp_resource_point or emp_cap_point entities found."))
        else:
            for row in all_rows:
                tag = "RES" if row.kind == "resource" else "FLAG"
                be_s = f"{row.be_distance_hu:.0f}" if row.be_distance_hu is not None else "—"
                nf_s = f"{row.nf_distance_hu:.0f}" if row.nf_distance_hu is not None else "—"
                li = QListWidgetItem(f"[{tag}] {row.label}: BE {be_s} vs NF {nf_s} HU ({row.closer_team})")
                li.setData(Qt.ItemDataRole.UserRole, ("object", row.object_id, row.origin))
                self.balance_rows_list.addItem(li)

    def set_mirror_axis(self, axis: VmfMirrorAxis) -> None:
        self._updating = True
        try:
            self.mirror_enabled_cb.setChecked(axis.enabled)
            self._set_combo_data(self.mirror_mode_combo, axis.mode)
            self.mirror_cx_spin.setValue(axis.center_x)
            self.mirror_cy_spin.setValue(axis.center_y)
            self.mirror_angle_spin.setValue(axis.angle_deg)
            self.mirror_angle_spin.setEnabled(axis.mode == "custom_line")
            self.mirror_swap_faction_cb.setChecked(axis.swap_faction)
        finally:
            self._updating = False

    def set_export_busy(self, busy: bool, message: str = "") -> None:
        self.export_minimap_btn.setEnabled(not busy and self._current_setup is not None)
        if message:
            self.export_status_label.setText(message)

    def current_params(self) -> VmfEmpiresParams:
        base = self._current_setup.params if self._current_setup is not None else VmfEmpiresParams()
        return VmfEmpiresParams(
            object_id=base.object_id,
            has_entity=base.has_entity,
            be_tickets=int(self.be_tickets_spin.value()),
            nf_tickets=int(self.nf_tickets_spin.value()),
            be_resources=int(self.be_res_spin.value()),
            nf_resources=int(self.nf_res_spin.value()),
            allowed_teams=int(self.allowed_teams_combo.currentData() or 0),
            map_theme=int(self.theme_combo.currentData() or 0),
            auto_research=bool(self.auto_research_cb.isChecked()),
            commander_enabled=bool(self.commander_cb.isChecked()),
            time_limit_minutes=int(self.timelimit_spin.value()),
            eng_restrict_be=int(self.eng_be_combo.currentData() or 0),
            eng_restrict_nf=int(self.eng_nf_combo.currentData() or 0),
            turret_restrict=int(self.turret_combo.currentData() or 0),
            be_commander_count=base.be_commander_count,
            nf_commander_count=base.nf_commander_count,
        )

    def current_overview(self) -> VmfEmpiresOverviewSpec:
        base = self._current_setup.overview if self._current_setup is not None else VmfEmpiresOverviewSpec()
        return VmfEmpiresOverviewSpec(
            object_id=base.object_id,
            has_entity=base.has_entity,
            camera_origin=base.camera_origin,
            camera_angles=base.camera_angles,
            min_bounds_x=float(self.ov_min_x_spin.value()),
            max_bounds_x=float(self.ov_max_x_spin.value()),
            min_bounds_y=float(self.ov_north_y_spin.value()),
            max_bounds_y=float(self.ov_south_y_spin.value()),
            scale=float(self.ov_scale_spin.value()),
        )

    def current_mirror_axis(self) -> VmfMirrorAxis:
        mode = str(self.mirror_mode_combo.currentData() or "mirror_x")
        return VmfMirrorAxis(
            enabled=bool(self.mirror_enabled_cb.isChecked()),
            mode=mode,  # type: ignore[arg-type]
            center_x=float(self.mirror_cx_spin.value()),
            center_y=float(self.mirror_cy_spin.value()),
            angle_deg=float(self.mirror_angle_spin.value()),
            swap_faction=bool(self.mirror_swap_faction_cb.isChecked()),
        )

    # ------------------------------------------------------------------ Internal Slots

    @staticmethod
    def _set_combo_data(combo: QComboBox, value: object) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _on_params_live_changed(self, _value: int) -> None:
        if self._updating or self._current_setup is None:
            return
        self._params_dirty = True
        self._emit_params(record_history=False)

    def _on_params_editing_finished(self) -> None:
        if self._updating or self._current_setup is None or not self._params_dirty:
            return
        self._params_dirty = False
        self._emit_params(record_history=True)

    def _emit_params(self, *, record_history: bool) -> None:
        if self._updating or self._current_setup is None:
            return
        if record_history:
            self._params_dirty = False
        self.empires_params_changed.emit(self.current_params(), bool(record_history))

    def _on_overview_live_changed(self, _value: float) -> None:
        if self._updating or self._current_setup is None:
            return
        self._overview_dirty = True
        self._emit_overview(record_history=False)

    def _on_overview_editing_finished(self) -> None:
        if self._updating or self._current_setup is None or not self._overview_dirty:
            return
        self._overview_dirty = False
        self._emit_overview(record_history=True)

    def _emit_overview(self, *, record_history: bool) -> None:
        if self._updating or self._current_setup is None:
            return
        if record_history:
            self._overview_dirty = False
        self.empires_overview_changed.emit(self.current_overview(), bool(record_history))

    def _emit_export_minimap(self) -> None:
        name = self.map_name_edit.text().strip()
        if not name and self._current_setup is not None:
            name = self._current_setup.map_name
        self.export_minimap_config_requested.emit(name, bool(self.deploy_game_cb.isChecked()))

    def _emit_mirror_axis_changed(self, *_args) -> None:
        if self._updating:
            return
        axis = self.current_mirror_axis()
        self.mirror_angle_spin.setEnabled(axis.mode == "custom_line")
        self.mirror_axis_changed.emit(axis)

    def _on_audit_item_double_clicked(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(data, tuple) or len(data) < 3:
            return
        _kind, oid, origin = data
        if oid:
            self.focus_object_requested.emit(str(oid))
        elif origin is not None:
            self.focus_position_requested.emit(float(origin[0]), float(origin[1]), float(origin[2]))


__all__ = ["VmfEmpiresPanel"]
