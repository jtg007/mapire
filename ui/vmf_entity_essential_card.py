"""Context-aware Smart Essential Controls card for selected VMF entities (Precision Studio).

Pure Qt presentation widget with zero ``source.*`` or ``tools.*`` imports.  Surfaces the
mapper-essential controls for the selected entity type in plain language (zero engine jargon)
with live 3D preview and atomic 1-Undo commits:
- ``prop_static`` / model props: Model swap & same-model actions, Skin, Collision (Solid),
  Fade Preset, Cast Shadows & Foliage Lighting switches.
- ``light`` / ``light_spot`` / ``light_dynamic`` / ``light_environment``: Color swatch,
  Brightness scrub slider, plus Pitch, Inner/Outer Cone & Focus for spotlights.
- Empires Gameplay (``emp_*``, ``trigger_*``, ``info_player_*``): Name (targetname), Team pills,
  Enabled/Start Disabled switch & top FGD choices.
- Generic entities: Name (targetname) & top 3-4 non-technical FGD fields.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core.scene.entity_catalog import EntityClassMetadata, EntityKvSpec
from core.scene.interfaces import SceneObject
from core.scene.vmf_lights import is_vmf_light_classname
from core.stock_prop_scaling import (
    STOCK_PROP_SCALE_DEFAULT,
    STOCK_PROP_SCALE_MAX,
    STOCK_PROP_SCALE_MIN,
    STOCK_PROP_SCALE_STEP,
    quantize_stock_prop_scale,
)

from .inspector_ui import inspector_field_label
from .scrub_slider import ScrubSlider
from .studio_controls import (
    AxisScrubField,
    StudioColorSwatch,
    StudioToggleSwitch,
    format_source_color,
    parse_source_color,
)

_FADE_PRESETS: tuple[tuple[str, str, str], ...] = (
    ("Never (-1)", "-1", "0"),
    ("Near (1200–1800 HU)", "1200", "1800"),
    ("Medium (2400–3600 HU)", "2400", "3600"),
    ("Far (4800–6400 HU)", "4800", "6400"),
    ("Vista (8000–12000 HU)", "8000", "12000"),
)

_SOLID_CHOICES: tuple[tuple[str, str], ...] = (
    ("0 — Not Solid", "0"),
    ("2 — Bounding Box", "2"),
    ("6 — VPhysics (Exact)", "6"),
)

_SKIP_GENERIC_KEYS: frozenset[str] = frozenset(
    {
        "classname",
        "origin",
        "angles",
        "spawnflags",
        "targetname",
        "id",
        "hammerid",
        "model",
        "maxdxlevel",
        "mindxlevel",
        "mincpulevel",
        "maxcpulevel",
        "mingpulevel",
        "maxgpulevel",
        "fadescale",
        "screenspacefade",
        "performancemode",
    }
)


def classify_entity_essential_mode(obj: SceneObject | None) -> str:
    """Classify *obj* into ``prop``, ``light``, ``gameplay``, or ``generic`` essential control mode."""
    if obj is None:
        return "generic"
    cls = obj.classname.lower()
    mdl = str(obj.model or "").strip().lower()
    if is_vmf_light_classname(obj.classname) or cls == "light_environment":
        return "light"
    if cls.startswith("prop_") or mdl.endswith(".mdl"):
        return "prop"
    if cls.startswith(("emp_", "trigger_", "info_player_")):
        return "gameplay"
    return "generic"


def entity_supports_3d_preview(obj: SceneObject | None) -> bool:
    """Return True when *obj* has a meaningful 3D mesh/volume/directional-light preview (hides for point/logic)."""
    if obj is None:
        return False
    cls = obj.classname.lower()
    mdl = str(obj.model or "").strip()
    if mdl.lower().endswith(".mdl") or cls.startswith("prop_"):
        return True
    if mdl.startswith("*") or cls.startswith(("func_", "trigger_", "emp_comm_restrict", "emp_eng_restrict")):
        return True
    if cls in ("light_environment", "light_spot", "env_sun"):
        return True
    return False


def _kv_map(obj: SceneObject) -> dict[str, str]:
    return {str(k).lower(): str(v) for k, v in obj.kv}


def _safe_float(raw: str, default: float) -> float:
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return default


def _safe_int(raw: str, default: int) -> int:
    try:
        return int(round(float(str(raw).strip())))
    except (TypeError, ValueError):
        return default


class VmfEntityEssentialCard(QFrame):
    """Elevated contextual essential controls card tailored to prop, light, gameplay, or generic entities."""

    kv_changed = Signal(str, object, bool)  # (object_id, dict[str, str], record_history)
    prop_scale_previewed = Signal(float)
    prop_scale_committed = Signal(float)
    prop_scale_cancelled = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("inspectorSection")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        self._obj: SceneObject | None = None
        self._meta: EntityClassMetadata | None = None
        self._mode: str = "generic"
        self._updating: bool = False
        self._editable: bool = False
        self._team_kv_key: str = ""
        self._enabled_kv_key: str = ""
        self._enabled_inverted: bool = False
        self._dynamic_rows: list[QWidget] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 9, 10, 10)
        root.setSpacing(7)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(6)
        self.section_title = QLabel("ESSENTIAL PROPERTIES", self)
        self.section_title.setObjectName("inspectorSectionTitle")
        self.mode_badge = QLabel("", self)
        self.mode_badge.setObjectName("drawerStatusBadge")
        self.mode_badge.setVisible(False)
        hdr.addWidget(self.section_title, 1)
        hdr.addWidget(self.mode_badge, 0)
        root.addLayout(hdr)

        self._stack = QStackedWidget(self)
        self._stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._build_prop_page()
        self._build_light_page()
        self._build_gameplay_page()
        self._build_generic_page()
        root.addWidget(self._stack)
        self.setVisible(False)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(0, super().minimumSizeHint().height()))

    @property
    def active_mode(self) -> str:
        return self._mode

    def mount_model_actions_widget(self, widget: QWidget) -> None:
        """Mount ``VmfSingleModelBar`` directly at the top of the Prop essential controls."""
        widget.setParent(self._prop_page)
        self._prop_model_bar_host.addWidget(widget)

    # ------------------------------------------------------------------ Page builders

    def _build_prop_page(self) -> None:
        self._prop_page = QWidget(self._stack)
        lay = QVBoxLayout(self._prop_page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(7)

        self._prop_model_bar_host = QVBoxLayout()
        self._prop_model_bar_host.setContentsMargins(0, 0, 0, 0)
        self._prop_model_bar_host.setSpacing(0)
        lay.addLayout(self._prop_model_bar_host)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)

        self.prop_skin_spin = QSpinBox(self._prop_page)
        self.prop_skin_spin.setRange(0, 32)
        self.prop_skin_spin.setFixedHeight(28)
        self.prop_skin_spin.editingFinished.connect(self._on_prop_skin_committed)

        self.prop_solid_combo = QComboBox(self._prop_page)
        self.prop_solid_combo.setFixedHeight(28)
        self.prop_solid_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.prop_solid_combo.setMinimumContentsLength(6)
        for lbl, val in _SOLID_CHOICES:
            self.prop_solid_combo.addItem(lbl, val)
        self.prop_solid_combo.currentIndexChanged.connect(self._on_prop_solid_changed)

        self.prop_fade_combo = QComboBox(self._prop_page)
        self.prop_fade_combo.setFixedHeight(28)
        self.prop_fade_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.prop_fade_combo.setMinimumContentsLength(6)
        self.prop_fade_combo.addItem("Custom", None)
        for lbl, fmin, fmax in _FADE_PRESETS:
            self.prop_fade_combo.addItem(lbl, (fmin, fmax))
        self.prop_fade_combo.currentIndexChanged.connect(self._on_prop_fade_changed)

        grid.addWidget(inspector_field_label(self._prop_page, "Collision", min_width=64), 0, 0)
        grid.addWidget(self.prop_solid_combo, 0, 1)
        grid.addWidget(inspector_field_label(self._prop_page, "Skin", min_width=32), 0, 2)
        grid.addWidget(self.prop_skin_spin, 0, 3)
        grid.addWidget(inspector_field_label(self._prop_page, "Fade", min_width=64), 1, 0)
        grid.addWidget(self.prop_fade_combo, 1, 1, 1, 3)

        self._prop_scale_label = inspector_field_label(self._prop_page, "Scale", min_width=64)
        self.prop_scale_field = AxisScrubField(
            "",
            axis_key="z",
            minimum=STOCK_PROP_SCALE_MIN,
            maximum=STOCK_PROP_SCALE_MAX,
            step=STOCK_PROP_SCALE_STEP,
            decimals=2,
            suffix="×",
            parent=self._prop_page,
        )
        self.prop_scale_field.setToolTip(
            "Uniform prop_static scale on the 0.05 grid (0.25×–4.00×; live GPU preview, 1-Undo commit, Esc cancels)."
        )
        self.prop_scale_field.valuePreviewed.connect(self._on_prop_scale_previewed)
        self.prop_scale_field.valueCommitted.connect(self._on_prop_scale_committed)
        self.prop_scale_field.valueCancelled.connect(self._on_prop_scale_cancelled)
        self.prop_scale_reset_btn = QPushButton("1.00×", self._prop_page)
        self.prop_scale_reset_btn.setObjectName("subtleButton")
        self.prop_scale_reset_btn.setFixedHeight(28)
        self.prop_scale_reset_btn.setToolTip("Reset prop_static scale to 1.00× (zero-overhead original VPK model).")
        self.prop_scale_reset_btn.clicked.connect(self._on_prop_scale_reset)
        grid.addWidget(self._prop_scale_label, 2, 0)
        grid.addWidget(self.prop_scale_field, 2, 1, 1, 2)
        grid.addWidget(self.prop_scale_reset_btn, 2, 3)
        lay.addLayout(grid)

        sw_row = QHBoxLayout()
        sw_row.setContentsMargins(0, 2, 0, 0)
        sw_row.setSpacing(12)
        self.prop_shadows_switch = StudioToggleSwitch("Cast Shadows", self._prop_page)
        self.prop_shadows_switch.setToolTip("When off, sets disableshadows=1 for faster VRAD lighting.")
        self.prop_shadows_switch.toggled.connect(self._on_prop_shadows_toggled)
        self.prop_foliage_switch = StudioToggleSwitch("Foliage Light", self._prop_page)
        self.prop_foliage_switch.setToolTip(
            "Sets disableselfshadowing=1 & ignorenormals=1 (required for crisp VRAD -StaticPropPolys foliage)."
        )
        self.prop_foliage_switch.toggled.connect(self._on_prop_foliage_toggled)
        sw_row.addWidget(self.prop_shadows_switch, 1)
        sw_row.addWidget(self.prop_foliage_switch, 1)
        lay.addLayout(sw_row)
        self._stack.addWidget(self._prop_page)

    def _build_light_page(self) -> None:
        self._light_page = QWidget(self._stack)
        lay = QVBoxLayout(self._light_page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(7)

        color_row = QHBoxLayout()
        color_row.setContentsMargins(0, 0, 0, 0)
        color_row.setSpacing(8)
        color_row.addWidget(inspector_field_label(self._light_page, "Color", min_width=64), 0)
        self.light_color_swatch = StudioColorSwatch(include_intensity=False, show_text=True, parent=self._light_page)
        self.light_color_swatch.colorPreviewed.connect(lambda _t: self._emit_light_kv(record_history=False))
        self.light_color_swatch.colorCommitted.connect(lambda _t: self._emit_light_kv(record_history=True))
        color_row.addWidget(self.light_color_swatch, 1)
        lay.addLayout(color_row)

        self.light_brightness_slider = ScrubSlider(self._light_page)
        self.light_brightness_slider.setRange(10, 2000)
        self.light_brightness_slider.setSingleStep(10)
        self.light_brightness_slider.set_numeric_mapping(1.0, offset=0.0, decimals=0)
        self.light_brightness_slider.set_default_value(400)
        self.light_brightness_slider.set_emphasize_value(True)
        self.light_brightness_slider.set_display_text("Brightness", "400")
        self.light_brightness_slider.valueChanged.connect(self._on_light_brightness_changed)
        self.light_brightness_slider.sliderReleased.connect(lambda: self._emit_light_kv(record_history=True))
        lay.addWidget(self.light_brightness_slider)

        self.light_spot_group = QWidget(self._light_page)
        sp_grid = QGridLayout(self.light_spot_group)
        sp_grid.setContentsMargins(0, 0, 0, 0)
        sp_grid.setHorizontalSpacing(5)
        sp_grid.setVerticalSpacing(5)
        self.light_pitch_field = AxisScrubField(
            "Pitch", axis_key="x", minimum=-90.0, maximum=90.0, step=1.0, decimals=0, suffix="°", parent=self.light_spot_group
        )
        self.light_inner_cone = AxisScrubField(
            "Inner", axis_key="y", minimum=1.0, maximum=89.0, step=1.0, decimals=0, suffix="°", parent=self.light_spot_group
        )
        self.light_outer_cone = AxisScrubField(
            "Outer", axis_key="z", minimum=2.0, maximum=90.0, step=1.0, decimals=0, suffix="°", parent=self.light_spot_group
        )
        self.light_focus_field = AxisScrubField(
            "Focus", axis_key="neutral", minimum=0.0, maximum=10.0, step=0.5, decimals=1, parent=self.light_spot_group
        )
        sp_grid.addWidget(self.light_pitch_field, 0, 0)
        sp_grid.addWidget(self.light_focus_field, 0, 1)
        sp_grid.addWidget(self.light_inner_cone, 1, 0)
        sp_grid.addWidget(self.light_outer_cone, 1, 1)
        for field, key in (
            (self.light_pitch_field, "pitch"),
            (self.light_inner_cone, "_inner_cone"),
            (self.light_outer_cone, "_cone"),
            (self.light_focus_field, "_exponent"),
        ):
            field.valuePreviewed.connect(lambda v, k=key: self._emit_single_kv(k, f"{v:g}", record_history=False))
            field.valueCommitted.connect(lambda v, k=key: self._emit_single_kv(k, f"{v:g}", record_history=True))
        lay.addWidget(self.light_spot_group)
        self._stack.addWidget(self._light_page)

    def _build_gameplay_page(self) -> None:
        self._gameplay_page = QWidget(self._stack)
        lay = QVBoxLayout(self._gameplay_page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(7)

        name_row = QHBoxLayout()
        name_row.setContentsMargins(0, 0, 0, 0)
        name_row.setSpacing(8)
        name_row.addWidget(inspector_field_label(self._gameplay_page, "Name", min_width=64), 0)
        self.gameplay_name_edit = QLineEdit(self._gameplay_page)
        self.gameplay_name_edit.setPlaceholderText("targetname (optional)")
        self.gameplay_name_edit.setFixedHeight(28)
        self.gameplay_name_edit.editingFinished.connect(
            lambda: self._emit_single_kv("targetname", self.gameplay_name_edit.text().strip(), record_history=True)
        )
        name_row.addWidget(self.gameplay_name_edit, 1)
        lay.addLayout(name_row)

        self.gameplay_team_row = QWidget(self._gameplay_page)
        t_lay = QHBoxLayout(self.gameplay_team_row)
        t_lay.setContentsMargins(0, 0, 0, 0)
        t_lay.setSpacing(6)
        t_lay.addWidget(inspector_field_label(self.gameplay_team_row, "Team", min_width=64), 0)
        self.team_pills: dict[str, QToolButton] = {}
        for val, text in (("0", "Neutral"), ("2", "NF"), ("3", "BE")):
            btn = QToolButton(self.gameplay_team_row)
            btn.setObjectName("studioFilterChip")
            btn.setText(text)
            btn.setCheckable(True)
            btn.setFixedHeight(26)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, tv=val: self._on_team_pill_clicked(tv))
            t_lay.addWidget(btn, 1)
            self.team_pills[val] = btn
        lay.addWidget(self.gameplay_team_row)

        self.gameplay_enabled_switch = StudioToggleSwitch("Enabled at match start", self._gameplay_page)
        self.gameplay_enabled_switch.toggled.connect(self._on_gameplay_enabled_toggled)
        lay.addWidget(self.gameplay_enabled_switch)

        self._gameplay_extra_layout = QVBoxLayout()
        self._gameplay_extra_layout.setContentsMargins(0, 0, 0, 0)
        self._gameplay_extra_layout.setSpacing(6)
        lay.addLayout(self._gameplay_extra_layout)
        self._stack.addWidget(self._gameplay_page)

    def _build_generic_page(self) -> None:
        self._generic_page = QWidget(self._stack)
        lay = QVBoxLayout(self._generic_page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(7)

        name_row = QHBoxLayout()
        name_row.setContentsMargins(0, 0, 0, 0)
        name_row.setSpacing(8)
        name_row.addWidget(inspector_field_label(self._generic_page, "Name", min_width=64), 0)
        self.generic_name_edit = QLineEdit(self._generic_page)
        self.generic_name_edit.setPlaceholderText("targetname (optional)")
        self.generic_name_edit.setFixedHeight(28)
        self.generic_name_edit.editingFinished.connect(
            lambda: self._emit_single_kv("targetname", self.generic_name_edit.text().strip(), record_history=True)
        )
        name_row.addWidget(self.generic_name_edit, 1)
        lay.addLayout(name_row)

        self._generic_extra_layout = QVBoxLayout()
        self._generic_extra_layout.setContentsMargins(0, 0, 0, 0)
        self._generic_extra_layout.setSpacing(6)
        lay.addLayout(self._generic_extra_layout)
        self._stack.addWidget(self._generic_page)

    # ------------------------------------------------------------------ Public binding

    def set_entity(
        self,
        obj: SceneObject | None,
        *,
        meta: EntityClassMetadata | None = None,
        editable: bool = True,
    ) -> None:
        self._obj = obj
        self._meta = meta
        self._editable = bool(editable)
        if obj is None:
            self.setVisible(False)
            return

        self._mode = classify_entity_essential_mode(obj)
        self._updating = True
        try:
            kv = _kv_map(obj)
            if self._mode == "prop":
                self.section_title.setText("PROP SETTINGS")
                self.mode_badge.setText("Model")
                self.mode_badge.setVisible(True)
                self._sync_prop_controls(kv)
                self._stack.setCurrentWidget(self._prop_page)
            elif self._mode == "light":
                self.section_title.setText("LIGHT SETTINGS")
                self.mode_badge.setText("Live GPU")
                self.mode_badge.setVisible(True)
                self._sync_light_controls(obj, kv)
                self._stack.setCurrentWidget(self._light_page)
            elif self._mode == "gameplay":
                self.section_title.setText("GAMEPLAY SETTINGS")
                self.mode_badge.setText("Empires")
                self.mode_badge.setVisible(True)
                self._sync_gameplay_controls(kv)
                self._stack.setCurrentWidget(self._gameplay_page)
            else:
                self.section_title.setText("ENTITY SETTINGS")
                self.mode_badge.setVisible(False)
                self._sync_generic_controls(kv)
                self._stack.setCurrentWidget(self._generic_page)
            self._apply_enabled(self._editable)
            self.setVisible(True)
        finally:
            self._updating = False

    def _apply_enabled(self, enabled: bool) -> None:
        for w in (
            self.prop_skin_spin,
            self.prop_solid_combo,
            self.prop_fade_combo,
            self.prop_scale_field,
            self.prop_scale_reset_btn,
            self.prop_shadows_switch,
            self.prop_foliage_switch,
            self.light_color_swatch,
            self.light_brightness_slider,
            self.light_pitch_field,
            self.light_inner_cone,
            self.light_outer_cone,
            self.light_focus_field,
            self.gameplay_name_edit,
            self.gameplay_enabled_switch,
            self.generic_name_edit,
            *self.team_pills.values(),
            *self._dynamic_rows,
        ):
            w.setEnabled(enabled)

    def _clear_dynamic_rows(self) -> None:
        for lay in (self._gameplay_extra_layout, self._generic_extra_layout):
            while lay.count():
                item = lay.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.setParent(None)
                    w.deleteLater()
        self._dynamic_rows.clear()

    def _populate_dynamic_fgd_rows(
        self,
        target_layout: QVBoxLayout,
        parent: QWidget,
        kv: dict[str, str],
        *,
        exclude_keys: set[str],
        limit: int = 3,
    ) -> None:
        if self._meta is None:
            return
        candidates: list[EntityKvSpec] = []
        for spec in self._meta.keyvalues:
            kl = spec.name.lower()
            if kl in _SKIP_GENERIC_KEYS or kl in exclude_keys:
                continue
            candidates.append(spec)
            if len(candidates) >= limit:
                break
        label_counts: dict[str, int] = {}
        for spec in candidates:
            key_lbl = (spec.label or spec.name).strip().lower()
            label_counts[key_lbl] = label_counts.get(key_lbl, 0) + 1
        for spec in candidates:
            kl = spec.name.lower()
            base_lbl = (spec.label or spec.name).strip()
            display_lbl = spec.name if label_counts.get(base_lbl.lower(), 0) > 1 else base_lbl
            row_w = self._make_fgd_field_row(parent, spec, kv.get(kl, spec.default), display_label=display_lbl)
            target_layout.addWidget(row_w)
            self._dynamic_rows.append(row_w)

    def _make_fgd_field_row(
        self,
        parent: QWidget,
        spec: EntityKvSpec,
        cur_val: str,
        *,
        display_label: str | None = None,
    ) -> QWidget:
        wrap = QWidget(parent)
        row = QHBoxLayout(wrap)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        raw_lbl = (display_label or spec.label or spec.name).strip()
        if len(raw_lbl) > 22:
            raw_lbl = raw_lbl[:21].rstrip() + "…"
        lbl = inspector_field_label(wrap, raw_lbl, min_width=108)
        lbl.setToolTip(f"{spec.label} ({spec.name})\n{spec.description}".strip())
        row.addWidget(lbl, 0)
        if spec.choices:
            cb = QComboBox(wrap)
            cb.setFixedHeight(28)
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(6)
            matched = -1
            for idx, ch in enumerate(spec.choices):
                cb.addItem(ch.display_text, ch.value)
                if ch.value == cur_val:
                    matched = idx
            if matched >= 0:
                cb.setCurrentIndex(matched)
            cb.currentIndexChanged.connect(
                lambda _i, k=spec.name, box=cb: self._emit_single_kv(k, str(box.currentData() or ""), record_history=True)
            )
            row.addWidget(cb, 1)
        elif spec.value_type in ("color255", "color1"):
            sw = StudioColorSwatch(include_intensity=False, show_text=True, parent=wrap)
            sw.set_color_string(cur_val or "255 255 255")
            sw.colorCommitted.connect(lambda text, k=spec.name: self._emit_single_kv(k, text, record_history=True))
            row.addWidget(sw, 1)
        else:
            ed = QLineEdit(wrap)
            ed.setFixedHeight(28)
            ed.setText(cur_val)
            ed.setPlaceholderText(spec.default or spec.value_type)
            ed.editingFinished.connect(lambda k=spec.name, le=ed: self._emit_single_kv(k, le.text().strip(), record_history=True))
            row.addWidget(ed, 1)
        return wrap

    # ------------------------------------------------------------------ Sync helpers

    def _sync_prop_controls(self, kv: dict[str, str]) -> None:
        self.prop_skin_spin.setValue(max(0, min(32, _safe_int(kv.get("skin", "0"), 0))))
        solid_val = kv.get("solid", "6").strip() or "6"
        s_idx = self.prop_solid_combo.findData(solid_val)
        self.prop_solid_combo.setCurrentIndex(s_idx if s_idx >= 0 else 2)

        fmin = kv.get("fademindist", "-1").strip() or "-1"
        fmax = kv.get("fademaxdist", "0").strip() or "0"
        f_idx = 0
        for i in range(1, self.prop_fade_combo.count()):
            if self.prop_fade_combo.itemData(i) == (fmin, fmax):
                f_idx = i
                break
        self.prop_fade_combo.setCurrentIndex(f_idx)

        self.prop_shadows_switch.setChecked(kv.get("disableshadows", "0").strip() != "1")
        foliage_on = kv.get("disableselfshadowing", "0").strip() == "1" and kv.get("ignorenormals", "0").strip() == "1"
        self.prop_foliage_switch.setChecked(foliage_on)
        is_static_prop = self._obj is not None and self._obj.classname.strip().lower() == "prop_static"
        self._prop_scale_label.setVisible(is_static_prop)
        self.prop_scale_field.setVisible(is_static_prop)
        self.prop_scale_reset_btn.setVisible(is_static_prop)
        if is_static_prop and self._obj is not None:
            self.prop_scale_field.setValue(float(getattr(self._obj, "scale", 1.0)))

    def _sync_light_controls(self, obj: SceneObject, kv: dict[str, str]) -> None:
        raw_light = kv.get("_light", "255 245 220 400")
        r, g, b, inten = parse_source_color(raw_light, default=(255, 245, 220))
        bright = max(10, min(2000, inten if inten is not None else 400))
        self.light_color_swatch.set_rgb(r, g, b)
        self.light_brightness_slider.setValue(bright)
        self.light_brightness_slider.set_display_text("Brightness", str(bright))

        cls = obj.classname.lower()
        is_spot = cls == "light_spot"
        has_pitch = cls in ("light_spot", "light_environment")
        self.light_spot_group.setVisible(has_pitch)
        if has_pitch:
            self.light_pitch_field.setValue(_safe_float(kv.get("pitch", str(obj.angles[0] if obj.angles else -45.0)), -45.0))
            self.light_inner_cone.setVisible(is_spot)
            self.light_outer_cone.setVisible(is_spot)
            self.light_focus_field.setVisible(is_spot)
            if is_spot:
                self.light_inner_cone.setValue(_safe_float(kv.get("_inner_cone", "30"), 30.0))
                self.light_outer_cone.setValue(_safe_float(kv.get("_cone", "45"), 45.0))
                self.light_focus_field.setValue(_safe_float(kv.get("_exponent", "1"), 1.0))

    def _sync_gameplay_controls(self, kv: dict[str, str]) -> None:
        self._clear_dynamic_rows()
        self.gameplay_name_edit.setText(kv.get("targetname", ""))

        # Detect team KV if defined in FGD or already present on the entity
        team_candidates = ("team", "owningteam", "startteam", "filterteam", "emp_team")
        self._team_kv_key = ""
        for cand in team_candidates:
            if cand in kv or (self._meta is not None and self._meta.kv_by_name(cand) is not None):
                self._team_kv_key = cand
                break
        self.gameplay_team_row.setVisible(bool(self._team_kv_key))
        if self._team_kv_key:
            cur_team = kv.get(self._team_kv_key, "0").strip() or "0"
            for tv, btn in self.team_pills.items():
                btn.setChecked(tv == cur_team)

        # Detect StartDisabled / Enabled toggle
        self._enabled_kv_key = ""
        self._enabled_inverted = False
        if "startdisabled" in kv or (self._meta is not None and self._meta.kv_by_name("StartDisabled") is not None):
            self._enabled_kv_key = "StartDisabled"
            self._enabled_inverted = True
            self.gameplay_enabled_switch.setChecked(kv.get("startdisabled", "0").strip() != "1")
        elif "enabled" in kv or (self._meta is not None and self._meta.kv_by_name("Enabled") is not None):
            self._enabled_kv_key = "Enabled"
            self._enabled_inverted = False
            self.gameplay_enabled_switch.setChecked(kv.get("enabled", "1").strip() != "0")
        self.gameplay_enabled_switch.setVisible(bool(self._enabled_kv_key))

        exclude = {self._team_kv_key.lower(), self._enabled_kv_key.lower()}
        self._populate_dynamic_fgd_rows(self._gameplay_extra_layout, self._gameplay_page, kv, exclude_keys=exclude, limit=3)

    def _sync_generic_controls(self, kv: dict[str, str]) -> None:
        self._clear_dynamic_rows()
        self.generic_name_edit.setText(kv.get("targetname", ""))
        self._populate_dynamic_fgd_rows(self._generic_extra_layout, self._generic_page, kv, exclude_keys=set(), limit=4)

    # ------------------------------------------------------------------ Live 1-Undo emitters

    def _emit_single_kv(self, key: str, value: str, *, record_history: bool) -> None:
        if self._updating or self._obj is None or not key:
            return
        self.kv_changed.emit(self._obj.object_id, {key: str(value)}, bool(record_history))

    def _on_prop_skin_committed(self) -> None:
        self._emit_single_kv("skin", str(int(self.prop_skin_spin.value())), record_history=True)

    def _on_prop_solid_changed(self, _idx: int) -> None:
        val = self.prop_solid_combo.currentData()
        if val is not None:
            self._emit_single_kv("solid", str(val), record_history=True)

    def _on_prop_fade_changed(self, _idx: int) -> None:
        data = self.prop_fade_combo.currentData()
        if self._updating or self._obj is None or not isinstance(data, tuple):
            return
        self.kv_changed.emit(self._obj.object_id, {"fademindist": data[0], "fademaxdist": data[1]}, True)

    def _on_prop_shadows_toggled(self, checked: bool) -> None:
        self._emit_single_kv("disableshadows", "0" if checked else "1", record_history=True)

    def _on_prop_foliage_toggled(self, checked: bool) -> None:
        if self._updating or self._obj is None:
            return
        val = "1" if checked else "0"
        self.kv_changed.emit(self._obj.object_id, {"disableselfshadowing": val, "ignorenormals": val}, True)

    def _on_prop_scale_previewed(self, val: float) -> None:
        if self._updating or self._obj is None:
            return
        self.prop_scale_previewed.emit(quantize_stock_prop_scale(val))

    def _on_prop_scale_committed(self, val: float) -> None:
        if self._updating or self._obj is None:
            return
        q_val = quantize_stock_prop_scale(val)
        self._updating = True
        try:
            self.prop_scale_field.setValue(q_val)
        finally:
            self._updating = False
        self.prop_scale_committed.emit(q_val)

    def _on_prop_scale_cancelled(self, _restored: float) -> None:
        if self._updating or self._obj is None:
            return
        self.prop_scale_cancelled.emit()

    def _on_prop_scale_reset(self) -> None:
        if self._updating or self._obj is None:
            return
        self._updating = True
        try:
            self.prop_scale_field.setValue(STOCK_PROP_SCALE_DEFAULT)
        finally:
            self._updating = False
        self.prop_scale_committed.emit(STOCK_PROP_SCALE_DEFAULT)

    def _on_light_brightness_changed(self, val: int) -> None:
        self.light_brightness_slider.set_display_text("Brightness", str(int(val)))
        if self._updating or self._obj is None:
            return
        rec = not self.light_brightness_slider.isSliderDown()
        self._emit_light_kv(record_history=rec)

    def _emit_light_kv(self, *, record_history: bool) -> None:
        if self._updating or self._obj is None:
            return
        r, g, b = self.light_color_swatch.rgb()
        bright = int(self.light_brightness_slider.value())
        self.kv_changed.emit(self._obj.object_id, {"_light": format_source_color(r, g, b, bright)}, bool(record_history))

    def _on_team_pill_clicked(self, team_val: str) -> None:
        if self._updating or not self._team_kv_key:
            return
        for tv, btn in self.team_pills.items():
            was = btn.blockSignals(True)
            btn.setChecked(tv == team_val)
            btn.blockSignals(was)
        self._emit_single_kv(self._team_kv_key, team_val, record_history=True)

    def _on_gameplay_enabled_toggled(self, checked: bool) -> None:
        if self._updating or not self._enabled_kv_key:
            return
        val = ("0" if checked else "1") if self._enabled_inverted else ("1" if checked else "0")
        self._emit_single_kv(self._enabled_kv_key, val, record_history=True)


__all__ = [
    "VmfEntityEssentialCard",
    "classify_entity_essential_mode",
    "entity_supports_3d_preview",
]
