"""Collapsible Outdoor Weather (``func_precipitation``) drawer for World & Style tabs (Etappe 4a.4).

Collapsed by default (0 px layout drift in the 4-tab sidebar). Zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from typing import Any, Sequence

from PySide6.QtCore import QSettings, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QWidget,
)

from core.brush_entities import BrushEntityRecord
from core.convex_brush import ConvexBrush
from core.weather_volumes import (
    DEFAULT_WEATHER_CELL_SIZE_HU,
    WEATHER_PRECIP_CHOICES,
    find_generated_weather_entity,
    normalize_precip_type,
)

from .collapsible_drawer import CollapsibleAdvancedSection
from .inspector_ui import inspector_field_label


class OutdoorWeatherDrawer(CollapsibleAdvancedSection):
    """Compact drawer for Roof-Aware Outdoor Weather (``func_precipitation``, 1 edict, 1 Undo)."""

    generate_weather_requested = Signal(dict)
    clear_weather_requested = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        settings: QSettings | None = None,
        settings_key: str = "studio/adv_outdoor_weather",
    ) -> None:
        super().__init__(
            "Outdoor Weather (func_precipitation)",
            parent,
            settings=settings,
            settings_key=settings_key,
            default_expanded=False,
            subtitle="Roof-aware snow/rain/ash volumes (dry interiors · 1 edict · 1 Undo)",
        )
        body = self.body_widget
        lay = self.content_layout

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(5)

        grid.addWidget(inspector_field_label(body, "Preset"), 0, 0)
        self.preset_combo = QComboBox(body)
        for code, label, _rgb, _def_d in WEATHER_PRECIP_CHOICES[:4]:
            self.preset_combo.addItem(label, label.lower())
        snow_idx = self.preset_combo.findData("snow")
        if snow_idx >= 0:
            self.preset_combo.setCurrentIndex(snow_idx)
        self.preset_combo.setToolTip("Source func_precipitation particle preset (Snow, Rain, Ash, Snowfall).")
        grid.addWidget(self.preset_combo, 0, 1)

        grid.addWidget(inspector_field_label(body, "Density"), 1, 0)
        self.density_spin = QSpinBox(body)
        self.density_spin.setRange(1, 100)
        self.density_spin.setValue(60)
        self.density_spin.setSuffix(" %")
        self.density_spin.setToolTip("func_precipitation renderamt density (1..100).")
        grid.addWidget(self.density_spin, 1, 1)

        grid.addWidget(inspector_field_label(body, "Ceiling Cap"), 2, 0)
        ceil_row = QHBoxLayout()
        ceil_row.setContentsMargins(0, 0, 0, 0)
        ceil_row.setSpacing(6)
        self.auto_ceiling_check = QCheckBox("Auto", body)
        self.auto_ceiling_check.setChecked(True)
        self.auto_ceiling_check.setToolTip(
            "Automatically cap precipitation below skybox lid / Commander sight ceiling."
        )
        self.ceiling_spin = QDoubleSpinBox(body)
        self.ceiling_spin.setRange(-16288.0, 16288.0)
        self.ceiling_spin.setSingleStep(64.0)
        self.ceiling_spin.setDecimals(0)
        self.ceiling_spin.setValue(2048.0)
        self.ceiling_spin.setSuffix(" HU")
        self.ceiling_spin.setEnabled(False)
        self.ceiling_spin.setToolTip("Explicit Commander-camera ceiling Z cap (HU).")
        self.auto_ceiling_check.toggled.connect(lambda chk: self.ceiling_spin.setEnabled(not chk))
        ceil_row.addWidget(self.auto_ceiling_check, 0)
        ceil_row.addWidget(self.ceiling_spin, 1)
        grid.addLayout(ceil_row, 2, 1)

        grid.addWidget(inspector_field_label(body, "Scan Cell"), 3, 0)
        self.cell_size_combo = QComboBox(body)
        for cs in (64, 128, 256):
            self.cell_size_combo.addItem(f"{cs} HU", cs)
        idx = self.cell_size_combo.findData(DEFAULT_WEATHER_CELL_SIZE_HU)
        if idx >= 0:
            self.cell_size_combo.setCurrentIndex(idx)
        self.cell_size_combo.setToolTip("Hammer-aligned XY scan cell size (smaller = tighter roof silhouettes).")
        grid.addWidget(self.cell_size_combo, 3, 1)

        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 2, 0, 0)
        btn_row.setSpacing(6)
        self.generate_btn = QPushButton("Generate / Refresh", body)
        self.generate_btn.setObjectName("primaryButton")
        self.generate_btn.setToolTip(
            "Generate or idempotently refresh roof-aware func_precipitation volumes (1 Undo step)."
        )
        self.generate_btn.clicked.connect(self._on_generate_clicked)
        self.clear_btn = QPushButton("Clear Weather", body)
        self.clear_btn.setObjectName("subtleButton")
        self.clear_btn.setEnabled(False)
        self.clear_btn.setToolTip("Remove Mapire-generated func_precipitation volumes (1 Undo step).")
        self.clear_btn.clicked.connect(self.clear_weather_requested.emit)
        btn_row.addWidget(self.generate_btn, 1)
        btn_row.addWidget(self.clear_btn, 0)
        lay.addLayout(btn_row)

        self.status_label = QLabel("No outdoor weather volumes.", body)
        self.status_label.setObjectName("hintLabel")
        self.status_label.setWordWrap(True)
        lay.addWidget(self.status_label)

    def current_config_dict(self) -> dict[str, Any]:
        """Return current UI weather settings as a plain config dict."""
        return {
            "preciptype": str(self.preset_combo.currentData() or "snow"),
            "density": int(self.density_spin.value()),
            "ceiling_z_hu": None if self.auto_ceiling_check.isChecked() else float(self.ceiling_spin.value()),
            "cell_size_hu": int(self.cell_size_combo.currentData() or DEFAULT_WEATHER_CELL_SIZE_HU),
        }

    def _on_generate_clicked(self) -> None:
        self.generate_weather_requested.emit(self.current_config_dict())

    def sync_from_brush_entities(
        self,
        brush_entities: Sequence[BrushEntityRecord],
        brushes: Sequence[ConvexBrush],
        *,
        enabled: bool = True,
    ) -> None:
        """Update drawer status badge & Clear button from active scene weather entity (no layout drift)."""
        self.generate_btn.setEnabled(bool(enabled))
        ent = find_generated_weather_entity(brush_entities)
        if ent is None:
            self.clear_btn.setEnabled(False)
            self.set_modified(False)
            self.set_badge("")
            self.status_label.setText("No outdoor weather volumes.")
            return
        props = ent.properties_dict()
        _code, label, _rgb, _def_d = normalize_precip_type(props.get("preciptype", "snow"))
        solids = sum(1 for b in brushes if b.brush_entity_id == ent.brush_entity_id)
        ceil_txt = props.get("_mapire_weather_ceiling_z", "")
        ceil_part = f" · cap {ceil_txt} HU" if ceil_txt else ""
        self.clear_btn.setEnabled(bool(enabled))
        self.set_modified(True, tooltip=f"Active {label} func_precipitation ({solids} solids)")
        self.set_badge(f"{label} · {solids}", tone="accent")
        self.status_label.setText(f"Active: {label} · {solids} solid{'s' if solids != 1 else ''}{ceil_part} (1 edict).")


__all__ = ["OutdoorWeatherDrawer"]
