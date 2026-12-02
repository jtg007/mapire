"""Simple editor mode (D-142): presets and plain words instead of raw Source numbers.

The simple controls never write project state themselves.  They set the
existing expert widgets of :class:`TerrainSettingsPanel` and call its single
``apply_controls_to_draft`` path, so undo/redo, validation and the exported
heights are exactly those of the expert mode.  Every simple control maps to
named ``TerrainSettings`` fields (tests/test_simple_mode.py).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from math import isfinite

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from core import (
    BorderStyle,
    BUILTIN_TEXTURE_PRESETS,
    CompoundCommand,
    LAYOUT_SHAPED_STYLES,
    LayoutAnalysisResult,
    ProjectState,
    SEED_MAX,
    SEED_MIN,
    SetTerrainSettings,
    SetTextures,
    TerrainAnalysisResult,
    TerrainResult,
    TerrainStyle,
    TextureSettings,
    has_layout,
    landscape_profile,
    layout_signature,
    pick_random_variant,
)
from core.analysis.sightlines import SightlineResult
from core.terrain_settings import TerrainSettings, TerrainVariation, WallShape

from .branding import ui_icon
from .terrain_panel import TerrainSettingsPanel


@dataclass(frozen=True)
class LandscapeLook:
    """A named look: exact TerrainSettings values plus a starting height."""

    key: str
    title: str
    description: str
    style: TerrainStyle
    wall_shape: WallShape
    variation: TerrainVariation
    default_height_hu: float
    # Canyon shaping fields (LANDSCAPE_FIELDS names); ignored by the other styles.
    shaping: tuple[tuple[str, float], ...] = ()
    # Additional TerrainSettings fields not represented as expert landscape spinboxes.
    extra_settings: tuple[tuple[str, float], ...] = ()
    # Applied when switching to this look while decoration is still 0 (off).
    default_decoration: float | None = None


# Canyon = the verified high-end reference landscape (examples/canyon_paths, compiled and seen in game, D-127..D-153).
_CANYON = (
    ("wall_roughness_hu", 600.0),
    ("wall_erosion_hu", 220.0),
    ("wall_terrace_hu", 320.0),
    ("slope_irregularity_hu", 500.0),
    ("smoothing_sigma_hu", 150.0),
    ("junction_basin_radius_hu", 1800.0),
    ("floor_hills_hu", 220.0),
    ("edge_ridge_hu", 900.0),
    ("route_track_width_hu", 384.0),
    ("ground_patch_strength", 0.2),
)
_CANYON_EXTRA = (
    ("floor_relief_hu", 512.0),
    ("floor_relief_wavelength_hu", 4096.0),
)

# Coast: coastal cliffs, sandy crescent bays, headlands & open ocean horizon.
_COAST = (
    ("wall_roughness_hu", 420.0),
    ("wall_erosion_hu", 180.0),
    ("wall_terrace_hu", 260.0),
    ("slope_irregularity_hu", 400.0),
    ("smoothing_sigma_hu", 140.0),
    ("junction_basin_radius_hu", 1400.0),
    ("floor_hills_hu", 120.0),
    ("edge_ridge_hu", 500.0),
    ("route_track_width_hu", 384.0),
    ("ground_patch_strength", 0.18),
)
_COAST_EXTRA = (
    ("floor_relief_hu", 256.0),
    ("floor_relief_wavelength_hu", 4096.0),
)

# Islands: tropical volcanic archipelago linked by driveable sandbars/causeways & 360° ocean.
_ISLANDS = (
    ("wall_roughness_hu", 460.0),
    ("wall_erosion_hu", 170.0),
    ("wall_terrace_hu", 280.0),
    ("slope_irregularity_hu", 380.0),
    ("smoothing_sigma_hu", 130.0),
    ("junction_basin_radius_hu", 1400.0),
    ("floor_hills_hu", 100.0),
    ("edge_ridge_hu", 0.0),
    ("route_track_width_hu", 384.0),
    ("ground_patch_strength", 0.16),
)
_ISLANDS_EXTRA = (
    ("floor_relief_hu", 192.0),
    ("floor_relief_wavelength_hu", 4096.0),
)

# Highlands: multi-elevation glacial valley & elevated tactical plateaus with vehicle ramps.
_HIGHLANDS = (
    ("wall_roughness_hu", 560.0),
    ("wall_erosion_hu", 240.0),
    ("wall_terrace_hu", 320.0),
    ("slope_irregularity_hu", 420.0),
    ("smoothing_sigma_hu", 160.0),
    ("junction_basin_radius_hu", 1500.0),
    ("floor_hills_hu", 180.0),
    ("edge_ridge_hu", 850.0),
    ("route_track_width_hu", 384.0),
    ("ground_patch_strength", 0.18),
)
_HIGHLANDS_EXTRA = (
    ("floor_relief_hu", 384.0),
    ("floor_relief_wavelength_hu", 4096.0),
)

# Mesa: arid desert basin with wind-carved sand dunes & Monument-Valley flat-topped caprock mesas.
_MESA = (
    ("wall_roughness_hu", 480.0),
    ("wall_erosion_hu", 160.0),
    ("wall_terrace_hu", 240.0),
    ("slope_irregularity_hu", 450.0),
    ("smoothing_sigma_hu", 120.0),
    ("junction_basin_radius_hu", 1600.0),
    ("floor_hills_hu", 170.0),
    ("edge_ridge_hu", 650.0),
    ("route_track_width_hu", 384.0),
    ("ground_patch_strength", 0.22),
)
_MESA_EXTRA = (
    ("floor_relief_hu", 256.0),
    ("floor_relief_wavelength_hu", 4096.0),
)

LOOKS: tuple[LandscapeLook, ...] = (
    LandscapeLook(
        "canyon", "Canyon", "Steep stratified rock canyons with terraced ledges, erosion gullies, vista pass and lush valley floor.",
        TerrainStyle.CANYON, WallShape.CLIFF, TerrainVariation.SMOOTH, 1536.0, _CANYON, _CANYON_EXTRA, 2.0,
    ),
    LandscapeLook(
        "coast", "Coast", "Dramatic coastal cliffs, crescent beaches, headlands, inland passes and an open ocean horizon.",
        TerrainStyle.COAST, WallShape.CLIFF, TerrainVariation.SMOOTH, 1280.0, _COAST, _COAST_EXTRA, 2.0,
    ),
    LandscapeLook(
        "islands", "Islands", "Tropical volcanic archipelago with harbor islands, palm beaches, driveable sandbars and 360° ocean.",
        TerrainStyle.ISLANDS, WallShape.CLIFF, TerrainVariation.SMOOTH, 1152.0, _ISLANDS, _ISLANDS_EXTRA, 2.0,
    ),
    LandscapeLook(
        "highlands", "Highlands", "Multi-elevation alpine valley and elevated tactical plateaus linked by vehicle ramps and snow peaks.",
        TerrainStyle.HIGHLANDS, WallShape.CLIFF, TerrainVariation.SMOOTH, 1664.0, _HIGHLANDS, _HIGHLANDS_EXTRA, 2.0,
    ),
    LandscapeLook(
        "mesa", "Mesa", "Sun-baked desert basin with wind-carved sand dunes, flat-topped sandstone mesas and dry wadis.",
        TerrainStyle.MESA, WallShape.CLIFF, TerrainVariation.SMOOTH, 1408.0, _MESA, _MESA_EXTRA, 1.5,
    ),
)
LEGACY_LOOK_ALIASES: dict[str, str] = {"rugged_canyon": "canyon"}
CUSTOM_LOOK = "custom"
_BUILTIN_PRESETS_BY_KEY = {preset.key: preset for preset in BUILTIN_TEXTURE_PRESETS}

# Editor templates, not engine limits.  Large = the example map (28672 x 20480, compiled and played by bots).
MAP_SIZES: tuple[tuple[str, float, float], ...] = (
    ("Tiny (layout test)", 8192.0, 4096.0),
    ("Small", 16384.0, 12288.0),
    ("Medium", 22528.0, 16384.0),
    ("Large", 28672.0, 20480.0),
)

HEIGHT_STEP_HU = 128.0
HEIGHT_MAX_HU = 3072.0
DECORATION_STEP = 0.5
DECORATION_MAX = 4.0


def look_for_settings(settings: TerrainSettings) -> str:
    """Return the key of the look the settings match exactly, else ``CUSTOM_LOOK``."""

    for look in LOOKS:
        if (settings.style, settings.wall_shape, settings.variation) != (look.style, look.wall_shape, look.variation):
            continue
        if all(abs(getattr(settings, name) - value) < 1e-6 for name, value in (*look.shaping, *look.extra_settings)):
            return look.key
    return CUSTOM_LOOK


def height_words(height_hu: float) -> str:
    if height_hu <= 0:
        return "None"
    if height_hu < 1024:
        return "Low"
    if height_hu <= 1792:
        return "Medium"
    if height_hu <= 2432:
        return "High"
    return "Very high"


def decoration_words(density: float) -> str:
    if density <= 0:
        return "None"
    if density <= 1.0:
        return "Sparse"
    if density <= 2.0:
        return "Normal"
    if density <= 3.0:
        return "Dense"
    return "Very dense"


def size_label(width_hu: float, height_hu: float) -> str:
    for title, width, height in MAP_SIZES:
        if abs(width - width_hu) < 0.5 and abs(height - height_hu) < 0.5:
            return title
    return "Custom"


class ScrubSlider(QSlider):
    """Blender/Gaea-style horizontal value scrub bar preserving the full ``QSlider`` API."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._left_text = ""
        self._right_text = ""
        self._hovered = False
        self.setFixedHeight(26)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setMouseTracking(True)

    def set_display_text(self, left_text: str, right_text: str = "") -> None:
        self._left_text = left_text
        self._right_text = right_text
        self.update()

    def _value_for_x(self, x: float) -> int:
        span = max(1, self.maximum() - self.minimum())
        usable = max(1.0, float(self.width() - 4))
        frac = max(0.0, min(1.0, (x - 2.0) / usable))
        return int(round(self.minimum() + frac * span))

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self.setSliderDown(True)
            self.setValue(self._value_for_x(event.position().x()))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self.isSliderDown() and self.isEnabled():
            self.setValue(self._value_for_x(event.position().x()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() == Qt.MouseButton.LeftButton and self.isSliderDown():
            self.setValue(self._value_for_x(event.position().x()))
            self.setSliderDown(False)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.5, 0.5, max(1.0, self.width() - 1.0), max(1.0, self.height() - 1.0))
        path = QPainterPath()
        path.addRoundedRect(rect, 4.0, 4.0)

        enabled = self.isEnabled()
        painter.fillPath(path, QColor("#151618" if enabled else "#191a1d"))

        span = max(1, self.maximum() - self.minimum())
        frac = max(0.0, min(1.0, (self.value() - self.minimum()) / float(span)))
        fill_w = rect.width() * frac
        if fill_w > 0.5:
            painter.save()
            painter.setClipPath(path)
            fill_rect = QRectF(rect.left(), rect.top(), fill_w, rect.height())
            painter.fillRect(fill_rect, QColor(92, 156, 230, 44 if enabled else 18))
            if enabled:
                painter.fillRect(QRectF(rect.left() + max(0.0, fill_w - 2.0), rect.top(), 2.0, rect.height()), QColor("#5c9ce6"))
            painter.restore()

        border_hex = "#5c9ce6" if self.isSliderDown() else ("#3d414b" if self._hovered and enabled else "#2c2f36")
        painter.setPen(QPen(QColor(border_hex), 1.0))
        painter.drawPath(path)

        text_rect = rect.adjusted(8.0, 0.0, -8.0, 0.0)
        painter.setPen(QColor("#e5e7eb" if enabled else "#666c78"))
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._left_text)

        if self._right_text:
            mono = QFont(painter.font())
            mono.setStyleHint(QFont.StyleHint.Monospace)
            mono.setPointSizeF(max(8.0, mono.pointSizeF() - 0.7))
            painter.setFont(mono)
            painter.setPen(QColor("#848a96" if enabled else "#525763"))
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self._right_text)
        painter.end()


def _inspector_section(parent: QWidget, title: str, right_widget: QWidget | None = None) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame(parent)
    frame.setObjectName("inspectorSection")
    frame.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    outer = QVBoxLayout(frame)
    outer.setContentsMargins(12, 8, 12, 9)
    outer.setSpacing(6)
    hdr = QHBoxLayout()
    hdr.setContentsMargins(0, 0, 0, 0)
    hdr.setSpacing(6)
    lbl = QLabel(title, frame)
    lbl.setObjectName("inspectorSectionTitle")
    hdr.addWidget(lbl)
    hdr.addStretch(1)
    if right_widget is not None:
        hdr.addWidget(right_widget)
    outer.addLayout(hdr)
    return frame, outer


class SimpleTerrainPanel(QFrame):
    """Flat, beginner-friendly inspector sections driving the expert terrain controls."""

    compare_variants_requested = Signal()
    variant_applied = Signal(str)

    def __init__(self, settings_panel: TerrainSettingsPanel, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.settings_panel = settings_panel
        self._syncing = False
        self._random = random.SystemRandom()
        self._auto_layout_sig: object | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- Section 1: Landscape Preset ----
        self.look_combo = QComboBox(self)
        for look in LOOKS:
            self.look_combo.addItem(look.title, look.key)
            self.look_combo.setItemData(self.look_combo.count() - 1, look.description, Qt.ItemDataRole.ToolTipRole)
        self.look_combo.addItem("Custom (set in expert mode)", CUSTOM_LOOK)
        self.look_hint = QLabel(self)
        self.look_hint.setObjectName("hintLabel")
        self.look_hint.setWordWrap(True)

        preset_count = QLabel(f"{len(LOOKS)} archetypes", self)
        preset_count.setObjectName("hintLabel")
        sec_preset, preset_layout = _inspector_section(self, "LANDSCAPE PRESET", preset_count)
        preset_form = QFormLayout()
        preset_form.setContentsMargins(0, 0, 0, 0)
        preset_form.setHorizontalSpacing(10)
        preset_form.setVerticalSpacing(6)
        preset_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        arch_lbl = QLabel("Archetype", sec_preset)
        arch_lbl.setObjectName("inspectorFieldLabel")
        arch_lbl.setMinimumWidth(78)
        preset_form.addRow(arch_lbl, self.look_combo)
        preset_layout.addLayout(preset_form)
        preset_layout.addWidget(self.look_hint)
        root.addWidget(sec_preset)

        # ---- Section 2: Shape & Scale ----
        self.height_slider = ScrubSlider(self)
        self.height_slider.setRange(0, int(HEIGHT_MAX_HU / HEIGHT_STEP_HU))
        self.height_slider.setPageStep(2)
        self.height_value = QLabel(self)
        self.height_value.setVisible(False)

        self.decoration_slider = ScrubSlider(self)
        self.decoration_slider.setRange(0, int(DECORATION_MAX / DECORATION_STEP))
        self.decoration_slider.setPageStep(2)
        self.decoration_value = QLabel(self)
        self.decoration_value.setVisible(False)
        self.decoration_slider.setToolTip("Trees, rocks and bushes beside the routes.")

        self.size_combo = QComboBox(self)
        for title, width, height in MAP_SIZES:
            self.size_combo.addItem(f"{title}  ·  {width / 1024:g}k × {height / 1024:g}k", (width, height))
        self.size_combo.addItem("Custom (set in expert mode)", None)
        self.size_combo.setToolTip(
            "Playable area. Scales existing bases, routes and resources proportionally to fit the new size."
        )

        self.border_combo = QComboBox(self)
        self.border_combo.addItem("Natural rock edge", BorderStyle.ROCK_EDGE)
        self.border_combo.addItem("Fortified wall", BorderStyle.FORTIFIED_WALL)

        sec_shape, shape_layout = _inspector_section(self, "SHAPE & SCALE")
        shape_form = QFormLayout()
        shape_form.setContentsMargins(0, 0, 0, 0)
        shape_form.setHorizontalSpacing(10)
        shape_form.setVerticalSpacing(7)
        shape_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for text, field in (
            ("Height", self.height_slider),
            ("Decoration", self.decoration_slider),
            ("Map size", self.size_combo),
            ("Map border", self.border_combo),
        ):
            lbl = QLabel(text, sec_shape)
            lbl.setObjectName("inspectorFieldLabel")
            lbl.setMinimumWidth(78)
            shape_form.addRow(lbl, field)
        shape_layout.addLayout(shape_form)
        root.addWidget(sec_shape)

        # ---- Section 3: Seed & Variations ----
        self.variant_label = QLabel(self)
        self.variant_label.setStyleSheet("font-family: monospace; color: #e5e7eb;")
        self.variant_label.setToolTip("Same layout and settings + same variant number = the same terrain every time.")
        self.new_variant_button = QPushButton(" Reroll Terrain", self)
        self.new_variant_button.setIcon(ui_icon("reroll", 14))
        self.new_variant_button.setIconSize(QSize(14, 14))
        self.new_variant_button.setToolTip(
            "Roll a new verified terrain seed and generate immediately. "
            "Keeps your current layout (or empty map) unchanged."
        )
        self.random_map_button = QPushButton(" Layout + Terrain", self)
        self.random_map_button.setIcon(ui_icon("shuffle", 14))
        self.random_map_button.setIconSize(QSize(14, 14))
        self.random_map_button.setToolTip(
            "Generate a landscape-tailored symmetric layout (bases, resources, junctions, routes) "
            "with a verified terrain seed and generate immediately."
        )
        self.compare_button = QPushButton("Compare Variants Side-by-Side…", self)
        self.compare_button.setObjectName("subtleButton")
        self.compare_button.setToolTip("Generate several variants side by side and pick the best one.")

        sec_seed, seed_layout = _inspector_section(self, "SEED & VARIATIONS", self.variant_label)
        random_row = QHBoxLayout()
        random_row.setContentsMargins(0, 0, 0, 0)
        random_row.setSpacing(6)
        random_row.addWidget(self.new_variant_button, 1)
        random_row.addWidget(self.random_map_button, 1)
        seed_layout.addLayout(random_row)
        seed_layout.addWidget(self.compare_button)
        root.addWidget(sec_seed)

        self.look_combo.activated.connect(self._look_chosen)
        self.height_slider.valueChanged.connect(self._height_moved)
        self.height_slider.sliderReleased.connect(self._commit_height)
        self.decoration_slider.valueChanged.connect(self._decoration_moved)
        self.decoration_slider.sliderReleased.connect(self._commit_decoration)
        self.size_combo.activated.connect(self._size_chosen)
        self.border_combo.activated.connect(self._border_chosen)
        self.new_variant_button.clicked.connect(self._roll_terrain_clicked)
        self.random_map_button.clicked.connect(self._roll_random_map_clicked)
        self.compare_button.clicked.connect(self.compare_variants_requested)

    # ------------------------------------------------------------------ state → widgets
    def set_state(self, state: ProjectState) -> None:
        settings = state.terrain_settings
        self._syncing = True
        try:
            key = look_for_settings(settings)
            self.look_combo.setCurrentIndex(self.look_combo.findData(key))
            look = next((item for item in LOOKS if item.key == key), None)
            self.look_hint.setText(
                look.description if look else "Hand-tuned values – switch on Expert mode to see every setting."
            )
            shaped = settings.style in LAYOUT_SHAPED_STYLES
            self.height_slider.setValue(round(settings.terrain_height_hu / HEIGHT_STEP_HU))
            self.height_slider.setEnabled(settings.style is not TerrainStyle.CUSTOM_HEIGHTMAP)
            self._show_height(settings.terrain_height_hu)
            self.decoration_slider.setValue(round(settings.cover_density / DECORATION_STEP))
            self.decoration_slider.setEnabled(shaped)
            self._show_decoration(settings.cover_density if shaped else 0.0, shaped)
            size_index = next(
                (
                    index
                    for index, (_t, width, height) in enumerate(MAP_SIZES)
                    if abs(width - state.map_width_hu) < 0.5 and abs(height - state.map_height_hu) < 0.5
                ),
                len(MAP_SIZES),
            )
            self.size_combo.setItemText(
                len(MAP_SIZES),
                f"Custom  ·  {state.map_width_hu / 1024:g}k × {state.map_height_hu / 1024:g}k",
            )
            self.size_combo.setCurrentIndex(size_index)
            self.border_combo.setCurrentIndex(self.border_combo.findData(state.border_style))
            self.variant_label.setText(f"#{state.seed}")
            if self._auto_layout_sig is not None and layout_signature(state) != self._auto_layout_sig:
                self._auto_layout_sig = None
        finally:
            self._syncing = False

    def _show_height(self, height_hu: float) -> None:
        word = height_words(height_hu)
        self.height_value.setText(f"{word}  ·  {height_hu:g}")
        self.height_slider.set_display_text(word, f"{height_hu:g} HU")

    def _show_decoration(self, density: float, available: bool = True) -> None:
        word = decoration_words(density) if available else "Unavailable"
        self.decoration_value.setText(word)
        self.decoration_slider.set_display_text(word, f"{density:g}×" if available else "")

    # ------------------------------------------------------------------ widgets → expert controls
    def _apply(self) -> bool:
        return self.settings_panel.apply_controls_to_draft()

    def apply_look(self, key: str) -> bool:
        canonical = LEGACY_LOOK_ALIASES.get(key, key)
        look = next((item for item in LOOKS if item.key == canonical), None)
        if look is None:
            return False
        panel = self.settings_panel
        for combo, value in (
            (panel.style_combo, look.style),
            (panel.wall_combo, look.wall_shape),
            (panel.variation_combo, look.variation),
        ):
            combo.blockSignals(True)
            combo.setCurrentIndex(combo.findData(value))
            combo.blockSignals(False)
        panel.terrain_height_spin.setValue(look.default_height_hu)
        for name, value in look.shaping:
            panel.landscape_spins[name].setValue(value)
        if look.default_decoration is not None and panel.landscape_spins["cover_density"].value() == 0.0:
            panel.landscape_spins["cover_density"].setValue(look.default_decoration)
        extra = dict(look.extra_settings) if look.extra_settings else None
        controller = panel.controller
        try:
            target = panel.terrain_state_from_controls(extra_terrain_settings=extra)
        except (AttributeError, TypeError, ValueError):
            return panel.apply_controls_to_draft(extra_terrain_settings=extra)
        cur = controller.draft_state
        commands = []
        if target.terrain_settings != cur.terrain_settings:
            commands.append(SetTerrainSettings(target.terrain_settings))
        cur_tex = cur.textures
        is_auto_or_builtin = (
            cur_tex is None
            or (cur_tex.preset_key is not None and cur_tex.preset_key in _BUILTIN_PRESETS_BY_KEY)
        )
        if is_auto_or_builtin:
            lprof = landscape_profile(look.style)
            preset = _BUILTIN_PRESETS_BY_KEY.get(lprof.default_texture_preset or "")
            if preset is not None and (cur_tex is not None or look.style is not TerrainStyle.CANYON):
                target_tex = (
                    None
                    if look.style is TerrainStyle.CANYON and cur_tex is None
                    else TextureSettings(
                        slots=preset.slots,
                        look=preset.look,
                        atmosphere=preset.atmosphere,
                        preset_key=preset.key,
                    )
                )
                if target_tex != cur_tex:
                    commands.append(SetTextures(target_tex))
        if len(commands) == 1:
            controller.execute(commands[0])
        elif len(commands) > 1:
            controller.execute(CompoundCommand(tuple(commands)))
        panel._update_heightmap_controls(target.terrain_settings.style)
        return True

    def _look_chosen(self, index: int) -> None:
        key = self.look_combo.itemData(index)
        if key == CUSTOM_LOOK:
            self.set_state(self.settings_panel.controller.draft_state)
            return
        self.apply_look(key)

    def _height_moved(self, value: int) -> None:
        self._show_height(value * HEIGHT_STEP_HU)
        if not self._syncing and not self.height_slider.isSliderDown():
            self._commit_height()

    def _commit_height(self) -> None:
        if self._syncing:
            return
        self.settings_panel.terrain_height_spin.setValue(self.height_slider.value() * HEIGHT_STEP_HU)
        self._apply()

    def _decoration_moved(self, value: int) -> None:
        self._show_decoration(value * DECORATION_STEP)
        if not self._syncing and not self.decoration_slider.isSliderDown():
            self._commit_decoration()

    def _commit_decoration(self) -> None:
        if self._syncing:
            return
        self.settings_panel.landscape_spins["cover_density"].setValue(self.decoration_slider.value() * DECORATION_STEP)
        self._apply()

    def _size_chosen(self, index: int) -> None:
        dimensions = self.size_combo.itemData(index)
        if dimensions is None:
            self.set_state(self.settings_panel.controller.draft_state)
            return
        controller = self.settings_panel.controller
        current = controller.draft_state
        width, height = float(dimensions[0]), float(dimensions[1])
        if abs(width - current.map_width_hu) < 1e-6 and abs(height - current.map_height_hu) < 1e-6:
            return
        try:
            controller.set_map_dimensions(width, height, scale_layout=True)
        except (AttributeError, TypeError, ValueError):
            self.set_state(controller.draft_state)

    def _border_chosen(self, index: int) -> None:
        combo = self.settings_panel.border_style_combo
        combo.setCurrentIndex(combo.findData(self.border_combo.itemData(index)))

    def _has_custom_layout(self, state: ProjectState) -> bool:
        return has_layout(state) and (
            self._auto_layout_sig is None or layout_signature(state) != self._auto_layout_sig
        )

    def _confirm_replace_layout(self) -> bool:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Replace current layout?")
        box.setText("Replace your current layout with a generated random layout?")
        box.setInformativeText(
            "Existing bases, resources, junctions and routes will be replaced "
            "(you can undo in one step with Ctrl+Z)."
        )
        replace_btn = box.addButton("Replace", QMessageBox.ButtonRole.AcceptRole)
        cancel_btn = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel_btn)
        box.exec()
        return box.clickedButton() is replace_btn

    def _roll_terrain_clicked(self) -> None:
        self.new_variant(include_layout=False)

    def _roll_random_map_clicked(self) -> None:
        self.new_random_map()

    def new_random_map(self, *, confirm_replace: bool | None = None) -> int | None:
        """Generate a landscape-tailored symmetric layout and verified terrain seed."""

        return self.new_variant(include_layout=True, confirm_replace=confirm_replace)

    def new_variant(
        self,
        *,
        include_layout: bool = False,
        confirm_replace: bool | None = None,
    ) -> int | None:
        controller = self.settings_panel.controller
        current = controller.draft_state
        if include_layout and self._has_custom_layout(current):
            if confirm_replace is False:
                return None
            if confirm_replace is None and not self._confirm_replace_layout():
                return None

        start_seed = current.seed
        while start_seed == current.seed:
            start_seed = self._random.randrange(SEED_MIN, SEED_MAX + 1)

        result = pick_random_variant(
            current,
            start_seed=start_seed,
            generate_layout=include_layout,
        )
        style_title = landscape_profile(current.terrain_settings.style).title
        if result.layout_generated:
            target = result.state
            controller.replace_layout(
                be_base=target.be_base,
                nf_base=target.nf_base,
                resources=target.resources,
                junctions=target.junctions,
                routes=target.routes,
                build_plots=target.build_plots,
                seed=result.seed,
            )
            self._auto_layout_sig = layout_signature(controller.draft_state)
            status = f"Random {style_title} layout & terrain #{result.seed} — generating terrain…"
        else:
            if self._auto_layout_sig is not None and layout_signature(current) != self._auto_layout_sig:
                self._auto_layout_sig = None
            controller.set_seed(result.seed)
            if has_layout(current):
                status = f"Random verified {style_title} terrain #{result.seed} (layout kept) — generating terrain…"
            else:
                status = f"Random {style_title} terrain #{result.seed} — generating terrain…"

        self.settings_panel.seed_spin.blockSignals(True)
        self.settings_panel.seed_spin.setValue(result.seed)
        self.settings_panel.seed_spin.blockSignals(False)
        self.variant_label.setText(f"#{result.seed}")
        self.variant_applied.emit(status)
        return result.seed


# ---------------------------------------------------------------------- map check

OK, WARN, INFO = "ok", "warn", "info"
_ICONS = {OK: ("✓", "#5ec285"), WARN: ("!", "#d9a24c"), INFO: ("·", "#848a96")}


def _distance(value: float | None) -> str:
    return "–" if value is None or not isfinite(value) else f"{value:,.0f}".replace(",", " ")


def map_check_items(
    layout: LayoutAnalysisResult | None,
    terrain: TerrainResult | None = None,
    terrain_analysis: TerrainAnalysisResult | None = None,
    sightlines: SightlineResult | None = None,
    *,
    terrain_stale: bool = False,
) -> list[tuple[str, str, str]]:
    """Plain-language measurements as (section, level, text); no quality score (AGENTS 5.7)."""

    items: list[tuple[str, str, str]] = []
    if layout is not None:
        section = "Layout"
        connected = layout.connectivity.base_connectivity
        items.append((section, OK if connected else WARN, "BE and NF are connected by routes" if connected
                      else "BE and NF are not connected – draw a route between the bases"))
        paths = layout.route_redundancy.edge_disjoint_paths_be_nf
        if connected:
            if paths >= 2:
                items.append((section, OK, f"{paths} separate ways from base to base – no single choke route"))
            else:
                items.append((section, WARN, "Only one way between the bases – one blocked route cuts the map"))
        unreachable = [r.resource_id for r in layout.resources if not (r.be_reachable and r.nf_reachable)]
        if unreachable:
            items.append((section, WARN, f"Resources not reachable from both bases: {', '.join(unreachable)}"))
        fair = [r for r in layout.resources if r.be_distance_hu is not None and r.nf_distance_hu is not None]
        if fair:
            be_closer = sum(1 for r in fair if r.be_distance_hu < r.nf_distance_hu)
            nf_closer = sum(1 for r in fair if r.nf_distance_hu < r.be_distance_hu)
            items.append((section, INFO, f"Resources closer to BE: {be_closer}  ·  closer to NF: {nf_closer}"
                          f"  ·  equal: {len(fair) - be_closer - nf_closer}"))
            be_total = sum(r.be_distance_hu for r in fair)
            nf_total = sum(r.nf_distance_hu for r in fair)
            items.append((section, INFO, f"Route distance to all resources: BE {_distance(be_total)}  ·  "
                          f"NF {_distance(nf_total)} units"))
        elif not layout.resources:
            items.append((section, INFO, "No resources placed yet"))
        if layout.connectivity.isolated_route_ids:
            items.append((section, WARN, "Routes not connected to anything: "
                          + ", ".join(layout.connectivity.isolated_route_ids)))

    section = "Terrain"
    if terrain is None:
        items.append((section, INFO, "Generate the terrain to check slopes and sightlines"))
        return items
    if terrain_stale:
        items.append((section, WARN, "Settings changed since the last generation – generate again"))
    if terrain_analysis is not None:
        connectivity = terrain_analysis.terrain_connectivity
        if connectivity is not None and connectivity.connected_under_slope_threshold is not None:
            ok = connectivity.connected_under_slope_threshold
            items.append((section, OK if ok else WARN, "Bases reachable over the ground" if ok
                          else "Bases are not reachable over the ground at the slope limit"))
            stranded = sorted(set(connectivity.unreachable_from_be) | set(connectivity.unreachable_from_nf))
            if stranded:
                items.append((section, WARN, f"Resources cut off by steep terrain: {', '.join(stranded)}"))
        if terrain_analysis.routes:
            steepest = max(terrain_analysis.routes, key=lambda r: r.max_centerline_slope_degrees)
            items.append((section, INFO, f"Steepest route: {steepest.route_id} "
                          f"({steepest.max_centerline_slope_degrees:.0f}° at its steepest point)"))
        if terrain_analysis.traversability is not None:
            items.append((section, INFO, f"Walkable ground: {terrain_analysis.traversability.passable_area_fraction:.0%}"
                          " of the map"))
    if sightlines is not None:
        if sightlines.bases_see_each_other is not None:
            see = sightlines.bases_see_each_other
            items.append(("Sightlines", WARN if see else OK, "The bases can see each other" if see
                          else "The bases cannot see each other"))
        items.append(("Sightlines", INFO, f"Longest open view: {_distance(sightlines.max_clear_distance_hu)} units"))
    return items


class MapCheckPanel(QWidget):
    """Readable summary of layout and terrain measurements for simple mode."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._label = QLabel(self)
        self._label.setTextFormat(Qt.TextFormat.RichText)
        self._label.setWordWrap(True)
        self._label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.addWidget(self._label)
        layout.addStretch(1)
        self._items: list[tuple[str, str, str]] = []

    @property
    def items(self) -> list[tuple[str, str, str]]:
        return list(self._items)

    def set_items(self, items: list[tuple[str, str, str]]) -> None:
        self._items = list(items)
        parts: list[str] = []
        section = None
        for item_section, level, text in items:
            if item_section != section:
                section = item_section
                parts.append(f"<p style='margin:12px 0 4px 0; color:#5c9ce6; font-weight:600; letter-spacing:0.4px'>{section.upper()}</p>")
            icon, colour = _ICONS[level]
            parts.append(f"<div style='margin:2px 0'><span style='color:{colour}'>{icon}</span>&nbsp;&nbsp;{text}</div>")
        self._label.setText("".join(parts))


__all__ = [
    "CUSTOM_LOOK",
    "LOOKS",
    "MAP_SIZES",
    "MapCheckPanel",
    "SimpleTerrainPanel",
    "decoration_words",
    "height_words",
    "look_for_settings",
    "map_check_items",
    "size_label",
]
