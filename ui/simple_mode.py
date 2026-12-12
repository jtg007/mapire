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
from typing import Any

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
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
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core import (
    BorderStyle,
    BUILTIN_TEXTURE_PRESETS,
    CompoundCommand,
    LAYOUT_SHAPED_STYLES,
    LayoutAnalysisResult,
    LayoutGenerationOptions,
    ProjectState,
    SEED_MAX,
    SEED_MIN,
    SetMatchSettings,
    SetTerrainSettings,
    SetTextures,
    SpawnOrientation,
    TerrainAnalysisResult,
    TerrainResult,
    TerrainStyle,
    TextureSettings,
    archetype_default_texture_preset,
    has_layout,
    landscape_profile,
    layout_signature,
    pick_random_variant,
)
from core.analysis.sightlines import SightlineResult
from core.validation import MAX_MATCH_VALUE
from core.terrain_settings import TerrainSettings, TerrainVariation, WallShape

from .branding import archetype_icon, ui_icon
from .collapsible_drawer import CollapsibleAdvancedSection
from .inspector_ui import ScrubSlider, inspector_section as _inspector_section
from .prop_categories_dialog import summarize_prop_spawn_settings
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
    # Hide unfinished archetypes behind a disabled "Work in Progress" dropdown placeholder.
    work_in_progress: bool = False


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

# Mountain Fortress: symmetric high-alpine citadel valleys with VVIS divide massif, twin tank passes,
# elevated infantry galleries, open-sky base basins, and pre-carved U-shaped cliff pockets.
_MOUNTAIN_FORTRESS = (
    ("wall_roughness_hu", 384.0),
    ("wall_erosion_hu", 260.0),
    ("wall_terrace_hu", 224.0),
    ("slope_irregularity_hu", 0.0),
    ("smoothing_sigma_hu", 120.0),
    ("junction_basin_radius_hu", 1400.0),
    ("floor_hills_hu", 110.0),
    ("edge_ridge_hu", 760.0),
    ("route_track_width_hu", 448.0),
    ("ground_patch_strength", 0.0),
)
_MOUNTAIN_FORTRESS_EXTRA = (
    ("floor_relief_hu", 224.0),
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
    LandscapeLook(
        "mountain_fortress", "Mountain Fortress",
        "Symmetric high-alpine citadel valleys with massive VVIS divide massif, twin tank passes, infantry cliff galleries and U-pockets.",
        TerrainStyle.MOUNTAIN_FORTRESS, WallShape.CLIFF, TerrainVariation.SMOOTH, 1920.0, _MOUNTAIN_FORTRESS, _MOUNTAIN_FORTRESS_EXTRA, 2.0,
        work_in_progress=True,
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
BUMPS_STEP_HU = 16.0
BUMPS_MAX_HU = 240.0
RESOURCE_PAD_MIN_HU = 340.0
RESOURCE_PAD_MAX_HU = 512.0
RESOURCE_PAD_STEP_HU = 4.0
DEFAULT_VARIATION_STEP_HU = 8.0
DEFAULT_VARIATION_MAX_HU = 256.0
DECORATION_STEP = 0.5
DECORATION_MAX = 4.0
AMOUNT_STEP = 0.25
AMOUNT_MAX = 2.0
ROCK_AMOUNT_MAX = 4.0
# (TerrainSettings field, label, maximum, tooltip) of the per-kind sliders below "All props".
AMOUNT_SLIDERS: tuple[tuple[str, str, float, str], ...] = (
    ("tree_amount", "Trees", AMOUNT_MAX,
     "How many trees grow. Woods stand on plateaus, map edges and along walls."),
    ("bush_amount", "Bushes", AMOUNT_MAX, "How many bushes grow. Vehicles drive through them."),
    ("rock_amount", "Rocks", ROCK_AMOUNT_MAX, "How many rocks lie at cliffs and wall feet (up to 400%)."),
    ("field_tree_amount", "Field trees", 1.0,
     "Single trees and pairs spread over the driving area. Routes and build pads stay free."),
)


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


def amount_words(amount: float, *, field_trees: bool = False) -> str:
    if amount <= 0:
        return "None"
    if field_trees:
        return "Few" if amount <= 0.25 else "Normal" if amount <= 0.5 else "Many"
    if amount <= 0.5:
        return "Few"
    if amount < 1.0:
        return "Less"
    if amount == 1.0:
        return "Normal"
    if amount <= 1.5:
        return "More"
    if amount <= 2.0:
        return "Many"
    return "Abundant"


def bumps_words(bumps_hu: float) -> str:
    if bumps_hu <= 0:
        return "Flat"
    if bumps_hu <= 48:
        return "Subtle"
    if bumps_hu <= 112:
        return "Rolling"
    if bumps_hu <= 176:
        return "Bumpy"
    return "Rugged"


def size_label(width_hu: float, height_hu: float) -> str:
    for title, width, height in MAP_SIZES:
        if abs(width - width_hu) < 0.5 and abs(height - height_hu) < 0.5:
            return title
    return "Custom"


class SimpleTerrainPanel(QFrame):
    """Flat, beginner-friendly inspector sections driving the expert terrain controls."""

    compare_variants_requested = Signal()
    variant_applied = Signal(str)
    terrain_edited = Signal()

    def __init__(self, settings_panel: TerrainSettingsPanel, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.settings_panel = settings_panel
        self._syncing = False
        self._random = random.SystemRandom()
        self._auto_layout_sig: object | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        # ---- Section 1: Landscape Preset & Quick Actions ----
        self.look_combo = QComboBox(self)
        self.look_combo.setIconSize(QSize(24, 18))
        for look in LOOKS:
            if look.work_in_progress:
                self.look_combo.addItem(archetype_icon("wip", 18), "Work in Progress", look.key)
                idx = self.look_combo.count() - 1
                self.look_combo.setItemData(
                    idx,
                    "Work in Progress — upcoming landscape archetype currently in development.",
                    Qt.ItemDataRole.ToolTipRole,
                )
                model = self.look_combo.model()
                item_getter = getattr(model, "item", None)
                if callable(item_getter):
                    model_item = item_getter(idx)
                    if model_item is not None:
                        model_item.setEnabled(False)
            else:
                self.look_combo.addItem(archetype_icon(look.key, 18), look.title, look.key)
                self.look_combo.setItemData(self.look_combo.count() - 1, look.description, Qt.ItemDataRole.ToolTipRole)
        self.look_combo.addItem(archetype_icon(CUSTOM_LOOK, 18), "Custom (hand-tuned)", CUSTOM_LOOK)
        self.look_hint = QLabel(self)
        self.look_hint.setObjectName("hintLabel")
        self.look_hint.setWordWrap(True)

        self.variant_label = QLabel(self)
        self.variant_label.setStyleSheet("font-family: monospace; color: #9ea7b8; font-size: 8.3pt;")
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
            "Generate an Empires-style symmetric layout (diagonal spawns, lanes, resource nodes) "
            "with a verified terrain seed and generate immediately."
        )
        self.compare_button = QPushButton("Compare Variants Side-by-Side…", self)
        self.compare_button.setObjectName("subtleButton")
        self.compare_button.setToolTip("Generate several variants side by side and pick the best one.")

        sec_preset, preset_layout = _inspector_section(self, "LANDSCAPE & SEED", self.variant_label)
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
        random_row = QHBoxLayout()
        random_row.setContentsMargins(0, 2, 0, 0)
        random_row.setSpacing(6)
        random_row.addWidget(self.new_variant_button, 1)
        random_row.addWidget(self.random_map_button, 1)
        preset_layout.addLayout(random_row)
        preset_layout.addWidget(self.compare_button)
        root.addWidget(sec_preset)

        # ---- Section 2: Shape & Scale ----
        self.height_slider = ScrubSlider(self)
        self.height_slider.setRange(0, int(HEIGHT_MAX_HU / HEIGHT_STEP_HU))
        self.height_slider.setPageStep(2)
        self.height_slider.set_numeric_mapping(HEIGHT_STEP_HU, decimals=0)
        self.height_slider.set_default_value(round(LOOKS[0].default_height_hu / HEIGHT_STEP_HU))
        self.height_value = QLabel(self)
        self.height_value.setVisible(False)

        self.bumps_slider = ScrubSlider(self)
        self.bumps_slider.setRange(0, int(BUMPS_MAX_HU / BUMPS_STEP_HU))
        self.bumps_slider.setPageStep(2)
        self.bumps_slider.set_numeric_mapping(BUMPS_STEP_HU, decimals=0)
        self.bumps_slider.set_default_value(0)
        self.bumps_value = QLabel(self)
        self.bumps_value.setVisible(False)
        self.bumps_slider.setToolTip(
            "Small rolling height differences across routes and playable ground (base and resource pads stay flat)."
        )

        self.resource_pad_slider = ScrubSlider(self)
        self.resource_pad_slider.setRange(
            round(RESOURCE_PAD_MIN_HU / RESOURCE_PAD_STEP_HU),
            round(RESOURCE_PAD_MAX_HU / RESOURCE_PAD_STEP_HU),
        )
        self.resource_pad_slider.setPageStep(4)
        self.resource_pad_slider.set_numeric_mapping(RESOURCE_PAD_STEP_HU, decimals=0)
        self.resource_pad_slider.set_default_value(round(RESOURCE_PAD_MAX_HU / RESOURCE_PAD_STEP_HU))
        self.resource_pad_slider.setToolTip(
            "Clearing & flat build pad radius around each resource node (340–512 HU)."
        )

        self.default_variation_slider = ScrubSlider(self)
        self.default_variation_slider.setRange(0, round(DEFAULT_VARIATION_MAX_HU / DEFAULT_VARIATION_STEP_HU))
        self.default_variation_slider.setPageStep(2)
        self.default_variation_slider.set_numeric_mapping(DEFAULT_VARIATION_STEP_HU, decimals=0)
        self.default_variation_slider.set_default_value(0)
        self.default_variation_slider.setToolTip(
            "Default local height variation (HU) applied automatically to newly created routes & junctions."
        )
        self.apply_variation_all_button = QPushButton("Apply all", self)
        self.apply_variation_all_button.setToolTip(
            "Save default variation and apply it to all existing routes and junctions (one undo step)."
        )
        default_var_wrap = QWidget(self)
        default_var_row = QHBoxLayout(default_var_wrap)
        default_var_row.setContentsMargins(0, 0, 0, 0)
        default_var_row.setSpacing(6)
        default_var_row.addWidget(self.default_variation_slider, 1)
        default_var_row.addWidget(self.apply_variation_all_button, 0)

        self.prop_categories_button = QPushButton("Prop Models… (Biome defaults)", self)
        self.prop_categories_button.setToolTip(
            "Choose which 3D prop models may spawn per category (Cliff Rocks, Large & Small Boulders, "
            "Large & Small Trees, Bushes) with live 3D preview. Non-destructive: terrain and manual props stay intact."
        )

        self.decoration_slider = ScrubSlider(self)
        self.decoration_slider.setRange(0, int(DECORATION_MAX / DECORATION_STEP))
        self.decoration_slider.setPageStep(2)
        self.decoration_slider.set_numeric_mapping(DECORATION_STEP * 50.0, decimals=0)
        self.decoration_slider.set_default_value(round(2.0 / DECORATION_STEP))
        self.decoration_value = QLabel(self)
        self.decoration_value.setVisible(False)
        self.decoration_slider.setToolTip("Overall amount of trees, bushes and rocks. None removes all of them.")
        self.amount_sliders: dict[str, ScrubSlider] = {}
        for name, _label, maximum, tip in AMOUNT_SLIDERS:
            slider = ScrubSlider(self)
            slider.setRange(0, round(maximum / AMOUNT_STEP))
            slider.setPageStep(1)
            slider.set_numeric_mapping(AMOUNT_STEP * 100.0, decimals=0)
            slider.set_default_value(round((0.5 if name == "field_tree_amount" else 1.0) / AMOUNT_STEP))
            slider.setToolTip(tip)
            self.amount_sliders[name] = slider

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
        shape_form.setVerticalSpacing(6)
        shape_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for text, field in (
            ("Map size", self.size_combo),
            ("Height", self.height_slider),
            ("Ground bumps", self.bumps_slider),
        ):
            lbl = QLabel(text, sec_shape)
            lbl.setObjectName("inspectorFieldLabel")
            lbl.setMinimumWidth(78)
            shape_form.addRow(lbl, field)
        shape_layout.addLayout(shape_form)
        root.addWidget(sec_shape)
        self.shape_section = sec_shape

        self.shape_details_drawer = CollapsibleAdvancedSection(
            "Pads, Variation & Border",
            self,
            subtitle="Flat pad radii, default route bumps & map border",
            badge="Fine-tune",
        )
        shape_det_form = QFormLayout()
        shape_det_form.setContentsMargins(0, 0, 0, 0)
        shape_det_form.setHorizontalSpacing(10)
        shape_det_form.setVerticalSpacing(6)
        shape_det_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for text, field in (
            ("Resource pad", self.resource_pad_slider),
            ("Default var", default_var_wrap),
            ("Map border", self.border_combo),
        ):
            lbl = QLabel(text, self.shape_details_drawer.body_widget)
            lbl.setObjectName("inspectorFieldLabel")
            lbl.setMinimumWidth(78)
            shape_det_form.addRow(lbl, field)
        self.shape_details_drawer.add_layout(shape_det_form)
        root.addWidget(self.shape_details_drawer)

        # ---- Section 3: Vegetation & Props ----
        sec_props, props_layout = _inspector_section(self, "VEGETATION & PROPS")
        props_form = QFormLayout()
        props_form.setContentsMargins(0, 0, 0, 0)
        props_form.setHorizontalSpacing(10)
        props_form.setVerticalSpacing(6)
        props_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        all_props_lbl = QLabel("All props", sec_props)
        all_props_lbl.setObjectName("inspectorFieldLabel")
        all_props_lbl.setMinimumWidth(78)
        all_props_lbl.setToolTip(self.decoration_slider.toolTip())
        props_form.addRow(all_props_lbl, self.decoration_slider)
        props_layout.addLayout(props_form)
        root.addWidget(sec_props)
        self.vegetation_section = sec_props

        self.vegetation_details_drawer = CollapsibleAdvancedSection(
            "Prop Mix & 3D Models",
            self,
            subtitle="Per-category density sliders & 3D model picker",
            badge="Models",
        )
        veg_det_form = QFormLayout()
        veg_det_form.setContentsMargins(0, 0, 0, 0)
        veg_det_form.setHorizontalSpacing(10)
        veg_det_form.setVerticalSpacing(6)
        veg_det_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for text, field in (
            *((label, self.amount_sliders[name]) for name, label, _maximum, _tip in AMOUNT_SLIDERS),
            ("Prop models", self.prop_categories_button),
        ):
            lbl = QLabel(text, self.vegetation_details_drawer.body_widget)
            lbl.setObjectName("inspectorFieldLabel")
            lbl.setMinimumWidth(78)
            lbl.setToolTip(field.toolTip())
            veg_det_form.addRow(lbl, field)
        self.vegetation_details_drawer.add_layout(veg_det_form)
        root.addWidget(self.vegetation_details_drawer)

        # ---- Section 4: Layout Rules & Match Start (collapsible for tidy default view) ----
        self.spawn_orientation_combo = QComboBox(self)
        self.spawn_orientation_combo.addItem("Diagonal corners (auto)", SpawnOrientation.DIAGONAL)
        self.spawn_orientation_combo.addItem("Diagonal SW ↔ NE", SpawnOrientation.DIAGONAL_SW_NE)
        self.spawn_orientation_combo.addItem("Diagonal NW ↔ SE", SpawnOrientation.DIAGONAL_NW_SE)
        self.spawn_orientation_combo.addItem("West ↔ East", SpawnOrientation.WEST_EAST)
        self.spawn_orientation_combo.setToolTip(
            "Team spawn placement for generated Empires layouts (opposite corners by default)."
        )

        self.main_lanes_spin = QSpinBox(self)
        self.main_lanes_spin.setRange(0, 3)
        self.main_lanes_spin.setValue(0)
        self.main_lanes_spin.setSpecialValueText("Auto")
        self.main_lanes_spin.setToolTip("Desired number of Main lanes (Auto or 1–3).")

        self.flank_lanes_spin = QSpinBox(self)
        self.flank_lanes_spin.setRange(-1, 4)
        self.flank_lanes_spin.setValue(-1)
        self.flank_lanes_spin.setSpecialValueText("Auto")
        self.flank_lanes_spin.setToolTip("Desired number of Flank lanes (Auto or 0–4).")

        self.resource_nodes_spin = QSpinBox(self)
        self.resource_nodes_spin.setRange(0, 16)
        self.resource_nodes_spin.setValue(0)
        self.resource_nodes_spin.setSpecialValueText("Auto")
        self.resource_nodes_spin.setToolTip(
            "Desired total Resource Nodes (Auto or 1–16; odd counts include a contested center node)."
        )

        self.resource_barracks_checkbox = QCheckBox("Plan Barracks spot at resource nodes", self)
        self.resource_barracks_checkbox.setChecked(True)
        self.resource_barracks_checkbox.setToolTip(
            "Reserve a buildable flat Barracks pad right beside each standard resource node during terrain generation."
        )

        self.high_value_chance_slider = ScrubSlider(self)
        self.high_value_chance_slider.setRange(0, 20)
        self.high_value_chance_slider.setPageStep(2)
        self.high_value_chance_slider.set_numeric_mapping(5.0, decimals=0)
        self.high_value_chance_slider.set_default_value(0)
        self.high_value_chance_slider.setValue(0)
        self.high_value_chance_slider.setToolTip(
            "Chance per symmetric resource pair to omit the Barracks spot and instead boost income by +50% (1.5×)."
        )
        self._show_high_value_chance(0)

        self.layout_section_drawer = CollapsibleAdvancedSection(
            "Layout Rules & Match Start",
            self,
            subtitle="Spawns, lane counts, resources & starting tickets",
            badge="Match",
        )
        gen_form = QFormLayout()
        gen_form.setContentsMargins(0, 0, 0, 0)
        gen_form.setHorizontalSpacing(10)
        gen_form.setVerticalSpacing(6)
        gen_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        lanes_row = QHBoxLayout()
        lanes_row.setContentsMargins(0, 0, 0, 0)
        lanes_row.setSpacing(6)
        m_lbl = QLabel("Main", self.layout_section_drawer.body_widget)
        m_lbl.setObjectName("hintLabel")
        f_lbl = QLabel("Flank", self.layout_section_drawer.body_widget)
        f_lbl.setObjectName("hintLabel")
        lanes_row.addWidget(m_lbl)
        lanes_row.addWidget(self.main_lanes_spin, 1)
        lanes_row.addWidget(f_lbl)
        lanes_row.addWidget(self.flank_lanes_spin, 1)
        lanes_wrap = QWidget(self.layout_section_drawer.body_widget)
        lanes_wrap.setLayout(lanes_row)

        for text, field in (
            ("Spawns", self.spawn_orientation_combo),
            ("Lanes", lanes_wrap),
            ("Resources", self.resource_nodes_spin),
        ):
            lbl = QLabel(text, self.layout_section_drawer.body_widget)
            lbl.setObjectName("inspectorFieldLabel")
            lbl.setMinimumWidth(78)
            gen_form.addRow(lbl, field)
        self._gen_form = gen_form
        self.layout_section_drawer.add_layout(gen_form)

        self.layout_advanced_drawer = CollapsibleAdvancedSection(
            "Advanced Layout Options",
            self.layout_section_drawer.body_widget,
            subtitle="High-value +50% nodes & resource Barracks pads",
            badge="Advanced",
        )
        adv_gen_form = QFormLayout()
        adv_gen_form.setContentsMargins(0, 0, 0, 0)
        adv_gen_form.setHorizontalSpacing(10)
        adv_gen_form.setVerticalSpacing(6)
        adv_gen_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        hv_lbl = QLabel("+50% chance", self.layout_advanced_drawer.body_widget)
        hv_lbl.setObjectName("inspectorFieldLabel")
        hv_lbl.setMinimumWidth(78)
        adv_gen_form.addRow(hv_lbl, self.high_value_chance_slider)
        self.layout_advanced_drawer.add_layout(adv_gen_form)
        self.layout_advanced_drawer.add_widget(self.resource_barracks_checkbox)
        self.layout_section_drawer.add_widget(self.layout_advanced_drawer)

        self.tickets_spin = QSpinBox(self)
        self.tickets_spin.setRange(1, MAX_MATCH_VALUE)
        self.tickets_spin.setSingleStep(50)
        self.tickets_spin.setToolTip("Tickets (reinforcements) each team starts the match with.")
        self.start_resources_spin = QSpinBox(self)
        self.start_resources_spin.setRange(0, MAX_MATCH_VALUE)
        self.start_resources_spin.setSingleStep(100)
        self.start_resources_spin.setToolTip("Resources each team starts the match with.")
        match_form = QFormLayout()
        match_form.setContentsMargins(0, 4, 0, 0)
        match_form.setHorizontalSpacing(10)
        match_form.setVerticalSpacing(6)
        match_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for text, spin in (("Start tickets", self.tickets_spin), ("Start resources", self.start_resources_spin)):
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self._commit_match)
            lbl = QLabel(text, self.layout_section_drawer.body_widget)
            lbl.setObjectName("inspectorFieldLabel")
            lbl.setMinimumWidth(78)
            lbl.setToolTip(spin.toolTip())
            match_form.addRow(lbl, spin)
        self.layout_section_drawer.add_layout(match_form)
        root.addWidget(self.layout_section_drawer)

        self.look_combo.activated.connect(self._look_chosen)
        self.height_slider.valueChanged.connect(self._height_moved)
        self.height_slider.sliderReleased.connect(self._commit_height)
        self.bumps_slider.valueChanged.connect(self._bumps_moved)
        self.bumps_slider.sliderReleased.connect(self._commit_bumps)
        self.resource_pad_slider.valueChanged.connect(self._resource_pad_moved)
        self.resource_pad_slider.sliderReleased.connect(self._commit_resource_pad)
        self.default_variation_slider.valueChanged.connect(self._default_variation_moved)
        self.default_variation_slider.sliderReleased.connect(self._commit_default_variation)
        self.apply_variation_all_button.clicked.connect(self._apply_default_variation_all)
        self.prop_categories_button.clicked.connect(self.settings_panel.open_prop_categories_dialog)
        self.decoration_slider.valueChanged.connect(self._decoration_moved)
        self.decoration_slider.sliderReleased.connect(self._commit_decoration)
        for name, slider in self.amount_sliders.items():
            slider.valueChanged.connect(lambda _value, field=name: self._amount_moved(field))
            slider.sliderReleased.connect(lambda field=name: self._commit_amount(field))
        self.high_value_chance_slider.valueChanged.connect(self._show_high_value_chance)
        self.size_combo.activated.connect(self._size_chosen)
        self.border_combo.activated.connect(self._border_chosen)
        self.new_variant_button.clicked.connect(self._roll_terrain_clicked)
        self.random_map_button.clicked.connect(self._roll_random_map_clicked)
        self.compare_button.clicked.connect(self.compare_variants_requested)
        self.set_expert_mode(False)

    def set_expert_mode(self, expert: bool) -> None:
        """Progressive disclosure: keep clean core visible and expand in-place pro drawers."""

        flag = bool(expert)
        self.shape_section.setVisible(True)
        self.vegetation_section.setVisible(True)
        self.shape_details_drawer.set_expanded(flag, persist=False)
        self.vegetation_details_drawer.set_expanded(flag, persist=False)
        self.layout_section_drawer.set_expanded(flag, persist=False)
        self.layout_advanced_drawer.set_expanded(flag, persist=False)

    # ------------------------------------------------------------------ state → widgets
    def set_state(self, state: ProjectState) -> None:
        settings = state.terrain_settings
        self._syncing = True
        try:
            key = look_for_settings(settings)
            self.look_combo.setCurrentIndex(self.look_combo.findData(key))
            look = next((item for item in LOOKS if item.key == key), None)
            style_look = look or next((item for item in LOOKS if item.style is settings.style), LOOKS[0])
            self.look_hint.setText(
                "Work in Progress — upcoming landscape archetype currently in development."
                if (look is not None and look.work_in_progress)
                else (
                    look.description
                    if look
                    else "Hand-tuned values — modified sliders show a blue dot (double-click to reset)."
                )
            )
            self.height_slider.set_default_value(round(style_look.default_height_hu / HEIGHT_STEP_HU))
            default_dec = style_look.default_decoration if style_look.default_decoration is not None else 2.0
            self.decoration_slider.set_default_value(round(default_dec / DECORATION_STEP))
            shaped = settings.style in LAYOUT_SHAPED_STYLES
            self.height_slider.setValue(round(settings.terrain_height_hu / HEIGHT_STEP_HU))
            self.height_slider.setEnabled(settings.style is not TerrainStyle.CUSTOM_HEIGHTMAP)
            self._show_height(settings.terrain_height_hu)
            self.bumps_slider.setValue(round(settings.floor_detail_hu / BUMPS_STEP_HU))
            self.bumps_slider.setEnabled(shaped)
            self._show_bumps(settings.floor_detail_hu if shaped else 0.0, shaped)
            pad_r = (
                min(RESOURCE_PAD_MAX_HU, max(RESOURCE_PAD_MIN_HU, float(settings.resource_pad_radius_hu)))
                if settings.resource_pad_radius_hu is not None
                else RESOURCE_PAD_MAX_HU
            )
            self.resource_pad_slider.setValue(round(pad_r / RESOURCE_PAD_STEP_HU))
            self._show_resource_pad(pad_r)
            def_var = min(DEFAULT_VARIATION_MAX_HU, max(0.0, float(state.default_height_variation_hu)))
            self.default_variation_slider.setValue(round(def_var / DEFAULT_VARIATION_STEP_HU))
            self._show_default_variation(def_var)
            spawn_options = self.settings_panel.controller.spawn_model_options_for_state(state)
            self.prop_categories_button.setText(
                f"Prop Models… ({summarize_prop_spawn_settings(state.allowed_spawn_models, state.prop_category_models, spawn_options)})"
            )
            self.decoration_slider.setValue(round(settings.cover_density / DECORATION_STEP))
            self.decoration_slider.setEnabled(shaped)
            self._show_decoration(settings.cover_density if shaped else 0.0, shaped)
            for name, slider in self.amount_sliders.items():
                amount = float(getattr(settings, name))
                slider.setValue(round(amount / AMOUNT_STEP))
                slider.setEnabled(shaped and settings.cover_density > 0.0)
                self._show_amount(name, amount)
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
            self.tickets_spin.setValue(state.starting_tickets)
            self.start_resources_spin.setValue(state.starting_resources)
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
        self.decoration_slider.set_display_text(word, f"{density * 50:.0f}%" if available else "")

    def _show_amount(self, name: str, amount: float) -> None:
        self.amount_sliders[name].set_display_text(
            amount_words(amount, field_trees=name == "field_tree_amount"), f"{amount * 100:.0f}%"
        )

    def _show_bumps(self, bumps_hu: float, available: bool = True) -> None:
        word = bumps_words(bumps_hu) if available else "Unavailable"
        self.bumps_value.setText(f"{word}  ·  {bumps_hu:g}" if available else word)
        self.bumps_slider.set_display_text(word, f"{bumps_hu:g} HU" if available else "")

    def _show_resource_pad(self, radius_hu: float) -> None:
        self.resource_pad_slider.set_display_text("Clearing", f"{radius_hu:.0f} HU")

    def _show_default_variation(self, variation_hu: float) -> None:
        word = "Flat" if variation_hu <= 0.0 else "Varied"
        self.default_variation_slider.set_display_text(word, f"{variation_hu:.0f} HU")

    def _show_high_value_chance(self, steps: int) -> None:
        pct = max(0, min(100, int(steps) * 5))
        if pct <= 0:
            self.high_value_chance_slider.set_display_text("Off", "0%")
        else:
            self.high_value_chance_slider.set_display_text("Risk/reward", f"{pct}% (+50%)")

    def layout_generation_options(self) -> LayoutGenerationOptions:
        """Read the current Empires layout generation parameters from the controls."""

        orient = self.spawn_orientation_combo.currentData()
        if not isinstance(orient, SpawnOrientation):
            orient = SpawnOrientation.DIAGONAL
        main_val = self.main_lanes_spin.value()
        flank_val = self.flank_lanes_spin.value()
        res_val = self.resource_nodes_spin.value()
        return LayoutGenerationOptions(
            spawn_orientation=orient,
            main_lanes=None if main_val <= 0 else int(main_val),
            flank_lanes=None if flank_val < 0 else int(flank_val),
            resource_nodes=None if res_val <= 0 else int(res_val),
            resource_barracks_spots=bool(self.resource_barracks_checkbox.isChecked()),
            high_value_no_barracks_chance=round(self.high_value_chance_slider.value() * 0.05, 4),
        )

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
        for name, value in (*look.shaping, *look.extra_settings):
            if name in panel.landscape_spins:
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
            or not cur_tex.has_surface_overrides()
            or (cur_tex.preset_key is not None and cur_tex.preset_key in _BUILTIN_PRESETS_BY_KEY)
        )
        if is_auto_or_builtin:
            preset = archetype_default_texture_preset(look.style)
            if preset is not None and (cur_tex is not None or look.style is not TerrainStyle.CANYON):
                target_tex = (
                    None
                    if look.style is TerrainStyle.CANYON and cur_tex is None
                    else TextureSettings(
                        slots=preset.slots,
                        look=preset.look,
                        atmosphere=preset.atmosphere,
                        preset_key=preset.key,
                        paint_strokes=cur_tex.paint_strokes if cur_tex is not None else (),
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
        selected_look = next((item for item in LOOKS if item.key == key), None)
        if key == CUSTOM_LOOK or (selected_look is not None and selected_look.work_in_progress):
            self.set_state(self.settings_panel.controller.draft_state)
            return
        if self.apply_look(key):
            self.terrain_edited.emit()

    def _height_moved(self, value: int) -> None:
        self._show_height(value * HEIGHT_STEP_HU)
        if not self._syncing and not self.height_slider.isSliderDown():
            self._commit_height()

    def _commit_height(self) -> None:
        if self._syncing:
            return
        self.settings_panel.terrain_height_spin.setValue(self.height_slider.value() * HEIGHT_STEP_HU)
        if self._apply():
            self.terrain_edited.emit()

    def _bumps_moved(self, value: int) -> None:
        self._show_bumps(value * BUMPS_STEP_HU)
        if not self._syncing and not self.bumps_slider.isSliderDown():
            self._commit_bumps()

    def _commit_bumps(self) -> None:
        if self._syncing:
            return
        self.settings_panel.landscape_spins["floor_detail_hu"].setValue(self.bumps_slider.value() * BUMPS_STEP_HU)
        if self._apply():
            self.terrain_edited.emit()

    def _resource_pad_moved(self, value: int) -> None:
        self._show_resource_pad(value * RESOURCE_PAD_STEP_HU)
        if not self._syncing and not self.resource_pad_slider.isSliderDown():
            self._commit_resource_pad()

    def _commit_resource_pad(self) -> None:
        if self._syncing:
            return
        self.settings_panel.resource_pad_spin.setValue(self.resource_pad_slider.value() * RESOURCE_PAD_STEP_HU)
        if self._apply():
            self.terrain_edited.emit()

    def _default_variation_moved(self, value: int) -> None:
        self._show_default_variation(value * DEFAULT_VARIATION_STEP_HU)
        if not self._syncing and not self.default_variation_slider.isSliderDown():
            self._commit_default_variation()

    def _commit_default_variation(self) -> None:
        if self._syncing:
            return
        val = float(self.default_variation_slider.value() * DEFAULT_VARIATION_STEP_HU)
        self.settings_panel.default_height_variation_spin.setValue(val)
        self.settings_panel._commit_default_height_variation()

    def _apply_default_variation_all(self) -> None:
        if self._syncing:
            return
        val = float(self.default_variation_slider.value() * DEFAULT_VARIATION_STEP_HU)
        self.settings_panel.default_height_variation_spin.setValue(val)
        self.settings_panel._apply_default_variation_to_all()

    def _decoration_moved(self, value: int) -> None:
        self._show_decoration(value * DECORATION_STEP)
        if not self._syncing and not self.decoration_slider.isSliderDown():
            self._commit_decoration()

    def _commit_decoration(self) -> None:
        if self._syncing:
            return
        self.settings_panel.landscape_spins["cover_density"].setValue(self.decoration_slider.value() * DECORATION_STEP)
        self._apply()

    def _amount_moved(self, name: str) -> None:
        slider = self.amount_sliders[name]
        self._show_amount(name, slider.value() * AMOUNT_STEP)
        if not self._syncing and not slider.isSliderDown():
            self._commit_amount(name)

    def _commit_amount(self, name: str) -> None:
        if self._syncing:
            return
        self.settings_panel.landscape_spins[name].setValue(self.amount_sliders[name].value() * AMOUNT_STEP)
        self._apply()

    def _commit_match(self) -> None:
        if not self._syncing:
            self.settings_panel.controller.execute(
                SetMatchSettings(self.tickets_spin.value(), self.start_resources_spin.value())
            )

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
            self.terrain_edited.emit()
        except (AttributeError, TypeError, ValueError):
            self.set_state(controller.draft_state)

    def _border_chosen(self, index: int) -> None:
        combo = self.settings_panel.border_style_combo
        combo.setCurrentIndex(combo.findData(self.border_combo.itemData(index)))
        self.terrain_edited.emit()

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
            layout_options=self.layout_generation_options() if include_layout else None,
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


def vmf_map_check_items(vmf_backend: Any) -> list[tuple[str, str, str]]:
    """Empires gameplay & scene health checks for a loaded non-destructive VMF overlay scene."""

    from core.scene import read_vmf_empires_params

    items: list[tuple[str, str, str]] = []
    section = "VMF Empires Check"
    active = tuple(vmf_backend.objects.active_objects())
    be_cvs = [o for o in active if o.classname.strip().lower() == "emp_imp_commander"]
    nf_cvs = [o for o in active if o.classname.strip().lower() == "emp_nf_commander"]
    be_rax = sum(1 for o in active if o.classname.strip().lower() == "emp_building_imp_barracks")
    nf_rax = sum(1 for o in active if o.classname.strip().lower() == "emp_building_nf_barracks")
    be_spawns = sum(1 for o in active if o.classname.strip().lower() == "emp_info_player_imp")
    nf_spawns = sum(1 for o in active if o.classname.strip().lower() == "emp_info_player_nf")
    resources = sum(1 for o in active if o.classname.strip().lower() == "emp_resource_point")
    caps = sum(1 for o in active if o.classname.strip().lower() == "emp_cap_point")
    templates = sum(1 for o in active if o.classname.strip().lower() == "point_template")

    if be_cvs and nf_cvs:
        items.append((section, OK, f"Command Vehicles present (BE: {len(be_cvs)} · NF: {len(nf_cvs)})"))
    elif not be_cvs and not nf_cvs:
        items.append((section, INFO, "No Command Vehicles in VMF (infantry map or template-spawned)"))
    else:
        items.append((
            section,
            WARN,
            f"Asymmetric Command Vehicles (BE: {len(be_cvs)} · NF: {len(nf_cvs)}) – "
            "a missing CV can end the match immediately",
        ))

    for nf_cv in nf_cvs:
        ox, oy, oz = float(nf_cv.origin[0]), float(nf_cv.origin[1]), float(nf_cv.origin[2])
        hit = vmf_backend.surface.sample_ground(ox, oy, ref_z=oz)
        if hit is not None:
            clearance = oz - float(hit.z)
            if clearance < 50.0:
                items.append((
                    section,
                    WARN,
                    f"NF Command Vehicle is only {clearance:.0f} HU above ground "
                    "(needs ~90 HU clearance or it sinks into the floor) – re-place with NF Base (N)",
                ))

    be_spawn_ok = be_rax > 0 or be_spawns > 0
    nf_spawn_ok = nf_rax > 0 or nf_spawns > 0
    if be_spawn_ok and nf_spawn_ok:
        extra = f" · Player spawns BE: {be_spawns} · NF: {nf_spawns}" if (be_spawns or nf_spawns) else ""
        items.append((section, OK, f"Team spawns ready (Barracks BE: {be_rax} · NF: {nf_rax}{extra})"))
    else:
        missing = [fac for fac, ok in (("BE", be_spawn_ok), ("NF", nf_spawn_ok)) if not ok]
        items.append((
            section,
            WARN,
            f"Missing Barracks / player spawns for {' & '.join(missing)} – "
            "use Base (B/N) → Place Barracks or VMF Scene → Place Prop/Entity",
        ))

    params = read_vmf_empires_params(vmf_backend)
    if not params.has_entity:
        items.append((section, WARN, "No emp_info_params entity – configure match setup in VMF Scene"))
    elif params.be_tickets <= 0 or params.nf_tickets <= 0:
        items.append((
            section,
            WARN,
            f"emp_info_params has 0 tickets (BE: {params.be_tickets} · NF: {params.nf_tickets}) – "
            "match will end immediately",
        ))
    else:
        items.append((
            section,
            OK,
            f"emp_info_params set (Tickets BE {params.be_tickets} / NF {params.nf_tickets} · "
            f"Res {params.be_resources} / {params.nf_resources})",
        ))

    tpl_note = f" · Point templates: {templates}" if templates else ""
    items.append((section, INFO, f"Resources: {resources} · Capture points: {caps}{tpl_note}"))

    geo_sec = "VMF Scene"
    stats = getattr(getattr(vmf_backend, "base_data", None), "stats", None)
    if stats is not None:
        brushes = int(stats.world_brushes) + int(stats.detail_brushes)
        items.append((
            geo_sec,
            INFO,
            f"{brushes:,} brushes · {int(stats.displacements):,} displacements · {int(stats.entities):,} entities",
        ))
    items.append((
        geo_sec,
        INFO,
        "Open the VMF Scene tab for Pre-Compile Audit, Empires Setup, Entity I/O, and non-destructive export",
    ))
    return items


def map_check_items(
    layout: LayoutAnalysisResult | None,
    terrain: TerrainResult | None = None,
    terrain_analysis: TerrainAnalysisResult | None = None,
    sightlines: SightlineResult | None = None,
    *,
    terrain_stale: bool = False,
    vmf_backend: Any | None = None,
) -> list[tuple[str, str, str]]:
    """Plain-language measurements as (section, level, text); no quality score (AGENTS 5.7)."""

    if vmf_backend is not None:
        return vmf_map_check_items(vmf_backend)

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


class MapCheckPanel(QFrame):
    """Readable summary of layout and terrain measurements using the studio inspector design."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(0, 0, 0, 0)
        self._root.setSpacing(0)
        self._sections_layout = QVBoxLayout()
        self._sections_layout.setContentsMargins(0, 0, 0, 0)
        self._sections_layout.setSpacing(8)
        self._root.addLayout(self._sections_layout)
        self._root.addStretch(1)
        self._section_widgets: list[QWidget] = []
        self._items: list[tuple[str, str, str]] = []

    @property
    def items(self) -> list[tuple[str, str, str]]:
        return list(self._items)

    def set_items(self, items: list[tuple[str, str, str]]) -> None:
        self._items = list(items)
        for widget in self._section_widgets:
            self._sections_layout.removeWidget(widget)
            widget.deleteLater()
        self._section_widgets.clear()

        grouped: list[tuple[str, list[tuple[str, str]]]] = []
        for item_section, level, text in items:
            if not grouped or grouped[-1][0] != item_section:
                grouped.append((item_section, []))
            grouped[-1][1].append((level, text))

        if not grouped:
            sec, sec_layout = _inspector_section(self, "MAP CHECK", divider=False)
            empty = QLabel("No measurements available yet.", sec)
            empty.setObjectName("hintLabel")
            sec_layout.addWidget(empty)
            self._sections_layout.addWidget(sec)
            self._section_widgets.append(sec)
            return

        for idx, (section_name, entries) in enumerate(grouped):
            warns = sum(1 for lvl, _ in entries if lvl == WARN)
            oks = sum(1 for lvl, _ in entries if lvl == OK)
            badge = QLabel(self)
            badge.setObjectName("hintLabel")
            if warns > 0:
                badge.setText(f"{warns} warning" if warns == 1 else f"{warns} warnings")
                badge.setStyleSheet("color: #d9a24c;")
            elif oks > 0:
                badge.setText("All clear")
                badge.setStyleSheet("color: #5ec285;")
            else:
                badge.setText(f"{len(entries)} note" if len(entries) == 1 else f"{len(entries)} notes")

            sec, sec_layout = _inspector_section(self, section_name, badge, divider=True)
            rows_html = []
            for level, text in entries:
                icon, colour = _ICONS[level]
                rows_html.append(
                    f"<div style='margin:2px 0; line-height:1.35;'>"
                    f"<span style='color:{colour}; font-weight:600;'>{icon}</span>&nbsp;&nbsp;{text}"
                    f"</div>"
                )
            body = QLabel("".join(rows_html), sec)
            body.setTextFormat(Qt.TextFormat.RichText)
            body.setWordWrap(True)
            body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            sec_layout.addWidget(body)
            self._sections_layout.addWidget(sec)
            self._section_widgets.append(sec)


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
    "vmf_map_check_items",
]
