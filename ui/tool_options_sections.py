"""Extracted section builders & responsive density helpers for MapToolOptionsBar.

Pure structural extraction keeping ``ui/tool_options_bar.py`` well below its
falling line-count ratchet with zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from core import (
    DEFAULT_HURT_DAMAGE,
    Faction,
    MAP_ZONE_KIND_ORDER,
    MAP_ZONE_SPECS,
    PropZoneKind,
    SculptFalloff,
    SculptKind,
    STRUCTURE_KIND_ORDER,
    STRUCTURE_KIND_SPECS,
    StructureKind,
    TexturePaintMode,
)
from core.stock_prop_scaling import (
    STOCK_PROP_SCALE_DEFAULT,
    STOCK_PROP_SCALE_MAX,
    STOCK_PROP_SCALE_MIN,
    STOCK_PROP_SCALE_STEP,
)

from .prop_brush_tool import PropToolMode
from .selection_context_bar import selection_bar_icon
from .tool_option_icons import (
    INK_ACTIVE,
    PAINT_SWATCHES_BY_LABEL,
    bar_divider,
    make_scrub_slider,
    option_bar_icon,
    paint_swatch_icon,
    segment_group_frame,
)

if TYPE_CHECKING:
    from .tool_options_bar import MapToolOptionsBar


def build_sculpt_section(bar: MapToolOptionsBar) -> None:
    """Populate the Sculpt brush & VMF displacement options section onto *bar*."""

    bar.sculpt_container = QWidget(bar._strip)
    layout = QHBoxLayout(bar.sculpt_container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    bar._sculpt_kind = SculptKind.RAISE
    bar._sculpt_falloff = SculptFalloff.SOFT
    bar._vmf_mode = False
    bar._vmf_alpha_mode = None
    bar.sculpt_buttons = {}
    bar.sculpt_falloff_buttons = {}

    seg, seg_l = segment_group_frame(bar.sculpt_container)
    bar._sculpt_seg = seg
    group = QButtonGroup(bar)
    group.setExclusive(True)
    for kind, title, icon_name, tip in (
        (SculptKind.RAISE, "Raise", "sculpt_raise", "Raise terrain smoothly under the brush."),
        (SculptKind.LOWER, "Lower", "sculpt_lower", "Lower terrain smoothly under the brush."),
        (SculptKind.FLATTEN, "Flatten", "sculpt_flatten", "Level terrain smoothly toward the starting click height."),
        (SculptKind.SMOOTH, "Smooth", "sculpt_smooth", "Soften sharp ridges and bumps under the brush."),
        (SculptKind.PLATEAU, "Plateau", "sculpt_plateau", "Build a flat-topped plateau with a smooth outer ramp (works on land and lifts cleanly above water)."),
        (SculptKind.RAMP, "Ramp", "sculpt_ramp", "Click A and drag to B to grade a laterally level, tank-drivable ramp with C2 side embankments (green <= 20°, yellow 20-28°, red > 28°)."),
        (SculptKind.ROUGHEN, "Roughen", "sculpt_roughen", "Add deterministic symmetric fBm micro-relief bumps & hollows under the brush."),
        (SculptKind.CLIFF, "Cliff", "sculpt_cliff", "Draw a directed line to carve a sharp emp_flat-style cliff escarpment (left side elevated, right side floor)."),
    ):
        btn = bar._make_segment_btn(seg, title, icon_name, tip)
        btn.clicked.connect(lambda _c=False, k=kind: bar._set_sculpt_kind(k))
        group.addButton(btn)
        seg_l.addWidget(btn)
        bar.sculpt_buttons[kind] = btn
    bar.sculpt_buttons[SculptKind.RAISE].setChecked(True)

    bar.alpha_raise_button = bar._make_segment_btn(
        seg, "Blend +", "blend_plus", "Paint VMF displacement blend alpha toward layer 2 (e.g. sand/dirt/rock)."
    )
    bar.alpha_raise_button.clicked.connect(lambda _c=False: bar._set_vmf_alpha_mode("alpha_raise"))
    group.addButton(bar.alpha_raise_button)
    seg_l.addWidget(bar.alpha_raise_button)

    bar.alpha_lower_button = bar._make_segment_btn(
        seg, "Blend -", "blend_minus", "Paint VMF displacement blend alpha back toward layer 1."
    )
    bar.alpha_lower_button.clicked.connect(lambda _c=False: bar._set_vmf_alpha_mode("alpha_lower"))
    group.addButton(bar.alpha_lower_button)
    seg_l.addWidget(bar.alpha_lower_button)
    bar.alpha_raise_button.setVisible(False)
    bar.alpha_lower_button.setVisible(False)

    bar.radius_slider = make_scrub_slider(
        bar.sculpt_container, minimum=2, maximum=24, value=8, width=96,
        tooltip="Brush radius in Hammer units (drag, scroll, or [ / ]).", default_value=8,
    )
    bar.radius_slider.valueChanged.connect(bar._update_labels)

    bar.strength_slider = make_scrub_slider(
        bar.sculpt_container, minimum=1, maximum=20, value=8, width=104,
        tooltip="How strongly each brush stroke raises, lowers, flattens or smooths terrain (drag or scroll).",
        default_value=8,
    )
    bar.strength_slider.valueChanged.connect(bar._update_labels)

    bar._falloff_divider = bar_divider(bar.sculpt_container)
    bar._falloff_seg, falloff_l = segment_group_frame(bar.sculpt_container)
    falloff_group = QButtonGroup(bar)
    falloff_group.setExclusive(True)
    for falloff, title, icon_name, tip in (
        (SculptFalloff.SOFT, "Soft", "falloff_soft", "Soft cosine-bell falloff for rolling hills and smooth edges."),
        (SculptFalloff.LINEAR, "Linear", "falloff_linear", "Linear cone falloff for straight, even slopes."),
        (SculptFalloff.SHARP, "Sharp", "falloff_sharp", "Sharp plateau-like falloff with crisp shoulders and edges."),
    ):
        fbtn = QToolButton(bar._falloff_seg)
        fbtn.setObjectName("toolOptionSegment")
        fbtn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        fbtn.setIcon(selection_bar_icon(icon_name, 13))
        fbtn.setIconSize(QSize(13, 13))
        fbtn.setText(title)
        fbtn.setToolTip(tip)
        fbtn.setCheckable(True)
        fbtn.setFixedHeight(24)
        fbtn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        fbtn.clicked.connect(lambda _c=False, f=falloff: bar.set_sculpt_falloff(f))
        falloff_group.addButton(fbtn)
        falloff_l.addWidget(fbtn)
        bar.sculpt_falloff_buttons[falloff] = fbtn
    bar.sculpt_falloff_buttons[SculptFalloff.SOFT].setChecked(True)

    bar.reground_props_button = QToolButton(bar.sculpt_container)
    bar.reground_props_button.setObjectName("toolOptionChip")
    bar.reground_props_button.setFixedHeight(26)
    bar.reground_props_button.setText("Re-ground")
    bar.reground_props_button.setCheckable(True)
    bar.reground_props_button.setChecked(True)
    bar.reground_props_button.setToolTip(
        "Automatically re-ground VMF props & entities inside sculpted terrain areas (preserves Z-offset, 1-Undo)."
    )
    bar.reground_props_button.toggled.connect(bar.auto_reground_toggled.emit)
    bar.reground_props_button.setVisible(False)

    bar.clear_sculpts_button = bar._make_reset_btn(bar.sculpt_container, "Remove all manual sculpt strokes.")
    bar.clear_sculpts_button.clicked.connect(bar.clear_sculpts_requested)

    for w in (
        seg, bar_divider(bar.sculpt_container), bar.radius_slider, bar.strength_slider,
        bar._falloff_divider, bar._falloff_seg, bar.reground_props_button,
        bar_divider(bar.sculpt_container), bar.clear_sculpts_button,
    ):
        layout.addWidget(w)


def build_texture_paint_section(bar: MapToolOptionsBar) -> None:
    """Populate the Texture Paint / VMF Blend-Alpha paint section onto *bar*."""

    bar.texture_paint_container = QWidget(bar._strip)
    layout = QHBoxLayout(bar.texture_paint_container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(7)
    bar._texture_paint_mode = TexturePaintMode.CLIFF_ROCK
    bar.texture_paint_buttons = {}

    seg, seg_l = segment_group_frame(bar.texture_paint_container)
    group = QButtonGroup(bar)
    group.setExclusive(True)
    for pmode, title, tip in (
        (TexturePaintMode.CLIFF_ROCK, "Cliff / Rock", "Paint cliff/rock blend texture onto terrain (no height rebuild)."),
        (TexturePaintMode.GRASS_FLOOR, "Grass / Floor", "Restore grass/floor layer over cliff rock or dirt."),
        (TexturePaintMode.DIRT_GRAVEL, "Dirt / Gravel", "Paint worn dirt/gravel/sand paths and aprons."),
        (TexturePaintMode.ERASE_PAINT, "Erase Paint", "Restore underlying procedural surface blend where painted."),
    ):
        is_erase = pmode is TexturePaintMode.ERASE_PAINT
        pbtn = bar._make_segment_btn(
            seg, title, "erase" if is_erase else None, tip,
            swatch_hex=None if is_erase else PAINT_SWATCHES_BY_LABEL.get(title, "#7b8089"),
        )
        pbtn.clicked.connect(lambda _c=False, m=pmode: bar._set_texture_paint_mode(m))
        group.addButton(pbtn)
        seg_l.addWidget(pbtn)
        bar.texture_paint_buttons[pmode] = pbtn
    bar.texture_paint_buttons[TexturePaintMode.CLIFF_ROCK].setChecked(True)

    bar.paint_radius_slider = make_scrub_slider(
        bar.texture_paint_container, minimum=2, maximum=24, value=6, width=112,
        tooltip="Texture paint brush radius in Hammer units (drag, scroll, or [ / ]).", default_value=6,
    )
    bar.paint_radius_slider.valueChanged.connect(bar._on_texture_paint_option_changed)

    bar.paint_strength_slider = make_scrub_slider(
        bar.texture_paint_container, minimum=2, maximum=20, value=17, width=124,
        tooltip="Opacity / blend strength of each paint stroke (drag or scroll).", default_value=17,
    )
    bar.paint_strength_slider.valueChanged.connect(bar._on_texture_paint_option_changed)

    bar.auto_slope_blend_button = QPushButton("Auto-Slope", bar.texture_paint_container)
    bar.auto_slope_blend_button.setObjectName("toolOptionAction")
    bar.auto_slope_blend_button.setFixedHeight(26)
    bar.auto_slope_blend_button.setToolTip(
        "Automatically paint VMF displacement blend alpha from surface slope (1 Undo step)."
    )
    bar.auto_slope_blend_button.clicked.connect(bar.auto_slope_blend_requested)
    bar.auto_slope_blend_button.setVisible(False)

    bar.clear_paint_button = bar._make_reset_btn(
        bar.texture_paint_container,
        "Remove all manual texture paint strokes (1 Undo step).",
    )
    bar.clear_paint_button.clicked.connect(bar.clear_paint_requested)

    for w in (
        seg, bar_divider(bar.texture_paint_container), bar.paint_radius_slider, bar.paint_strength_slider,
        bar.auto_slope_blend_button, bar_divider(bar.texture_paint_container), bar.clear_paint_button,
    ):
        layout.addWidget(w)


def build_walkability_section(bar: MapToolOptionsBar) -> None:
    """Populate the Walkability / Empires & Bot Map-Zone section onto *bar*."""

    bar.walkability_container = QWidget(bar._strip)
    layout = QHBoxLayout(bar.walkability_container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    bar._walkability_mode = "block"
    bar._walkability_shape = "brush"
    bar._walkability_zone_team = "ALL"
    bar._walkability_zone_damage = DEFAULT_HURT_DAMAGE
    bar.walkability_buttons = {}
    bar.walkability_shape_buttons = {}

    bar.walkability_zone_kind_combo = QComboBox(bar.walkability_container)
    bar.walkability_zone_kind_combo.setObjectName("toolOptionCombo")
    bar.walkability_zone_kind_combo.setFixedHeight(26)
    bar.walkability_zone_kind_combo.setMinimumWidth(148)
    bar.walkability_zone_kind_combo.setToolTip(
        "Select Zone Type: World Clips (Block All, Player Clip, Block Bullets), "
        "Empires Rules (Comm/Eng No-Build, No Mines, Infantry Restrict, Kill/Hazard, Vehicle Repair/Spawn), "
        "or Bot Navigation (Bot Avoid, Bot Prefer, Bot Block)."
    )
    for zkind in MAP_ZONE_KIND_ORDER:
        spec = MAP_ZONE_SPECS[zkind]
        bar.walkability_zone_kind_combo.addItem(paint_swatch_icon(spec.color_hex, 11), spec.label, zkind)
        idx = bar.walkability_zone_kind_combo.count() - 1
        bar.walkability_zone_kind_combo.setItemData(idx, spec.description, Qt.ItemDataRole.ToolTipRole)
    bar.walkability_zone_kind_combo.currentIndexChanged.connect(bar._on_walkability_zone_kind_changed)

    seg, seg_l = segment_group_frame(bar.walkability_container)
    group = QButtonGroup(bar)
    group.setExclusive(True)
    for mode_key, title, icon_name, tip in (
        ("block", "Add", "block_add", "Paint or draw the selected Clip, Empires Gameplay, or Bot Nav zone."),
        ("unblock", "Erase", "erase", "Erase placed zones or painted block strokes (click a zone or drag to clear)."),
        ("toggle", "Toggle", "block_toggle", "Click any coloured plateau or basin to flip Blocked (red) ↔ Walkable (blue)."),
    ):
        w_btn = bar._make_segment_btn(seg, title, icon_name, tip)
        w_btn.clicked.connect(lambda _c=False, m=mode_key: bar._set_walkability_brush_mode(m))
        group.addButton(w_btn)
        seg_l.addWidget(w_btn)
        bar.walkability_buttons[mode_key] = w_btn
    bar.walkability_buttons["block"].setChecked(True)

    bar._walkability_shape_seg, shape_l = segment_group_frame(bar.walkability_container)
    shape_group = QButtonGroup(bar)
    shape_group.setExclusive(True)
    for skey, stitle, sicon, stip in (
        ("brush", "Brush", "prop_spray", "Freehand round brush (Block All clip or raised cliff on procedural terrain)."),
        ("box", "Box", "block_add", "Click and drag a clean axis-aligned rectangle zone."),
        ("polygon", "Poly", "prop_zone", "Click ≥3 vertices to draw an exact polygon zone (Double-click / Enter to close)."),
    ):
        s_btn = bar._make_segment_btn(bar._walkability_shape_seg, stitle, sicon, stip)
        s_btn.clicked.connect(lambda _c=False, s=skey: bar._set_walkability_shape(s))
        shape_group.addButton(s_btn)
        shape_l.addWidget(s_btn)
        bar.walkability_shape_buttons[skey] = s_btn
    bar.walkability_shape_buttons["brush"].setChecked(True)

    bar.walkability_radius_slider = make_scrub_slider(
        bar.walkability_container, minimum=2, maximum=24, value=6, width=108,
        tooltip="Zone brush / erase radius in Hammer units (drag, scroll, or [ / ]).", default_value=6,
    )
    bar.walkability_radius_slider.valueChanged.connect(bar._on_walkability_radius_changed)

    bar.walkability_team_button = QToolButton(bar.walkability_container)
    bar.walkability_team_button.setObjectName("toolOptionChip")
    bar.walkability_team_button.setFixedHeight(26)
    bar.walkability_team_button.setText("Team: All")
    bar.walkability_team_button.setToolTip(
        "Cycle affected team (All → BE → NF). Automatically swaps BE ↔ NF under 2-way symmetry."
    )
    bar.walkability_team_button.clicked.connect(bar._cycle_walkability_zone_team)
    bar.walkability_team_button.setVisible(False)

    bar.walkability_damage_button = QToolButton(bar.walkability_container)
    bar.walkability_damage_button.setObjectName("toolOptionChip")
    bar.walkability_damage_button.setFixedHeight(26)
    bar.walkability_damage_button.setText(f"{DEFAULT_HURT_DAMAGE} DMG")
    bar.walkability_damage_button.setToolTip("Cycle trigger_hurt damage per tick (50 / 100 / 200 / 500 / 1000).")
    bar.walkability_damage_button.clicked.connect(bar._cycle_walkability_zone_damage)
    bar.walkability_damage_button.setVisible(False)

    bar.walkability_nav_tags_edit = QLineEdit(bar.walkability_container)
    bar.walkability_nav_tags_edit.setObjectName("toolOptionInput")
    bar.walkability_nav_tags_edit.setFixedHeight(24)
    bar.walkability_nav_tags_edit.setFixedWidth(116)
    bar.walkability_nav_tags_edit.setPlaceholderText("nav tags…")
    bar.walkability_nav_tags_edit.setToolTip(
        "Optional space-separated Source 'tags' keyvalue for func_nav_avoid / func_nav_prefer (e.g. tank flank)."
    )
    bar.walkability_nav_tags_edit.textChanged.connect(lambda _t="": bar.walkability_options_changed.emit())
    bar.walkability_nav_tags_edit.setVisible(False)

    bar.walkability_cliff_button = QToolButton(bar.walkability_container)
    bar.walkability_cliff_button.setObjectName("toolOptionChip")
    bar.walkability_cliff_button.setFixedHeight(26)
    bar.walkability_cliff_button.setText("Raise Cliff")
    bar.walkability_cliff_button.setCheckable(True)
    bar.walkability_cliff_button.setChecked(False)
    bar.walkability_cliff_button.setToolTip(
        "When checked, Block All brush strokes raise a steep physical cliff escarpment instead of an invisible tools/toolsclip barrier."
    )
    bar.walkability_cliff_button.toggled.connect(lambda _c=False: bar.walkability_options_changed.emit())

    bar.finish_map_zone_button = QPushButton("Finish Zone", bar.walkability_container)
    bar.finish_map_zone_button.setObjectName("toolOptionPrimary")
    bar.finish_map_zone_button.setIcon(option_bar_icon("check", 13, normal_color=INK_ACTIVE, active_color=INK_ACTIVE))
    bar.finish_map_zone_button.setIconSize(QSize(13, 13))
    bar.finish_map_zone_button.setFixedHeight(26)
    bar.finish_map_zone_button.setToolTip("Close the active polygon zone (Enter / Double-click, requires ≥3 points).")
    bar.finish_map_zone_button.clicked.connect(bar.finish_map_zone_requested)
    bar.finish_map_zone_button.setVisible(False)

    bar.walkability_auto_button = QToolButton(bar.walkability_container)
    bar.walkability_auto_button.setObjectName("toolOptionChip")
    bar.walkability_auto_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    bar.walkability_auto_button.setIcon(option_bar_icon("auto_rim", 13, active_color="#e5e7eb"))
    bar.walkability_auto_button.setIconSize(QSize(13, 13))
    bar.walkability_auto_button.setFixedHeight(26)
    bar.walkability_auto_button.setText("Auto rim")
    bar.walkability_auto_button.setCheckable(True)
    bar.walkability_auto_button.setChecked(True)
    bar.walkability_auto_button.setToolTip(
        "Automatically block raised perimeter rims and plateaus. Turn off for 100% manual zones."
    )
    bar.walkability_auto_button.clicked.connect(bar.walkability_auto_toggled)

    bar.walkability_full_height_button = QToolButton(bar.walkability_container)
    bar.walkability_full_height_button.setObjectName("toolOptionChip")
    bar.walkability_full_height_button.setFixedHeight(26)
    bar.walkability_full_height_button.setText("Roof → Sky")
    bar.walkability_full_height_button.setCheckable(True)
    bar.walkability_full_height_button.setChecked(False)
    bar.walkability_full_height_button.setToolTip(
        "VMF zone vertical range: 'Roof → Sky' starts at the clicked roof/surface upward (rooms below stay open); "
        "'Full Height' spans from map floor to sky ceiling."
    )
    bar.walkability_full_height_button.toggled.connect(bar._on_walkability_full_height_toggled)
    bar.walkability_full_height_button.setVisible(False)

    bar.clear_walkability_button = bar._make_reset_btn(
        bar.walkability_container, "Remove all manual zone paints, overrides, and placed zones."
    )
    bar.clear_walkability_button.clicked.connect(bar.clear_walkability_requested)

    for w in (
        bar.walkability_zone_kind_combo,
        bar_divider(bar.walkability_container),
        seg,
        bar._walkability_shape_seg,
        bar.walkability_radius_slider,
        bar.walkability_team_button,
        bar.walkability_damage_button,
        bar.walkability_nav_tags_edit,
        bar.walkability_cliff_button,
        bar.finish_map_zone_button,
        bar.walkability_auto_button,
        bar.walkability_full_height_button,
        bar_divider(bar.walkability_container),
        bar.clear_walkability_button,
    ):
        layout.addWidget(w)
    bar._sync_walkability_subcontrols()


def build_structure_section(bar: MapToolOptionsBar) -> None:
    """Populate the Structure prefab placement & dimension controls onto *bar*."""

    bar.structure_container = QWidget(bar._strip)
    layout = QHBoxLayout(bar.structure_container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    bar._structure_kind = StructureKind.BRIDGE
    bar.structure_kind_buttons = {}

    seg, seg_l = segment_group_frame(bar.structure_container)
    group = QButtonGroup(bar)
    group.setExclusive(True)
    struct_icons = {
        StructureKind.BRIDGE: "struct_bridge",
        StructureKind.BUNKER: "struct_bunker",
        StructureKind.RETAINING_WALL: "struct_wall",
    }
    for skind in STRUCTURE_KIND_ORDER:
        spec = STRUCTURE_KIND_SPECS[skind]
        title = "Wall" if skind is StructureKind.RETAINING_WALL else spec.short_label
        sbtn = bar._make_segment_btn(seg, title, struct_icons.get(skind, "struct_bridge"), spec.description)
        sbtn.clicked.connect(lambda _c=False, k=skind: bar._set_structure_kind(k))
        group.addButton(sbtn)
        seg_l.addWidget(sbtn)
        bar.structure_kind_buttons[skind] = sbtn
    bar.structure_kind_buttons[StructureKind.BRIDGE].setChecked(True)

    bar.structure_rot_m15 = QToolButton(bar.structure_container)
    bar.structure_rot_m15.setObjectName("toolOptionStepper")
    bar.structure_rot_m15.setFixedHeight(26)
    bar.structure_rot_m15.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    bar.structure_rot_m15.setText("-15°")
    bar.structure_rot_m15.setToolTip("Rotate structure 15° counter-clockwise (Q).")
    bar.structure_rot_m15.clicked.connect(lambda: bar.rotate_structure_yaw(-15.0))

    bar.structure_yaw_slider = make_scrub_slider(
        bar.structure_container, minimum=0, maximum=23, value=0, width=80,
        tooltip="Structure yaw rotation in degrees (drag, scroll, or Q / E).", default_value=0,
    )
    bar.structure_yaw_slider.valueChanged.connect(bar._on_structure_control_changed)

    bar.structure_rot_p15 = QToolButton(bar.structure_container)
    bar.structure_rot_p15.setObjectName("toolOptionStepper")
    bar.structure_rot_p15.setFixedHeight(26)
    bar.structure_rot_p15.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    bar.structure_rot_p15.setText("+15°")
    bar.structure_rot_p15.setToolTip("Rotate structure 15° clockwise (E).")
    bar.structure_rot_p15.clicked.connect(lambda: bar.rotate_structure_yaw(15.0))

    bar.structure_length_slider = make_scrub_slider(
        bar.structure_container, minimum=2, maximum=32, value=12, width=92,
        tooltip="Structure length in Hammer units (drag or scroll).", default_value=12,
    )
    bar.structure_length_slider.valueChanged.connect(bar._on_structure_control_changed)

    bar.structure_width_slider = make_scrub_slider(
        bar.structure_container, minimum=2, maximum=32, value=14, width=92,
        tooltip="Structure width in Hammer units (drag or scroll).", default_value=14,
    )
    bar.structure_width_slider.valueChanged.connect(bar._on_structure_control_changed)

    bar.structure_height_slider = make_scrub_slider(
        bar.structure_container, minimum=4, maximum=32, value=10, width=92,
        tooltip="Structure height in Hammer units (drag or scroll).", default_value=10,
    )
    bar.structure_height_slider.valueChanged.connect(bar._on_structure_control_changed)

    for w in (
        seg, bar_divider(bar.structure_container),
        bar.structure_rot_m15, bar.structure_yaw_slider, bar.structure_rot_p15,
        bar_divider(bar.structure_container),
        bar.structure_length_slider, bar.structure_width_slider, bar.structure_height_slider,
    ):
        layout.addWidget(w)


def build_plot_section(bar: MapToolOptionsBar) -> None:
    """Populate the Build Plot placement options section onto *bar*."""

    bar.plot_container = QWidget(bar._strip)
    layout = QHBoxLayout(bar.plot_container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(7)

    bar.plot_faction_combo = QComboBox(bar.plot_container)
    bar.plot_faction_combo.setObjectName("toolOptionCombo")
    bar.plot_faction_combo.setFixedHeight(26)
    bar.plot_faction_combo.setToolTip("Choose which team owns the placed build plot (Auto picks nearest base).")
    bar.plot_faction_combo.addItem("Auto team", None)
    bar.plot_faction_combo.addItem("BE plot", Faction.BE)
    bar.plot_faction_combo.addItem("NF plot", Faction.NF)

    bar.plot_radius_slider = make_scrub_slider(
        bar.plot_container, minimum=4, maximum=24, value=12, width=126,
        tooltip="Radius of the flat build area in Hammer units (drag or scroll).", default_value=12,
    )
    bar.plot_radius_slider.valueChanged.connect(bar._update_labels)

    bar.propose_plots_button = QPushButton("Auto-place fair plots", bar.plot_container)
    bar.propose_plots_button.setObjectName("toolOptionAction")
    bar.propose_plots_button.setIcon(option_bar_icon("sparkle", 13))
    bar.propose_plots_button.setIconSize(QSize(13, 13))
    bar.propose_plots_button.setFixedHeight(26)
    bar.propose_plots_button.setToolTip("Place symmetric build plots along BE and NF main routes.")
    bar.propose_plots_button.clicked.connect(bar.propose_plots_requested)

    bar._plot_divider = bar_divider(bar.plot_container)
    for w in (bar.plot_faction_combo, bar.plot_radius_slider, bar._plot_divider, bar.propose_plots_button):
        layout.addWidget(w)


def build_prop_section(bar: MapToolOptionsBar) -> None:
    """Populate the Procedural Prop place/spray/erase/zone options section onto *bar*."""

    bar.prop_container = QWidget(bar._strip)
    layout = QHBoxLayout(bar.prop_container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    bar._prop_tool_mode = PropToolMode.PLACE
    bar._prop_variant = 0
    bar._prop_yaw = 0.0
    bar._prop_z_offset = 0.0
    bar._prop_scale = STOCK_PROP_SCALE_DEFAULT
    bar._prop_model_path = None
    bar._prop_mix = ()

    bar._prop_mode_seg, seg_l = segment_group_frame(bar.prop_container)
    bar.prop_mode_buttons = {}
    group = QButtonGroup(bar)
    group.setExclusive(True)
    for pmode, title, icon_name, tip in (
        (PropToolMode.PLACE, "Place", "prop_place", "Click to place one prop at exact yaw & Z offset."),
        (PropToolMode.SPRAY, "Spray", "prop_spray", "Drag to spray organically spaced prop clusters."),
        (PropToolMode.ERASE, "Erase", "erase", "Drag to erase procedural & manual foliage/rocks in brush radius."),
        (PropToolMode.ZONE, "Zone", "prop_zone", "Click vertices to draw a polygon Forest, Bush, Rock or Exclusion zone."),
    ):
        mbtn = bar._make_segment_btn(bar._prop_mode_seg, title, icon_name, tip)
        mbtn.clicked.connect(lambda _c=False, m=pmode: bar._set_prop_tool_mode(m))
        group.addButton(mbtn)
        seg_l.addWidget(mbtn)
        bar.prop_mode_buttons[pmode] = mbtn
    bar.prop_mode_buttons[PropToolMode.PLACE].setChecked(True)
    layout.addWidget(bar._prop_mode_seg)

    bar._prop_mode_divider = bar_divider(bar.prop_container)
    layout.addWidget(bar._prop_mode_divider)

    bar.prop_kind_combo = QComboBox(bar.prop_container)
    bar.prop_kind_combo.setObjectName("toolOptionCombo")
    bar.prop_kind_combo.setFixedHeight(26)
    bar.prop_kind_combo.setMaximumWidth(116)
    bar.prop_kind_combo.setToolTip("Choose which Empires 3D prop family to place or spray.")
    for kind_id, title in bar._PROP_CHOICES:
        bar.prop_kind_combo.addItem(title, kind_id)
    bar.prop_kind_combo.currentIndexChanged.connect(bar._on_prop_kind_changed)

    bar.prop_picker_button = QPushButton("Pick 3D…", bar.prop_container)
    bar.prop_picker_button.setObjectName("toolOptionAction")
    bar.prop_picker_button.setIcon(option_bar_icon("cube_3d", 13))
    bar.prop_picker_button.setIconSize(QSize(13, 13))
    bar.prop_picker_button.setFixedHeight(26)
    bar.prop_picker_button.setToolTip("Open searchable 3D VPK Prop Picker over all audited catalog models.")
    bar.prop_picker_button.clicked.connect(bar.prop_picker_requested)

    bar.blender_prefabs_button = QPushButton("Blender Prefabs…", bar.prop_container)
    bar.blender_prefabs_button.setObjectName("toolOptionAction")
    bar.blender_prefabs_button.setFixedHeight(26)
    bar.blender_prefabs_button.setToolTip("Open Blender Prefabs (.mprefab) library to import, hot-reload, and place custom buildings.")
    bar.blender_prefabs_button.clicked.connect(bar.blender_prefabs_requested)

    bar.prop_mix_button = QPushButton("Mix…", bar.prop_container)
    bar.prop_mix_button.setObjectName("toolOptionAction")
    bar.prop_mix_button.setIcon(option_bar_icon("mix", 13))
    bar.prop_mix_button.setIconSize(QSize(13, 13))
    bar.prop_mix_button.setFixedHeight(26)
    bar.prop_mix_button.setToolTip("Configure weighted multi-model ratios for Spray clusters and Prop Zones.")
    bar.prop_mix_button.clicked.connect(bar._open_prop_mix_dialog)

    bar.prop_variant_button = QPushButton("Style #1", bar.prop_container)
    bar.prop_variant_button.setObjectName("toolOptionAction")
    bar.prop_variant_button.setFixedHeight(26)
    bar.prop_variant_button.setToolTip("Cycle verified Empires model variant for this prop kind.")
    bar.prop_variant_button.clicked.connect(bar._cycle_prop_variant)

    bar.prop_zone_kind_combo = QComboBox(bar.prop_container)
    bar.prop_zone_kind_combo.setObjectName("toolOptionCombo")
    bar.prop_zone_kind_combo.setFixedHeight(26)
    bar.prop_zone_kind_combo.setToolTip("Select polygon zone type: Forest, Bush, Rock, or Exclusion clearing.")
    for zkind, zlabel in bar._PROP_ZONE_CHOICES:
        bar.prop_zone_kind_combo.addItem(zlabel, zkind)
    bar.prop_zone_kind_combo.currentIndexChanged.connect(bar._on_prop_brush_changed)

    bar.prop_brush_radius_slider = make_scrub_slider(
        bar.prop_container, minimum=2, maximum=24, value=6, width=114,
        tooltip="Prop Spray / Foliage Erase brush radius in HU (drag, scroll, or [ / ]).", default_value=6,
    )
    bar.prop_brush_radius_slider.valueChanged.connect(bar._on_prop_brush_changed)

    bar.prop_density_slider = make_scrub_slider(
        bar.prop_container, minimum=2, maximum=30, value=10, width=116,
        tooltip="Prop density multiplier for Spray brush and additive Polygon Zones (double-click resets to 1.0x).",
        default_value=10,
    )
    bar.prop_density_slider.valueChanged.connect(bar._on_prop_brush_changed)

    bar.finish_prop_zone_button = QPushButton("Finish Zone", bar.prop_container)
    bar.finish_prop_zone_button.setObjectName("toolOptionPrimary")
    bar.finish_prop_zone_button.setIcon(option_bar_icon("check", 13, normal_color=INK_ACTIVE, active_color=INK_ACTIVE))
    bar.finish_prop_zone_button.setIconSize(QSize(13, 13))
    bar.finish_prop_zone_button.setFixedHeight(26)
    bar.finish_prop_zone_button.setToolTip("Close the current polygon prop zone (Enter, requires >= 3 points).")
    bar.finish_prop_zone_button.clicked.connect(bar.finish_prop_zone_requested)

    bar.clear_prop_zones_button = bar._make_reset_btn(bar.prop_container, "Clear polygon prop zones or foliage erase strokes.")
    bar.clear_prop_zones_button.clicked.connect(bar._on_clear_prop_zones_or_erases)

    bar._prop_transform_divider = bar_divider(bar.prop_container)

    def _rot_btn(text: str, delta: float, tip: str) -> QToolButton:
        b = QToolButton(bar.prop_container)
        b.setObjectName("toolOptionStepper")
        b.setFixedHeight(26)
        b.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        b.setText(text)
        b.setToolTip(tip)
        b.clicked.connect(lambda _c=False, d=delta: bar.rotate_prop_yaw(d))
        return b

    bar.rot_m45 = _rot_btn("-45°", -45.0, "Rotate prop 45° counter-clockwise.")
    bar.rot_m15 = _rot_btn("-15°", -15.0, "Rotate prop 15° counter-clockwise (shortcut: [).")
    bar.prop_yaw_slider = make_scrub_slider(
        bar.prop_container, minimum=0, maximum=23, value=0, width=78,
        tooltip="Prop facing angle in degrees (drag, scroll, or [ / ]; double-click resets to 0°).", default_value=0,
    )
    bar.prop_yaw_slider.valueChanged.connect(bar._on_prop_yaw_changed)
    bar.rot_p15 = _rot_btn("+15°", 15.0, "Rotate prop 15° clockwise (shortcut: ]). ")
    bar.rot_p45 = _rot_btn("+45°", 45.0, "Rotate prop 45° clockwise.")

    bar.prop_z_slider = make_scrub_slider(
        bar.prop_container, minimum=-8, maximum=16, value=0, width=70,
        tooltip="Height offset relative to ground snap (double-click resets to 0).", bipolar=True, default_value=0,
    )
    bar.prop_z_slider.valueChanged.connect(bar._on_prop_z_changed)

    bar.prop_ground_button = QToolButton(bar.prop_container)
    bar.prop_ground_button.setObjectName("toolOptionChip")
    bar.prop_ground_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    bar.prop_ground_button.setIcon(option_bar_icon("ground", 13))
    bar.prop_ground_button.setIconSize(QSize(13, 13))
    bar.prop_ground_button.setFixedHeight(26)
    bar.prop_ground_button.setText("Ground")
    bar.prop_ground_button.setToolTip("Reset height offset to 0 (flush on terrain).")
    bar.prop_ground_button.clicked.connect(lambda: bar._on_prop_z_changed(0))

    bar.prop_scale_slider = make_scrub_slider(
        bar.prop_container,
        minimum=int(round(STOCK_PROP_SCALE_MIN / STOCK_PROP_SCALE_STEP)),
        maximum=int(round(STOCK_PROP_SCALE_MAX / STOCK_PROP_SCALE_STEP)),
        value=int(round(STOCK_PROP_SCALE_DEFAULT / STOCK_PROP_SCALE_STEP)),
        width=80,
        tooltip="Uniform stock-prop scale on the 0.05 grid (0.25×–4.00×; double-click resets to 1.00×).",
        default_value=int(round(STOCK_PROP_SCALE_DEFAULT / STOCK_PROP_SCALE_STEP)),
    )
    bar.prop_scale_slider.set_numeric_mapping(STOCK_PROP_SCALE_STEP, offset=0.0, decimals=2)
    bar.prop_scale_slider.valueChanged.connect(bar._on_prop_scale_changed)

    bar.prop_scale_reset_button = QToolButton(bar.prop_container)
    bar.prop_scale_reset_button.setObjectName("toolOptionChip")
    bar.prop_scale_reset_button.setFixedHeight(26)
    bar.prop_scale_reset_button.setText("1.00×")
    bar.prop_scale_reset_button.setToolTip("Reset prop placement scale to 1.00× (zero-overhead fast-path).")
    bar.prop_scale_reset_button.clicked.connect(lambda: bar.set_prop_scale(STOCK_PROP_SCALE_DEFAULT, emit=True))

    for w in (
        bar.prop_kind_combo, bar.prop_picker_button, bar.blender_prefabs_button, bar.prop_variant_button,
        bar.prop_zone_kind_combo, bar.prop_mix_button, bar.prop_brush_radius_slider,
        bar.prop_density_slider, bar.finish_prop_zone_button, bar.clear_prop_zones_button,
        bar._prop_transform_divider, bar.rot_m45, bar.rot_m15, bar.prop_yaw_slider,
        bar.rot_p15, bar.rot_p45, bar.prop_z_slider, bar.prop_ground_button,
        bar.prop_scale_slider, bar.prop_scale_reset_button,
    ):
        layout.addWidget(w)


def apply_responsive_density(bar: MapToolOptionsBar) -> None:
    """Switch dense segment labels to icon-only pills on narrow viewports so bars stay scrollbar-free."""

    parent = bar.parentWidget()
    w = parent.width() if (parent is not None and parent.width() > 0) else bar.width()
    if w <= 0:
        return
    bar.selection_bar.set_compact_actions(w < 1040)
    compact_sculpt = w < 900
    if compact_sculpt != bar._compact_sculpt:
        bar._compact_sculpt = compact_sculpt
        style = (
            Qt.ToolButtonStyle.ToolButtonIconOnly
            if compact_sculpt
            else Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        for btn in bar.sculpt_buttons.values():
            btn.setToolButtonStyle(style)
            btn.setMinimumWidth(26 if compact_sculpt else 0)
            btn.setMaximumWidth(26 if compact_sculpt else 16777215)
            btn.updateGeometry()
        for fbtn in bar.sculpt_falloff_buttons.values():
            fbtn.setToolButtonStyle(style)
            fbtn.setMinimumWidth(24 if compact_sculpt else 0)
            fbtn.setMaximumWidth(24 if compact_sculpt else 16777215)
            fbtn.updateGeometry()
        bar.radius_slider.setFixedWidth(72 if compact_sculpt else 96)
        bar.strength_slider.setFixedWidth(78 if compact_sculpt else 104)
        bar.sculpt_container.layout().setSpacing(4 if compact_sculpt else 6)
        bar.clear_sculpts_button.setText("" if compact_sculpt else "Reset")
        bar.clear_sculpts_button.setMinimumWidth(28 if compact_sculpt else 0)
        bar.clear_sculpts_button.setMaximumWidth(28 if compact_sculpt else 16777215)
        bar.clear_sculpts_button.updateGeometry()
        bar._sculpt_seg.layout().invalidate()
        bar._sculpt_seg.adjustSize()
        bar._falloff_seg.layout().invalidate()
        bar._falloff_seg.adjustSize()
        bar.sculpt_container.layout().invalidate()
        bar.sculpt_container.adjustSize()
        bar._strip_layout.invalidate()
        bar._strip.adjustSize()

    compact_prop = w < 1040
    if compact_prop != bar._compact_prop_modes:
        bar._compact_prop_modes = compact_prop
        pstyle = (
            Qt.ToolButtonStyle.ToolButtonIconOnly
            if compact_prop
            else Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        for btn in bar.prop_mode_buttons.values():
            btn.setToolButtonStyle(pstyle)
            btn.setMinimumWidth(28 if compact_prop else 0)
            btn.setMaximumWidth(28 if compact_prop else 16777215)
            btn.updateGeometry()
        bar._prop_mode_seg.layout().invalidate()
        bar._prop_mode_seg.adjustSize()
        bar.prop_container.layout().invalidate()
        bar.prop_container.adjustSize()
        bar._strip_layout.invalidate()
        bar._strip.adjustSize()


def update_tool_options_idle_hint(bar: MapToolOptionsBar, tool: object, *, has_any_active: bool) -> None:
    """Keep the 40 px docked bar calm and non-duplicative when no tool or selection strip is active."""
    from .tools import EditorTool

    bar.idle_hint_label.setVisible(not has_any_active)
    if not has_any_active:
        if tool is EditorTool.MEASURE:
            bar.idle_hint_label.setText(
                "Measure · Drag between two points for distance & sightline check"
            )
        else:
            bar.idle_hint_label.setText(
                "No selection · Click an object to inspect · Right-click for context menu"
            )


__all__ = [
    "apply_responsive_density",
    "build_plot_section",
    "build_prop_section",
    "build_sculpt_section",
    "build_structure_section",
    "build_texture_paint_section",
    "build_walkability_section",
    "update_tool_options_idle_hint",
]
