"""Interactive 2D/3D Empires Building Visualizer overlay & studio controls (AP-5a).

Owns:
- :class:`BuildingVisualizerState`: shared 2D/3D selection, yaw, display toggles,
  pinned reference ghosts, and cached :class:`BuildingPlacementContext`.
- :class:`BuildingVisualizerOptionsWidget`: compact studio bottom-bar controls
  embedded by :class:`MapToolOptionsBar`.
- :func:`draw_building_visualizer_2d`: top-down QPainter hull, clearance, trace
  ring, exit arrow, failing-cell markers, and status pill renderer.
- :func:`build_building_visualizer_mesh_3d`: 3D terrain-hugging wireframe prism,
  clearance rim, exit arrow, and Commander trace ring ``ColoredMesh``.
- :func:`draw_building_visualizer_hud_3d`: screen-projected 3D HUD badges.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from core.analysis.building_visualizer import (
    BUILDING_KIND_ORDER,
    BuildRuleProfile,
    BuildingKind,
    BuildingPlacementContext,
    BuildingPlacementEvaluation,
    PinnedBuildingGhost,
    evaluate_building_placement,
    get_building_spec,
)
from core.layout import Faction
from core.project_state import ProjectState
from core.terrain.heightfield import HeightField

from .branding import BE_BLUE, NF_RED
from .mesh_3d import ColoredMesh, _append_box, _append_cone, _append_disc_ring, _concat_colored, _sample_z_array, _sample_z_scalar
from .tool_option_icons import bar_divider, make_scrub_slider, segment_group_frame


_FIT_HEX = "#35d07f"
_BLOCK_HEX = "#ff4d57"
_FIT_RGB = (0.21, 0.86, 0.50)
_BLOCK_RGB = (1.0, 0.30, 0.34)
_CLEARANCE_FIT_RGB = (0.48, 0.94, 0.72)
_CLEARANCE_BLOCK_RGB = (1.0, 0.58, 0.52)
_TRACE_RGB = (0.42, 0.80, 0.98)
_ARROW_RGB = (1.0, 0.90, 0.38)


def project_world_to_screen(
    mvp_matrix: np.ndarray,
    x: float,
    y: float,
    z: float,
    viewport_width: float,
    viewport_height: float,
) -> tuple[float, float, float] | None:
    """Project a 3D world point through ``mvp_matrix`` into widget pixels ``(sx, sy, ndc_z)``."""
    clip = mvp_matrix.astype(np.float64) @ np.array([float(x), float(y), float(z), 1.0], dtype=np.float64)
    w = float(clip[3])
    if w <= 1e-6:
        return None
    ndc_x = float(clip[0]) / w
    ndc_y = float(clip[1]) / w
    ndc_z = float(clip[2]) / w
    if ndc_z < -1.0 or ndc_z > 1.0 or abs(ndc_x) > 1.25 or abs(ndc_y) > 1.25:
        return None
    sx = (ndc_x * 0.5 + 0.5) * float(viewport_width)
    sy = (1.0 - (ndc_y * 0.5 + 0.5)) * float(viewport_height)
    return (sx, sy, ndc_z)


class BuildingVisualizerState:
    """Shared mutable UI-only state for the 2D & 3D Building Visualizer tool."""

    def __init__(self) -> None:
        self.faction: Faction = Faction.BE
        self.kind: BuildingKind = BuildingKind.VEHICLE_FACTORY
        self.yaw_degrees: float = 0.0
        self.rule_profile: BuildRuleProfile = BuildRuleProfile.EMPIRES_INGAME
        self.show_trace_ring: bool = True
        self.show_clearance: bool = True
        self.keep_pins_visible: bool = True
        self.pinned_ghosts: list[PinnedBuildingGhost] = []
        self._next_pin_id: int = 1
        self._ctx_key: tuple[int, int, int, int, int, int] | None = None
        self._ctx: BuildingPlacementContext | None = None
        self.last_live_evaluation: BuildingPlacementEvaluation | None = None

    @property
    def current_spec(self):
        return get_building_spec(self.faction, self.kind)

    def rotate_yaw(self, delta_deg: float) -> float:
        self.yaw_degrees = (float(self.yaw_degrees) + float(delta_deg)) % 360.0
        return self.yaw_degrees

    def pin_at(self, x_hu: float, y_hu: float) -> PinnedBuildingGhost:
        pin = PinnedBuildingGhost(
            pin_id=self._next_pin_id,
            faction=self.faction,
            kind=self.kind,
            x_hu=float(x_hu),
            y_hu=float(y_hu),
            yaw_degrees=float(self.yaw_degrees) % 360.0,
        )
        self._next_pin_id += 1
        self.pinned_ghosts.append(pin)
        return pin

    def unpin_near(self, x_hu: float, y_hu: float, *, max_dist_hu: float = 360.0) -> PinnedBuildingGhost | None:
        best_idx = -1
        best_d = float(max_dist_hu)
        for idx, pin in enumerate(self.pinned_ghosts):
            d = math.hypot(pin.x_hu - x_hu, pin.y_hu - y_hu)
            if d <= best_d:
                best_d = d
                best_idx = idx
        if best_idx >= 0:
            return self.pinned_ghosts.pop(best_idx)
        return None

    def clear_pins(self) -> int:
        count = len(self.pinned_ghosts)
        self.pinned_ghosts.clear()
        return count

    def invalidate_cache(self) -> None:
        self._ctx_key = None
        self._ctx = None

    def get_context(
        self,
        state: ProjectState,
        terrain_result,
        *,
        revision: int = 0,
        scene_backend=None,
    ) -> BuildingPlacementContext:
        field: HeightField | None = terrain_result.heightfield if terrain_result is not None else None
        sb_id = id(scene_backend) if scene_backend is not None else 0
        sb_trev = int(scene_backend.surface.terrain_revision) if scene_backend is not None else 0
        sb_orev = int(scene_backend.objects.overlay_revision) if scene_backend is not None else 0
        key = (int(revision), id(state), id(terrain_result) if terrain_result is not None else 0, sb_id, sb_trev, sb_orev)
        if self._ctx is not None and self._ctx_key == key:
            return self._ctx
        water_level = getattr(terrain_result, "water_level_hu", None) if terrain_result is not None else None
        walkability = getattr(terrain_result, "walkability", None) if terrain_result is not None else None
        self._ctx = BuildingPlacementContext(
            state,
            field,
            water_level_hu=water_level,
            walkability=walkability,
            scene_backend=scene_backend,
        )
        self._ctx_key = key
        return self._ctx

    def evaluate_all(
        self,
        state: ProjectState,
        terrain_result,
        hover_xy: tuple[float, float] | None,
        *,
        revision: int = 0,
        include_live: bool = True,
        scene_backend=None,
    ) -> tuple[BuildingPlacementEvaluation | None, tuple[tuple[PinnedBuildingGhost, BuildingPlacementEvaluation], ...]]:
        """Evaluate the live cursor ghost (if active) and all pinned reference ghosts."""
        if not include_live and not self.pinned_ghosts:
            self.last_live_evaluation = None
            return None, ()
        ctx = self.get_context(state, terrain_result, revision=revision, scene_backend=scene_backend)
        pinned_evals: list[tuple[PinnedBuildingGhost, BuildingPlacementEvaluation]] = []
        for idx, pin in enumerate(self.pinned_ghosts):
            others = tuple(p for j, p in enumerate(self.pinned_ghosts) if j != idx)
            ev = evaluate_building_placement(
                ctx,
                pin.faction,
                pin.kind,
                pin.x_hu,
                pin.y_hu,
                pin.yaw_degrees,
                profile=self.rule_profile,
                pinned_ghosts=others,
            )
            pinned_evals.append((pin, ev))

        live_eval: BuildingPlacementEvaluation | None = None
        if include_live and hover_xy is not None:
            live_eval = evaluate_building_placement(
                ctx,
                self.faction,
                self.kind,
                hover_xy[0],
                hover_xy[1],
                self.yaw_degrees,
                profile=self.rule_profile,
                pinned_ghosts=self.pinned_ghosts,
            )
        self.last_live_evaluation = live_eval
        return live_eval, tuple(pinned_evals)


# ---------------------------------------------------------------- Studio options bar widget


class BuildingVisualizerOptionsWidget(QWidget):
    """Compact studio bottom-bar controls for the Empires Building Visualizer."""

    settings_changed = Signal()

    def __init__(self, parent: QWidget | None = None, state: BuildingVisualizerState | None = None):
        super().__init__(parent)
        self._state = state if state is not None else BuildingVisualizerState()
        self._syncing = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        # 1) Faction toggle (BE | NF)
        fac_frame, fac_layout = segment_group_frame(self)
        self._faction_group = QButtonGroup(self)
        self._faction_group.setExclusive(True)
        self.faction_buttons: dict[Faction, QToolButton] = {}
        for fac, tip in (
            (Faction.BE, "Brenodi Empire (BE) building hulls from Empires 2.39 VPKs."),
            (Faction.NF, "Northern Faction (NF) building hulls from Empires 2.39 VPKs."),
        ):
            btn = QToolButton(fac_frame)
            btn.setObjectName("toolOptionSegment")
            btn.setText(fac.value)
            btn.setToolTip(tip)
            btn.setCheckable(True)
            btn.setFixedHeight(24)
            btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            btn.clicked.connect(lambda _c=False, f=fac: self._set_faction(f))
            self._faction_group.addButton(btn)
            fac_layout.addWidget(btn)
            self.faction_buttons[fac] = btn

        # 2) Building selector combo
        self.building_combo = QComboBox(self)
        self.building_combo.setObjectName("toolOptCombo")
        self.building_combo.setFixedHeight(26)
        self.building_combo.setMinimumWidth(148)
        self.building_combo.setToolTip("Choose Empires building footprint to preview.")
        for kind in BUILDING_KIND_ORDER:
            spec = get_building_spec(self._state.faction, kind)
            self.building_combo.addItem(f"{spec.label} ({spec.length_hu:.0f}×{spec.width_hu:.0f})", kind)
        self.building_combo.currentIndexChanged.connect(self._on_building_combo_changed)

        # 3) Yaw controls (-15°, scrubber, +15°)
        self.rot_m15_btn = QToolButton(self)
        self.rot_m15_btn.setObjectName("toolOptionStepper")
        self.rot_m15_btn.setFixedHeight(26)
        self.rot_m15_btn.setText("-15°")
        self.rot_m15_btn.setToolTip("Rotate building ghost 15° counter-clockwise (Q / [).")
        self.rot_m15_btn.clicked.connect(lambda: self.rotate_yaw(-15.0))

        self.yaw_slider = make_scrub_slider(
            self,
            minimum=0,
            maximum=23,
            value=0,
            width=76,
            tooltip="Building ghost yaw rotation (drag, scroll, or Q / E / [ / ]).",
            default_value=0,
        )
        self.yaw_slider.valueChanged.connect(self._on_yaw_slider_changed)

        self.rot_p15_btn = QToolButton(self)
        self.rot_p15_btn.setObjectName("toolOptionStepper")
        self.rot_p15_btn.setFixedHeight(26)
        self.rot_p15_btn.setText("+15°")
        self.rot_p15_btn.setToolTip("Rotate building ghost 15° clockwise (E / ]).")
        self.rot_p15_btn.clicked.connect(lambda: self.rotate_yaw(15.0))

        # 4) Rule profile toggle (Empires (In-Game) | Strict (Map-Design))
        prof_frame, prof_layout = segment_group_frame(self)
        self._profile_group = QButtonGroup(self)
        self._profile_group.setExclusive(True)
        self.profile_buttons: dict[BuildRuleProfile, QToolButton] = {}
        for prof, lbl, tip in (
            (
                BuildRuleProfile.EMPIRES_INGAME,
                "Empires (In-Game)",
                "Real Empires 2.39 placement rules: CollisionRadius AABB (+10/+14 HU lift), 8-point ring drop/rise, type-specific normalZ, roads allowed, mask 0x4600402b (ignores playerclip).",
            ),
            (
                BuildRuleProfile.STRICT_MAP_DESIGN,
                "Strict (Map-Design)",
                "Conservative map-design check: <=3.0° comfort slope, roads kept clear, +64 HU design clearance around full visual MDL hull.",
            ),
        ):
            pbtn = QToolButton(prof_frame)
            pbtn.setObjectName("toolOptionSegment")
            pbtn.setText(lbl)
            pbtn.setToolTip(tip)
            pbtn.setCheckable(True)
            pbtn.setFixedHeight(24)
            pbtn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            pbtn.clicked.connect(lambda _c=False, p=prof: self._set_rule_profile(p))
            self._profile_group.addButton(pbtn)
            prof_layout.addWidget(pbtn)
            self.profile_buttons[prof] = pbtn

        # 5) Display toggles (Trace Ring | Keep Pins)
        opt_frame, opt_layout = segment_group_frame(self)
        self.trace_ring_btn = QToolButton(opt_frame)
        self.trace_ring_btn.setObjectName("toolOptionSegment")
        self.trace_ring_btn.setText("Trace Ring")
        self.trace_ring_btn.setToolTip("Show scripts/buildings.txt Commander CollisionRadius trace ring.")
        self.trace_ring_btn.setCheckable(True)
        self.trace_ring_btn.setFixedHeight(24)
        self.trace_ring_btn.toggled.connect(self._on_trace_ring_toggled)
        opt_layout.addWidget(self.trace_ring_btn)

        self.keep_pins_btn = QToolButton(opt_frame)
        self.keep_pins_btn.setObjectName("toolOptionSegment")
        self.keep_pins_btn.setText("Keep Pins")
        self.keep_pins_btn.setToolTip("Keep pinned building ghosts visible while using Sculpt, Routes, or Select.")
        self.keep_pins_btn.setCheckable(True)
        self.keep_pins_btn.setFixedHeight(24)
        self.keep_pins_btn.toggled.connect(self._on_keep_pins_toggled)
        opt_layout.addWidget(self.keep_pins_btn)

        # 5) Clear Pins button
        self.clear_pins_btn = QPushButton("Clear Pins", self)
        self.clear_pins_btn.setObjectName("toolOptionGhost")
        self.clear_pins_btn.setFixedHeight(26)
        self.clear_pins_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.clear_pins_btn.setToolTip("Remove all pinned building ghosts (does not alter project state).")
        self.clear_pins_btn.clicked.connect(self._on_clear_pins_clicked)

        # 6) Live status badge
        self.status_badge = QLabel("Hover map to check fit", self)
        self.status_badge.setFixedHeight(24)
        self.status_badge.setStyleSheet(
            "QLabel { color: #9ea6b2; background: rgba(255,255,255,0.05); "
            "border: 1px solid rgba(255,255,255,0.10); border-radius: 4px; "
            "padding: 0 8px; font-size: 8.5pt; font-weight: 600; }"
        )

        for w in (
            fac_frame,
            self.building_combo,
            bar_divider(self),
            prof_frame,
            bar_divider(self),
            self.rot_m15_btn,
            self.yaw_slider,
            self.rot_p15_btn,
            bar_divider(self),
            opt_frame,
            self.clear_pins_btn,
            bar_divider(self),
            self.status_badge,
        ):
            layout.addWidget(w)

        self.sync_from_state()

    @property
    def state(self) -> BuildingVisualizerState:
        return self._state

    def set_state(self, state: BuildingVisualizerState) -> None:
        self._state = state
        self.sync_from_state()

    def _refresh_combo_labels(self) -> None:
        for i, kind in enumerate(BUILDING_KIND_ORDER):
            spec = get_building_spec(self._state.faction, kind)
            self.building_combo.setItemText(i, f"{spec.label} ({spec.length_hu:.0f}×{spec.width_hu:.0f})")

    def sync_from_state(self) -> None:
        self._syncing = True
        try:
            for fac, btn in self.faction_buttons.items():
                btn.setChecked(fac is self._state.faction)
            for prof, pbtn in self.profile_buttons.items():
                pbtn.setChecked(prof is self._state.rule_profile)
            self._refresh_combo_labels()
            idx = BUILDING_KIND_ORDER.index(self._state.kind)
            self.building_combo.setCurrentIndex(idx)
            step = int(round((self._state.yaw_degrees % 360.0) / 15.0)) % 24
            self.yaw_slider.setValue(step)
            self.yaw_slider.set_display_text("Yaw", f"{self._state.yaw_degrees:.0f}°")
            self.trace_ring_btn.setChecked(self._state.show_trace_ring)
            self.keep_pins_btn.setChecked(self._state.keep_pins_visible)
            n_pins = len(self._state.pinned_ghosts)
            self.clear_pins_btn.setText(f"Clear ({n_pins})" if n_pins else "Clear Pins")
            self.clear_pins_btn.setEnabled(n_pins > 0)
            self.update_live_status(self._state.last_live_evaluation)
        finally:
            self._syncing = False

    def update_live_status(self, evaluation: BuildingPlacementEvaluation | None) -> None:
        if evaluation is None:
            self.status_badge.setText("Hover map to check fit")
            self.status_badge.setToolTip("")
            self.status_badge.setStyleSheet(
                "QLabel { color: #9ea6b2; background: rgba(255,255,255,0.05); "
                "border: 1px solid rgba(255,255,255,0.10); border-radius: 4px; "
                "padding: 0 8px; font-size: 8.5pt; font-weight: 600; }"
            )
            return
        details = "\n".join(f"• {i.label}: {i.detail}" for i in evaluation.issues)
        self.status_badge.setToolTip(details or evaluation.summary_text)
        if evaluation.fits:
            self.status_badge.setText(f"✓ {evaluation.summary_text}")
            self.status_badge.setStyleSheet(
                "QLabel { color: #6cf0a8; background: rgba(53,208,127,0.14); "
                "border: 1px solid rgba(53,208,127,0.50); border-radius: 4px; "
                "padding: 0 8px; font-size: 8.5pt; font-weight: 600; }"
            )
        else:
            self.status_badge.setText(f"✗ {evaluation.summary_text}")
            self.status_badge.setStyleSheet(
                "QLabel { color: #ff8086; background: rgba(255,77,87,0.16); "
                "border: 1px solid rgba(255,77,87,0.55); border-radius: 4px; "
                "padding: 0 8px; font-size: 8.5pt; font-weight: 600; }"
            )

    def _set_rule_profile(self, profile: BuildRuleProfile) -> None:
        if self._syncing:
            return
        self._state.rule_profile = profile
        self.sync_from_state()
        self.settings_changed.emit()

    def rotate_yaw(self, delta_deg: float) -> None:
        self._state.rotate_yaw(delta_deg)
        self.sync_from_state()
        self.settings_changed.emit()

    def _set_faction(self, faction: Faction) -> None:
        if self._syncing:
            return
        self._state.faction = faction
        self.sync_from_state()
        self.settings_changed.emit()

    def _on_building_combo_changed(self, index: int) -> None:
        if self._syncing or index < 0:
            return
        kind = self.building_combo.itemData(index)
        if isinstance(kind, BuildingKind):
            self._state.kind = kind
            self.settings_changed.emit()

    def _on_yaw_slider_changed(self, value: int) -> None:
        if self._syncing:
            return
        self._state.yaw_degrees = (float(value) * 15.0) % 360.0
        self.yaw_slider.set_display_text("Yaw", f"{self._state.yaw_degrees:.0f}°")
        self.settings_changed.emit()

    def _on_trace_ring_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        self._state.show_trace_ring = bool(checked)
        self.settings_changed.emit()

    def _on_keep_pins_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        self._state.keep_pins_visible = bool(checked)
        self.settings_changed.emit()

    def _on_clear_pins_clicked(self) -> None:
        self._state.clear_pins()
        self.sync_from_state()
        self.settings_changed.emit()


# ---------------------------------------------------------------- 2D QPainter renderer


def _draw_pill_label(
    painter: QPainter,
    center: QPointF,
    text: str,
    accent: QColor,
    *,
    bg_alpha: int = 215,
) -> None:
    painter.save()
    font = QFont("Sans", 8)
    font.setBold(True)
    painter.setFont(font)
    metrics = painter.fontMetrics()
    w = float(metrics.horizontalAdvance(text)) + 14.0
    h = float(metrics.height()) + 6.0
    box = QRectF(center.x() - w * 0.5, center.y() - h * 0.5, w, h)
    border = QColor(accent)
    border.setAlpha(225)
    painter.setPen(QPen(border, 1.3))
    painter.setBrush(QColor(16, 20, 25, bg_alpha))
    painter.drawRoundedRect(box, 4.0, 4.0)
    painter.setPen(QColor("#f2f6fa"))
    painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
    painter.restore()


def _draw_single_building_2d(
    painter: QPainter,
    world_to_screen: Callable[[float, float], QPointF],
    pixels_per_hu: float,
    evaluation: BuildingPlacementEvaluation,
    *,
    show_trace_ring: bool,
    show_clearance: bool,
    pin_id: int | None = None,
) -> None:
    accent = QColor(_FIT_HEX if evaluation.fits else _BLOCK_HEX)
    faction_tint = QColor(BE_BLUE if evaluation.spec.faction is Faction.BE else NF_RED)

    # 1) Optional Commander CollisionRadius trace ring (scripts/buildings.txt)
    if show_trace_ring and evaluation.trace_radius_hu > 0.0:
        tc = world_to_screen(*evaluation.trace_center_xy)
        r_px = max(3.0, evaluation.trace_radius_hu * pixels_per_hu)
        ring_color = QColor("#6bc8f5" if evaluation.fits else "#ff7a7a")
        ring_color.setAlpha(150 if pin_id is None else 105)
        painter.setPen(QPen(ring_color, 1.3, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(tc, r_px, r_px)

    # 2) Outer clearance envelope (+64 HU in Strict) or active CollisionRadius AABB (Empires In-Game)
    if show_clearance and evaluation.clearance_hu > 0.0:
        clr_poly = QPolygonF([world_to_screen(x, y) for x, y in evaluation.clearance_corners_xy])
        clr_pen_col = QColor(accent)
        clr_pen_col.setAlpha(140 if pin_id is None else 95)
        painter.setPen(QPen(clr_pen_col, 1.2, Qt.PenStyle.DotLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolygon(clr_poly)
    elif evaluation.collision_aabb_corners_xy:
        aabb_poly = QPolygonF([world_to_screen(x, y) for x, y in evaluation.collision_aabb_corners_xy])
        aabb_fill = QColor(accent)
        aabb_fill.setAlpha(58 if pin_id is None else 36)
        aabb_pen = QColor(accent)
        aabb_pen.setAlpha(240 if pin_id is None else 195)
        painter.setBrush(QBrush(aabb_fill))
        painter.setPen(QPen(aabb_pen, 2.2 if pin_id is None else 1.7, Qt.PenStyle.SolidLine if pin_id is None else Qt.PenStyle.DashLine))
        painter.drawPolygon(aabb_poly)

    # 3) Rotated visual MDL hull polygon (solid in Strict; subtle non-blocking orientation outline in In-Game)
    hull_poly = QPolygonF([world_to_screen(x, y) for x, y in evaluation.hull_corners_xy])
    is_ingame_aabb = evaluation.profile is BuildRuleProfile.EMPIRES_INGAME and bool(evaluation.collision_aabb_corners_xy)
    fill = QColor(accent)
    fill.setAlpha(18 if is_ingame_aabb else (68 if pin_id is None else 44))
    outline = QColor(accent)
    outline.setAlpha(135 if is_ingame_aabb else (240 if pin_id is None else 200))
    painter.setBrush(QBrush(fill))
    pen_style = Qt.PenStyle.DashLine if (is_ingame_aabb or pin_id is not None) else Qt.PenStyle.SolidLine
    painter.setPen(QPen(outline, 1.3 if is_ingame_aabb else (2.2 if pin_id is None else 1.7), pen_style))
    painter.drawPolygon(hull_poly)

    # 4) Origin pip (entity placement pivot) & directional front/exit arrow
    hc = evaluation.hull_center_xy
    hc_sc = world_to_screen(*hc)
    orig_sc = world_to_screen(evaluation.x_hu, evaluation.y_hu)
    fx, fy = evaluation.front_direction_xy
    if evaluation.spec.has_exit_front:
        arrow_len = max(140.0, evaluation.spec.length_hu * 0.52 + 120.0)
        tip = world_to_screen(hc[0] + fx * arrow_len, hc[1] + fy * arrow_len)
        base_pt = world_to_screen(hc[0] + fx * (evaluation.spec.length_hu * 0.12), hc[1] + fy * (evaluation.spec.length_hu * 0.12))
        arrow_pen = QPen(QColor("#ffe46b"), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(arrow_pen)
        painter.drawLine(base_pt, tip)
        # Arrowhead wings
        nx, ny = -fy, fx
        head_back = 95.0
        head_half = 55.0
        w1 = world_to_screen(hc[0] + fx * (arrow_len - head_back) + nx * head_half, hc[1] + fy * (arrow_len - head_back) + ny * head_half)
        w2 = world_to_screen(hc[0] + fx * (arrow_len - head_back) - nx * head_half, hc[1] + fy * (arrow_len - head_back) - ny * head_half)
        painter.drawPolyline(QPolygonF([w1, tip, w2]))

    painter.setPen(QPen(QColor("#101418"), 1.6))
    painter.setBrush(QBrush(faction_tint))
    painter.drawEllipse(orig_sc, 4.2, 4.2)

    # 5) Failing hull sample points (steep slope or water cells)
    if evaluation.fail_points_xy:
        fail_fill = QColor("#ff3b47")
        fail_fill.setAlpha(220)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(fail_fill))
        for px, py in evaluation.fail_points_xy:
            sp = world_to_screen(px, py)
            painter.drawEllipse(sp, 2.7, 2.7)

    # 6) Compact readable status badge
    prefix = f"#{pin_id} " if pin_id is not None else ""
    mark = "✓" if evaluation.fits else "✗"
    label = f"{prefix}{evaluation.spec.display_title} · {mark} {evaluation.summary_text}"
    ys = [world_to_screen(x, y).y() for x, y in evaluation.hull_corners_xy]
    top_y = min(ys) - 14.0
    _draw_pill_label(painter, QPointF(hc_sc.x(), top_y), label, accent)


def draw_building_visualizer_2d(
    painter: QPainter,
    world_to_screen: Callable[[float, float], QPointF],
    pixels_per_hu: float,
    live_evaluation: BuildingPlacementEvaluation | None,
    pinned_evaluations: Sequence[tuple[PinnedBuildingGhost, BuildingPlacementEvaluation]] = (),
    *,
    show_trace_ring: bool = True,
    show_clearance: bool = True,
) -> None:
    """Paint pinned and live Building Visualizer ghosts on the 2D canvas."""
    if live_evaluation is None and not pinned_evaluations:
        return
    painter.save()
    for pin, ev in pinned_evaluations:
        _draw_single_building_2d(
            painter,
            world_to_screen,
            pixels_per_hu,
            ev,
            show_trace_ring=show_trace_ring,
            show_clearance=show_clearance,
            pin_id=pin.pin_id,
        )
    if live_evaluation is not None:
        _draw_single_building_2d(
            painter,
            world_to_screen,
            pixels_per_hu,
            live_evaluation,
            show_trace_ring=show_trace_ring,
            show_clearance=show_clearance,
            pin_id=None,
        )
    painter.restore()


# ---------------------------------------------------------------- 3D mesh & HUD renderer


def _append_edge_beam(
    out: list[np.ndarray],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    half_thickness: float,
    rgb: tuple[float, float, float],
) -> None:
    """Append a crisp 3D double-ribbon beam between ``p0`` and ``p1`` (visible from any angle)."""
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    horiz = math.hypot(dx, dy)
    r, g, b = rgb
    rows = []
    if horiz > 1e-4:
        nx, ny = -dy / horiz * half_thickness, dx / horiz * half_thickness
        a0 = (p0[0] - nx, p0[1] - ny, p0[2])
        a1 = (p0[0] + nx, p0[1] + ny, p0[2])
        b1 = (p1[0] + nx, p1[1] + ny, p1[2])
        b0 = (p1[0] - nx, p1[1] - ny, p1[2])
        for tri in ((a0, a1, b1), (a0, b1, b0)):
            for p in tri:
                rows.append((p[0], p[1], p[2], 0.0, 0.0, 1.0, r, g, b))
        v0 = (p0[0], p0[1], p0[2] - half_thickness)
        v1 = (p0[0], p0[1], p0[2] + half_thickness)
        v2 = (p1[0], p1[1], p1[2] + half_thickness)
        v3 = (p1[0], p1[1], p1[2] - half_thickness)
        unx, uny = -dy / horiz, dx / horiz
        for tri in ((v0, v1, v2), (v0, v2, v3)):
            for p in tri:
                rows.append((p[0], p[1], p[2], unx, uny, 0.0, r, g, b))
    if rows:
        out.append(np.array(rows, dtype=np.float32))


def _append_ground_quad_outline(
    out: list[np.ndarray],
    field: HeightField,
    corners_xy: Sequence[tuple[float, float]],
    rgb: tuple[float, float, float],
    *,
    half_width: float = 22.0,
    z_offset: float = 26.0,
    min_z_hu: float | None = None,
) -> None:
    """Subdivide a rotated rectangle onto the terrain surface as a terrain-hugging 3D ribbon."""
    r, g, b = rgb
    rows = []
    for i in range(4):
        ax, ay = corners_xy[i]
        bx, by = corners_xy[(i + 1) % 4]
        dist = math.hypot(bx - ax, by - ay)
        steps = max(2, int(math.ceil(dist / 128.0)))
        ts = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)
        xs = ax + (bx - ax) * ts
        ys = ay + (by - ay) * ts
        zs = _sample_z_array(field, xs, ys)
        if min_z_hu is not None:
            zs = np.maximum(zs, float(min_z_hu))
        zs = zs + z_offset
        if dist <= 1e-4:
            continue
        nx, ny = -(by - ay) / dist * half_width, (bx - ax) / dist * half_width
        for j in range(steps):
            p00 = (float(xs[j] - nx), float(ys[j] - ny), float(zs[j]))
            p10 = (float(xs[j] + nx), float(ys[j] + ny), float(zs[j]))
            p11 = (float(xs[j + 1] + nx), float(ys[j + 1] + ny), float(zs[j + 1]))
            p01 = (float(xs[j + 1] - nx), float(ys[j + 1] - ny), float(zs[j + 1]))
            for tri in ((p00, p10, p11), (p00, p11, p01)):
                for p in tri:
                    rows.append((p[0], p[1], p[2], 0.0, 0.0, 1.0, r, g, b))
    if rows:
        out.append(np.array(rows, dtype=np.float32))


def _append_building_ghost_3d(
    chunks: list[np.ndarray],
    field: HeightField,
    evaluation: BuildingPlacementEvaluation,
    *,
    show_trace_ring: bool,
    show_clearance: bool,
    water_level_hu: float | None,
    dim_factor: float = 1.0,
) -> None:
    base_rgb = _FIT_RGB if evaluation.fits else _BLOCK_RGB
    rgb = tuple(c * dim_factor for c in base_rgb)
    clr_base = _CLEARANCE_FIT_RGB if evaluation.fits else _CLEARANCE_BLOCK_RGB
    clr_rgb = tuple(c * dim_factor for c in clr_base)

    # 1) Ground-hugging hull footprint outline
    beam_w = max(14.0, min(32.0, min(evaluation.spec.length_hu, evaluation.spec.width_hu) * 0.05))
    _append_ground_quad_outline(
        chunks,
        field,
        evaluation.hull_corners_xy,
        rgb,
        half_width=beam_w,
        z_offset=28.0,
        min_z_hu=water_level_hu,
    )

    # 2) Clearance outer outline (Strict) or CollisionRadius AABB footprint (Empires In-Game)
    if show_clearance and evaluation.clearance_hu > 0.0:
        _append_ground_quad_outline(
            chunks,
            field,
            evaluation.clearance_corners_xy,
            clr_rgb,
            half_width=max(8.0, beam_w * 0.45),
            z_offset=20.0,
            min_z_hu=water_level_hu,
        )
    elif evaluation.collision_aabb_corners_xy:
        _append_ground_quad_outline(
            chunks,
            field,
            evaluation.collision_aabb_corners_xy,
            rgb,
            half_width=max(12.0, beam_w * 0.85),
            z_offset=32.0,
            min_z_hu=water_level_hu,
        )

    # 3) 3D wireframe volume (vertical corner columns + top perimeter beams at true VPK height!)
    base_z = evaluation.ground_z_hu
    if water_level_hu is not None:
        base_z = max(base_z, float(water_level_hu))
    top_z = base_z + evaluation.spec.height_hu
    col_w = max(16.0, min(36.0, min(evaluation.spec.length_hu, evaluation.spec.width_hu) * 0.06))
    top_pts = []
    for cx, cy in evaluation.hull_corners_xy:
        cz = _sample_z_scalar(field, cx, cy)
        if water_level_hu is not None:
            cz = max(cz, float(water_level_hu))
        col_h = max(36.0, top_z - cz)
        _append_box(chunks, cx, cy, cz, col_w, col_w, col_h, rgb)
        top_pts.append((cx, cy, cz + col_h))
    for i in range(4):
        _append_edge_beam(chunks, top_pts[i], top_pts[(i + 1) % 4], max(10.0, col_w * 0.45), rgb)

    # 4) Commander trace ring (scripts/buildings.txt CollisionRadius)
    if show_trace_ring and evaluation.trace_radius_hu > 0.0:
        tr_rgb = tuple(c * dim_factor for c in (_TRACE_RGB if evaluation.fits else (1.0, 0.50, 0.46)))
        _append_disc_ring(
            chunks,
            field,
            evaluation.trace_center_xy[0],
            evaluation.trace_center_xy[1],
            evaluation.trace_radius_hu,
            max(16.0, min(42.0, evaluation.trace_radius_hu * 0.07)),
            24.0,
            tr_rgb,
            sides=44,
            min_z_hu=water_level_hu,
        )

    # 5) Front/exit directional arrow for VF / Barracks / Armory / Repair Pad
    if evaluation.spec.has_exit_front:
        hc_x, hc_y = evaluation.hull_center_xy
        fx, fy = evaluation.front_direction_xy
        arrow_len = max(180.0, evaluation.spec.length_hu * 0.56 + 140.0)
        sx, sy = hc_x + fx * (evaluation.spec.length_hu * 0.12), hc_y + fy * (evaluation.spec.length_hu * 0.12)
        tx, ty = hc_x + fx * arrow_len, hc_y + fy * arrow_len
        sz = _sample_z_scalar(field, sx, sy)
        tz = _sample_z_scalar(field, tx, ty)
        if water_level_hu is not None:
            sz = max(sz, float(water_level_hu))
            tz = max(tz, float(water_level_hu))
        arrow_rgb = tuple(c * dim_factor for c in _ARROW_RGB)
        _append_edge_beam(chunks, (sx, sy, sz + 42.0), (tx, ty, tz + 42.0), 18.0, arrow_rgb)
        _append_cone(chunks, tx, ty, tz + 26.0, 56.0, 140.0, 4, arrow_rgb)

    # 6) Red warning markers on failing terrain cells
    if evaluation.fail_points_xy:
        for px, py in evaluation.fail_points_xy[:16]:
            pz = _sample_z_scalar(field, px, py)
            if water_level_hu is not None:
                pz = max(pz, float(water_level_hu))
            _append_cone(chunks, px, py, pz + 12.0, 26.0, 96.0, 4, (1.0, 0.20, 0.24))


def build_building_visualizer_mesh_3d(
    field: HeightField,
    live_evaluation: BuildingPlacementEvaluation | None,
    pinned_evaluations: Sequence[tuple[PinnedBuildingGhost, BuildingPlacementEvaluation]] = (),
    *,
    show_trace_ring: bool = True,
    show_clearance: bool = True,
    water_level_hu: float | None = None,
) -> ColoredMesh:
    """Build batched 3D ``ColoredMesh`` for all pinned and live Building Visualizer ghosts."""
    chunks: list[np.ndarray] = []
    for _pin, ev in pinned_evaluations:
        _append_building_ghost_3d(
            chunks,
            field,
            ev,
            show_trace_ring=show_trace_ring,
            show_clearance=show_clearance,
            water_level_hu=water_level_hu,
            dim_factor=0.78,
        )
    if live_evaluation is not None:
        _append_building_ghost_3d(
            chunks,
            field,
            live_evaluation,
            show_trace_ring=show_trace_ring,
            show_clearance=show_clearance,
            water_level_hu=water_level_hu,
            dim_factor=1.0,
        )
    return _concat_colored(chunks)


def draw_building_visualizer_hud_3d(
    painter: QPainter,
    viewport_width: float,
    viewport_height: float,
    mvp_matrix: np.ndarray,
    live_evaluation: BuildingPlacementEvaluation | None,
    pinned_evaluations: Sequence[tuple[PinnedBuildingGhost, BuildingPlacementEvaluation]] = (),
) -> None:
    """Paint screen-projected 3D HUD badges above each active Building Visualizer ghost."""
    if live_evaluation is None and not pinned_evaluations:
        return
    items: list[tuple[int | None, BuildingPlacementEvaluation]] = [
        (pin.pin_id, ev) for pin, ev in pinned_evaluations
    ]
    if live_evaluation is not None:
        items.append((None, live_evaluation))
    for pin_id, ev in items:
        proj = project_world_to_screen(
            mvp_matrix,
            ev.hull_center_xy[0],
            ev.hull_center_xy[1],
            ev.ground_z_hu + ev.spec.height_hu + 48.0,
            viewport_width,
            viewport_height,
        )
        if proj is None:
            continue
        sx, sy, _ = proj
        accent = QColor(_FIT_HEX if ev.fits else _BLOCK_HEX)
        prefix = f"#{pin_id} " if pin_id is not None else ""
        mark = "✓" if ev.fits else "✗"
        text = f"{prefix}{ev.spec.display_title} · {mark} {ev.summary_text}"
        _draw_pill_label(painter, QPointF(sx, sy), text, accent)


__all__ = [
    "BuildingVisualizerOptionsWidget",
    "BuildingVisualizerState",
    "build_building_visualizer_mesh_3d",
    "draw_building_visualizer_2d",
    "draw_building_visualizer_hud_3d",
    "project_world_to_screen",
]
