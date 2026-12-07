"""Interactive 2D/3D Empires Artillery Range Finder overlay & studio controls (AP-5b).

Owns:
- :class:`ArtilleryRangeState`: shared 2D/3D weapon toggles, Terrain ΔZ / Min 85°
  modes, pinned artillery firing positions, and pinned-ring caching.
- :class:`ArtilleryRangeOptionsWidget`: compact studio bottom-bar controls
  embedded by :class:`MapToolOptionsBar`.
- :func:`draw_artillery_range_2d`: top-down QPainter labeled concentric range
  circles / elevation-compensated contours and pin badges.
- :func:`build_artillery_range_mesh_3d`: 3D terrain-hugging range rings & origin
  beacons as ``ColoredMesh``.
- :func:`draw_artillery_range_hud_3d`: screen-projected 3D HUD ring labels.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from core.analysis.artillery_range import (
    ARTILLERY_MAX_ELEVATION_DEG,
    ARTILLERY_MIN_ELEVATION_DEG,
    ARTILLERY_WEAPONS,
    ArtilleryRangeRing,
    ArtilleryWeaponId,
    ArtilleryWeaponSpec,
    EMPIRES_SV_GRAVITY_HU_S2,
    compute_artillery_rings,
    max_flat_range_hu,
)
from core.terrain.heightfield import HeightField

from .building_visualizer_tool import _draw_pill_label, project_world_to_screen
from .mesh_3d import ColoredMesh, _append_cone, _append_disc_ring, _concat_colored, _sample_z_array, _sample_z_scalar
from .tool_option_icons import bar_divider, paint_swatch_icon, segment_group_frame


# Distinct label azimuth angles (degrees, 0=+X East, 90=+Y North) so the 4 rings' labels never stack.
_RING_LABEL_AZIMUTH_DEG: dict[ArtilleryWeaponId, float] = {
    ArtilleryWeaponId.SMALL: 90.0,
    ArtilleryWeaponId.MEDIUM: 64.0,
    ArtilleryWeaponId.HE: 116.0,
    ArtilleryWeaponId.RANGED: 42.0,
}


class ArtilleryRangeState:
    """Shared mutable UI-only state for the 2D & 3D Artillery Range Finder."""

    def __init__(self) -> None:
        self.enabled_weapons: set[ArtilleryWeaponId] = {spec.weapon_id for spec in ARTILLERY_WEAPONS}
        self.terrain_adjusted: bool = False
        self.show_min_range: bool = False
        self.keep_pins_visible: bool = True
        self.pinned_origins: list[tuple[int, float, float]] = []
        self._next_pin_id: int = 1
        self._pinned_cache_key: tuple | None = None
        self._pinned_cache: tuple[tuple[int, tuple[ArtilleryRangeRing, ...]], ...] = ()

    def active_weapons(self) -> tuple[ArtilleryWeaponSpec, ...]:
        return tuple(spec for spec in ARTILLERY_WEAPONS if spec.weapon_id in self.enabled_weapons)

    def set_weapon_enabled(self, weapon_id: ArtilleryWeaponId, enabled: bool) -> None:
        if enabled:
            self.enabled_weapons.add(weapon_id)
        else:
            self.enabled_weapons.discard(weapon_id)
        self._pinned_cache_key = None

    def pin_at(self, x_hu: float, y_hu: float) -> tuple[int, float, float]:
        pin = (self._next_pin_id, float(x_hu), float(y_hu))
        self._next_pin_id += 1
        self.pinned_origins.append(pin)
        self._pinned_cache_key = None
        return pin

    def unpin_near(self, x_hu: float, y_hu: float, *, max_dist_hu: float = 420.0) -> tuple[int, float, float] | None:
        best_idx = -1
        best_d = float(max_dist_hu)
        for idx, (_pid, px, py) in enumerate(self.pinned_origins):
            d = math.hypot(px - x_hu, py - y_hu)
            if d <= best_d:
                best_d = d
                best_idx = idx
        if best_idx >= 0:
            self._pinned_cache_key = None
            return self.pinned_origins.pop(best_idx)
        return None

    def clear_pins(self) -> int:
        count = len(self.pinned_origins)
        self.pinned_origins.clear()
        self._pinned_cache_key = None
        self._pinned_cache = ()
        return count

    def invalidate_cache(self) -> None:
        self._pinned_cache_key = None

    def compute_all(
        self,
        field: HeightField | None,
        hover_xy: tuple[float, float] | None,
        *,
        include_live: bool = True,
    ) -> tuple[tuple[ArtilleryRangeRing, ...], tuple[tuple[int, tuple[ArtilleryRangeRing, ...]], ...]]:
        """Compute live cursor rings and cached pinned origin ring sets."""
        weapons = self.active_weapons()
        if not weapons:
            return (), ()

        pin_key = (
            tuple(self.pinned_origins),
            tuple(w.weapon_id for w in weapons),
            bool(self.terrain_adjusted),
            id(field) if field is not None else 0,
        )
        if self._pinned_cache_key != pin_key:
            pinned_sets: list[tuple[int, tuple[ArtilleryRangeRing, ...]]] = []
            for pid, px, py in self.pinned_origins:
                rings = compute_artillery_rings(
                    px,
                    py,
                    field=field,
                    terrain_adjusted=self.terrain_adjusted,
                    weapons=weapons,
                )
                pinned_sets.append((pid, rings))
            self._pinned_cache = tuple(pinned_sets)
            self._pinned_cache_key = pin_key

        live_rings: tuple[ArtilleryRangeRing, ...] = ()
        if include_live and hover_xy is not None:
            live_rings = compute_artillery_rings(
                hover_xy[0],
                hover_xy[1],
                field=field,
                terrain_adjusted=self.terrain_adjusted,
                weapons=weapons,
            )
        return live_rings, self._pinned_cache


# ---------------------------------------------------------------- Studio options bar widget


class ArtilleryRangeOptionsWidget(QWidget):
    """Compact studio bottom-bar controls for the Empires Artillery Range Finder."""

    settings_changed = Signal()
    clear_pins_requested = Signal()

    def __init__(self, parent: QWidget | None = None, state: ArtilleryRangeState | None = None):
        super().__init__(parent)
        self._state = state if state is not None else ArtilleryRangeState()
        self._syncing = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        # 1) 4 color-coded cannon toggle pills
        weap_frame, weap_layout = segment_group_frame(self)
        self.weapon_buttons: dict[ArtilleryWeaponId, QToolButton] = {}
        for spec in ARTILLERY_WEAPONS:
            r_max = max_flat_range_hu(spec)
            btn = QToolButton(weap_frame)
            btn.setObjectName("toolOptionSegment")
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            btn.setIcon(paint_swatch_icon(spec.color_hex, 12))
            btn.setIconSize(QSize(12, 12))
            btn.setText(f"{spec.short_label} {r_max / 1000.0:.1f}k")
            btn.setToolTip(
                f"<b>{spec.name}</b><br>"
                f"Speed {spec.speed_hu_s:.0f} HU/s · Gravity {spec.gravity_scale:g} · "
                f"Flat max range <b>{r_max:,.0f} HU</b><br>"
                f"Damage {spec.damage} · Splash {spec.explosion_radius_hu:.0f} HU · Cost {spec.cost}"
            )
            btn.setCheckable(True)
            btn.setFixedHeight(24)
            btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            btn.toggled.connect(lambda checked, wid=spec.weapon_id: self._on_weapon_toggled(wid, checked))
            weap_layout.addWidget(btn)
            self.weapon_buttons[spec.weapon_id] = btn

        # 2) Ballistic display mode toggles (Terrain ΔZ | Min 85° | Keep Pins)
        mode_frame, mode_layout = segment_group_frame(self)
        self.terrain_dz_btn = QToolButton(mode_frame)
        self.terrain_dz_btn.setObjectName("toolOptionSegment")
        self.terrain_dz_btn.setText("Terrain ΔZ")
        self.terrain_dz_btn.setToolTip(
            "Compensate ballistic range for elevation difference (ΔZ) across the live HeightField "
            "(hilltops reach further downhill, uphill targets shrink)."
        )
        self.terrain_dz_btn.setCheckable(True)
        self.terrain_dz_btn.setFixedHeight(24)
        self.terrain_dz_btn.toggled.connect(self._on_terrain_dz_toggled)
        mode_layout.addWidget(self.terrain_dz_btn)

        self.min_range_btn = QToolButton(mode_frame)
        self.min_range_btn.setObjectName("toolOptionSegment")
        self.min_range_btn.setText("Min 85°")
        self.min_range_btn.setToolTip(
            f"Show inner minimum-range dead-zone circles at max barrel pitch ({ARTILLERY_MAX_ELEVATION_DEG:.0f}°)."
        )
        self.min_range_btn.setCheckable(True)
        self.min_range_btn.setFixedHeight(24)
        self.min_range_btn.toggled.connect(self._on_min_range_toggled)
        mode_layout.addWidget(self.min_range_btn)

        self.keep_pins_btn = QToolButton(mode_frame)
        self.keep_pins_btn.setObjectName("toolOptionSegment")
        self.keep_pins_btn.setText("Keep Pins")
        self.keep_pins_btn.setToolTip("Keep pinned artillery firing positions visible while using other tools.")
        self.keep_pins_btn.setCheckable(True)
        self.keep_pins_btn.setFixedHeight(24)
        self.keep_pins_btn.toggled.connect(self._on_keep_pins_toggled)
        mode_layout.addWidget(self.keep_pins_btn)

        # 3) Clear Pins button
        self.clear_pins_btn = QPushButton("Clear Pins", self)
        self.clear_pins_btn.setObjectName("toolOptionGhost")
        self.clear_pins_btn.setFixedHeight(26)
        self.clear_pins_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.clear_pins_btn.setToolTip("Remove all pinned artillery range markers.")
        self.clear_pins_btn.clicked.connect(self._on_clear_pins_clicked)

        # 4) Physics readout pill
        self.physics_badge = QLabel(
            f"g={EMPIRES_SV_GRAVITY_HU_S2:.0f} · {ARTILLERY_MIN_ELEVATION_DEG:.0f}°–{ARTILLERY_MAX_ELEVATION_DEG:.0f}°",
            self,
        )
        self.physics_badge.setFixedHeight(24)
        self.physics_badge.setToolTip(
            "Verified Empires 2.39 physics: sv_gravity = 800 HU/s², artillery tank pitch = 15° to 85°."
        )
        self.physics_badge.setStyleSheet(
            "QLabel { color: #9ea6b2; background: rgba(255,255,255,0.05); "
            "border: 1px solid rgba(255,255,255,0.10); border-radius: 4px; "
            "padding: 0 7px; font-size: 8.2pt; font-family: monospace; }"
        )

        for w in (
            weap_frame,
            bar_divider(self),
            mode_frame,
            self.clear_pins_btn,
            bar_divider(self),
            self.physics_badge,
        ):
            layout.addWidget(w)

        self.sync_from_state()

    @property
    def state(self) -> ArtilleryRangeState:
        return self._state

    def set_state(self, state: ArtilleryRangeState) -> None:
        self._state = state
        self.sync_from_state()

    def sync_from_state(self) -> None:
        self._syncing = True
        try:
            for wid, btn in self.weapon_buttons.items():
                btn.setChecked(wid in self._state.enabled_weapons)
            self.terrain_dz_btn.setChecked(self._state.terrain_adjusted)
            self.min_range_btn.setChecked(self._state.show_min_range)
            self.keep_pins_btn.setChecked(self._state.keep_pins_visible)
            n_pins = len(self._state.pinned_origins)
            self.clear_pins_btn.setText(f"Clear ({n_pins})" if n_pins else "Clear Pins")
            self.clear_pins_btn.setEnabled(n_pins > 0)
        finally:
            self._syncing = False

    def _on_weapon_toggled(self, weapon_id: ArtilleryWeaponId, checked: bool) -> None:
        if self._syncing:
            return
        self._state.set_weapon_enabled(weapon_id, checked)
        self.settings_changed.emit()

    def _on_terrain_dz_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        self._state.terrain_adjusted = bool(checked)
        self._state.invalidate_cache()
        self.settings_changed.emit()

    def _on_min_range_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        self._state.show_min_range = bool(checked)
        self.settings_changed.emit()

    def _on_keep_pins_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        self._state.keep_pins_visible = bool(checked)
        self.settings_changed.emit()

    def _on_clear_pins_clicked(self) -> None:
        self._state.clear_pins()
        self.sync_from_state()
        self.clear_pins_requested.emit()
        self.settings_changed.emit()


# ---------------------------------------------------------------- 2D QPainter renderer


def _ring_label_anchor_world(ring: ArtilleryRangeRing) -> tuple[float, float]:
    """Choose a world-space point on ``ring`` at a per-weapon staggered azimuth."""
    az_deg = _RING_LABEL_AZIMUTH_DEG.get(ring.spec.weapon_id, 90.0)
    if ring.terrain_polygon_xy:
        n = len(ring.terrain_polygon_xy)
        idx = int(round((az_deg % 360.0) / 360.0 * n)) % n
        return ring.terrain_polygon_xy[idx]
    rad = math.radians(az_deg)
    return (
        ring.origin_x_hu + math.cos(rad) * ring.nominal_max_range_hu,
        ring.origin_y_hu + math.sin(rad) * ring.nominal_max_range_hu,
    )


def _draw_artillery_ring_set_2d(
    painter: QPainter,
    world_to_screen: Callable[[float, float], QPointF],
    pixels_per_hu: float,
    rings: Sequence[ArtilleryRangeRing],
    *,
    show_min_range: bool,
    pin_id: int | None = None,
) -> None:
    if not rings:
        return
    origin_x = rings[0].origin_x_hu
    origin_y = rings[0].origin_y_hu
    origin_sc = world_to_screen(origin_x, origin_y)
    is_pin = pin_id is not None

    # Draw largest -> smallest so inner fills/strokes stay crisp.
    for ring in sorted(rings, key=lambda r: r.nominal_max_range_hu, reverse=True):
        col = QColor(ring.spec.color_hex)
        # 1) Optional inner min-range dead zone (85° pitch)
        if show_min_range and ring.min_range_hu > 0.0:
            min_r_px = ring.min_range_hu * pixels_per_hu
            if min_r_px >= 3.0:
                min_col = QColor(col)
                min_col.setAlpha(110 if not is_pin else 75)
                painter.setPen(QPen(min_col, 1.1, Qt.PenStyle.DotLine))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(origin_sc, min_r_px, min_r_px)

        # 2) Outer max range (terrain-adjusted polygon or nominal flat circle)
        if ring.terrain_polygon_xy:
            # Subtle dotted flat nominal reference circle
            nom_r_px = ring.nominal_max_range_hu * pixels_per_hu
            if nom_r_px >= 4.0:
                ref_col = QColor(col)
                ref_col.setAlpha(70 if not is_pin else 45)
                painter.setPen(QPen(ref_col, 1.0, Qt.PenStyle.DotLine))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(origin_sc, nom_r_px, nom_r_px)
            poly = QPolygonF([world_to_screen(px, py) for px, py in ring.terrain_polygon_xy])
            stroke = QColor(col)
            stroke.setAlpha(235 if not is_pin else 180)
            fill = QColor(col)
            fill.setAlpha(14 if not is_pin else 9)
            painter.setPen(QPen(stroke, 2.0 if not is_pin else 1.5, Qt.PenStyle.SolidLine if not is_pin else Qt.PenStyle.DashLine))
            painter.setBrush(QBrush(fill))
            painter.drawPolygon(poly)
        else:
            r_px = ring.nominal_max_range_hu * pixels_per_hu
            if r_px < 2.0:
                continue
            stroke = QColor(col)
            stroke.setAlpha(235 if not is_pin else 175)
            fill = QColor(col)
            fill.setAlpha(12 if not is_pin else 8)
            painter.setPen(QPen(stroke, 2.0 if not is_pin else 1.5, Qt.PenStyle.SolidLine if not is_pin else Qt.PenStyle.DashLine))
            painter.setBrush(QBrush(fill))
            painter.drawEllipse(origin_sc, r_px, r_px)

    # 3) Origin crosshair + pin badge
    cross_col = QColor("#ffe078" if is_pin else "#f4f7fb")
    painter.setPen(QPen(cross_col, 1.8))
    painter.drawLine(QPointF(origin_sc.x() - 7.0, origin_sc.y()), QPointF(origin_sc.x() + 7.0, origin_sc.y()))
    painter.drawLine(QPointF(origin_sc.x(), origin_sc.y() - 7.0), QPointF(origin_sc.x(), origin_sc.y() + 7.0))
    painter.setBrush(QBrush(cross_col))
    painter.setPen(QPen(QColor("#11151b"), 1.3))
    painter.drawEllipse(origin_sc, 3.8, 3.8)
    if is_pin:
        _draw_pill_label(painter, QPointF(origin_sc.x(), origin_sc.y() - 18.0), f"Arty #{pin_id}", cross_col, bg_alpha=210)

    # 4) Non-overlapping ring labels
    for ring in rings:
        r_px = ring.nominal_max_range_hu * pixels_per_hu
        if r_px < 18.0:
            continue
        ax, ay = _ring_label_anchor_world(ring)
        anchor_sc = world_to_screen(ax, ay)
        col = QColor(ring.spec.color_hex)
        if ring.terrain_polygon_xy and ring.terrain_max_reach_hu is not None:
            reach_d = math.hypot(ax - origin_x, ay - origin_y)
            txt = f"{ring.spec.short_label} {reach_d:,.0f} HU (ΔZ)".replace(",", " ")
        else:
            txt = ring.label_text
        if is_pin:
            txt = f"#{pin_id} {ring.compact_label_text}"
        _draw_pill_label(painter, anchor_sc, txt, col, bg_alpha=210 if not is_pin else 175)


def draw_artillery_range_2d(
    painter: QPainter,
    world_to_screen: Callable[[float, float], QPointF],
    pixels_per_hu: float,
    live_rings: Sequence[ArtilleryRangeRing],
    pinned_ring_sets: Sequence[tuple[int, Sequence[ArtilleryRangeRing]]] = (),
    *,
    show_min_range: bool = False,
) -> None:
    """Paint pinned and live Artillery Range Finder circles and labels on the 2D canvas."""
    if not live_rings and not pinned_ring_sets:
        return
    painter.save()
    for pid, rings in pinned_ring_sets:
        _draw_artillery_ring_set_2d(
            painter,
            world_to_screen,
            pixels_per_hu,
            rings,
            show_min_range=show_min_range,
            pin_id=pid,
        )
    if live_rings:
        _draw_artillery_ring_set_2d(
            painter,
            world_to_screen,
            pixels_per_hu,
            live_rings,
            show_min_range=show_min_range,
            pin_id=None,
        )
    painter.restore()


# ---------------------------------------------------------------- 3D mesh & HUD renderer


def _append_closed_terrain_ribbon(
    out: list[np.ndarray],
    field: HeightField,
    points_xy: Sequence[tuple[float, float]],
    rgb: tuple[float, float, float],
    *,
    half_width: float = 48.0,
    z_offset: float = 34.0,
    min_z_hu: float | None = None,
) -> None:
    """Build a closed terrain-hugging 3D ribbon loop from an ordered polygon ``points_xy``."""
    n = len(points_xy)
    if n < 3:
        return
    pts = np.asarray(points_xy, dtype=np.float64)
    xs = np.concatenate([pts[:, 0], pts[:1, 0]])
    ys = np.concatenate([pts[:, 1], pts[:1, 1]])
    zs = _sample_z_array(field, xs, ys)
    if min_z_hu is not None:
        zs = np.maximum(zs, float(min_z_hu))
    zs = zs + z_offset

    # Outward normals per vertex
    r, g, b = rgb
    rows = []
    for i in range(n):
        ax, ay, az = float(xs[i]), float(ys[i]), float(zs[i])
        bx, by, bz = float(xs[i + 1]), float(ys[i + 1]), float(zs[i + 1])
        dx, dy = bx - ax, by - ay
        seg = math.hypot(dx, dy)
        if seg <= 1e-4:
            continue
        nx, ny = -dy / seg * half_width, dx / seg * half_width
        p00 = (ax - nx, ay - ny, az)
        p10 = (ax + nx, ay + ny, az)
        p11 = (bx + nx, by + ny, bz)
        p01 = (bx - nx, by - ny, bz)
        for tri in ((p00, p10, p11), (p00, p11, p01)):
            for p in tri:
                rows.append((p[0], p[1], p[2], 0.0, 0.0, 1.0, r, g, b))
    if rows:
        out.append(np.array(rows, dtype=np.float32))


def _append_artillery_ring_set_3d(
    chunks: list[np.ndarray],
    field: HeightField,
    rings: Sequence[ArtilleryRangeRing],
    *,
    show_min_range: bool,
    water_level_hu: float | None,
    dim_factor: float = 1.0,
) -> None:
    if not rings:
        return
    ox, oy = rings[0].origin_x_hu, rings[0].origin_y_hu
    oz = _sample_z_scalar(field, ox, oy)
    if water_level_hu is not None:
        oz = max(oz, float(water_level_hu))
    beacon_rgb = (1.0 * dim_factor, 0.88 * dim_factor, 0.42 * dim_factor)
    _append_cone(chunks, ox, oy, oz + 12.0, 96.0, 320.0, 6, beacon_rgb)

    for ring in rings:
        rgb = tuple(c * dim_factor for c in ring.spec.rgb_01)
        thickness = max(56.0, min(160.0, ring.nominal_max_range_hu * 0.012))
        if ring.terrain_polygon_xy:
            _append_closed_terrain_ribbon(
                chunks,
                field,
                ring.terrain_polygon_xy,
                rgb,
                half_width=thickness * 0.55,
                z_offset=36.0,
                min_z_hu=water_level_hu,
            )
        else:
            _append_disc_ring(
                chunks,
                field,
                ox,
                oy,
                ring.nominal_max_range_hu,
                thickness,
                36.0,
                rgb,
                sides=84,
                min_z_hu=water_level_hu,
            )
        if show_min_range and ring.min_range_hu > 0.0:
            dim_min = tuple(c * 0.65 for c in rgb)
            _append_disc_ring(
                chunks,
                field,
                ox,
                oy,
                ring.min_range_hu,
                max(32.0, thickness * 0.5),
                28.0,
                dim_min,
                sides=48,
                min_z_hu=water_level_hu,
            )


def build_artillery_range_mesh_3d(
    field: HeightField,
    live_rings: Sequence[ArtilleryRangeRing],
    pinned_ring_sets: Sequence[tuple[int, Sequence[ArtilleryRangeRing]]] = (),
    *,
    show_min_range: bool = False,
    water_level_hu: float | None = None,
) -> ColoredMesh:
    """Build batched 3D terrain-hugging ``ColoredMesh`` for Artillery Range Finder."""
    chunks: list[np.ndarray] = []
    for _pid, rings in pinned_ring_sets:
        _append_artillery_ring_set_3d(
            chunks,
            field,
            rings,
            show_min_range=show_min_range,
            water_level_hu=water_level_hu,
            dim_factor=0.76,
        )
    if live_rings:
        _append_artillery_ring_set_3d(
            chunks,
            field,
            live_rings,
            show_min_range=show_min_range,
            water_level_hu=water_level_hu,
            dim_factor=1.0,
        )
    return _concat_colored(chunks)


def _best_visible_ring_screen_point(
    ring: ArtilleryRangeRing,
    field: HeightField | None,
    mvp_matrix: np.ndarray,
    viewport_width: float,
    viewport_height: float,
    *,
    water_level_hu: float | None = None,
) -> tuple[float, float] | None:
    """Pick a visible screen-space point on ``ring`` preferring the upper-center viewport."""
    preferred = _RING_LABEL_AZIMUTH_DEG.get(ring.spec.weapon_id, 90.0)
    candidate_angles = [preferred + offset for offset in (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0)]
    best: tuple[float, float, float] | None = None
    margin_x = 56.0
    margin_y = 28.0
    cx = viewport_width * 0.5
    cy = viewport_height * 0.38
    for deg in candidate_angles:
        if ring.terrain_polygon_xy:
            n = len(ring.terrain_polygon_xy)
            idx = int(round((deg % 360.0) / 360.0 * n)) % n
            wx, wy = ring.terrain_polygon_xy[idx]
        else:
            rad = math.radians(deg)
            wx = ring.origin_x_hu + math.cos(rad) * ring.nominal_max_range_hu
            wy = ring.origin_y_hu + math.sin(rad) * ring.nominal_max_range_hu
        if field is not None:
            wz = _sample_z_scalar(field, wx, wy)
        else:
            wz = ring.origin_z_hu
        if water_level_hu is not None:
            wz = max(wz, float(water_level_hu))
        proj = project_world_to_screen(mvp_matrix, wx, wy, wz + 64.0, viewport_width, viewport_height)
        if proj is None:
            continue
        sx, sy, _ = proj
        if margin_x <= sx <= viewport_width - margin_x and margin_y <= sy <= viewport_height - margin_y:
            score = math.hypot((sx - cx) / max(viewport_width, 1.0), (sy - cy) / max(viewport_height, 1.0))
            if best is None or score < best[0]:
                best = (score, sx, sy)
    return (best[1], best[2]) if best is not None else None


def draw_artillery_range_hud_3d(
    painter: QPainter,
    viewport_width: float,
    viewport_height: float,
    mvp_matrix: np.ndarray,
    field: HeightField | None,
    live_rings: Sequence[ArtilleryRangeRing],
    pinned_ring_sets: Sequence[tuple[int, Sequence[ArtilleryRangeRing]]] = (),
    *,
    water_level_hu: float | None = None,
) -> None:
    """Paint screen-projected 3D HUD badges on visible Artillery Range Finder rings."""
    if not live_rings and not pinned_ring_sets:
        return
    all_sets: list[tuple[int | None, Sequence[ArtilleryRangeRing]]] = [
        (pid, rings) for pid, rings in pinned_ring_sets
    ]
    if live_rings:
        all_sets.append((None, live_rings))

    for pin_id, rings in all_sets:
        if not rings:
            continue
        is_pin = pin_id is not None
        # Origin pin badge
        if is_pin:
            ox, oy = rings[0].origin_x_hu, rings[0].origin_y_hu
            oz = _sample_z_scalar(field, ox, oy) if field is not None else rings[0].origin_z_hu
            if water_level_hu is not None:
                oz = max(oz, float(water_level_hu))
            proj = project_world_to_screen(mvp_matrix, ox, oy, oz + 360.0, viewport_width, viewport_height)
            if proj is not None:
                _draw_pill_label(painter, QPointF(proj[0], proj[1]), f"Arty #{pin_id}", QColor("#ffe078"), bg_alpha=205)

        for ring in rings:
            pt = _best_visible_ring_screen_point(
                ring,
                field,
                mvp_matrix,
                viewport_width,
                viewport_height,
                water_level_hu=water_level_hu,
            )
            if pt is None:
                continue
            col = QColor(ring.spec.color_hex)
            txt = f"#{pin_id} {ring.compact_label_text}" if is_pin else ring.label_text
            _draw_pill_label(painter, QPointF(pt[0], pt[1]), txt, col, bg_alpha=210 if not is_pin else 175)


__all__ = [
    "ArtilleryRangeOptionsWidget",
    "ArtilleryRangeState",
    "build_artillery_range_mesh_3d",
    "draw_artillery_range_2d",
    "draw_artillery_range_hud_3d",
]
