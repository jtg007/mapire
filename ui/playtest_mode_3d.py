"""Play-in-Editor 3D controller, Heavy Tank chase mesh, and telemetry HUD (Paket 1).

Bridges the pure-core :mod:`core.playtest_sim` physics with ``TerrainViewport3D``
without bloating ``ui/viewport_3d.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRect, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMenu, QToolButton, QVBoxLayout, QWidget

from core.playtest_sim import (
    CameraPose,
    DEFAULT_VEHICLE_ID,
    EMPIRES_VEHICLES,
    PlaytestInput,
    PlaytestMode,
    PlaytestState,
    PlaytestWorld,
    TANK_GUN_MAX_DEPRESSION_DEG,
    TANK_GUN_MAX_ELEVATION_DEG,
    TractionState,
    adjust_tank_follow_camera,
    create_playtest_state,
    get_vehicle_spec,
    playtest_camera_pose,
    step_playtest,
    unstuck_vehicle,
)
from source.preview_assets import PropInstance
from .branding import ui_icon
from .camera_3d import OrbitFlyCamera
from .map_overlay import add_popover_section
from .mesh_3d import ColoredMesh
from .viewport_header_style import (
    HEADER_GROUP_SPACING,
    HEADER_SEGMENT_INNER_HEIGHT,
    StudioDropdownButton,
    style_segment_group_frame,
)


@dataclass(frozen=True)
class SavedCameraSnapshot:
    """Editor camera state captured before entering Walk/Tank playtest."""

    target_x: float
    target_y: float
    target_z: float
    yaw_deg: float
    pitch_deg: float
    distance_hu: float
    fov_deg: float


def capture_camera_snapshot(camera: OrbitFlyCamera) -> SavedCameraSnapshot:
    return SavedCameraSnapshot(
        target_x=float(camera.target_x),
        target_y=float(camera.target_y),
        target_z=float(camera.target_z),
        yaw_deg=float(camera.yaw_deg),
        pitch_deg=float(camera.pitch_deg),
        distance_hu=float(camera.distance_hu),
        fov_deg=float(camera.fov_deg),
    )


def restore_camera_snapshot(camera: OrbitFlyCamera, snap: SavedCameraSnapshot) -> None:
    camera.target_x = snap.target_x
    camera.target_y = snap.target_y
    camera.target_z = snap.target_z
    camera.yaw_deg = snap.yaw_deg
    camera.pitch_deg = snap.pitch_deg
    camera.distance_hu = snap.distance_hu
    camera.fov_deg = snap.fov_deg


def apply_pose_to_camera(camera: OrbitFlyCamera, pose: CameraPose) -> None:
    camera.target_x = float(pose.target[0])
    camera.target_y = float(pose.target[1])
    camera.target_z = float(pose.target[2])
    camera.yaw_deg = float(pose.yaw_deg)
    camera.pitch_deg = float(pose.pitch_deg)
    camera.distance_hu = max(12.0, float(pose.distance_hu))
    camera.fov_deg = float(pose.fov_deg)


# ------------------------------------------------------------------ 3rd-person Tank procedural mesh

def _box_triangles(
    center: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    rot: np.ndarray,
    origin: np.ndarray,
    rgb: tuple[float, float, float],
) -> np.ndarray:
    """Build 12 world-space triangles ``(36, 9)`` for an oriented box."""

    cx, cy, cz = center
    hx, hy, hz = half_extents
    local_corners = np.array(
        [
            [cx - hx, cy - hy, cz - hz],  # 0
            [cx + hx, cy - hy, cz - hz],  # 1
            [cx + hx, cy + hy, cz - hz],  # 2
            [cx - hx, cy + hy, cz - hz],  # 3
            [cx - hx, cy - hy, cz + hz],  # 4
            [cx + hx, cy - hy, cz + hz],  # 5
            [cx + hx, cy + hy, cz + hz],  # 6
            [cx - hx, cy + hy, cz + hz],  # 7
        ],
        dtype=np.float64,
    )
    world_corners = (local_corners @ rot.T) + origin
    faces = (
        ((4, 5, 6, 7), (0.0, 0.0, 1.0)),   # top
        ((0, 3, 2, 1), (0.0, 0.0, -1.0)),  # bottom
        ((3, 7, 6, 2), (0.0, 1.0, 0.0)),   # front (+Y)
        ((0, 1, 5, 4), (0.0, -1.0, 0.0)),  # rear (-Y)
        ((1, 2, 6, 5), (1.0, 0.0, 0.0)),   # right (+X)
        ((0, 4, 7, 3), (-1.0, 0.0, 0.0)),  # left (-X)
    )
    out = np.empty((36, 9), dtype=np.float32)
    idx = 0
    for (i0, i1, i2, i3), local_n in faces:
        wn = (np.array(local_n, dtype=np.float64) @ rot.T).astype(np.float32)
        for tri in ((i0, i1, i2), (i0, i2, i3)):
            for vi in tri:
                out[idx, 0:3] = world_corners[vi]
                out[idx, 3:6] = wn
                out[idx, 6:9] = rgb
                idx += 1
    return out


def _hull_rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Rotation matrix mapping local tank coords (``+Y`` fwd, ``+X`` right, ``+Z`` up) to world HU."""

    y = math.radians(float(yaw_deg))
    p = math.radians(float(pitch_deg))
    r = math.radians(float(roll_deg))
    # Yaw clockwise around +Z (0 = +Y, 90 = +X)
    cy, sy = math.cos(y), math.sin(y)
    rz = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Pitch nose-up (+p tilts +Y toward +Z)
    cp, sp = math.cos(p), math.sin(p)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    # Roll right-down (+r tilts +X toward -Z)
    cr, sr = math.cos(r), math.sin(r)
    ry = np.array([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]], dtype=np.float64)
    return rz @ rx @ ry


def rotation_matrix_to_source_angles(rot: np.ndarray) -> tuple[float, float, float]:
    """Convert a 3x3 world rotation matrix into Source ``(pitch, yaw, roll)`` degrees.

    Exact inverse of :func:`ui.gl_scene_3d.source_angle_matrix_rows` so multi-part
    Empires vehicles (hull + turret + cannon) align identically with real StudioMDLs.
    """

    sp = max(-1.0, min(1.0, float(-rot[2, 0])))
    pitch = math.asin(sp)
    cp = math.cos(pitch)
    if abs(cp) > 1e-6:
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
        roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
    else:
        yaw = math.atan2(float(-rot[0, 1]), float(rot[1, 1]))
        roll = 0.0
    return (math.degrees(pitch), math.degrees(yaw), math.degrees(roll))


def build_vehicle_mdl_instances(state: PlaytestState) -> dict[str, list[PropInstance]]:
    """Build real Empires StudioMDL ``PropInstance`` groups (hull + turret + cannon) for 3rd-person Drive."""

    if state.mode is not PlaytestMode.TANK or not state.third_person:
        return {}

    spec = get_vehicle_spec(state.vehicle_id)
    hull_rot_fwd = _hull_rotation_matrix(state.yaw_deg, state.hull_pitch_deg, state.hull_roll_deg)
    ground_origin = np.array([state.x, state.y, state.z], dtype=np.float64)
    hull_origin = ground_origin + (hull_rot_fwd @ np.array([0.0, 0.0, spec.z_offset_hu], dtype=np.float64))

    groups: dict[str, list[PropInstance]] = {}

    def _add(model_path: str, pos: np.ndarray, rot: np.ndarray) -> None:
        sp, sy, sr = rotation_matrix_to_source_angles(rot)
        groups.setdefault(model_path, []).append(
            PropInstance(
                model_path=model_path,
                x=float(pos[0]),
                y=float(pos[1]),
                z=float(pos[2]),
                yaw_degrees=sy,
                scale=1.0,
                kind_id="vehicle",
                footprint_radius_hu=float(spec.radius_hu),
                pitch_degrees=sp,
                roll_degrees=sr,
                skin=0,
            )
        )

    # 1) Vehicle hull
    hull_mdl_rot = hull_rot_fwd @ _hull_rotation_matrix(spec.hull_yaw_offset_deg, 0.0, 0.0)
    _add(spec.hull_model, hull_origin, hull_mdl_rot)

    # 2) Independent turret & cannon (when present on this vehicle class)
    if spec.turret_model is not None or spec.cannon_model is not None:
        turret_origin = hull_origin + (hull_rot_fwd @ np.array(spec.turret_pivot_local, dtype=np.float64))
        rel_turret_yaw = state.turret_yaw_deg - state.yaw_deg
        turret_rot_fwd = hull_rot_fwd @ _hull_rotation_matrix(rel_turret_yaw, 0.0, 0.0)

        if spec.turret_model is not None:
            turret_mdl_rot = turret_rot_fwd @ _hull_rotation_matrix(spec.turret_yaw_offset_deg, 0.0, 0.0)
            _add(spec.turret_model, turret_origin, turret_mdl_rot)

        if spec.cannon_model is not None:
            cannon_origin = turret_origin + (turret_rot_fwd @ np.array(spec.cannon_pivot_local, dtype=np.float64))
            clamped_elev = max(-spec.gun_max_depression_deg, min(spec.gun_max_elevation_deg, state.gun_elevation_deg))
            cannon_rot_fwd = turret_rot_fwd @ _hull_rotation_matrix(0.0, clamped_elev, 0.0)
            cannon_mdl_rot = cannon_rot_fwd @ _hull_rotation_matrix(spec.cannon_yaw_offset_deg, 0.0, 0.0)
            _add(spec.cannon_model, cannon_origin, cannon_mdl_rot)

    return groups


def build_tank_preview_mesh(state: PlaytestState) -> ColoredMesh:
    """Build an accurately scaled Empires Heavy Tank mesh for 3rd-person Tank playtest."""

    if state.mode is not PlaytestMode.TANK or not state.third_person:
        return ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)

    origin = np.array([state.x, state.y, state.z], dtype=np.float64)
    hull_rot = _hull_rotation_matrix(state.yaw_deg, state.hull_pitch_deg, state.hull_roll_deg)

    olive_hull = (0.34, 0.40, 0.30)
    olive_turret = (0.38, 0.44, 0.33)
    dark_tread = (0.14, 0.15, 0.16)
    gun_metal = (0.24, 0.26, 0.28)
    headlight_accent = (0.86, 0.78, 0.44)

    parts = [
        # Main armored hull (156 wide x 304 long x 50 tall)
        _box_triangles((0.0, 0.0, 44.0), (76.0, 152.0, 25.0), hull_rot, origin, olive_hull),
        # Left & right armored tracks (200 HU overall width)
        _box_triangles((-86.0, 0.0, 24.0), (16.0, 158.0, 24.0), hull_rot, origin, dark_tread),
        _box_triangles((86.0, 0.0, 24.0), (16.0, 158.0, 24.0), hull_rot, origin, dark_tread),
        # Front headlights strip so hull heading is obvious at a glance
        _box_triangles((0.0, 154.0, 56.0), (54.0, 4.0, 5.0), hull_rot, origin, headlight_accent),
    ]

    # Turret rotates around hull local +Z by (turret_yaw - hull_yaw)
    rel_turret_yaw = state.turret_yaw_deg - state.yaw_deg
    turret_rot = hull_rot @ _hull_rotation_matrix(rel_turret_yaw, 0.0, 0.0)
    turret_pivot = origin + (np.array([0.0, -8.0, 86.0], dtype=np.float64) @ hull_rot.T)
    parts.append(_box_triangles((0.0, 0.0, 0.0), (54.0, 68.0, 22.0), turret_rot, turret_pivot, olive_turret))

    # Main cannon barrel + muzzle brake clamped to realistic gun depression/elevation
    clamped_elev = max(-TANK_GUN_MAX_DEPRESSION_DEG, min(TANK_GUN_MAX_ELEVATION_DEG, state.gun_elevation_deg))
    barrel_rot = turret_rot @ _hull_rotation_matrix(0.0, clamped_elev, 0.0)
    barrel_pivot = turret_pivot + (np.array([0.0, 66.0, 4.0], dtype=np.float64) @ turret_rot.T)
    parts.append(_box_triangles((0.0, 108.0, 0.0), (8.0, 108.0, 8.0), barrel_rot, barrel_pivot, gun_metal))
    parts.append(_box_triangles((0.0, 214.0, 0.0), (13.0, 10.0, 11.0), barrel_rot, barrel_pivot, dark_tread))
    # Commander cupola on turret roof
    parts.append(_box_triangles((-16.0, -14.0, 26.0), (16.0, 16.0, 8.0), turret_rot, turret_pivot, olive_hull))

    merged = np.ascontiguousarray(np.vstack(parts), dtype=np.float32)
    return ColoredMesh(merged, int(merged.shape[0]))


# ------------------------------------------------------------------ Telemetry HUD & Mode Switch widgets

def format_playtest_telemetry(state: PlaytestState) -> tuple[str, str]:
    """Return ``(summary_text, accent_hex)`` for the live Play-in-Editor HUD."""

    traction_colors = {
        TractionState.OK: "#5ec97a",
        TractionState.SLOW: "#e6b34d",
        TractionState.STALL: "#e85d5d",
        TractionState.HIGH_CENTERED: "#ff4757",
        TractionState.NOSE_DIG: "#ff6b35",
        TractionState.SIDE_SLIP: "#f0a53a",
        TractionState.TIPPING: "#ff3838",
        TractionState.FLOODED: "#3d9df2",
        TractionState.SWIMMING: "#4fb4e8",
        TractionState.AIRBORNE: "#80c7ff",
    }
    accent = traction_colors.get(state.traction, "#8fa0b5")
    traction_label = {
        TractionState.OK: "OK",
        TractionState.SLOW: "SLOW",
        TractionState.STALL: "STALL",
        TractionState.HIGH_CENTERED: "BEACHED / HIGH-CENTERED",
        TractionState.NOSE_DIG: "NOSE DIG",
        TractionState.SIDE_SLIP: "SIDE SLIP",
        TractionState.TIPPING: "TIPPING!",
        TractionState.FLOODED: "FLOODED",
        TractionState.SWIMMING: "WATER",
        TractionState.AIRBORNE: "AIR",
    }.get(state.traction, "OK")

    if state.mode is PlaytestMode.TANK:
        spec = get_vehicle_spec(state.vehicle_id)
        cam_tag = "3RD" if state.third_person else "1ST"
        grip_part = f"   ·   Grip {int(round(state.wheel_contact * 100.0))}%" if state.wheel_contact < 0.92 else ""
        gun_part = ""
        if spec.has_turret:
            lof_tag = "LOF CLEAR" if state.hull_down_clear else "CREST BLOCKED"
            gun_part = f"   ·   Gun {state.gun_elevation_deg:+.1f}° ({lof_tag})"
        text = (
            f"{spec.label.upper()} ({cam_tag})   ·   {state.speed_kmh:4.1f} km/h ({abs(state.speed_hu_s):.0f} HU/s)"
            f"   ·   Slope {state.slope_deg:4.1f}° [{traction_label}]{grip_part}"
            f"   ·   Pitch {state.hull_pitch_deg:+.1f}°  Roll {state.hull_roll_deg:+.1f}°"
            f"{gun_part}"
            f"   ·   X {state.x:+.0f}  Y {state.y:+.0f}  Z {state.z:.0f}"
        )
        return text, accent

    stance = "CROUCH" if state.crouching else ("SWIM" if state.submerged else "STAND")
    text = (
        f"INFANTRY WALK ({stance})   ·   {state.speed_kmh:4.1f} km/h ({abs(state.speed_hu_s):.0f} HU/s)"
        f"   ·   Slope {state.slope_deg:4.1f}° [{traction_label}]"
        f"   ·   X {state.x:+.0f}  Y {state.y:+.0f}  Z {state.z:.0f}"
    )
    return text, accent


class PlaytestModeBar(QFrame):
    """Compact docked ``Editor | Walk | Drive + Vehicle Picker`` switcher for the 3D viewport header."""

    mode_requested = Signal(object)   # PlaytestMode
    vehicle_selected = Signal(str)    # vehicle_id

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("mapOverlay")
        self.setProperty("docked", True)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(HEADER_GROUP_SPACING)

        seg_frame = QFrame(self)
        self.mode_segment_frame = seg_frame
        seg_layout = style_segment_group_frame(seg_frame)

        self._buttons: dict[PlaytestMode, QToolButton] = {}
        specs = (
            (PlaytestMode.EDITOR, "Editor", "Return to free 3D Editor camera (Esc)."),
            (PlaytestMode.WALK, "Walk", "Infantry Walk playtest at 64 HU eye height (F5). WASD + Space + Ctrl."),
            (PlaytestMode.TANK, "Drive", "Empires Vehicle test-drive (Shift+F5). Wheel/C toggles 1st/3rd, [ ] cycles vehicles."),
        )
        for mode, label, tip in specs:
            btn = QToolButton(seg_frame)
            btn.setObjectName("mapSegmentButton")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCheckable(True)
            btn.setFixedHeight(HEADER_SEGMENT_INNER_HEIGHT)
            btn.setText(label)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _checked=False, m=mode: self.mode_requested.emit(m))
            seg_layout.addWidget(btn)
            self._buttons[mode] = btn
        layout.addWidget(seg_frame)

        self.vehicle_menu = QMenu(self)
        self._vehicle_actions: dict[str, object] = {}
        add_popover_section(self.vehicle_menu, "BRENODI EMPIRE (BE)", first=True)
        for v in EMPIRES_VEHICLES:
            if v.faction != "BE":
                continue
            act = self.vehicle_menu.addAction(ui_icon("dot_be", 10), v.label)
            act.setCheckable(True)
            act.triggered.connect(lambda _c=False, vid=v.vehicle_id: self.vehicle_selected.emit(vid))
            self._vehicle_actions[v.vehicle_id] = act
        add_popover_section(self.vehicle_menu, "NORTHERN FACTION (NF)")
        for v in EMPIRES_VEHICLES:
            if v.faction != "NF":
                continue
            act = self.vehicle_menu.addAction(ui_icon("dot_nf", 10), v.label)
            act.setCheckable(True)
            act.triggered.connect(lambda _c=False, vid=v.vehicle_id: self.vehicle_selected.emit(vid))
            self._vehicle_actions[v.vehicle_id] = act

        self.vehicle_button = StudioDropdownButton(self)
        self.vehicle_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.vehicle_button.setMenu(self.vehicle_menu)
        self.vehicle_button.setToolTip("Select any Empires BE or NF vehicle to test-drive in 3D.")
        layout.addWidget(self.vehicle_button)

        self._vehicle_id = DEFAULT_VEHICLE_ID
        self.set_vehicle_id(DEFAULT_VEHICLE_ID)
        self.set_mode(PlaytestMode.EDITOR)

    def set_mode(self, mode: PlaytestMode) -> None:
        for m, btn in self._buttons.items():
            btn.blockSignals(True)
            btn.setChecked(m is mode)
            btn.blockSignals(False)

    def set_vehicle_id(self, vehicle_id: str) -> None:
        spec = get_vehicle_spec(vehicle_id)
        self._vehicle_id = spec.vehicle_id
        self.vehicle_button.setText(spec.short_label)
        for vid, act in self._vehicle_actions.items():
            act.setChecked(vid == spec.vehicle_id)


def draw_playtest_reticle(painter: QPainter, rect: QRect, state: PlaytestState | None) -> None:
    """Paint a crisp Empires-style crosshair (Walk) or gunner reticle + hull/turret diagram (Drive)."""

    if state is None or state.mode is PlaytestMode.EDITOR:
        return
    cx = rect.center().x()
    cy = rect.center().y()
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    if state.mode is PlaytestMode.WALK:
        # Clean Source-style 4-tick crosshair
        shadow_pen = QPen(QColor(0, 0, 0, 165), 3.0)
        main_pen = QPen(QColor(232, 246, 236, 220), 1.5)
        for pen in (shadow_pen, main_pen):
            painter.setPen(pen)
            painter.drawLine(cx - 10, cy, cx - 4, cy)
            painter.drawLine(cx + 4, cy, cx + 10, cy)
            painter.drawLine(cx, cy - 10, cx, cy - 4)
            painter.drawLine(cx, cy + 4, cx, cy + 10)
        painter.restore()
        return

    spec = get_vehicle_spec(state.vehicle_id)
    # Gunner aiming reticle (shown in 1st-person and subtly in 3rd-person for armed vehicles)
    if spec.has_turret:
        col = QColor(94, 214, 128, 225) if state.hull_down_clear else QColor(240, 108, 78, 225)
        shadow = QPen(QColor(0, 0, 0, 170), 3.0)
        fg = QPen(col, 1.6)
        gap = 7 if not state.third_person else 10
        arm = 18 if not state.third_person else 14
        for pen in (shadow, fg):
            painter.setPen(pen)
            painter.drawLine(cx - arm, cy, cx - gap, cy)
            painter.drawLine(cx + gap, cy, cx + arm, cy)
            painter.drawLine(cx, cy - arm + 4, cx, cy - gap)
            painter.drawLine(cx, cy + gap, cx, cy + arm - 2)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(col)
        painter.drawEllipse(QPointF(cx, cy), 2.2, 2.2)

    # Empires-style mini Hull-vs-Turret alignment widget (bottom-right above telemetry bar)
    ind_r = 26.0
    ix = float(rect.right()) - 46.0
    iy = float(rect.bottom()) - 72.0
    painter.setPen(QPen(QColor(255, 255, 255, 55), 1.2))
    painter.setBrush(QColor(16, 18, 22, 185))
    painter.drawEllipse(QPointF(ix, iy), ind_r, ind_r)

    # Turret always points straight UP in the indicator; hull rotates by (hull_yaw - turret_yaw)
    rel_hull_deg = state.yaw_deg - state.turret_yaw_deg
    painter.save()
    painter.translate(ix, iy)
    painter.rotate(rel_hull_deg)
    painter.setPen(QPen(QColor(180, 200, 175, 210), 1.5))
    painter.setBrush(QColor(88, 118, 86, 150))
    painter.drawRoundedRect(-9, -15, 18, 30, 3, 3)
    # Front-of-hull bright marker
    painter.setPen(QPen(QColor(240, 220, 120, 240), 2.2))
    painter.drawLine(-6, -15, 6, -15)
    painter.restore()

    # Forward turret barrel line (pointing straight up = camera aim direction)
    if spec.has_turret:
        painter.setPen(QPen(QColor(120, 230, 150, 235), 2.0))
        painter.drawLine(QPointF(ix, iy), QPointF(ix, iy - 21.0))
        painter.setBrush(QColor(120, 230, 150, 235))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(ix, iy), 4.0, 4.0)
    else:
        # Clean center driving sight for turretless Jeeps & Command Vehicles
        painter.setPen(QPen(QColor(235, 245, 255, 195), 1.5))
        painter.drawLine(QPointF(cx - 8.0, cy), QPointF(cx - 2.5, cy))
        painter.drawLine(QPointF(cx + 2.5, cy), QPointF(cx + 8.0, cy))
        painter.drawLine(QPointF(cx, cy - 8.0), QPointF(cx, cy - 2.5))
        painter.drawLine(QPointF(cx, cy + 2.5), QPointF(cx, cy + 8.0))

    painter.restore()


class PlaytestTelemetryHud(QFrame):
    """Compact bottom-center live telemetry strip shown during Walk / Tank playtest."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("playtestTelemetryHud")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setStyleSheet(
            "QFrame#playtestTelemetryHud {"
            "  background: rgba(16, 18, 22, 224);"
            "  border: 1px solid rgba(255, 255, 255, 38);"
            "  border-radius: 6px;"
            "}"
            "QFrame#playtestTelemetryHud QLabel {"
            "  background: transparent;"
            "  color: #e6ebf2;"
            "  font-family: Consolas, 'Cascadia Mono', 'DejaVu Sans Mono', monospace;"
            "  font-size: 9pt;"
            "}"
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 5, 12, 5)
        outer.setSpacing(2)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(8)
        self._dot = QLabel("●", self)
        self._label = QLabel("", self)
        top_row.addWidget(self._dot, 0)
        top_row.addWidget(self._label, 1)
        outer.addLayout(top_row)

        self._hint = QLabel("WASD Drive · Mouse Aim · Space Brake · F/C/Wheel 1st/3rd · Esc Exit", self)
        self._hint.setStyleSheet("color: #9ba5b4; font-size: 8.2pt;")
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(self._hint, 0)
        self._last_text = ""
        self._last_accent = ""
        self._last_mode: PlaytestMode | None = None
        self.setVisible(False)

    def update_state(self, state: PlaytestState | None) -> None:
        if state is None or state.mode is PlaytestMode.EDITOR:
            self._last_text = ""
            self._last_accent = ""
            self._last_mode = None
            self.setVisible(False)
            return
        text, accent = format_playtest_telemetry(state)
        if accent != self._last_accent:
            self._last_accent = accent
            self._dot.setStyleSheet(f"color: {accent}; font-weight: bold;")
        mode_changed = state.mode is not self._last_mode
        if mode_changed:
            self._last_mode = state.mode
            self._hint.setText(
                "WASD Drive · Mouse Aim · Space Brake · F/C/Wheel 1st/3rd · [ ] Vehicle · R Unstuck · Alt Cursor · Esc Exit"
                if state.mode is PlaytestMode.TANK
                else "WASD Walk · Mouse Look · Shift Sprint · Space Jump · Ctrl Crouch · Alt Cursor · Esc Exit"
            )
        if text != self._last_text:
            self._last_text = text
            self._label.setText(text)
        if not self.isVisible() or mode_changed:
            self.adjustSize()
            self.setVisible(True)


# ------------------------------------------------------------------ Interactive Controller

class PlaytestController3D(QObject):
    """Owns Play-in-Editor state, keyboard/mouse input routing, and camera restoration."""

    mode_changed = Signal(object)       # PlaytestMode
    state_updated = Signal(object)      # PlaytestState | None
    input_activity = Signal()           # Emitted on any user input to wake idle timer immediately

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.mode: PlaytestMode = PlaytestMode.EDITOR
        self.vehicle_id: str = DEFAULT_VEHICLE_ID
        self.state: PlaytestState | None = None
        self.saved_camera: SavedCameraSnapshot | None = None
        self._keys_down: set[str] = set()
        self._last_tick_time: float = 0.0

    @property
    def active(self) -> bool:
        return self.mode is not PlaytestMode.EDITOR and self.state is not None

    @property
    def has_active_input(self) -> bool:
        return bool(self._keys_down)

    def reset_tick_clock(self) -> None:
        """Reset monotonic tick timestamp when waking from an idle pause to prevent dt jumps."""
        self._last_tick_time = time.monotonic()

    def start(
        self,
        mode: PlaytestMode,
        world: PlaytestWorld,
        camera: OrbitFlyCamera,
        *,
        spawn_xy: tuple[float, float] | None = None,
        spawn_yaw_deg: float | None = None,
        z_scale: float = 1.0,
        vehicle_id: str | None = None,
    ) -> PlaytestState | None:
        if mode is PlaytestMode.EDITOR:
            self.stop(camera)
            return None

        if vehicle_id is not None:
            self.vehicle_id = get_vehicle_spec(vehicle_id).vehicle_id

        if self.saved_camera is None:
            self.saved_camera = capture_camera_snapshot(camera)

        keep_third = (
            self.state.third_person
            if (self.state is not None and self.state.mode is PlaytestMode.TANK)
            else (mode is PlaytestMode.TANK)
        )
        if self.state is not None and spawn_xy is None:
            sx, sy = self.state.x, self.state.y
            yaw = float(spawn_yaw_deg) if spawn_yaw_deg is not None else self.state.turret_yaw_deg
        elif spawn_xy is not None:
            sx, sy = float(spawn_xy[0]), float(spawn_xy[1])
            yaw = float(spawn_yaw_deg) if spawn_yaw_deg is not None else float(camera.yaw_deg)
        else:
            sx, sy = float(camera.target_x), float(camera.target_y)
            yaw = float(spawn_yaw_deg) if spawn_yaw_deg is not None else float(camera.yaw_deg)

        self.mode = mode
        self.state = create_playtest_state(
            world,
            mode,
            sx,
            sy,
            yaw_deg=yaw,
            third_person=keep_third,
            vehicle_id=self.vehicle_id,
        )
        self._keys_down.clear()
        self._last_tick_time = time.monotonic()
        pose = playtest_camera_pose(self.state, world, z_scale=z_scale)
        apply_pose_to_camera(camera, pose)
        self.mode_changed.emit(self.mode)
        self.state_updated.emit(self.state)
        self.input_activity.emit()
        return self.state

    def cycle_vehicle(
        self,
        delta: int,
        world: PlaytestWorld,
        camera: OrbitFlyCamera,
        *,
        z_scale: float = 1.0,
    ) -> str:
        ids = [v.vehicle_id for v in EMPIRES_VEHICLES]
        idx = ids.index(self.vehicle_id) if self.vehicle_id in ids else 0
        nxt_id = ids[(idx + int(delta)) % len(ids)]
        self.vehicle_id = nxt_id
        if self.active and self.mode is PlaytestMode.TANK:
            self.start(PlaytestMode.TANK, world, camera, z_scale=z_scale, vehicle_id=nxt_id)
        return nxt_id

    def stop(self, camera: OrbitFlyCamera) -> bool:
        if self.mode is PlaytestMode.EDITOR and self.state is None:
            return False
        self.mode = PlaytestMode.EDITOR
        self.state = None
        self._keys_down.clear()
        self._last_tick_time = 0.0
        if self.saved_camera is not None:
            restore_camera_snapshot(camera, self.saved_camera)
            self.saved_camera = None
        self.mode_changed.emit(PlaytestMode.EDITOR)
        self.state_updated.emit(None)
        return True

    def clear_keys(self) -> None:
        self._keys_down.clear()

    def set_action_pressed(self, action: str, pressed: bool) -> None:
        if pressed:
            self._keys_down.add(action)
            self.input_activity.emit()
        else:
            self._keys_down.discard(action)

    def apply_mouse_look(
        self,
        dx_px: float,
        dy_px: float,
        world: PlaytestWorld,
        camera: OrbitFlyCamera,
        *,
        z_scale: float = 1.0,
        sensitivity: float = 0.24,
    ) -> PlaytestState | None:
        if not self.active or self.state is None:
            return None
        inp = PlaytestInput(
            look_yaw_delta_deg=float(dx_px) * sensitivity,
            look_pitch_delta_deg=float(dy_px) * sensitivity,
        )
        self.state = step_playtest(self.state, world, inp, 0.0)
        pose = playtest_camera_pose(self.state, world, z_scale=z_scale)
        apply_pose_to_camera(camera, pose)
        self.state_updated.emit(self.state)
        self.input_activity.emit()
        return self.state

    def apply_wheel(
        self,
        wheel_steps: float,
        world: PlaytestWorld,
        camera: OrbitFlyCamera,
        *,
        z_scale: float = 1.0,
    ) -> bool:
        if not self.active or self.state is None or self.mode is not PlaytestMode.TANK:
            return False
        self.state = adjust_tank_follow_camera(self.state, wheel_steps)
        pose = playtest_camera_pose(self.state, world, z_scale=z_scale)
        apply_pose_to_camera(camera, pose)
        self.state_updated.emit(self.state)
        self.input_activity.emit()
        return True

    def unstuck(
        self,
        world: PlaytestWorld,
        camera: OrbitFlyCamera,
        *,
        z_scale: float = 1.0,
    ) -> bool:
        if not self.active or self.state is None or self.mode is not PlaytestMode.TANK:
            return False
        self.state = unstuck_vehicle(self.state, world)
        pose = playtest_camera_pose(self.state, world, z_scale=z_scale)
        apply_pose_to_camera(camera, pose)
        self.state_updated.emit(self.state)
        self.input_activity.emit()
        return True

    def toggle_tank_camera(
        self,
        world: PlaytestWorld,
        camera: OrbitFlyCamera,
        *,
        z_scale: float = 1.0,
    ) -> bool:
        if not self.active or self.state is None or self.mode is not PlaytestMode.TANK:
            return False
        want_third = not self.state.third_person
        self.state = replace(self.state, third_person=want_third)
        pose = playtest_camera_pose(self.state, world, z_scale=z_scale)
        apply_pose_to_camera(camera, pose)
        self.state_updated.emit(self.state)
        self.input_activity.emit()
        return True

    def tick(
        self,
        world: PlaytestWorld,
        camera: OrbitFlyCamera,
        *,
        z_scale: float = 1.0,
        dt_override: float | None = None,
    ) -> PlaytestState | None:
        if not self.active or self.state is None:
            return None
        now = time.monotonic()
        if dt_override is not None:
            dt = float(dt_override)
        elif self._last_tick_time > 0.0:
            dt = max(0.001, min(0.05, now - self._last_tick_time))
        else:
            dt = 1.0 / 60.0
        self._last_tick_time = now

        fwd = (1.0 if "forward" in self._keys_down else 0.0) - (1.0 if "back" in self._keys_down else 0.0)
        right = (1.0 if "right" in self._keys_down else 0.0) - (1.0 if "left" in self._keys_down else 0.0)
        inp = PlaytestInput(
            forward=fwd,
            right=right,
            jump=("jump" in self._keys_down),
            crouch=("crouch" in self._keys_down),
            sprint=("boost" in self._keys_down),
        )
        next_state = step_playtest(self.state, world, inp, dt)
        if next_state == self.state:
            return self.state
        self.state = next_state
        pose = playtest_camera_pose(self.state, world, z_scale=z_scale)
        apply_pose_to_camera(camera, pose)
        self.state_updated.emit(self.state)
        return self.state


__all__ = [
    "PlaytestController3D",
    "PlaytestModeBar",
    "PlaytestTelemetryHud",
    "SavedCameraSnapshot",
    "apply_pose_to_camera",
    "build_tank_preview_mesh",
    "build_vehicle_mdl_instances",
    "capture_camera_snapshot",
    "draw_playtest_reticle",
    "format_playtest_telemetry",
    "restore_camera_snapshot",
    "rotation_matrix_to_source_angles",
]
