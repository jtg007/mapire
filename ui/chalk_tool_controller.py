"""Interactive 3D Marking Mode (``M``) controller & parameter strip (Mapire 3.0 Schritt 3, Etappe 3B).

Provides frictionless 3D visual direction from human -> agent without blocking 3D camera
navigation (Right-drag look + ``WASD`` fly + Middle pan + Alt+Left orbit stay 100% live):
- ``M`` toggles Marking Mode on/off in 3D view (also via Tool Rail / parameter strip toggle).
- ``1`` / ``2`` / ``3`` switch instantly between Red (``#FF4D4D``), Blue (``#38BDF8``), and
  Yellow (``#FACC15``) while Marking Mode is active (zero QShortcut ambiguity!).
- Sub-modes: Batch Chalk Brush (auto line/region classification), Pin/Arrow, Commander Ground Box.
- ``[`` / ``]`` or ``Shift + Wheel`` adjusts brush radius (``96..512 HU``); ``Backspace`` undoes
  the last chalk mark without touching VMF/Project geometry history.

Zero ``source.*``, ``tools.*``, ``srctools``, or ``mapire_native`` imports.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QToolButton,
    QWidget,
)

from core.chalk_annotations import (
    CHALK_COLOR_HEX,
    CHALK_KEY_TO_COLOR,
    ChalkAnnotationStore,
    ChalkColor,
    DEFAULT_CHALK_BRUSH_RADIUS_HU,
    MAX_CHALK_BRUSH_RADIUS_HU,
    MIN_CHALK_BRUSH_RADIUS_HU,
    clamp_chalk_brush_radius,
    normalize_chalk_color,
)

from .vmf_picking_3d import pick_vmf_surface_hit_3d

if TYPE_CHECKING:
    from .viewport_3d import TerrainViewport3D

ChalkSubMode = Literal["brush", "pin", "box"]

_COMMAND_MODS = (
    Qt.KeyboardModifier.ControlModifier
    | Qt.KeyboardModifier.AltModifier
    | Qt.KeyboardModifier.MetaModifier
)
_COLOR_LABELS: tuple[tuple[ChalkColor, str, str], ...] = (
    ("red", "1 Rot", CHALK_COLOR_HEX["red"]),
    ("blue", "2 Blau", CHALK_COLOR_HEX["blue"]),
    ("yellow", "3 Gelb", CHALK_COLOR_HEX["yellow"]),
)
_SUBMODE_LABELS: tuple[tuple[ChalkSubMode, str], ...] = (
    ("brush", "Kreidepinsel"),
    ("pin", "Pin / Pfeil"),
    ("box", "Boden-Rahmen"),
)


class ChalkToolOptionsStrip(QFrame):
    """Compact dark-glass parameter strip shown in 3D view while Marking Mode (``M``) is active."""

    color_selected = Signal(str)
    submode_selected = Signal(str)
    radius_step_requested = Signal(float)
    undo_requested = Signal()
    clear_requested = Signal()
    exit_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("chalkToolOptionsStrip")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(
            "QFrame#chalkToolOptionsStrip { background: rgba(18, 22, 29, 228); "
            "border: 1px solid rgba(110, 196, 255, 95); border-radius: 6px; }"
            "QToolButton { color: #dce4f0; background: rgba(34, 40, 52, 190); "
            "border: 1px solid rgba(120, 136, 160, 70); border-radius: 4px; padding: 3px 7px; font-size: 8.5pt; }"
            "QToolButton:checked { background: rgba(56, 189, 248, 55); border-color: #38BDF8; color: #ffffff; }"
            "QLabel { color: #b8c4d4; font-size: 8.5pt; background: transparent; }"
        )
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 4, 8, 4)
        lay.setSpacing(5)

        title = QLabel("MARKIEREN (M):", self)
        title.setStyleSheet("color: #38BDF8; font-weight: bold; font-size: 8.5pt; background: transparent;")
        lay.addWidget(title)

        self.color_buttons: dict[ChalkColor, QToolButton] = {}
        c_group = QButtonGroup(self)
        c_group.setExclusive(True)
        for cname, lbl, hex_c in _COLOR_LABELS:
            btn = QToolButton(self)
            btn.setCheckable(True)
            btn.setText(f"● {lbl}")
            btn.setStyleSheet(
                f"QToolButton {{ color: {hex_c}; background: rgba(30, 35, 44, 200); "
                f"border: 1px solid rgba(120, 136, 160, 70); border-radius: 4px; padding: 3px 7px; font-weight: bold; }}"
                f"QToolButton:checked {{ border: 1.5px solid {hex_c}; background: rgba(255, 255, 255, 22); }}"
            )
            btn.clicked.connect(lambda _c=False, col=cname: self.color_selected.emit(col))
            c_group.addButton(btn)
            lay.addWidget(btn)
            self.color_buttons[cname] = btn

        self.submode_buttons: dict[ChalkSubMode, QToolButton] = {}
        m_group = QButtonGroup(self)
        m_group.setExclusive(True)
        for sm, lbl in _SUBMODE_LABELS:
            btn = QToolButton(self)
            btn.setCheckable(True)
            btn.setText(lbl)
            btn.clicked.connect(lambda _c=False, mode=sm: self.submode_selected.emit(mode))
            m_group.addButton(btn)
            lay.addWidget(btn)
            self.submode_buttons[sm] = btn

        btn_minus = QToolButton(self)
        btn_minus.setText("−")
        btn_minus.setToolTip("Pinsel schmaler ([ oder Shift+Mausrad)")
        btn_minus.clicked.connect(lambda: self.radius_step_requested.emit(-32.0))
        lay.addWidget(btn_minus)

        self.radius_label = QLabel("192 HU", self)
        lay.addWidget(self.radius_label)

        btn_plus = QToolButton(self)
        btn_plus.setText("+")
        btn_plus.setToolTip("Pinsel breiter (] oder Shift+Mausrad)")
        btn_plus.clicked.connect(lambda: self.radius_step_requested.emit(32.0))
        lay.addWidget(btn_plus)

        self.count_label = QLabel("0 Marks", self)
        lay.addWidget(self.count_label)

        self.undo_button = QToolButton(self)
        self.undo_button.setText("Undo")
        self.undo_button.setToolTip("Letzte Markierung rückgängig (Backspace)")
        self.undo_button.clicked.connect(self.undo_requested.emit)
        lay.addWidget(self.undo_button)

        self.clear_button = QToolButton(self)
        self.clear_button.setText("Clear")
        self.clear_button.setToolTip("Alle flüchtigen Kreide-Markierungen löschen")
        self.clear_button.clicked.connect(self.clear_requested.emit)
        lay.addWidget(self.clear_button)

        btn_done = QToolButton(self)
        btn_done.setText("Fertig (M)")
        btn_done.clicked.connect(self.exit_requested.emit)
        lay.addWidget(btn_done)

        self.hide()

    def sync_state(self, *, active: bool, color: ChalkColor, submode: ChalkSubMode, radius_hu: float, count: int) -> None:
        self.setVisible(bool(active))
        for c, btn in self.color_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(c == color)
            btn.blockSignals(False)
        for sm, btn in self.submode_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(sm == submode)
            btn.blockSignals(False)
        self.radius_label.setText(f"{int(round(radius_hu))} HU")
        self.count_label.setText(f"{count} Mark{'s' if count != 1 else ''}")


class ChalkToolController3D(QObject):
    """3D viewport controller for ``M`` Marking Mode (Pin/Arrow, Commander Box, Batch Chalk Brush)."""

    active_changed = Signal(bool)
    state_changed = Signal()

    def __init__(self, viewport: TerrainViewport3D, store: ChalkAnnotationStore | None = None) -> None:
        super().__init__(viewport)
        self._vp = viewport
        self._store: ChalkAnnotationStore = store if store is not None else ChalkAnnotationStore()
        self._active: bool = False
        self._color: ChalkColor = "red"
        self._submode: ChalkSubMode = "brush"
        self._brush_radius_hu: float = DEFAULT_CHALK_BRUSH_RADIUS_HU
        self._dragging: bool = False
        self._draft_points: list[tuple[float, float, float]] = []
        self._draft_normal: tuple[float, float, float] = (0.0, 0.0, 1.0)

        self.strip = ChalkToolOptionsStrip(viewport)
        self.strip.color_selected.connect(self.set_color)
        self.strip.submode_selected.connect(self.set_submode)
        self.strip.radius_step_requested.connect(self.adjust_brush_radius)
        self.strip.undo_requested.connect(self.undo_last_mark)
        self.strip.clear_requested.connect(self.clear_all_marks)
        self.strip.exit_requested.connect(lambda: self.set_active(False))
        self.bind_store(self._store)

    def bind_store(self, store: ChalkAnnotationStore) -> None:
        if self._store is not None:
            self._store.unsubscribe(self._on_store_changed)
        self._store = store
        self._store.subscribe(self._on_store_changed)
        self._vp.canvas._collab_overlay_3d.bind_store(
            store, on_repaint=self._vp.canvas._mark_dirty_and_update, timer_parent=self._vp
        )
        self._sync_ui()

    def _on_store_changed(self, _store: ChalkAnnotationStore) -> None:
        self._sync_ui()
        self.state_changed.emit()

    @property
    def store(self) -> ChalkAnnotationStore: return self._store
    @property
    def active(self) -> bool: return self._active
    @property
    def color(self) -> ChalkColor: return self._color
    @property
    def submode(self) -> ChalkSubMode: return self._submode
    @property
    def brush_radius_hu(self) -> float: return self._brush_radius_hu
    @property
    def is_dragging(self) -> bool: return self._dragging

    def _sync_ui(self) -> None:
        self.strip.sync_state(
            active=self._active, color=self._color, submode=self._submode,
            radius_hu=self._brush_radius_hu, count=self._store.count,
        )

    def set_active(self, enabled: bool) -> None:
        want = bool(enabled)
        if want == self._active:
            return
        self._active = want
        if not want:
            self.cancel_drag()
        self._sync_ui()
        self._vp.canvas._mark_dirty_and_update()
        self.active_changed.emit(self._active)
        self.state_changed.emit()

    def toggle(self) -> bool:
        self.set_active(not self._active)
        return self._active

    def set_color(self, color: str | int) -> None:
        nxt = normalize_chalk_color(color)
        if nxt != self._color:
            self._color = nxt
            self._sync_ui()
            self.state_changed.emit()

    def set_submode(self, submode: str) -> None:
        sm = str(submode).strip().lower()
        if sm not in ("brush", "pin", "box"):
            return
        if sm != self._submode:
            self.cancel_drag()
            self._submode = sm  # type: ignore[assignment]
            self._sync_ui()
            self.state_changed.emit()

    def adjust_brush_radius(self, delta_hu: float) -> float:
        nxt = clamp_chalk_brush_radius(self._brush_radius_hu + float(delta_hu))
        if abs(nxt - self._brush_radius_hu) > 1e-3:
            self._brush_radius_hu = nxt
            self._sync_ui()
            self.state_changed.emit()
        return self._brush_radius_hu

    def undo_last_mark(self) -> bool:
        ok = self._store.undo_last()
        if ok:
            self._vp.canvas._mark_dirty_and_update()
        return ok

    def clear_all_marks(self) -> list[str]:
        removed = self._store.clear(True)
        if removed:
            self._vp.canvas._mark_dirty_and_update()
        return removed

    def cancel_drag(self) -> bool:
        if not self._dragging and not self._draft_points:
            return False
        self._dragging = False
        self._draft_points.clear()
        self._vp.canvas._collab_overlay_3d.clear_live_draft()
        self._vp.canvas._mark_dirty_and_update()
        return True

    def _raycast_surface(self, canvas: Any, pos: Any) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
        be = getattr(canvas, "_scene_backend", None)
        if be is not None and not be.capabilities.supports_procedural_generation:
            hit = pick_vmf_surface_hit_3d(canvas, pos)
            if hit is not None:
                return (float(hit.x), float(hit.y), float(hit.z)), (float(hit.normal[0]), float(hit.normal[1]), float(hit.normal[2]))
            return None
        thit = canvas.pick_terrain(pos)
        if thit is not None:
            pt, z = thit
            return (float(pt.x), float(pt.y), float(z)), (0.0, 0.0, 1.0)
        return None

    def _make_ground_sampler(self, canvas: Any):
        be = getattr(canvas, "_scene_backend", None)
        if be is not None and not be.capabilities.supports_procedural_generation:
            def _vmf_z(x: float, y: float) -> float:
                h = be.surface.sample_ground(float(x), float(y))
                return float(h.z) if h is not None else 0.0
            return _vmf_z
        tr = getattr(canvas, "_terrain_result", None)
        if tr is not None:
            hf = tr.heightfield
            def _hf_z(x: float, y: float) -> float:
                cx = max(float(hf.min_x_hu) + 1e-3, min(float(hf.max_x_hu) - 1e-3, float(x)))
                cy = max(float(hf.min_y_hu) + 1e-3, min(float(hf.max_y_hu) - 1e-3, float(y)))
                return float(hf.sample_world(cx, cy))
            return _hf_z
        return None

    def handle_mouse_press(self, canvas: Any, event: Any) -> bool:
        if not self._active or event.button() != Qt.MouseButton.LeftButton:
            return False
        if event.modifiers() & _COMMAND_MODS:
            return False
        hit = self._raycast_surface(canvas, event.position())
        if hit is None:
            return True
        pt, nrm = hit
        self._dragging = True
        self._draft_points = [pt]
        self._draft_normal = nrm
        canvas._collab_overlay_3d.set_live_draft(
            self._submode, self._draft_points, color=self._color, radius_hu=self._brush_radius_hu
        )
        canvas._mark_dirty_and_update()
        return True

    def handle_mouse_move(self, canvas: Any, event: Any) -> bool:
        if not self._active or not self._dragging:
            return False
        if not (event.buttons() & Qt.MouseButton.LeftButton):
            return self.handle_mouse_release(canvas, event)
        hit = self._raycast_surface(canvas, event.position())
        if hit is None:
            return True
        pt, _nrm = hit
        if self._submode in ("pin", "box"):
            self._draft_points = [self._draft_points[0], pt]
        else:
            last = self._draft_points[-1]
            if math.hypot(pt[0] - last[0], pt[1] - last[1]) >= 24.0:
                self._draft_points.append(pt)
        canvas._collab_overlay_3d.set_live_draft(
            self._submode, self._draft_points, color=self._color, radius_hu=self._brush_radius_hu
        )
        canvas._mark_dirty_and_update()
        return True

    def handle_mouse_release(self, canvas: Any, event: Any) -> bool:
        if not self._dragging:
            return False
        self._dragging = False
        pts = list(self._draft_points)
        nrm = self._draft_normal
        self._draft_points.clear()
        canvas._collab_overlay_3d.clear_live_draft()
        if not pts:
            canvas._mark_dirty_and_update()
            return True
        if self._submode == "pin":
            yaw = None
            if len(pts) >= 2:
                dx, dy = pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]
                if math.hypot(dx, dy) >= 48.0:
                    yaw = math.degrees(math.atan2(dy, dx)) % 360.0
            self._store.add_pin(pts[0], color=self._color, normal=nrm, facing_yaw_deg=yaw)
        elif self._submode == "box":
            p0, p1 = pts[0], pts[-1]
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 32.0:
                half = self._brush_radius_hu
                p0 = (p0[0] - half, p0[1] - half, p0[2])
                p1 = (p1[0] + half, p1[1] + half, p1[2])
            self._store.add_box(p0, p1, color=self._color)
        else:
            self._store.add_stroke(
                pts, color=self._color, brush_radius_hu=self._brush_radius_hu,
                sample_z=self._make_ground_sampler(canvas),
            )
        canvas._mark_dirty_and_update()
        return True

    def handle_wheel(self, canvas: Any, event: Any) -> bool:
        if not self._active:
            return False
        if not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            return False
        dy = event.angleDelta().y()
        if dy == 0:
            return False
        self.adjust_brush_radius(32.0 if dy > 0 else -32.0)
        event.accept()
        canvas._mark_dirty_and_update()
        return True

    def handle_3d_key_event(self, event: Any, *, etype: QEvent.Type) -> bool:
        """Intercept ``M`` toggle and ``1/2/3/[/]/Backspace/Esc`` in 3D view without QShortcut clashes."""
        if getattr(self._vp.canvas, "_playtest_active", False):
            return False
        mods = event.modifiers()
        if mods & _COMMAND_MODS:
            return False
        key = event.key()
        if key == Qt.Key.Key_M:
            if etype == QEvent.Type.ShortcutOverride:
                event.accept()
                return True
            if etype == QEvent.Type.KeyPress and not event.isAutoRepeat():
                self.toggle()
                event.accept()
                return True
            return False
        if not self._active:
            return False
        color_keys = {Qt.Key.Key_1: 1, Qt.Key.Key_2: 2, Qt.Key.Key_3: 3}
        if key in color_keys:
            if etype == QEvent.Type.ShortcutOverride:
                event.accept()
                return True
            if etype == QEvent.Type.KeyPress:
                self.set_color(CHALK_KEY_TO_COLOR[color_keys[key]])
                event.accept()
                return True
            return False
        if key in (Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight):
            if etype == QEvent.Type.ShortcutOverride:
                event.accept()
                return True
            if etype == QEvent.Type.KeyPress:
                self.adjust_brush_radius(-32.0 if key == Qt.Key.Key_BracketLeft else 32.0)
                event.accept()
                return True
            return False
        if key == Qt.Key.Key_Backspace:
            if etype == QEvent.Type.ShortcutOverride:
                event.accept()
                return True
            if etype == QEvent.Type.KeyPress:
                self.undo_last_mark()
                event.accept()
                return True
            return False
        if key == Qt.Key.Key_Escape:
            if etype == QEvent.Type.ShortcutOverride:
                event.accept()
                return True
            if etype == QEvent.Type.KeyPress:
                if not self.cancel_drag():
                    self.set_active(False)
                event.accept()
                return True
            return False
        return False


def mount_chalk_toggle_on_tool_rail(tool_rail: Any, on_toggled: Any) -> QToolButton:
    """Add a compact checkable ``Mark (M)`` button to the left tool rail without altering ``TOOL_GROUPS``."""
    btn = QToolButton(tool_rail)
    btn.setObjectName("chalkMarkModeButton")
    btn.setCheckable(True)
    btn.setText("Mark (M)")
    btn.setToolTip("3D Markier- & Kreidepinsel-Modus (M): 1=Rot, 2=Blau, 3=Gelb, Shift+Rad=Breite, Backspace=Undo.")
    btn.setStyleSheet(
        "QToolButton#chalkMarkModeButton { color: #d6e4f2; background: rgba(28, 35, 48, 220); "
        "border: 1px solid rgba(56, 189, 248, 90); border-radius: 5px; padding: 4px 6px; font-weight: bold; }"
        "QToolButton#chalkMarkModeButton:checked { background: rgba(56, 189, 248, 70); "
        "border-color: #38BDF8; color: #ffffff; }"
    )
    btn.clicked.connect(lambda checked=False: on_toggled(bool(checked)))
    lay = tool_rail.layout()
    if lay is not None:
        lay.addWidget(btn)
    return btn


__all__ = [
    "ChalkSubMode",
    "ChalkToolController3D",
    "ChalkToolOptionsStrip",
    "mount_chalk_toggle_on_tool_rail",
]
