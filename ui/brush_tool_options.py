"""Compact contextual bottom-bar strip & 3D header pills for ConvexBrush blockout & Ortho-Snap (Etappe 3A.3).

Design invariants:
- Fixed height matching ``MapToolOptionsBar`` (40 px — 0 px layout drift across all tools).
- Permanent Hammer Grid badge (``1..512 HU``) + 1-click Tool-Texture bar (active world material,
  ``toolsnodraw``, ``toolsplayerclip``, ``toolsclip``, ``toolsskybox``) + ``Auto-nodraw`` &
  ``Hide Clips`` toggles.
- Compact 1-key Ortho-Snap segmented pill (``3D | Top | Front | Side``) for the 3D viewport header.
- Zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from core.convex_brush_uv import (
    DEFAULT_BRUSH_MATERIAL,
    QUICK_TOOL_MATERIALS,
    is_tool_material,
    normalize_brush_material,
)

from .brush_workplane_3d import (
    DEFAULT_HAMMER_GRID_HU,
    HAMMER_GRID_STEPS_HU,
    clamp_hammer_grid_hu,
)
from .ortho_snap_camera_3d import ORTHO_VIEW_LABELS, ORTHO_VIEW_MODES, OrthoViewMode


class BrushToolOptionsStrip(QWidget):
    """Fixed-height bottom contextual strip for ``EditorTool.BRUSH_BLOCKOUT`` (Procedural & VMF)."""

    shape_changed = Signal(str)  # "box" | "ramp"
    target_class_changed = Signal(str)  # "func_detail" | "worldspawn"
    grid_hu_changed = Signal(int)
    material_changed = Signal(str)
    auto_nodraw_toggled = Signal(bool)
    hide_clips_toggled = Signal(bool)
    texture_lock_toggled = Signal(bool)
    clip_requested = Signal()
    hollow_requested = Signal()
    opening_requested = Signal()
    tie_requested = Signal()
    move_to_world_requested = Signal()
    thaw_base_requested = Signal()
    foundation_requested = Signal()
    export_blockout_glb_requested = Signal()
    replace_blockout_model_requested = Signal()
    clearance_gauge_toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._world_material: str = DEFAULT_BRUSH_MATERIAL
        self._active_material: str = DEFAULT_BRUSH_MATERIAL

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        # 1) Shape segmented toggle: Box | Ramp
        self._shape_btns: dict[str, QToolButton] = {}
        shape_frame = self._make_seg_group(
            (("box", "Box", "6-face oriented box on 3D Smart Workplane"), ("ramp", "Ramp", "5-face wedge / ramp on 3D Smart Workplane")),
            self._shape_btns,
            "box",
            self._on_shape_clicked,
        )
        lay.addWidget(shape_frame)

        # 2) Role segmented toggle: Detail | World
        self._role_btns: dict[str, QToolButton] = {}
        role_frame = self._make_seg_group(
            (
                ("func_detail", "Detail", "Export as func_detail (default — keeps VVIS fast)"),
                ("worldspawn", "World", "Export as sealing worldspawn brush (VIS sealer / skybox)"),
            ),
            self._role_btns,
            "func_detail",
            self._on_role_clicked,
        )
        lay.addWidget(role_frame)

        # 3) Hammer Grid selector (1..512 HU)
        grid_lbl = QLabel("Grid", self)
        grid_lbl.setObjectName("toolOptionLabel")
        lay.addWidget(grid_lbl)

        self.grid_combo = QComboBox(self)
        self.grid_combo.setObjectName("toolOptionCombo")
        self.grid_combo.setFixedHeight(24)
        self.grid_combo.setMinimumWidth(68)
        self.grid_combo.setToolTip("Hammer Grid (1..512 HU). Keys: [ / ] or , / . · Hold Alt for 1 HU fine snap.")
        for step in HAMMER_GRID_STEPS_HU:
            self.grid_combo.addItem(f"{step} HU", step)
        idx = self.grid_combo.findData(DEFAULT_HAMMER_GRID_HU)
        if idx >= 0:
            self.grid_combo.setCurrentIndex(idx)
        self.grid_combo.currentIndexChanged.connect(self._on_grid_combo_changed)
        lay.addWidget(self.grid_combo)

        # 4) 1-Click Material / Tool-Texture bar
        self._mat_btns: dict[str, QToolButton] = {}
        mat_items: list[tuple[str, str, str]] = [
            ("__world__", "World", f"Active world material ({self._world_material})"),
            *((mat, lbl, f"Apply {mat}") for lbl, mat in QUICK_TOOL_MATERIALS),
        ]
        mat_frame = self._make_seg_group(mat_items, self._mat_btns, "__world__", self._on_material_clicked)
        lay.addWidget(mat_frame)

        # 5) Auto-nodraw hidden faces toggle
        self.auto_nodraw_btn = QToolButton(self)
        self.auto_nodraw_btn.setObjectName("toolOptionSegment")
        self.auto_nodraw_btn.setText("Auto-Nodraw")
        self.auto_nodraw_btn.setToolTip("Automatically assign tools/toolsnodraw to underside/hidden faces of world-material brushes.")
        self.auto_nodraw_btn.setCheckable(True)
        self.auto_nodraw_btn.setChecked(True)
        self.auto_nodraw_btn.setFixedHeight(22)
        self.auto_nodraw_btn.toggled.connect(self.auto_nodraw_toggled.emit)
        lay.addWidget(self.auto_nodraw_btn)

        # 6) Hide clip volumes filter toggle
        self.hide_clips_btn = QToolButton(self)
        self.hide_clips_btn.setObjectName("toolOptionSegment")
        self.hide_clips_btn.setText("Hide Clips")
        self.hide_clips_btn.setToolTip("Temporarily hide clip/trigger/hint helper brush volumes in the 3D viewport.")
        self.hide_clips_btn.setCheckable(True)
        self.hide_clips_btn.setChecked(False)
        self.hide_clips_btn.setFixedHeight(22)
        self.hide_clips_btn.toggled.connect(self.hide_clips_toggled.emit)
        lay.addWidget(self.hide_clips_btn)

        # 7) Live Valve-220 Texture Lock toggle (Default: ON)
        self.tex_lock_btn = QToolButton(self)
        self.tex_lock_btn.setObjectName("toolOptionSegment")
        self.tex_lock_btn.setText("TexLock")
        self.tex_lock_btn.setToolTip("Valve-220 Texture Lock (ON by default). Alt+RMB on a neighbor face edge-wraps UVs.")
        self.tex_lock_btn.setCheckable(True)
        self.tex_lock_btn.setChecked(True)
        self.tex_lock_btn.setFixedHeight(22)
        self.tex_lock_btn.toggled.connect(self.texture_lock_toggled.emit)
        lay.addWidget(self.tex_lock_btn)

        # 8) 1-Click Safe CSG Actions: Clip (Shift+X), Hollow, Opening
        self.clip_btn = QToolButton(self)
        self.clip_btn.setObjectName("toolOptionSegment")
        self.clip_btn.setText("Clip")
        self.clip_btn.setToolTip("3D Laser Clip selected ConvexBrush (Shift+X · press again to cycle Split/Front/Back).")
        self.clip_btn.setCheckable(True)
        self.clip_btn.setChecked(False)
        self.clip_btn.setFixedHeight(22)
        self.clip_btn.clicked.connect(lambda _chk=False: self.clip_requested.emit())
        lay.addWidget(self.clip_btn)

        self.hollow_btn = QToolButton(self)
        self.hollow_btn.setObjectName("toolOptionSegment")
        self.hollow_btn.setText("Hollow…")
        self.hollow_btn.setToolTip("Hollow selected ConvexBrush into strictly non-overlapping walls/floor/roof (0 corner overlap).")
        self.hollow_btn.setFixedHeight(22)
        self.hollow_btn.clicked.connect(lambda _chk=False: self.hollow_requested.emit())
        lay.addWidget(self.hollow_btn)

        self.opening_btn = QToolButton(self)
        self.opening_btn.setObjectName("toolOptionSegment")
        self.opening_btn.setText("Opening…")
        self.opening_btn.setToolTip("Punch splinter-free Door, Bunker Embrasure, or Heavy Tank Hangar Gate through a flat wall brush.")
        self.opening_btn.setFixedHeight(22)
        self.opening_btn.clicked.connect(lambda _chk=False: self.opening_requested.emit())
        lay.addWidget(self.opening_btn)

        # 9) Multi-Solid FGD Brush Entity & Base-VMF Thaw actions (Etappe 3C.3)
        self.tie_btn = QToolButton(self)
        self.tie_btn.setObjectName("toolOptionSegment")
        self.tie_btn.setText("Tie")
        self.tie_btn.setToolTip("Tie selected brushes to FGD Brush Entity (Ctrl+T, default func_detail). On base VMF worldspawn brush: thaws & ties atomically.")
        self.tie_btn.setFixedHeight(22)
        self.tie_btn.clicked.connect(lambda _chk=False: self.tie_requested.emit())
        lay.addWidget(self.tie_btn)

        self.to_world_btn = QToolButton(self)
        self.to_world_btn.setObjectName("toolOptionSegment")
        self.to_world_btn.setText("World")
        self.to_world_btn.setToolTip("Move selected brushes back to worldspawn and prune empty brush entities (Ctrl+Shift+W).")
        self.to_world_btn.setFixedHeight(22)
        self.to_world_btn.clicked.connect(lambda _chk=False: self.move_to_world_requested.emit())
        lay.addWidget(self.to_world_btn)

        self.thaw_btn = QToolButton(self)
        self.thaw_btn.setObjectName("toolOptionSegment")
        self.thaw_btn.setText("Thaw")
        self.thaw_btn.setToolTip("Edit World Brush (Thaw): convert targeted base VMF solid into an editable overlay brush (1 Undo step).")
        self.thaw_btn.setFixedHeight(22)
        self.thaw_btn.clicked.connect(lambda _chk=False: self.thaw_base_requested.emit())
        lay.addWidget(self.thaw_btn)

        # 10) Etappe 4a Exclusives: Auto-Foundation & Blender Blockout Bridge
        self.foundation_btn = QToolButton(self)
        self.foundation_btn.setObjectName("toolOptionSegment")
        self.foundation_btn.setText("Foundation")
        self.foundation_btn.setToolTip(
            "Snap Terrain Foundation: conform terrain/displacements seamlessly under selected brush(es) with ramp poke-through guard (1 Undo)."
        )
        self.foundation_btn.setFixedHeight(22)
        self.foundation_btn.clicked.connect(lambda _chk=False: self.foundation_requested.emit())
        lay.addWidget(self.foundation_btn)

        self.blender_bridge_btn = QToolButton(self)
        self.blender_bridge_btn.setObjectName("toolOptionSegment")
        self.blender_bridge_btn.setText("Blender")
        self.blender_bridge_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.blender_bridge_btn.setToolTip(
            "Blockout-to-Blender Bridge: export selected brushes to .glb or replace with .glb/.mprefab + opening-preserving 16-HU Auto-VIS-Sealer."
        )
        self.blender_bridge_btn.setFixedHeight(22)
        bmenu = QMenu(self.blender_bridge_btn)
        act_exp = bmenu.addAction("Export Blockout to .glb…")
        act_exp.triggered.connect(lambda _chk=False: self.export_blockout_glb_requested.emit())
        act_rep = bmenu.addAction("Replace Blockout with .glb/.mprefab + VIS-Sealer…")
        act_rep.triggered.connect(lambda _chk=False: self.replace_blockout_model_requested.emit())
        self.blender_bridge_btn.setMenu(bmenu)
        lay.addWidget(self.blender_bridge_btn)

        # 11) Etappe 4b: Live Vehicle Clearance & Ramp Gauge quick toggle
        self.clearance_gauge_btn = QToolButton(self)
        self.clearance_gauge_btn.setObjectName("toolOptionSegment")
        self.clearance_gauge_btn.setText("Gauge")
        self.clearance_gauge_btn.setToolTip(
            "Toggle Live 3D Vehicle Clearance & Ramp Slope Gauge (0% overhead when off; updates live during Push/Pull)."
        )
        self.clearance_gauge_btn.setCheckable(True)
        self.clearance_gauge_btn.setChecked(False)
        self.clearance_gauge_btn.setFixedHeight(22)
        self.clearance_gauge_btn.toggled.connect(self.clearance_gauge_toggled.emit)
        lay.addWidget(self.clearance_gauge_btn)

    def _make_seg_group(
        self,
        items: tuple[tuple[str, str, str], ...] | list[tuple[str, str, str]],
        store: dict[str, QToolButton],
        default_key: str,
        callback,
    ) -> QFrame:
        frame = QFrame(self)
        frame.setObjectName("toolOptionSegGroup")
        frame.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        hl = QHBoxLayout(frame)
        hl.setContentsMargins(2, 2, 2, 2)
        hl.setSpacing(2)
        grp = QButtonGroup(frame)
        grp.setExclusive(True)
        for key, label, tip in items:
            btn = QToolButton(frame)
            btn.setObjectName("toolOptionSegment")
            btn.setText(label)
            btn.setToolTip(tip)
            btn.setCheckable(True)
            btn.setFixedHeight(22)
            btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            if key == default_key:
                btn.setChecked(True)
            grp.addButton(btn)
            btn.clicked.connect(lambda _chk=False, k=key: callback(k))
            hl.addWidget(btn)
            store[key] = btn
        return frame

    def _on_shape_clicked(self, key: str) -> None:
        self.shape_changed.emit(key)

    def _on_role_clicked(self, key: str) -> None:
        self.target_class_changed.emit(key)

    def _on_grid_combo_changed(self, _index: int) -> None:
        data = self.grid_combo.currentData()
        if data is not None:
            self.grid_hu_changed.emit(clamp_hammer_grid_hu(int(data)))

    def _on_material_clicked(self, key: str) -> None:
        mat = self._world_material if key == "__world__" else key
        self._active_material = mat
        self.material_changed.emit(mat)

    def sync_state(
        self,
        *,
        shape: str | None = None,
        target_class: str | None = None,
        grid_hu: int | None = None,
        material: str | None = None,
        auto_nodraw: bool | None = None,
        hide_clips: bool | None = None,
        texture_lock: bool | None = None,
        clip_active: bool | None = None,
    ) -> None:
        if shape is not None and shape in self._shape_btns:
            self._shape_btns[shape].setChecked(True)
        if target_class is not None and target_class in self._role_btns:
            self._role_btns[target_class].setChecked(True)
        if grid_hu is not None:
            clamped = clamp_hammer_grid_hu(grid_hu)
            idx = self.grid_combo.findData(clamped)
            if idx >= 0 and idx != self.grid_combo.currentIndex():
                self.grid_combo.blockSignals(True)
                self.grid_combo.setCurrentIndex(idx)
                self.grid_combo.blockSignals(False)
        if material is not None:
            norm = normalize_brush_material(material)
            self._active_material = norm
            if not is_tool_material(norm):
                self._world_material = norm
                if "__world__" in self._mat_btns:
                    self._mat_btns["__world__"].setToolTip(f"Active world material ({norm})")
                    self._mat_btns["__world__"].setChecked(True)
            elif norm in self._mat_btns:
                self._mat_btns[norm].setChecked(True)
        if auto_nodraw is not None:
            self.auto_nodraw_btn.blockSignals(True)
            self.auto_nodraw_btn.setChecked(bool(auto_nodraw))
            self.auto_nodraw_btn.blockSignals(False)
        if hide_clips is not None:
            self.hide_clips_btn.blockSignals(True)
            self.hide_clips_btn.setChecked(bool(hide_clips))
            self.hide_clips_btn.blockSignals(False)
        if texture_lock is not None:
            self.tex_lock_btn.blockSignals(True)
            self.tex_lock_btn.setChecked(bool(texture_lock))
            self.tex_lock_btn.blockSignals(False)
        if clip_active is not None:
            self.clip_btn.blockSignals(True)
            self.clip_btn.setChecked(bool(clip_active))
            self.clip_btn.blockSignals(False)

    def set_clearance_gauge_active(self, active: bool, *, vehicle_id: str | None = None) -> None:
        self.clearance_gauge_btn.blockSignals(True)
        self.clearance_gauge_btn.setChecked(bool(active))
        self.clearance_gauge_btn.blockSignals(False)
        if vehicle_id:
            self.clearance_gauge_btn.setText(f"Gauge ({vehicle_id})" if active else "Gauge")


class ViewportHeaderOrthoGridStrip(QWidget):
    """Compact 3D viewport header pills for 1-Key Ortho-Snap (3D/Top/Front/Side) & Hammer Grid badge."""

    ortho_mode_requested = Signal(str)
    grid_step_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        self._ortho_frame = QFrame(self)
        self._ortho_frame.setObjectName("toolOptionSegGroup")
        self._ortho_frame.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        olay = QHBoxLayout(self._ortho_frame)
        olay.setContentsMargins(2, 1, 2, 1)
        olay.setSpacing(1)
        self._ortho_group = QButtonGroup(self._ortho_frame)
        self._ortho_group.setExclusive(True)
        self.ortho_buttons: dict[OrthoViewMode, QToolButton] = {}
        tips: dict[OrthoViewMode, str] = {
            "perspective": "3D Perspective Camera (Numpad 5 / RMB drag to return)",
            "top": "Orthographic Top View (F6 / Numpad 7 · composes with Z-Cutaway)",
            "front": "Orthographic Front View (F7 / Numpad 1 · composes with Z-Cutaway)",
            "side": "Orthographic Side View (F8 / Numpad 3 · composes with Z-Cutaway)",
        }
        for mode in ORTHO_VIEW_MODES:
            btn = QToolButton(self._ortho_frame)
            btn.setObjectName("toolOptionSegment")
            btn.setText(ORTHO_VIEW_LABELS[mode])
            btn.setToolTip(tips[mode])
            btn.setCheckable(True)
            btn.setChecked(mode == "perspective")
            btn.setFixedHeight(20)
            btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            self._ortho_group.addButton(btn)
            btn.clicked.connect(lambda _chk=False, m=mode: self.ortho_mode_requested.emit(m))
            olay.addWidget(btn)
            self.ortho_buttons[mode] = btn
        lay.addWidget(self._ortho_frame)

        self.grid_badge_btn = QToolButton(self)
        self.grid_badge_btn.setObjectName("toolOptionSegment")
        self.grid_badge_btn.setText(f"G:{DEFAULT_HAMMER_GRID_HU}")
        self.grid_badge_btn.setToolTip(
            "Active Hammer Grid (1..512 HU). Click to step up, Shift+Click to step down, or press [ / ] or , / ."
        )
        self.grid_badge_btn.setFixedHeight(20)
        self.grid_badge_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.grid_badge_btn.clicked.connect(self._on_grid_badge_clicked)
        lay.addWidget(self.grid_badge_btn)

    def _on_grid_badge_clicked(self) -> None:
        from PySide6.QtWidgets import QApplication

        mods = QApplication.keyboardModifiers()
        delta = -1 if bool(mods & Qt.KeyboardModifier.ShiftModifier) else 1
        self.grid_step_requested.emit(delta)

    def set_ortho_mode(self, mode: str) -> None:
        key = str(mode or "perspective").strip().lower()
        btn = self.ortho_buttons.get(key)  # type: ignore[arg-type]
        if btn is not None and not btn.isChecked():
            btn.blockSignals(True)
            btn.setChecked(True)
            btn.blockSignals(False)

    def set_grid_hu(self, grid_hu: int) -> None:
        val = clamp_hammer_grid_hu(grid_hu)
        self.grid_badge_btn.setText(f"G:{val}")


__all__ = [
    "BrushToolOptionsStrip",
    "ViewportHeaderOrthoGridStrip",
]

