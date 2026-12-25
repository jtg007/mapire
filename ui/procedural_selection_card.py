"""Contextual Selection Card for the Procedural 'Map' tab & Cross-Tab selection summaries.

Pure Qt view widget with zero ``source.*`` or ``tools.*`` imports.  Appears cleanly at the
top of the Procedural ``Map`` tab whenever one or more layout/terrain objects are selected
(Base, Resource, Junction, Build Plot, Route, Prop, ``.mprefab``, Structure, MapZone,
Starter Building, or Prop Zone) and collapses cleanly when deselected.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core import (
    CoreError,
    Faction,
    MPREFAB_SCALE_DEFAULT,
    MPREFAB_SCALE_MAX,
    MPREFAB_SCALE_MIN,
    MPREFAB_SCALE_STEP,
    SymmetryMode,
    map_zone_spec,
    quantize_mprefab_scale,
)

from .inspector_ui import inspector_field_label
from .mprefab_scale_worker import prewarm_widget_mprefab_scales
from .stock_prop_scale_worker import prewarm_widget_stock_prop_scales
from .project_controller import ProjectController
from .studio_controls import AxisScrubField
from .tools import Selection, SelectionKind

_KIND_ACCENTS: dict[SelectionKind, str] = {
    SelectionKind.BASE: "#5c9ce6",
    SelectionKind.RESOURCE: "#eab308",
    SelectionKind.JUNCTION: "#94a3b8",
    SelectionKind.BUILD_PLOT: "#38bdf8",
    SelectionKind.ROUTE: "#60a5fa",
    SelectionKind.PROP: "#4ade80",
    SelectionKind.MPREFAB: "#34d399",
    SelectionKind.STRUCTURE: "#38bdf8",
    SelectionKind.MAP_ZONE: "#a78bfa",
    SelectionKind.STARTER_BUILDING: "#f59e0b",
    SelectionKind.PROP_ZONE: "#4ade80",
    SelectionKind.CONVEX_BRUSH: "#38bdf8",
}

_KIND_LABELS: dict[SelectionKind, str] = {
    SelectionKind.BASE: "Base",
    SelectionKind.RESOURCE: "Resource",
    SelectionKind.JUNCTION: "Junction",
    SelectionKind.BUILD_PLOT: "Build Plot",
    SelectionKind.ROUTE: "Route",
    SelectionKind.PROP: "Prop",
    SelectionKind.MPREFAB: "Blender Prefab",
    SelectionKind.STRUCTURE: "Structure",
    SelectionKind.MAP_ZONE: "Map Zone",
    SelectionKind.STARTER_BUILDING: "Starter Bldg",
    SelectionKind.PROP_ZONE: "Prop Zone",
    SelectionKind.CONVEX_BRUSH: "Convex Brush",
}


def _selection_world_center(controller: ProjectController, sel: Selection) -> tuple[float, float, float] | None:
    """Resolve approximate world ``(x, y, z)`` of a single procedural selection for Focus."""
    state = controller.state
    if sel.kind is SelectionKind.BASE:
        base = controller.base(sel.object_id)
        return (float(base.x), float(base.y), float(base.base_height)) if base is not None else None
    if sel.kind is SelectionKind.RESOURCE:
        res = next((r for r in state.resources if r.resource_id == sel.object_id), None)
        return (float(res.x), float(res.y), float(res.base_height)) if res is not None else None
    if sel.kind is SelectionKind.JUNCTION:
        j = next((item for item in state.junctions if item.junction_id == sel.object_id), None)
        return (float(j.x), float(j.y), float(j.base_height)) if j is not None else None
    if sel.kind is SelectionKind.BUILD_PLOT:
        p = next((item for item in state.build_plots if item.plot_id == sel.object_id), None)
        return (float(p.x), float(p.y), 0.0) if p is not None else None
    if sel.kind is SelectionKind.ROUTE:
        rt = next((item for item in state.routes if item.route_id == sel.object_id), None)
        pts = (rt.points or rt.control_points) if rt is not None else ()
        if pts:
            mid = pts[len(pts) // 2]
            return (float(mid.x), float(mid.y), 0.0)
        return None
    if sel.kind is SelectionKind.PROP:
        prop = next((item for item in controller.props_for_edit(allow_compute=False) if item.prop_id == sel.object_id), None)
        return (float(prop.x), float(prop.y), float(prop.z_offset_hu)) if prop is not None else None
    if sel.kind is SelectionKind.MPREFAB:
        inst = next((item for item in state.mprefab_instances if item.instance_id == sel.object_id), None)
        return (float(inst.x), float(inst.y), float(inst.z_offset_hu)) if inst is not None else None
    if sel.kind is SelectionKind.STRUCTURE:
        st = next((item for item in state.structures if item.structure_id == sel.object_id), None)
        return (float(st.x), float(st.y), float(st.z_offset_hu)) if st is not None else None
    if sel.kind is SelectionKind.MAP_ZONE:
        mz = next((item for item in state.map_zones if item.zone_id == sel.object_id), None)
        if mz is not None and mz.points:
            cx = sum(pt.x for pt in mz.points) / len(mz.points)
            cy = sum(pt.y for pt in mz.points) / len(mz.points)
            return (float(cx), float(cy), float(mz.z_min_hu or 0.0))
        return None
    if sel.kind is SelectionKind.PROP_ZONE:
        pz = next((item for item in state.prop_zones if item.zone_id == sel.object_id), None)
        if pz is not None and pz.points:
            cx = sum(pt.x for pt in pz.points) / len(pz.points)
            cy = sum(pt.y for pt in pz.points) / len(pz.points)
            return (float(cx), float(cy), 0.0)
        return None
    if sel.kind is SelectionKind.CONVEX_BRUSH:
        br = next((item for item in state.convex_brushes if item.brush_id == sel.object_id), None)
        return br.center_xyz if br is not None else None
    return None


def describe_procedural_selection(
    controller: ProjectController,
    selections: Sequence[Selection],
) -> tuple[str, str, str] | None:
    """Return ``(title, subtitle, accent_hex)`` for the current procedural selection, or ``None``."""
    sels = tuple(s for s in selections if controller.selection_exists(s))
    if not sels:
        return None
    if len(sels) > 1:
        kinds = sorted({_KIND_LABELS.get(s.kind, s.kind.value) for s in sels})
        sub = kinds[0] if len(kinds) == 1 else f"{len(kinds)} types"
        return (f"{len(sels)} objects", sub, "#38bdf8")

    sel = sels[0]
    state = controller.state
    accent = _KIND_ACCENTS.get(sel.kind, "#5c9ce6")
    kind_lbl = _KIND_LABELS.get(sel.kind, sel.kind.value)
    if sel.kind is SelectionKind.BASE:
        fac = str(sel.object_id).upper()
        accent = "#dc575c" if fac == "NF" else "#5c9ce6"
        return (f"{fac} Base", "Faction HQ", accent)
    if sel.kind is SelectionKind.RESOURCE:
        return (sel.object_id, "Resource Node", accent)
    if sel.kind is SelectionKind.JUNCTION:
        return (sel.object_id, "Junction", accent)
    if sel.kind is SelectionKind.BUILD_PLOT:
        return (sel.object_id, "Build Plot", accent)
    if sel.kind is SelectionKind.ROUTE:
        rt = next((r for r in state.routes if r.route_id == sel.object_id), None)
        sub = f"{rt.route_type.value.title()} Route" if rt is not None else "Route"
        return (sel.object_id, sub, accent)
    if sel.kind is SelectionKind.PROP:
        prop = next((p for p in controller.props_for_edit(allow_compute=False) if p.prop_id == sel.object_id), None)
        title = prop.kind_id if prop is not None else sel.object_id
        return (title, "Prop", accent)
    if sel.kind is SelectionKind.MPREFAB:
        inst = next((m for m in state.mprefab_instances if m.instance_id == sel.object_id), None)
        return (inst.asset_id if inst is not None else sel.object_id, ".mprefab", accent)
    if sel.kind is SelectionKind.STRUCTURE:
        st = next((s for s in state.structures if s.structure_id == sel.object_id), None)
        return (st.kind.value.replace("_", " ").title() if st is not None else sel.object_id, "Structure", accent)
    if sel.kind is SelectionKind.MAP_ZONE:
        mz = next((z for z in state.map_zones if z.zone_id == sel.object_id), None)
        spec = map_zone_spec(mz.kind) if mz is not None else None
        return (spec.label if spec is not None else sel.object_id, "Map Zone", accent)
    return (sel.object_id, kind_lbl, accent)


class ProceduralSelectionCard(QFrame):
    """Contextual Precision Studio Selection Card mounted at the top of the Procedural 'Map' tab."""

    mirror_requested = Signal()
    focus_requested = Signal(float, float, float)
    delete_requested = Signal()
    layout_edited = Signal()

    def __init__(self, controller: ProjectController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._controller = controller
        self._selections: tuple[Selection, ...] = ()
        self._symmetry_mode: SymmetryMode = SymmetryMode.OFF
        self._updating: bool = False
        self._origin_xy: tuple[float, float] = (0.0, 0.0)

        self.setObjectName("entityIdentityCard")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        root = QVBoxLayout(self)
        root.setContentsMargins(11, 9, 10, 10)
        root.setSpacing(7)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(6)
        self.title_label = QLabel("No selection", self)
        self.title_label.setObjectName("entityTitleLabel")
        self.title_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.type_badge = QLabel("", self)
        self.type_badge.setObjectName("entityMetaPill")
        hdr.addWidget(self.title_label, 1)
        hdr.addWidget(self.type_badge, 0)
        root.addLayout(hdr)

        self.subtitle_label = QLabel("", self)
        self.subtitle_label.setObjectName("hintLabel")
        self.subtitle_label.setWordWrap(True)
        self.subtitle_label.setVisible(False)
        root.addWidget(self.subtitle_label)

        # Direct Scrub Fields (2-column grid for X/Y and contextual Radius/Height/Yaw)
        self._fields_wrap = QWidget(self)
        grid = QGridLayout(self._fields_wrap)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(5)
        grid.setVerticalSpacing(5)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)

        self._pos_label = inspector_field_label(self._fields_wrap, "Pos", min_width=40)
        self.x_field = AxisScrubField("X", axis_key="x", minimum=-32768.0, maximum=32768.0, step=16.0, decimals=0, parent=self._fields_wrap)
        self.y_field = AxisScrubField("Y", axis_key="y", minimum=-32768.0, maximum=32768.0, step=16.0, decimals=0, parent=self._fields_wrap)
        self.x_field.valueCommitted.connect(self._on_xy_committed)
        self.y_field.valueCommitted.connect(self._on_xy_committed)

        self._param_label = inspector_field_label(self._fields_wrap, "Tune", min_width=40)
        self.primary_param_field = AxisScrubField("R", axis_key="z", minimum=64.0, maximum=4096.0, step=32.0, decimals=0, suffix=" HU", parent=self._fields_wrap)
        self.secondary_param_field = AxisScrubField("Z", axis_key="neutral", minimum=-512.0, maximum=2048.0, step=16.0, decimals=0, suffix=" HU", parent=self._fields_wrap)
        self.primary_param_field.valueCommitted.connect(self._on_primary_param_committed)
        self.secondary_param_field.valueCommitted.connect(self._on_secondary_param_committed)

        grid.addWidget(self._pos_label, 0, 0)
        grid.addWidget(self.x_field, 0, 1)
        grid.addWidget(self.y_field, 0, 2)
        grid.addWidget(self._param_label, 1, 0)
        grid.addWidget(self.primary_param_field, 1, 1)
        grid.addWidget(self.secondary_param_field, 1, 2)

        self._scale_label = inspector_field_label(self._fields_wrap, "Scale", min_width=40)
        self.scale_field = AxisScrubField(
            "×",
            axis_key="neutral",
            minimum=MPREFAB_SCALE_MIN,
            maximum=MPREFAB_SCALE_MAX,
            step=MPREFAB_SCALE_STEP,
            decimals=2,
            suffix="×",
            default_value=MPREFAB_SCALE_DEFAULT,
            parent=self._fields_wrap,
        )
        self.scale_field.setToolTip(
            "Uniform .mprefab scale on the 0.05 grid (drag previews live, release commits 1 Undo, Esc cancels)."
        )
        self.scale_field.valuePreviewed.connect(self._on_mprefab_scale_previewed)
        self.scale_field.valueCommitted.connect(self._on_mprefab_scale_committed)
        self.scale_field.valueCancelled.connect(self._on_mprefab_scale_cancelled)
        self.scale_reset_btn = QPushButton("1.00×", self._fields_wrap)
        self.scale_reset_btn.setObjectName("subtleButton")
        self.scale_reset_btn.setFixedHeight(28)
        self.scale_reset_btn.setToolTip("Reset selected .mprefab scale(s) to 1.00× (zero-overhead fast-path).")
        self.scale_reset_btn.clicked.connect(self._on_mprefab_scale_reset)
        grid.addWidget(self._scale_label, 2, 0)
        grid.addWidget(self.scale_field, 2, 1)
        grid.addWidget(self.scale_reset_btn, 2, 2)
        self._scale_label.setVisible(False)
        self.scale_field.setVisible(False)
        self.scale_reset_btn.setVisible(False)
        root.addWidget(self._fields_wrap)

        # Quick Actions: Mirror | Focus | Delete
        acts = QHBoxLayout()
        acts.setContentsMargins(0, 2, 0, 0)
        acts.setSpacing(5)
        self.mirror_btn = QPushButton("Mirror", self)
        self.mirror_btn.setObjectName("subtleButton")
        self.mirror_btn.setToolTip("Mirror selected object(s) across the active symmetry axis (1 Undo).")
        self.mirror_btn.clicked.connect(self.mirror_requested.emit)
        self.focus_btn = QPushButton("Focus", self)
        self.focus_btn.setObjectName("subtleButton")
        self.focus_btn.setToolTip("Center the 2D and 3D viewports on the selected object.")
        self.focus_btn.clicked.connect(self._on_focus_clicked)
        self.delete_btn = QPushButton("Delete", self)
        self.delete_btn.setObjectName("subtleDangerButton")
        self.delete_btn.setToolTip("Delete selected object(s) (Del · Ctrl+Z to undo).")
        self.delete_btn.clicked.connect(self.delete_requested.emit)
        acts.addWidget(self.mirror_btn, 1)
        acts.addWidget(self.focus_btn, 1)
        acts.addWidget(self.delete_btn, 0)
        root.addLayout(acts)

        from .brush_entity_card import BrushEntityInspectorCard

        self.brush_entity_card = BrushEntityInspectorCard(self)
        self.brush_entity_card.setVisible(False)
        self._brush_card_wired = False
        root.addWidget(self.brush_entity_card)

        self._primary_role: str = ""
        self._secondary_role: str = ""
        self.setVisible(False)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, 0) if self.isHidden() else QSize(0, max(0, super().minimumSizeHint().height()))

    @property
    def active_selections(self) -> tuple[Selection, ...]:
        return self._selections

    def set_selections(
        self,
        selections: Sequence[Selection],
        *,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> None:
        self._symmetry_mode = symmetry_mode
        valid = tuple(s for s in selections if self._controller.selection_exists(s))
        self._selections = valid
        desc = describe_procedural_selection(self._controller, valid)
        if not valid or desc is None:
            self.setVisible(False)
            return

        title, badge, accent = desc
        self.title_label.setText(title)
        self.type_badge.setText(badge)
        self.setStyleSheet(f"QFrame#entityIdentityCard {{ border-left: 3px solid {accent}; }}")

        self._updating = True
        try:
            br_ids = [s.object_id for s in valid if s.kind is SelectionKind.CONVEX_BRUSH]
            if br_ids and len(br_ids) == len(valid):
                st = self._controller.state
                by_id = {b.brush_id: b for b in st.convex_brushes}
                sel_brs = [by_id[bid] for bid in br_ids if bid in by_id]
                if not self._brush_card_wired:
                    win = self.window()
                    if win is not None and hasattr(win, "project_controller"):
                        from .brush_entity_studio_ops import wire_brush_entity_card_signals

                        wire_brush_entity_card_signals(self.brush_entity_card, win)
                        self._brush_card_wired = True
                self.brush_entity_card.set_brush_selection(
                    sel_brs, all_brushes=st.convex_brushes, brush_entities=st.brush_entities, is_vmf_mode=False
                )
                self.brush_entity_card.setVisible(bool(sel_brs))
            else:
                self.brush_entity_card.setVisible(False)
            if len(valid) > 1:
                all_mprefab = all(s.kind is SelectionKind.MPREFAB for s in valid)
                all_props = all(s.kind is SelectionKind.PROP for s in valid)
                show_multi_scale = all_mprefab or all_props
                self._pos_label.setVisible(False)
                self.x_field.setVisible(False)
                self.y_field.setVisible(False)
                self._param_label.setVisible(False)
                self.primary_param_field.setVisible(False)
                self.secondary_param_field.setVisible(False)
                self._scale_label.setVisible(show_multi_scale)
                self.scale_field.setVisible(show_multi_scale)
                self.scale_reset_btn.setVisible(show_multi_scale)
                self._fields_wrap.setVisible(show_multi_scale)
                if all_mprefab:
                    by_id = {m.instance_id: m for m in self._controller.state.mprefab_instances}
                    scales = [float(by_id[s.object_id].scale) for s in valid if s.object_id in by_id]
                    self.scale_field.setValue(scales[0] if scales else MPREFAB_SCALE_DEFAULT)
                    self.subtitle_label.setText(f"{len(valid)} .mprefab instances — batch Scale commits 1 Undo.")
                elif all_props:
                    p_by_id = {p.prop_id: p for p in self._controller.props_for_edit(allow_compute=False)}
                    scales = [float(getattr(p_by_id[s.object_id], "scale", 1.0)) for s in valid if s.object_id in p_by_id]
                    self.scale_field.setValue(scales[0] if scales else MPREFAB_SCALE_DEFAULT)
                    self.subtitle_label.setText(f"{len(valid)} stock props — batch Scale commits 1 Undo.")
                else:
                    self.subtitle_label.setText("Multi-selection active — use Mirror, Focus, Delete or drag in 2D/3D.")
                self.subtitle_label.setVisible(True)
                self.mirror_btn.setEnabled(True)
                self.focus_btn.setEnabled(_selection_world_center(self._controller, valid[0]) is not None)
                self.delete_btn.setText(f"Delete ({len(valid)})")
            else:
                self.delete_btn.setText("Delete")
                self._bind_single(valid[0])
        finally:
            self._updating = False
        self.setVisible(True)

    def _bind_single(self, sel: Selection) -> None:
        state = self._controller.state
        self._primary_role = ""
        self._secondary_role = ""
        show_xy = False
        show_p1 = False
        show_p2 = False
        show_scale = False
        sub = ""
        self.mirror_btn.setEnabled(sel.kind not in (SelectionKind.BASE, SelectionKind.STARTER_BUILDING))
        self.focus_btn.setEnabled(_selection_world_center(self._controller, sel) is not None)

        if sel.kind is SelectionKind.BASE:
            base = self._controller.base(sel.object_id)
            if base is not None:
                show_xy = show_p1 = show_p2 = True
                self._origin_xy = (float(base.x), float(base.y))
                self.x_field.setValue(base.x)
                self.y_field.setValue(base.y)
                self._config_field(self.primary_param_field, "Rad", "z", 512.0, 4096.0, 64.0, 0, " HU", float(base.radius_hu or state.terrain_settings.base_pad_radius_hu or 1600.0))
                self._config_field(self.secondary_param_field, "H", "neutral", -512.0, 2048.0, 16.0, 0, " HU", float(base.base_height))
                self._primary_role, self._secondary_role = "base_radius", "base_height"
        elif sel.kind is SelectionKind.RESOURCE:
            res = next((r for r in state.resources if r.resource_id == sel.object_id), None)
            if res is not None:
                show_xy = show_p1 = show_p2 = True
                self._origin_xy = (float(res.x), float(res.y))
                self.x_field.setValue(res.x)
                self.y_field.setValue(res.y)
                self._config_field(self.primary_param_field, "Rad", "z", 256.0, 2048.0, 32.0, 0, " HU", float(res.radius_hu or state.terrain_settings.resource_pad_radius_hu or 512.0))
                self._config_field(self.secondary_param_field, "Val", "y", 0.25, 5.0, 0.25, 2, "×", float(res.value_multiplier))
                self._primary_role, self._secondary_role = "res_radius", "res_value"
        elif sel.kind is SelectionKind.JUNCTION:
            j = next((item for item in state.junctions if item.junction_id == sel.object_id), None)
            if j is not None:
                show_xy = show_p1 = show_p2 = True
                self._origin_xy = (float(j.x), float(j.y))
                self.x_field.setValue(j.x)
                self.y_field.setValue(j.y)
                self._config_field(self.primary_param_field, "Rad", "z", 128.0, 4096.0, 64.0, 0, " HU", float(j.radius or state.terrain_settings.junction_basin_radius_hu or 1800.0))
                self._config_field(self.secondary_param_field, "H", "neutral", -512.0, 2048.0, 16.0, 0, " HU", float(j.base_height))
                self._primary_role, self._secondary_role = "junc_radius", "junc_height"
        elif sel.kind is SelectionKind.BUILD_PLOT:
            bp = next((item for item in state.build_plots if item.plot_id == sel.object_id), None)
            if bp is not None:
                show_xy = show_p1 = True
                self._origin_xy = (float(bp.x), float(bp.y))
                self.x_field.setValue(bp.x)
                self.y_field.setValue(bp.y)
                self._config_field(self.primary_param_field, "Rad", "z", 256.0, 4096.0, 64.0, 0, " HU", float(bp.radius_hu))
                self._primary_role = "plot_radius"
        elif sel.kind is SelectionKind.ROUTE:
            rt = next((item for item in state.routes if item.route_id == sel.object_id), None)
            if rt is not None:
                show_p1 = show_p2 = True
                self._config_field(self.primary_param_field, "Wid", "z", 256.0, 4096.0, 64.0, 0, " HU", float(rt.width_hu))
                self._config_field(self.secondary_param_field, "Var", "neutral", 0.0, 256.0, 8.0, 0, " HU", float(rt.height_variation))
                self._primary_role, self._secondary_role = "route_width", "route_var"
        elif sel.kind is SelectionKind.PROP:
            prop = next((p for p in self._controller.props_for_edit(allow_compute=False) if p.prop_id == sel.object_id), None)
            if prop is not None:
                show_xy = show_p1 = show_p2 = show_scale = True
                self._origin_xy = (float(prop.x), float(prop.y))
                self.x_field.setValue(prop.x)
                self.y_field.setValue(prop.y)
                self._config_field(self.primary_param_field, "Yaw", "y", -360.0, 360.0, 5.0, 1, "°", float(prop.yaw_degrees))
                self._config_field(self.secondary_param_field, "Z", "z", -512.0, 512.0, 4.0, 0, " HU", float(prop.z_offset_hu))
                self.scale_field.setValue(float(getattr(prop, "scale", 1.0)))
                self._primary_role, self._secondary_role = "prop_yaw", "prop_z"
        elif sel.kind is SelectionKind.MPREFAB:
            inst = next((m for m in state.mprefab_instances if m.instance_id == sel.object_id), None)
            if inst is not None:
                show_xy = show_p1 = show_p2 = show_scale = True
                self._origin_xy = (float(inst.x), float(inst.y))
                self.x_field.setValue(inst.x)
                self.y_field.setValue(inst.y)
                self._config_field(self.primary_param_field, "Yaw", "y", -360.0, 360.0, 5.0, 1, "°", float(inst.yaw_degrees))
                self._config_field(self.secondary_param_field, "Z", "z", -1024.0, 1024.0, 4.0, 0, " HU", float(inst.z_offset_hu))
                self.scale_field.setValue(float(getattr(inst, "scale", 1.0)))
                self._primary_role, self._secondary_role = "mprefab_yaw", "mprefab_z"
        elif sel.kind is SelectionKind.STRUCTURE:
            st = next((s for s in state.structures if s.structure_id == sel.object_id), None)
            if st is not None:
                show_xy = show_p1 = show_p2 = True
                self._origin_xy = (float(st.x), float(st.y))
                self.x_field.setValue(st.x)
                self.y_field.setValue(st.y)
                self._config_field(self.primary_param_field, "Yaw", "y", -360.0, 360.0, 5.0, 1, "°", float(st.yaw_degrees))
                self._config_field(self.secondary_param_field, "Z", "z", -512.0, 512.0, 4.0, 0, " HU", float(st.z_offset_hu))
                self._primary_role, self._secondary_role = "struct_yaw", "struct_z"
        elif sel.kind is SelectionKind.MAP_ZONE:
            mz = next((z for z in state.map_zones if z.zone_id == sel.object_id), None)
            if mz is not None:
                show_p1 = show_p2 = True
                self._config_field(self.primary_param_field, "Z0", "z", -16288.0, 16288.0, 32.0, 0, " HU", float(mz.z_min_hu or 0.0))
                self._config_field(self.secondary_param_field, "Z1", "z", -16288.0, 16288.0, 32.0, 0, " HU", float(mz.z_max_hu or 1024.0))
                self._primary_role, self._secondary_role = "zone_z0", "zone_z1"
                sub = f"Team: {mz.team}" + (f" · Tags: {mz.nav_tags}" if mz.nav_tags else "")
        else:
            sub = "Edit attributes in the bottom selection bar or drag directly in 2D/3D."

        self._pos_label.setVisible(show_xy)
        self.x_field.setVisible(show_xy)
        self.y_field.setVisible(show_xy)
        self._param_label.setVisible(show_p1 or show_p2)
        self.primary_param_field.setVisible(show_p1)
        self.secondary_param_field.setVisible(show_p2)
        self._scale_label.setVisible(show_scale)
        self.scale_field.setVisible(show_scale)
        self.scale_reset_btn.setVisible(show_scale)
        self._fields_wrap.setVisible(show_xy or show_p1 or show_p2 or show_scale)
        self.subtitle_label.setText(sub)
        self.subtitle_label.setVisible(bool(sub))

    @staticmethod
    def _config_field(
        field: AxisScrubField, label: str, axis_key: str, lo: float, hi: float, step: float, dec: int, suffix: str, val: float
    ) -> None:
        field._axis_key = axis_key
        field.setPrefix(label)
        field.setRange(lo, hi)
        field.setSingleStep(step)
        field.setDecimals(dec)
        field.setSuffix(suffix)
        field.setValue(val)

    # ------------------------------------------------------------------ 1-Undo Edit Commits

    def _on_xy_committed(self, _val: float) -> None:
        if self._updating or len(self._selections) != 1:
            return
        dx = float(self.x_field.value()) - self._origin_xy[0]
        dy = float(self.y_field.value()) - self._origin_xy[1]
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return
        try:
            self._controller.move_selection(self._selections[0], dx, dy, symmetry_mode=self._symmetry_mode)
        except CoreError:
            self.set_selections(self._selections, symmetry_mode=self._symmetry_mode)
            return
        self._origin_xy = (float(self.x_field.value()), float(self.y_field.value()))
        self.layout_edited.emit()

    def _on_primary_param_committed(self, val: float) -> None:
        if self._updating or len(self._selections) != 1 or not self._primary_role:
            return
        self._apply_param(self._primary_role, float(val))

    def _on_secondary_param_committed(self, val: float) -> None:
        if self._updating or len(self._selections) != 1 or not self._secondary_role:
            return
        self._apply_param(self._secondary_role, float(val))

    def _apply_param(self, role: str, val: float) -> None:
        sel = self._selections[0]
        sym = self._symmetry_mode
        ctrl = self._controller
        try:
            if role == "base_radius":
                ctrl.update_base(Faction(sel.object_id), radius_hu=val, symmetry_mode=sym)
            elif role == "base_height":
                ctrl.update_base(Faction(sel.object_id), base_height=val, auto_height=(abs(val) < 1e-6), symmetry_mode=sym)
            elif role == "res_radius":
                ctrl.update_resource(sel.object_id, radius_hu=val, keep_barracks_spot=True, symmetry_mode=sym)
            elif role == "res_value":
                ctrl.update_resource(sel.object_id, value_multiplier=val, keep_barracks_spot=True, symmetry_mode=sym)
            elif role == "junc_radius":
                ctrl.update_junction(sel.object_id, radius=val, symmetry_mode=sym)
            elif role == "junc_height":
                ctrl.update_junction(sel.object_id, base_height=val, symmetry_mode=sym)
            elif role == "plot_radius":
                ctrl.update_build_plot(sel.object_id, radius_hu=val, symmetry_mode=sym)
            elif role == "route_width":
                ctrl.set_route_width(sel.object_id, val, symmetry_mode=sym)
            elif role == "route_var":
                ctrl.set_route_height_variation(sel.object_id, val, symmetry_mode=sym)
            elif role == "prop_yaw":
                ctrl.update_prop_selections((sel,), yaw_degrees=val)
            elif role == "prop_z":
                ctrl.update_prop_selections((sel,), z_offset_hu=val)
            elif role in ("mprefab_yaw", "mprefab_z"):
                inst = next((m for m in ctrl.state.mprefab_instances if m.instance_id == sel.object_id), None)
                if inst is not None:
                    upd = replace(inst, yaw_degrees=val % 360.0) if role == "mprefab_yaw" else replace(inst, z_offset_hu=val)
                    ctrl.update_mprefab_instance(upd, symmetry_mode=sym)
            elif role in ("struct_yaw", "struct_z"):
                st = next((s for s in ctrl.state.structures if s.structure_id == sel.object_id), None)
                if st is not None:
                    upd = replace(st, yaw_degrees=val % 360.0) if role == "struct_yaw" else replace(st, z_offset_hu=val)
                    ctrl.update_structure(upd, symmetry_mode=sym)
            elif role == "zone_z0":
                ctrl.update_map_zone(sel.object_id, z_min_hu=val, symmetry_mode=sym)
            elif role == "zone_z1":
                ctrl.update_map_zone(sel.object_id, z_max_hu=val, symmetry_mode=sym)
            else:
                return
        except CoreError:
            self.set_selections(self._selections, symmetry_mode=self._symmetry_mode)
            return
        self.layout_edited.emit()

    def _selected_mprefab_ids(self) -> tuple[str, ...]:
        return tuple(s.object_id for s in self._selections if s.kind is SelectionKind.MPREFAB)

    def _selected_prop_ids(self) -> tuple[str, ...]:
        return tuple(s.object_id for s in self._selections if s.kind is SelectionKind.PROP)

    def _on_mprefab_scale_previewed(self, val: float) -> None:
        if self._updating:
            return
        q_val = quantize_mprefab_scale(val)
        mp_ids = self._selected_mprefab_ids()
        if mp_ids:
            try:
                self._controller.preview_mprefab_scale(mp_ids, q_val, symmetry_mode=self._symmetry_mode)
            except CoreError:
                pass
            return
        prop_ids = self._selected_prop_ids()
        if prop_ids:
            try:
                self._controller.preview_prop_scale(prop_ids, q_val, symmetry_mode=self._symmetry_mode)
            except CoreError:
                pass

    def _on_mprefab_scale_committed(self, val: float) -> None:
        if self._updating:
            return
        q_val = quantize_mprefab_scale(val)
        mp_ids = self._selected_mprefab_ids()
        if mp_ids:
            try:
                self._controller.commit_mprefab_scale_preview(mp_ids, q_val, symmetry_mode=self._symmetry_mode)
            except CoreError:
                self.set_selections(self._selections, symmetry_mode=self._symmetry_mode)
                return
            self._updating = True
            try:
                self.scale_field.setValue(q_val)
            finally:
                self._updating = False
            prewarm_widget_mprefab_scales(self, self._controller.state, mp_ids)
            self.layout_edited.emit()
            return
        prop_ids = self._selected_prop_ids()
        if prop_ids:
            try:
                self._controller.commit_prop_scale_preview(prop_ids, q_val, symmetry_mode=self._symmetry_mode)
            except CoreError:
                self.set_selections(self._selections, symmetry_mode=self._symmetry_mode)
                return
            self._updating = True
            try:
                self.scale_field.setValue(q_val)
            finally:
                self._updating = False
            prewarm_widget_stock_prop_scales(self, self._controller.state, prop_ids)
            self.layout_edited.emit()

    def _on_mprefab_scale_cancelled(self, _restored: float) -> None:
        if self._updating:
            return
        if self._selected_mprefab_ids():
            self._controller.cancel_mprefab_scale_preview()
        elif self._selected_prop_ids():
            self._controller.cancel_prop_scale_preview()
        self.set_selections(self._selections, symmetry_mode=self._symmetry_mode)

    def _on_mprefab_scale_reset(self) -> None:
        mp_ids = self._selected_mprefab_ids()
        if mp_ids:
            try:
                self._controller.set_mprefab_scale(mp_ids, MPREFAB_SCALE_DEFAULT, symmetry_mode=self._symmetry_mode)
            except CoreError:
                return
        else:
            prop_ids = self._selected_prop_ids()
            if not prop_ids:
                return
            try:
                self._controller.set_prop_scale(prop_ids, MPREFAB_SCALE_DEFAULT, symmetry_mode=self._symmetry_mode)
            except CoreError:
                return
        self._updating = True
        try:
            self.scale_field.setValue(MPREFAB_SCALE_DEFAULT)
        finally:
            self._updating = False
        self.layout_edited.emit()

    def _on_focus_clicked(self) -> None:
        if not self._selections:
            return
        center = _selection_world_center(self._controller, self._selections[0])
        if center is not None:
            self.focus_requested.emit(center[0], center[1], center[2])


__all__ = [
    "ProceduralSelectionCard",
    "describe_procedural_selection",
]
