"""Studio UI dialogs, context-menu & ``Ctrl+K`` handlers for Etappe 4c Source Details.

Zero ``source.*``, ``tools.*``, or ``mapire_native`` imports; zero main-thread disk I/O.
Every scene creation commits in exactly **1 atomic Undo step** across both Procedural
and VMF-Overlay modes:
- ``Create Arch / Tunnel / Silo…`` (:func:`create_arch_or_cylinder_studio`)
- ``String Cable / Rope…`` (:func:`create_rope_span_studio`)
- ``Place Surface Overlay`` (:func:`place_surface_overlay_studio`)
- ``Build Tracktrain / Gondola Route…`` (:func:`create_tracktrain_route_studio`)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
)

from core.convex_brush_arch import (
    ArchBrushSpec,
    ConvexBrushArchError,
    create_arch_brushes_for_procedural,
    create_arch_brushes_for_vmf,
)
from core.convex_brush_uv import DEFAULT_BRUSH_MATERIAL, TOOL_NODRAW
from core.rope_catenary import (
    CURATED_ROPE_MATERIALS,
    DEFAULT_ROPE_MATERIAL,
    DEFAULT_ROPE_SAG_HU,
    DEFAULT_ROPE_SUBDIV,
    DEFAULT_ROPE_WIDTH_HU,
    RopeCatenaryError,
    RopeSpanSpec,
    build_rope_span_for_procedural,
    build_rope_span_for_vmf,
)
from core.surface_overlays import (
    CURATED_OVERLAY_MATERIALS,
    DEFAULT_OVERLAY_MATERIAL,
    SurfaceOverlayError,
    SurfaceOverlaySpec,
    place_or_update_surface_overlay_for_procedural,
    place_or_update_surface_overlay_for_vmf,
)
from core.tracktrain_builder import (
    TracktrainError,
    TracktrainRouteSpec,
    build_tracktrain_route_for_procedural,
    build_tracktrain_route_for_vmf,
)

if TYPE_CHECKING:
    from .main_window import MainWindow


def _default_anchor_world_pos(window: MainWindow, world_pos: tuple[float, float, float] | None) -> tuple[float, float, float]:
    if world_pos is not None:
        return (float(world_pos[0]), float(world_pos[1]), float(world_pos[2]))
    vp = getattr(window, "_viewport_3d", None)
    if vp is not None:
        cam = vp.canvas.camera
        return (round(float(cam.target_x), 1), round(float(cam.target_y), 1), round(float(cam.target_z), 1))
    return (0.0, 0.0, 64.0)


def _refresh_studio_after_detail_edit(window: MainWindow, *, is_vmf: bool) -> None:
    if is_vmf:
        window.scene_controller.notify_vmf_overlay_mutated()
        window._vmf_presenter.sync_views(refresh_panel=True)
    window._refresh()
    vp = getattr(window, "_viewport_3d", None)
    if vp is not None:
        vp.canvas._brush_renderer.invalidate()
        sd = getattr(vp.canvas, "_source_details_3d", None)
        if sd is not None:
            sd.invalidate()
        vp.canvas.update()


def _prompt_arch_spec(window: MainWindow, center_hu: tuple[float, float, float]) -> ArchBrushSpec | None:
    dlg = QDialog(window)
    dlg.setWindowTitle("Create Arch / Tunnel / Pipe / Silo")
    root = QVBoxLayout(dlg)
    form = QFormLayout()

    axis_cb = QComboBox(dlg)
    axis_cb.addItems(["Y (Tunnel N-S)", "X (Tunnel E-W)", "Z (Silo / Tower / Spiral)"])
    form.addRow("Axis:", axis_cb)

    rad_sp = QDoubleSpinBox(dlg)
    rad_sp.setRange(32.0, 4096.0)
    rad_sp.setValue(256.0)
    rad_sp.setSuffix(" HU")
    form.addRow("Outer Radius:", rad_sp)

    thick_sp = QDoubleSpinBox(dlg)
    thick_sp.setRange(4.0, 512.0)
    thick_sp.setValue(32.0)
    thick_sp.setSuffix(" HU")
    form.addRow("Wall Thickness:", thick_sp)

    len_sp = QDoubleSpinBox(dlg)
    len_sp.setRange(16.0, 4096.0)
    len_sp.setValue(512.0)
    len_sp.setSuffix(" HU")
    form.addRow("Length / Height:", len_sp)

    arc_sp = QDoubleSpinBox(dlg)
    arc_sp.setRange(15.0, 360.0)
    arc_sp.setValue(180.0)
    arc_sp.setSuffix("°")
    form.addRow("Arc Sweep:", arc_sp)

    seg_sp = QSpinBox(dlg)
    seg_sp.setRange(3, 32)
    seg_sp.setValue(8)
    form.addRow("Segments:", seg_sp)

    rise_sp = QDoubleSpinBox(dlg)
    rise_sp.setRange(-256.0, 256.0)
    rise_sp.setValue(0.0)
    rise_sp.setSuffix(" HU")
    form.addRow("Step Rise (Spiral):", rise_sp)

    mat_ed = QLineEdit(DEFAULT_BRUSH_MATERIAL, dlg)
    form.addRow("Material:", mat_ed)

    detail_cb = QCheckBox("Tie to func_detail (recommended for VVIS)", dlg)
    detail_cb.setChecked(True)
    form.addRow("", detail_cb)

    nodraw_cb = QCheckBox("Auto-nodraw hidden internal miter seams", dlg)
    nodraw_cb.setChecked(True)
    form.addRow("", nodraw_cb)

    root.addLayout(form)
    btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dlg)
    btns.accepted.connect(dlg.accept)
    btns.rejected.connect(dlg.reject)
    root.addWidget(btns)

    if dlg.exec() != QDialog.DialogCode.Accepted:
        return None
    axis_code = ("Y", "X", "Z")[max(0, axis_cb.currentIndex())]
    return ArchBrushSpec(
        center_hu=center_hu,
        axis=axis_code,  # type: ignore[arg-type]
        outer_radius_hu=float(rad_sp.value()),
        wall_thickness_hu=float(thick_sp.value()),
        length_hu=float(len_sp.value()),
        arc_deg=float(arc_sp.value()),
        segments=int(seg_sp.value()),
        step_rise_hu=float(rise_sp.value()),
        material=mat_ed.text().strip() or DEFAULT_BRUSH_MATERIAL,
        auto_nodraw_caps=nodraw_cb.isChecked(),
        tie_to_func_detail=detail_cb.isChecked(),
    )


def create_arch_or_cylinder_studio(
    window: MainWindow,
    world_pos: tuple[float, float, float] | None = None,
    *,
    spec_override: ArchBrushSpec | None = None,
) -> bool:
    """Create a parametric Arch / Tunnel / Pipe / Silo in 1 atomic Undo step."""
    center = _default_anchor_world_pos(window, world_pos)
    spec = spec_override if spec_override is not None else _prompt_arch_spec(window, center)
    if spec is None:
        return False

    is_vmf = bool(window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None)
    try:
        if is_vmf:
            be = window.scene_controller.vmf_backend
            nxt, res = create_arch_brushes_for_vmf(be.overlay, spec)
            be.apply_overlay(nxt, record_history=True)
        else:
            cmd, _nxt, res = create_arch_brushes_for_procedural(window.project_controller.state, spec)
            window.project_controller.execute(cmd)
    except (ConvexBrushArchError, ValueError) as exc:
        window.statusBar().showMessage(f"Create Arch failed: {exc}", 5000)
        return False

    _refresh_studio_after_detail_edit(window, is_vmf=is_vmf)
    window.statusBar().showMessage(
        f"Created {res.segments}-segment {res.arc_deg:g}° {res.axis}-axis arch "
        f"(R_in={res.inner_radius_hu:.0f}, R_out={res.outer_radius_hu:.0f} HU · Ctrl+Z to undo).",
        5000,
    )
    return True


def _prompt_rope_spec(window: MainWindow, start_hu: tuple[float, float, float]) -> RopeSpanSpec | None:
    dlg = QDialog(window)
    dlg.setWindowTitle("String Cable / Hanging Rope")
    root = QVBoxLayout(dlg)
    form = QFormLayout()

    span_sp = QDoubleSpinBox(dlg)
    span_sp.setRange(32.0, 8192.0)
    span_sp.setValue(512.0)
    span_sp.setSuffix(" HU")
    form.addRow("Span Length (+X):", span_sp)

    sag_sp = QDoubleSpinBox(dlg)
    sag_sp.setRange(0.0, 1024.0)
    sag_sp.setValue(DEFAULT_ROPE_SAG_HU)
    sag_sp.setSuffix(" HU")
    form.addRow("Midpoint Sag:", sag_sp)

    width_sp = QDoubleSpinBox(dlg)
    width_sp.setRange(1.0, 8.0)
    width_sp.setValue(DEFAULT_ROPE_WIDTH_HU)
    width_sp.setSuffix(" HU")
    form.addRow("Cable Width:", width_sp)

    wires_cb = QComboBox(dlg)
    wires_cb.addItems(["Single Wire (1)", "Twin Cable-Car (2)", "3-Phase Powerline (3)"])
    form.addRow("Wire Bundle:", wires_cb)

    mat_cb = QComboBox(dlg)
    mat_cb.setEditable(True)
    mat_cb.addItems(list(CURATED_ROPE_MATERIALS))
    form.addRow("RopeMaterial:", mat_cb)

    subdiv_sp = QSpinBox(dlg)
    subdiv_sp.setRange(2, 4)
    subdiv_sp.setValue(DEFAULT_ROPE_SUBDIV)
    form.addRow("Subdiv:", subdiv_sp)

    root.addLayout(form)
    btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dlg)
    btns.accepted.connect(dlg.accept)
    btns.rejected.connect(dlg.reject)
    root.addWidget(btns)

    if dlg.exec() != QDialog.DialogCode.Accepted:
        return None
    sx, sy, sz = start_hu
    span_len = float(span_sp.value())
    w_idx = wires_cb.currentIndex()
    if w_idx == 1:
        offsets: tuple[tuple[float, ...], ...] = ((-20.0, 0.0), (20.0, 0.0))
    elif w_idx == 2:
        offsets = ((-32.0, 0.0), (0.0, 16.0), (32.0, 0.0))
    else:
        offsets = ()
    return RopeSpanSpec(
        anchors_hu=((sx, sy, sz + 128.0), (sx + span_len, sy, sz + 128.0)),
        sag_hu=float(sag_sp.value()),
        width_hu=float(width_sp.value()),
        rope_material=mat_cb.currentText().strip() or DEFAULT_ROPE_MATERIAL,
        subdiv=int(subdiv_sp.value()),
        parallel_offsets_hu=offsets,
    )


def create_rope_span_studio(
    window: MainWindow,
    world_pos: tuple[float, float, float] | None = None,
    *,
    spec_override: RopeSpanSpec | None = None,
) -> bool:
    """Create a hanging ``move_rope`` / ``keyframe_rope`` span in 1 atomic Undo step."""
    anchor = _default_anchor_world_pos(window, world_pos)
    spec = spec_override if spec_override is not None else _prompt_rope_spec(window, anchor)
    if spec is None:
        return False

    is_vmf = bool(window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None)
    try:
        if is_vmf:
            be = window.scene_controller.vmf_backend
            nxt, res = build_rope_span_for_vmf(be.overlay, spec, base_objects=be.base_data.objects)
            be.apply_overlay(nxt, record_history=True)
        else:
            cmd, _nxt, res = build_rope_span_for_procedural(window.project_controller.state, spec)
            window.project_controller.execute(cmd)
    except (RopeCatenaryError, ValueError) as exc:
        window.statusBar().showMessage(f"String Cable failed: {exc}", 5000)
        return False

    _refresh_studio_after_detail_edit(window, is_vmf=is_vmf)
    window.statusBar().showMessage(
        f"Created {res.wire_count} cable wire(s) ({len(res.entity_ids)} rope nodes · Ctrl+Z to undo).",
        4500,
    )
    return True


def place_surface_overlay_studio(
    window: MainWindow,
    world_pos: tuple[float, float, float] | None = None,
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0),
    *,
    spec_override: SurfaceOverlaySpec | None = None,
) -> bool:
    """Place a 4-corner ``info_overlay`` decal at *world_pos* in 1 atomic Undo step."""
    pos = _default_anchor_world_pos(window, world_pos)
    spec = spec_override or SurfaceOverlaySpec(
        origin_hu=pos,
        normal=normal,
        material=CURATED_OVERLAY_MATERIALS[0] if CURATED_OVERLAY_MATERIALS else DEFAULT_OVERLAY_MATERIAL,
        width_hu=128.0,
        height_hu=128.0,
    )

    is_vmf = bool(window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None)
    try:
        if is_vmf:
            be = window.scene_controller.vmf_backend
            nxt, res = place_or_update_surface_overlay_for_vmf(be.overlay, spec)
            be.apply_overlay(nxt, record_history=True)
        else:
            cmd, _nxt, res = place_or_update_surface_overlay_for_procedural(window.project_controller.state, spec)
            window.project_controller.execute(cmd)
    except (SurfaceOverlayError, ValueError) as exc:
        window.statusBar().showMessage(f"Place Surface Overlay failed: {exc}", 5000)
        return False

    _refresh_studio_after_detail_edit(window, is_vmf=is_vmf)
    window.statusBar().showMessage(
        f"Placed 4-corner info_overlay '{res.entity_id}' ({res.overlay.material} · auto-sides on export · Ctrl+Z to undo).",
        4500,
    )
    return True


def _prompt_tracktrain_spec(window: MainWindow, origin_hu: tuple[float, float, float]) -> TracktrainRouteSpec | None:
    dlg = QDialog(window)
    dlg.setWindowTitle("Build Tracktrain / Gondola Route")
    root = QVBoxLayout(dlg)
    form = QFormLayout()

    mode_cb = QComboBox(dlg)
    mode_cb.addItems(["loop", "ping_pong", "one_way"])
    form.addRow("Route Mode:", mode_cb)

    motion_cb = QComboBox(dlg)
    motion_cb.addItems(["turning_train (+X Law)", "fixed_orientation_gondola (Cable Car)"])
    form.addRow("Motion Kind:", motion_cb)

    speed_sp = QDoubleSpinBox(dlg)
    speed_sp.setRange(16.0, 2048.0)
    speed_sp.setValue(180.0)
    speed_sp.setSuffix(" HU/s")
    form.addRow("Speed:", speed_sp)

    wheels_sp = QDoubleSpinBox(dlg)
    wheels_sp.setRange(8.0, 512.0)
    wheels_sp.setValue(64.0)
    wheels_sp.setSuffix(" HU")
    form.addRow("Wheelbase:", wheels_sp)

    span_sp = QDoubleSpinBox(dlg)
    span_sp.setRange(128.0, 8192.0)
    span_sp.setValue(512.0)
    span_sp.setSuffix(" HU")
    form.addRow("Route Span:", span_sp)

    model_ed = QLineEdit("", dlg)
    model_ed.setPlaceholderText("Optional MDL -> auto prop_dynamic_override")
    form.addRow("Visual Model:", model_ed)

    passable_cb = QCheckBox("Passable (Exterior Gondola / Abyss Setpiece)", dlg)
    form.addRow("", passable_cb)

    crush_sp = QDoubleSpinBox(dlg)
    crush_sp.setRange(0.0, 1000.0)
    crush_sp.setValue(0.0)
    form.addRow("Front Crush Damage:", crush_sp)

    root.addLayout(form)
    btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dlg)
    btns.accepted.connect(dlg.accept)
    btns.rejected.connect(dlg.reject)
    root.addWidget(btns)

    if dlg.exec() != QDialog.DialogCode.Accepted:
        return None
    ox, oy, oz = origin_hu
    span = float(span_sp.value())
    mode = mode_cb.currentText()
    motion = "turning_train" if motion_cb.currentIndex() == 0 else "fixed_orientation_gondola"
    if mode == "loop":
        wps = (
            (ox, oy, oz + 48.0),
            (ox + span, oy, oz + 48.0),
            (ox + span, oy + span, oz + 48.0),
            (ox, oy + span, oz + 48.0),
        )
    else:
        wps = ((ox, oy, oz + 48.0), (ox + span, oy, oz + 48.0))
    return TracktrainRouteSpec(
        waypoints_hu=wps,
        mode=mode,  # type: ignore[arg-type]
        motion_kind=motion,  # type: ignore[arg-type]
        speed_hu_s=float(speed_sp.value()),
        wheels_hu=float(wheels_sp.value()),
        model_path=model_ed.text().strip(),
        chassis_material=TOOL_NODRAW if model_ed.text().strip() else DEFAULT_BRUSH_MATERIAL,
        passable=passable_cb.isChecked(),
        crush_damage=float(crush_sp.value()),
    )


def create_tracktrain_route_studio(
    window: MainWindow,
    world_pos: tuple[float, float, float] | None = None,
    *,
    spec_override: TracktrainRouteSpec | None = None,
) -> bool:
    """Create a complete ``func_tracktrain`` + ``path_track`` setpiece in 1 atomic Undo step."""
    anchor = _default_anchor_world_pos(window, world_pos)
    spec = spec_override if spec_override is not None else _prompt_tracktrain_spec(window, anchor)
    if spec is None:
        return False

    is_vmf = bool(window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None)
    try:
        if is_vmf:
            be = window.scene_controller.vmf_backend
            nxt, res = build_tracktrain_route_for_vmf(be.overlay, spec, base_objects=be.base_data.objects)
            be.apply_overlay(nxt, record_history=True)
        else:
            cmd, _nxt, res = build_tracktrain_route_for_procedural(window.project_controller.state, spec)
            window.project_controller.execute(cmd)
    except (TracktrainError, ValueError) as exc:
        window.statusBar().showMessage(f"Build Tracktrain failed: {exc}", 5000)
        return False

    _refresh_studio_after_detail_edit(window, is_vmf=is_vmf)
    window.statusBar().showMessage(
        f"Built {res.train_targetname} ({res.mode}, {len(res.path_track_targetnames)} path_tracks, "
        f"+{res.added_dynamic_edicts} edicts · Ctrl+Z to undo).",
        5000,
    )
    return True


def handle_source_detail_palette_command(window: MainWindow, op: str) -> bool:
    """Dispatch one Etappe 4c ``Ctrl+K`` command palette action."""
    if op == "create_arch":
        return create_arch_or_cylinder_studio(window)
    if op == "create_rope":
        return create_rope_span_studio(window)
    if op == "place_overlay":
        return place_surface_overlay_studio(window)
    if op == "create_tracktrain":
        return create_tracktrain_route_studio(window)
    return False


__all__ = [
    "create_arch_or_cylinder_studio",
    "create_rope_span_studio",
    "create_tracktrain_route_studio",
    "handle_source_detail_palette_command",
    "place_surface_overlay_studio",
]
