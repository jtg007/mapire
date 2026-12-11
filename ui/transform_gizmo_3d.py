"""Triple-A OpenGL 3.3 Precision 3D Move/Rotate Transform Gizmo (VMF & Procedural).

Renders a sleek Unreal Engine 5 / Blender 4 architectural studio gizmo:
- Refined matte-studio axis needles (Crimson Steel X, Sage Jade Y, Brenodi Slate-Azure Z),
- Minimalist hairline L-bracket dual-axis plane handles (XY / XZ / YZ),
- Ultra-smooth 72-segment slim rotation rings with machined cardinal & 30° compass ticks,
- Live swept rotation angle wedge + reference/current needles and active-drag focus dimming,
- Brushed-titanium Normal-Snap center micro-hub (VMF mode) and crisp dark-glass cursor HUD.

Always renders cleanly on top of world geometry via ``glDepthRange(0.0, 0.01)`` while
preserving true 3D self-occlusion among shafts, needles, and rings.

Boundary rules: zero ``source.*`` imports, zero ``tools.*`` imports, strictly ``< 850`` lines.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QVector3D
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram

from core.scene.transform_gizmo import (
    ROTATE_RING_HANDLES,
    VALID_GIZMO_MODES,
    GizmoHandle,
    GizmoMode,
    TransformGizmoDragSession,
    align_entity_to_surface_normal,
    begin_gizmo_drag,
    compute_gizmo_ring_delta_deg,
    compute_gizmo_scale_hu,
    compute_surface_snap_origin,
    evaluate_gizmo_drag,
    hit_test_transform_gizmo,
)
from core.scene.vmf_lights import is_directional_light_classname, resolve_source_light_qangle
from core.scene.vmf_math import kv_ci
from core.scene.vmf_object_adapters import VmfGizmoTarget, resolve_vmf_gizmo_target
from core.scene.vmf_selection import VmfSelectionRef

from .gl_scene_3d import (
    GL_BLEND,
    GL_CULL_FACE,
    GL_DEPTH_TEST,
    GL_FLOAT,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_SRC_ALPHA,
    GL_TRIANGLES,
)
from .procedural_gizmo_bridge_3d import (
    PROCEDURAL_GIZMO_HANDLES,
    ProceduralGizmoTarget,
    clear_procedural_gizmo_preview,
    commit_procedural_gizmo_drag,
    preview_procedural_gizmo_drag,
    resolve_procedural_gizmo_target,
)
from .tools import EditorTool
from .transform_gizmo_mesh_3d import (
    GIZMO_FRAG_SRC as _GIZMO_FRAG_SRC,
    GIZMO_VERT_SRC as _GIZMO_VERT_SRC,
    build_transform_gizmo_vertices,
)
from .vmf_picking_3d import pick_vmf_surface_hit_3d, ray_world_from_canvas


class TransformGizmo3DController:
    """OpenGL 3.3 shaded 3D Transform Gizmo controller for both VMF entities and Procedural objects."""

    def __init__(self) -> None:
        self._mode: GizmoMode = "universal"
        self._enabled: bool = True
        self._normal_snap_enabled: bool = False
        self._hover_handle: GizmoHandle | None = None
        self._drag_session: TransformGizmoDragSession | None = None
        self._drag_object_id: str | None = None
        self._drag_classname: str = ""
        self._drag_vmf_target: VmfGizmoTarget | None = None
        self._drag_applied_origin: tuple[float, float, float] | None = None
        self._drag_procedural_target: ProceduralGizmoTarget | None = None
        self._drag_current_origin: tuple[float, float, float] | None = None
        self._drag_current_angles: tuple[float, float, float] | None = None
        self._drag_visual_pivot: tuple[float, float, float] | None = None
        self._drag_rotation_delta_deg: float = 0.0
        self._last_transform_rotated: bool = False
        self._drag_hud_text: str = ""
        self._cursor_pos: QPointF | None = None

        # OpenGL resources
        self._prog: QOpenGLShaderProgram | None = None
        self._vbo_opaque: QOpenGLBuffer | None = None
        self._vbo_trans: QOpenGLBuffer | None = None
        self._opaque_count: int = 0
        self._trans_count: int = 0
        self._mesh_key: tuple[Any, ...] | None = None

    @property
    def mode(self) -> GizmoMode:
        return self._mode

    def set_mode(self, mode: str) -> None:
        norm = str(mode or "universal").strip().lower()
        if norm in VALID_GIZMO_MODES:
            self._mode = norm  # type: ignore[assignment]
            self._mesh_key = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def normal_snap_enabled(self) -> bool:
        return self._normal_snap_enabled

    def set_normal_snap_enabled(self, enabled: bool) -> None:
        self._normal_snap_enabled = bool(enabled)
        self._mesh_key = None

    @property
    def hover_handle(self) -> GizmoHandle | None:
        return self._hover_handle

    @property
    def is_dragging(self) -> bool:
        return self._drag_session is not None and (
            self._drag_object_id is not None
            or self._drag_vmf_target is not None
            or self._drag_procedural_target is not None
        )

    @property
    def active_handle(self) -> GizmoHandle | None:
        return self._drag_session.handle if self._drag_session is not None else None

    @property
    def last_transform_rotated(self) -> bool:
        """True when the most recent gizmo preview/commit modified orientation (ring or Normal-Snap)."""
        return self._last_transform_rotated

    def _resolve_vmf_target(self, canvas: Any) -> VmfGizmoTarget | None:
        be = getattr(canvas, "_scene_backend", None)
        if be is None or be.capabilities.supports_procedural_generation:
            return None
        tool = getattr(canvas, "_edit_tool", None)
        if tool not in (EditorTool.SELECT, EditorTool.PROP):
            return None
        mp_bridge = getattr(canvas, "_mprefab_3d", None)
        if tool is EditorTool.PROP and mp_bridge is not None and mp_bridge.is_placing:
            return None
        if self._drag_vmf_target is not None:
            return self._drag_vmf_target
        sel_refs = tuple(getattr(canvas, "_selected_vmf_refs", ()))
        if not sel_refs:
            sel_ids = getattr(canvas, "_selected_scene_object_ids", ())
            sel_refs = tuple(VmfSelectionRef("entity", oid) for oid in sel_ids)
        return resolve_vmf_gizmo_target(be, sel_refs) if sel_refs else None

    def _resolve_full_target(
        self, canvas: Any
    ) -> tuple[
        str,
        tuple[float, float, float],
        tuple[float, float, float],
        str,
        ProceduralGizmoTarget | None,
        frozenset[GizmoHandle] | None,
    ] | None:
        if not self._enabled or getattr(canvas, "_playtest_active", False) or getattr(canvas, "in_game_mode", False):
            return None
        if self._drag_procedural_target is not None:
            pt = self._drag_procedural_target
            o = self._drag_visual_pivot or self._drag_current_origin or pt.origin_xyz
            a = self._drag_current_angles or pt.angles_pyr
            return (pt.selection.object_id, o, a, pt.selection.kind.value, pt, PROCEDURAL_GIZMO_HANDLES)

        be = getattr(canvas, "_scene_backend", None)
        if be is not None and not be.capabilities.supports_procedural_generation:
            vt = self._resolve_vmf_target(canvas)
            if vt is None:
                return None
            o = (self._drag_current_origin or vt.pivot_xyz) if self._drag_vmf_target is not None else vt.pivot_xyz
            a = (self._drag_current_angles or vt.angles_pyr) if self._drag_vmf_target is not None else vt.angles_pyr
            return (vt.primary_ref.item_id, o, a, vt.classname, None, vt.allowed_handles)

        proc_target = resolve_procedural_gizmo_target(canvas)
        if proc_target is None:
            return None
        return (
            proc_target.selection.object_id,
            proc_target.origin_xyz,
            proc_target.angles_pyr,
            proc_target.selection.kind.value,
            proc_target,
            PROCEDURAL_GIZMO_HANDLES,
        )

    def _gizmo_scale_for_canvas(self, canvas: Any, origin_xyz: tuple[float, float, float]) -> float:
        eye = canvas.camera.eye()
        return compute_gizmo_scale_hu(
            origin_xyz,
            (float(eye[0]), float(eye[1]), float(eye[2])),
            fov_deg=float(canvas.camera.fov_deg),
            z_scale=float(canvas.z_scale),
        )

    def handle_hover(self, canvas: Any, pos: QPointF) -> bool:
        """Update hover highlight when pointer moves over a 3D gizmo handle."""
        resolved = self._resolve_full_target(canvas)
        if resolved is None:
            if self._hover_handle is not None:
                self._hover_handle = None
                self._request_redraw(canvas)
            return False
        _oid, origin, _angles, _cname, _proc, allowed = resolved
        ray = ray_world_from_canvas(canvas, pos, unscale_z=False)
        if ray is None:
            return False
        sc = self._gizmo_scale_for_canvas(canvas, origin)
        hit = hit_test_transform_gizmo(
            ray[0],
            ray[1],
            origin,
            sc,
            mode=self._mode,
            z_scale=float(canvas.z_scale),
            allowed_handles=allowed,
        )
        new_hover = hit.handle if hit is not None else None
        if new_hover != self._hover_handle:
            self._hover_handle = new_hover
            self._request_redraw(canvas)
        return new_hover is not None

    def try_begin_drag(self, canvas: Any, pos: QPointF, mods: Any = None) -> bool:
        """Attempt to begin dragging a 3D gizmo handle at *pos*. Returns True if consumed."""
        resolved = self._resolve_full_target(canvas)
        if resolved is None:
            return False
        oid, origin, angles, cname, proc_target, allowed = resolved
        vmf_target = self._resolve_vmf_target(canvas) if proc_target is None else None
        ray = ray_world_from_canvas(canvas, pos, unscale_z=False)
        if ray is None:
            return False
        sc = self._gizmo_scale_for_canvas(canvas, origin)
        hit = hit_test_transform_gizmo(
            ray[0],
            ray[1],
            origin,
            sc,
            mode=self._mode,
            z_scale=float(canvas.z_scale),
            allowed_handles=allowed,
        )
        if hit is None:
            return False
        start_angles = angles
        if hit.handle in ROTATE_RING_HANDLES and is_directional_light_classname(cname):
            be = getattr(canvas, "_scene_backend", None)
            live_obj = be.objects.get(oid) if be is not None else None
            if live_obj is not None:
                start_angles = resolve_source_light_qangle(angles, kv_ci(live_obj.kv).get("pitch"))
        self._drag_session = begin_gizmo_drag(
            hit.handle, ray[0], ray[1], origin, start_angles, sc, z_scale=float(canvas.z_scale)
        )
        self._drag_object_id = oid
        self._drag_classname = cname
        self._drag_vmf_target = vmf_target
        self._drag_applied_origin = origin
        self._drag_procedural_target = proc_target
        self._drag_current_origin = origin
        self._drag_current_angles = start_angles
        self._drag_visual_pivot = origin
        self._drag_rotation_delta_deg = 0.0
        self._last_transform_rotated = hit.handle in ROTATE_RING_HANDLES or hit.handle == "center_normal"
        self._hover_handle = hit.handle
        self._cursor_pos = pos
        self._drag_hud_text = (
            "Normal-Snap Drag" if hit.handle == "center_normal" else f"{hit.handle.upper()} Transform"
        )
        self._request_redraw(canvas)
        return True

    def handle_drag_move(self, canvas: Any, pos: QPointF, mods: Any = None) -> bool:
        """Advance an active 3D gizmo drag, emitting live preview updates."""
        if not self.is_dragging or self._drag_session is None or self._drag_object_id is None:
            return False
        self._cursor_pos = pos
        sess = self._drag_session
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier) if mods is not None else False

        if sess.handle == "center_normal" and self._drag_procedural_target is None:
            hit = pick_vmf_surface_hit_3d(canvas, pos)
            if hit is None:
                return True
            nrm = (float(hit.normal[0]), float(hit.normal[1]), float(hit.normal[2]))
            new_origin = compute_surface_snap_origin(
                (float(hit.x), float(hit.y), float(hit.z)), nrm, classname=self._drag_classname
            )
            new_angles = align_entity_to_surface_normal(
                nrm, classname=self._drag_classname, current_yaw_deg=sess.start_angles[1]
            )
            surf_tag = "Ceiling" if nrm[2] < -0.7 else ("Floor" if nrm[2] > 0.7 else "Wall")
            hud = f"Normal-Snap ({surf_tag}): ({new_angles[0]:.0f}°, {new_angles[1]:.0f}°, {new_angles[2]:.0f}°)"
            self._drag_rotation_delta_deg = 0.0
        else:
            ray = ray_world_from_canvas(canvas, pos, unscale_z=False)
            if ray is None:
                return True
            snap_hu = 16.0 if ctrl else 0.0
            snap_deg = 15.0 if ctrl else 0.0
            new_origin, new_angles, hud = evaluate_gizmo_drag(
                sess, ray[0], ray[1], snap_step_hu=snap_hu, angle_snap_deg=snap_deg
            )
            if sess.handle in ROTATE_RING_HANDLES:
                rdelta = compute_gizmo_ring_delta_deg(sess, ray[0], ray[1], angle_snap_deg=snap_deg)
                self._drag_rotation_delta_deg = float(rdelta) if rdelta is not None else 0.0
            else:
                self._drag_rotation_delta_deg = 0.0

        self._last_transform_rotated = sess.handle in ROTATE_RING_HANDLES or sess.handle == "center_normal"

        self._drag_current_origin = new_origin
        self._drag_current_angles = new_angles
        self._drag_hud_text = hud

        if self._drag_procedural_target is not None:
            self._drag_visual_pivot = preview_procedural_gizmo_drag(
                canvas, self._drag_procedural_target, sess.handle, new_origin, new_angles
            )
        else:
            prev_applied = self._drag_applied_origin or sess.start_origin
            step_delta = (
                float(new_origin[0]) - float(prev_applied[0]),
                float(new_origin[1]) - float(prev_applied[1]),
                float(new_origin[2]) - float(prev_applied[2]),
            )
            self._drag_applied_origin = new_origin
            self._drag_visual_pivot = new_origin
            vt = self._drag_vmf_target
            is_single_ent = (
                vt is None or (not vt.is_multi and vt.primary_ref.kind == "entity")
            )
            if is_single_ent:
                canvas.vmf_entity_transform_preview.emit(self._drag_object_id, new_origin, new_angles, False)
            else:
                canvas._selection_3d.vmf_gizmo_transform_requested.emit(
                    vt.refs, step_delta, new_origin, new_angles, False
                )
        self._request_redraw(canvas)
        return True

    def handle_release(self, canvas: Any) -> bool:
        """Finalize active 3D gizmo drag as 1 single atomic Undo commit."""
        if not self.is_dragging or self._drag_session is None or self._drag_object_id is None:
            return False
        sess = self._drag_session
        oid = self._drag_object_id
        vt = self._drag_vmf_target
        prev_applied = self._drag_applied_origin or sess.start_origin
        proc_target = self._drag_procedural_target
        orig = self._drag_current_origin or sess.start_origin
        ang = self._drag_current_angles or sess.start_angles
        rotated = sess.handle in ROTATE_RING_HANDLES or sess.handle == "center_normal"
        changed = (orig != sess.start_origin) or (ang != sess.start_angles) or (sess.handle == "center_normal")
        step_delta = (
            float(orig[0]) - float(prev_applied[0]),
            float(orig[1]) - float(prev_applied[1]),
            float(orig[2]) - float(prev_applied[2]),
        )
        self._clear_drag_state()
        if proc_target is not None:
            commit_procedural_gizmo_drag(canvas, proc_target, sess.handle, orig, ang)
        elif changed:
            is_single_ent = (
                vt is None or (not vt.is_multi and vt.primary_ref.kind == "entity")
            )
            self._last_transform_rotated = rotated
            try:
                if is_single_ent:
                    canvas.vmf_entity_transform_preview.emit(oid, orig, ang, True)
                else:
                    canvas._selection_3d.vmf_gizmo_transform_requested.emit(
                        vt.refs, step_delta, orig, ang, True
                    )
            finally:
                self._last_transform_rotated = False
        self._request_redraw(canvas)
        return True

    def cancel_drag(self, canvas: Any) -> bool:
        """Cancel active 3D gizmo drag and discard any uncommitted VMF preview without phantom undo."""
        if not self.is_dragging or self._drag_session is None or self._drag_object_id is None:
            return False
        proc_target = self._drag_procedural_target
        self._clear_drag_state()
        if proc_target is not None:
            clear_procedural_gizmo_preview(canvas)
        else:
            bridge = getattr(canvas, "_selection_3d", None)
            if bridge is not None and hasattr(bridge, "vmf_preview_cancelled"):
                bridge.vmf_preview_cancelled.emit()
        self._request_redraw(canvas)
        return True

    def _clear_drag_state(self) -> None:
        self._drag_session = None
        self._drag_object_id = None
        self._drag_classname = ""
        self._drag_vmf_target = None
        self._drag_applied_origin = None
        self._drag_procedural_target = None
        self._drag_current_origin = None
        self._drag_current_angles = None
        self._drag_visual_pivot = None
        self._drag_rotation_delta_deg = 0.0
        self._drag_hud_text = ""
        self._cursor_pos = None

    @staticmethod
    def _request_redraw(canvas: Any) -> None:
        if hasattr(canvas, "_mark_dirty_and_update"):
            canvas._mark_dirty_and_update()
        else:
            canvas.update()

    # ------------------------------------------------------------------ OpenGL 3.3 Rendering

    def _ensure_gl(self, allowed_handles: frozenset[GizmoHandle] | None) -> bool:
        if self._prog is None:
            prog = QOpenGLShaderProgram()
            if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _GIZMO_VERT_SRC):
                return False
            if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _GIZMO_FRAG_SRC):
                return False
            if not prog.link():
                return False
            self._prog = prog

        rot_arc: tuple[GizmoHandle, float, float] | None = None
        if self._drag_session is not None and self._drag_session.handle in ROTATE_RING_HANDLES:
            rot_arc = (
                self._drag_session.handle,
                round(self._drag_session.start_ring_angle_deg, 1),
                round(self._drag_rotation_delta_deg, 1),
            )
        key = (self._mode, self._hover_handle, self.active_handle, self._normal_snap_enabled, allowed_handles, rot_arc)
        if self._mesh_key == key and self._vbo_opaque is not None and self._vbo_trans is not None:
            return True

        op_arr, tr_arr = build_transform_gizmo_vertices(
            mode=self._mode,
            hover_handle=self._hover_handle,
            active_handle=self.active_handle,
            normal_snap_enabled=self._normal_snap_enabled,
            allowed_handles=allowed_handles,
            rotation_arc=rot_arc,
        )
        if self._vbo_opaque is None:
            self._vbo_opaque = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            self._vbo_opaque.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
            if not self._vbo_opaque.create():
                return False
        self._vbo_opaque.bind()
        if op_arr.shape[0] > 0:
            self._vbo_opaque.allocate(op_arr.tobytes(), op_arr.nbytes)
        self._vbo_opaque.release()
        self._opaque_count = int(op_arr.shape[0])

        if self._vbo_trans is None:
            self._vbo_trans = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            self._vbo_trans.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
            if not self._vbo_trans.create():
                return False
        self._vbo_trans.bind()
        if tr_arr.shape[0] > 0:
            self._vbo_trans.allocate(tr_arr.tobytes(), tr_arr.nbytes)
        self._vbo_trans.release()
        self._trans_count = int(tr_arr.shape[0])
        self._mesh_key = key
        return True

    def draw_gl(self, canvas: Any, gl: Any, q_mvp: Any, eye_vec: QVector3D) -> None:
        """Render the studio-shaded 3D Transform Gizmo cleanly on top of world geometry."""
        resolved = self._resolve_full_target(canvas)
        if resolved is None:
            return
        _oid, origin, _angles, _cname, _proc, allowed = resolved
        if not self._ensure_gl(allowed):
            return
        assert self._prog is not None and self._vbo_opaque is not None and self._vbo_trans is not None
        zs = float(canvas.z_scale)
        scale_hu = self._gizmo_scale_for_canvas(canvas, origin)
        pivot = QVector3D(float(origin[0]), float(origin[1]), float(origin[2]) * zs)

        set_dr = getattr(gl, "glDepthRangef", None) or getattr(gl, "glDepthRange", None)
        gl.glEnable(GL_DEPTH_TEST)
        gl.glDisable(GL_CULL_FACE)

        prog = self._prog
        prog.bind()
        prog.setUniformValue("uMVP", q_mvp)
        prog.setUniformValue("uPivot", pivot)
        gl.glUniform1f(prog.uniformLocation("uScale"), float(scale_hu))
        prog.setUniformValue("uEyePos", eye_vec)
        loc_outline_exp = prog.uniformLocation("uOutlineExpand")
        loc_outline_col = prog.uniformLocation("uOutlineColor")

        stride = 10 * 4
        if self._opaque_count > 0:
            self._vbo_opaque.bind()
            prog.enableAttributeArray(0)
            prog.enableAttributeArray(1)
            prog.enableAttributeArray(2)
            prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, stride)
            prog.setAttributeBuffer(1, GL_FLOAT, 12, 3, stride)
            prog.setAttributeBuffer(2, GL_FLOAT, 24, 4, stride)

            # Pass 1: Crisp dark studio silhouette backing strictly behind foreground [0.012..0.022]
            if set_dr is not None:
                set_dr(0.012, 0.022)
            gl.glEnable(GL_BLEND)
            gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            gl.glDepthMask(True)
            gl.glUniform1f(loc_outline_exp, 0.0085)
            gl.glUniform4f(loc_outline_col, 0.04, 0.055, 0.085, 0.84)
            gl.glDrawArrays(GL_TRIANGLES, 0, self._opaque_count)

            # Pass 2: Machined satin-metallic foreground strictly in front [0.0..0.010]
            if set_dr is not None:
                set_dr(0.0, 0.010)
            gl.glDisable(GL_BLEND)
            gl.glDepthMask(True)
            gl.glUniform1f(loc_outline_exp, 0.0)
            gl.glDrawArrays(GL_TRIANGLES, 0, self._opaque_count)

            prog.disableAttributeArray(0)
            prog.disableAttributeArray(1)
            prog.disableAttributeArray(2)
            self._vbo_opaque.release()

        if self._trans_count > 0:
            if set_dr is not None:
                set_dr(0.0, 0.010)
            gl.glUniform1f(loc_outline_exp, 0.0)
            gl.glEnable(GL_BLEND)
            gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            gl.glDepthMask(False)
            self._vbo_trans.bind()
            prog.enableAttributeArray(0)
            prog.enableAttributeArray(1)
            prog.enableAttributeArray(2)
            prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, stride)
            prog.setAttributeBuffer(1, GL_FLOAT, 12, 3, stride)
            prog.setAttributeBuffer(2, GL_FLOAT, 24, 4, stride)
            gl.glDrawArrays(GL_TRIANGLES, 0, self._trans_count)
            prog.disableAttributeArray(0)
            prog.disableAttributeArray(1)
            prog.disableAttributeArray(2)
            self._vbo_trans.release()
            gl.glDepthMask(True)
            gl.glDisable(GL_BLEND)

        prog.release()
        if set_dr is not None:
            set_dr(0.0, 1.0)

    def draw_hud_2d(self, painter: QPainter, canvas: Any) -> None:
        """Render a crisp dark-glass studio transform pill next to the cursor during an active drag."""
        if not self.is_dragging or not self._drag_hud_text or self._cursor_pos is None:
            return
        painter.save()
        font = QFont(painter.font())
        font.setPointSize(8)
        font.setBold(True)
        painter.setFont(font)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(self._drag_hud_text) + 18
        th = fm.height() + 9
        x = min(max(8.0, float(self._cursor_pos.x()) + 16.0), max(8.0, float(canvas.width()) - tw - 8.0))
        y = min(max(8.0, float(self._cursor_pos.y()) - th - 12.0), max(8.0, float(canvas.height()) - th - 8.0))
        rect = QRectF(x, y, tw, th)
        painter.setBrush(QColor(18, 21, 27, 236))
        painter.setPen(QPen(QColor(245, 198, 78, 215), 1.1))
        painter.drawRoundedRect(rect, 4.0, 4.0)
        painter.setPen(QColor(243, 246, 251))
        painter.drawText(rect.adjusted(9, 0, -9, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._drag_hud_text)
        painter.restore()

    def destroy(self) -> None:
        if self._vbo_opaque is not None:
            self._vbo_opaque.destroy()
            self._vbo_opaque = None
        if self._vbo_trans is not None:
            self._vbo_trans.destroy()
            self._vbo_trans = None
        if self._prog is not None:
            self._prog.deleteLater()
            self._prog = None
        self._opaque_count = 0
        self._trans_count = 0
        self._mesh_key = None
        self._clear_drag_state()


__all__ = [
    "TransformGizmo3DController",
    "build_transform_gizmo_vertices",
]
