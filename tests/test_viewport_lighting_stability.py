"""Regression tests for view-independent 3D viewport lighting & spotlight stability.

Guards against two visual regressions:
1. OpenGL ``glFrontFace(GL_CW)`` leaking out of ``draw_mdl_prop_groups_3d`` whenever a
   ``GL_CW`` StudioMDL submesh is followed by a ``cull_front_face == 0`` (alpha-tested
   foliage / ``$nocull`` / mixed-winding) submesh, which inverted ``gl_FrontFacing``
   and turned sunlight & overhead spotlights off across CCW VMF terrain on the next frame.
2. Frustum-unaware Top-64 ``AccentLights3DState`` budgeting dropping visible spotlights in
   front of the camera whenever ``> 64`` lights exist behind the camera or props & VMF
   terrain disagree on ``focus_xyz``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from PySide6.QtGui import QMatrix4x4, QVector3D

from core.accent_lights import StaticAccentLight
from ui.accent_lights_3d import AccentLights3DState, MAX_GL_ACCENT_LIGHTS
from ui.camera_3d import OrbitFlyCamera
from ui.gl_program_cache import GL_CCW, GL_CULL_FACE, GL_CW, extract_frustum_planes
from ui.gl_scene_3d import GLPropModel, GLPropSubmesh
from ui.viewport_3d_gl_passes import draw_mdl_prop_groups_3d
from ui.viewport_3d_vmf_mesh import draw_vmf_material_batches_3d


class _RecordingGL:
    """Minimal pure-Python OpenGL recorder for verifying GL state restoration without a GPU."""

    def __init__(self) -> None:
        self.cull_enabled = False
        self.front_face = GL_CCW
        self.front_face_history: list[int] = []
        self.draw_front_faces: list[tuple[bool, int]] = []

    def glEnable(self, cap: int) -> None:
        if cap == GL_CULL_FACE:
            self.cull_enabled = True

    def glDisable(self, cap: int) -> None:
        if cap == GL_CULL_FACE:
            self.cull_enabled = False

    def glCullFace(self, _mode: int) -> None:
        pass

    def glFrontFace(self, mode: int) -> None:
        self.front_face = int(mode)
        self.front_face_history.append(int(mode))

    def glBlendFunc(self, *_a) -> None:
        pass

    def glDepthMask(self, *_a) -> None:
        pass

    def glUniform1i(self, *_a) -> None:
        pass

    def glUniform1f(self, *_a) -> None:
        pass

    def glUniform2f(self, *_a) -> None:
        pass

    def glUniform3f(self, *_a) -> None:
        pass

    def glUniform4f(self, *_a) -> None:
        pass

    def glDrawElements(self, *_a) -> None:
        self.draw_front_faces.append((self.cull_enabled, self.front_face))

    def glDrawArrays(self, *_a) -> None:
        self.draw_front_faces.append((self.cull_enabled, self.front_face))


class _FakeProgram:
    def programId(self) -> int:
        return 0

    def bind(self) -> None:
        pass

    def release(self) -> None:
        pass

    def uniformLocation(self, _name: str) -> int:
        return 1

    def attributeLocation(self, _name: str) -> int:
        return 0

    def setUniformValue(self, *_a) -> None:
        pass

    def enableAttributeArray(self, *_a) -> None:
        pass

    def disableAttributeArray(self, *_a) -> None:
        pass

    def setAttributeBuffer(self, *_a) -> None:
        pass


class _FakeBuffer:
    def bind(self) -> None:
        pass

    def release(self) -> None:
        pass


def _make_prop_canvas(submeshes: tuple[GLPropSubmesh, ...], accent_calls: list[dict]) -> tuple[SimpleNamespace, dict]:
    model = GLPropModel(
        model_path="models/test/mixed_prop.mdl",
        submeshes=submeshes,
        bounds_min=(-64.0, -64.0, 0.0),
        bounds_max=(64.0, 64.0, 128.0),
    )
    inst = SimpleNamespace(
        x=0.0,
        y=0.0,
        z=0.0,
        pitch_degrees=0.0,
        yaw_degrees=0.0,
        roll_degrees=0.0,
        scale=1.0,
        skin=0,
    )
    inst_cache = SimpleNamespace(
        get_skin_buckets=lambda _slot, _mp, insts: {0: list(insts)},
        get_skin_world_bounds=lambda *_a: ((-64.0, -64.0, 0.0), (64.0, 64.0, 128.0)),
        get_or_upload=lambda *_a: None,
    )
    prop_cache = SimpleNamespace(
        get_or_upload=lambda _mp, _lib, skin=0: model,
        get_cached_by_scope=lambda _mp, scope="", skin=0: model,
    )
    accent = SimpleNamespace(
        upload_uniforms=lambda _gl, _prog, **kw: accent_calls.append(dict(kw)),
    )
    shadow_map = SimpleNamespace(
        available=False,
        light_mvp=np.eye(4, dtype=np.float32),
        texel_size=1.0 / 2048.0,
        bind_texture=lambda *_a: True,
        release_texture=lambda *_a: None,
    )
    canvas = SimpleNamespace(
        _prop_prog=_FakeProgram(),
        _vmf_mat_prog=_FakeProgram(),
        _prog_cache=None,
        resolved_graphics_profile=None,
        z_scale=1.0,
        _world_size_hu=(24576.0, 24576.0),
        _gpu_sun_rgb=(0.8, 0.85, 0.98),
        _gpu_sun_gain=1.15,
        _gpu_ambient_rgb=(0.28, 0.41, 0.61),
        _gpu_ambient_gain=0.78,
        _accent_lights=accent,
        _fog_color2=(0.06, 0.13, 0.20),
        _fog_dir=(0.31, 0.95, 0.0),
        _fog_max_density=0.86,
        show_fog=True,
        show_wireframe=False,
        _gpu_light_tex=None,
        _scene_backend=object(),
        show_shadows=False,
        _shadow_map=shadow_map,
        camera=SimpleNamespace(target_x=12000.0, target_y=10000.0, target_z=-10000.0),
        _prop_instance_cache=inst_cache,
        _prop_cache=prop_cache,
        _get_model_library=lambda: SimpleNamespace(scope_id="test"),
        _active_prop_scope=lambda: "test",
        effective_cutaway_z=lambda: None,
        _vmf_gl_batches=[],
        _structure_gl_batches=[],
    )
    return canvas, {model.model_path: [inst]}


def test_draw_mdl_prop_groups_always_restores_gl_front_face_ccw_after_cw_then_nocull(monkeypatch) -> None:
    """A GL_CW prop followed by a no-cull/foliage submesh must never leak GL_CW into the next frame."""
    import ui.viewport_3d_gl_passes as gl_passes

    monkeypatch.setattr(gl_passes, "bind_prop_submesh_vao", lambda *_a, **_k: None)

    sub_cw_solid = GLPropSubmesh(
        vbo=_FakeBuffer(),
        ibo=_FakeBuffer(),
        index_count=36,
        texture=None,
        alpha_test=False,
        no_cull=False,
        tint_rgb=(1.0, 1.0, 1.0),
        cull_front_face=GL_CW,
        front_face=GL_CW,
    )
    sub_cw_foliage = GLPropSubmesh(
        vbo=_FakeBuffer(),
        ibo=_FakeBuffer(),
        index_count=24,
        texture=None,
        alpha_test=True,
        no_cull=True,
        tint_rgb=(1.0, 1.0, 1.0),
        cull_front_face=0,
        front_face=GL_CW,
    )
    sub_mixed_barrier = GLPropSubmesh(
        vbo=_FakeBuffer(),
        ibo=_FakeBuffer(),
        index_count=24,
        texture=None,
        alpha_test=False,
        no_cull=False,
        tint_rgb=(1.0, 1.0, 1.0),
        cull_front_face=0,
        front_face=GL_CCW,
    )

    # Case 1: GL_CW solid -> GL_CW foliage (last drawn submesh has cull_front_face == 0!)
    accent_calls: list[dict] = []
    canvas, groups = _make_prop_canvas((sub_cw_solid, sub_cw_foliage), accent_calls)
    gl = _RecordingGL()
    # Simulate dirty incoming state from an earlier pass
    gl.front_face = GL_CW
    drew = draw_mdl_prop_groups_3d(
        canvas,
        gl,
        groups,
        QMatrix4x4(),
        QVector3D(0.28, 0.85, 0.44),
        QVector3D(7400.0, -3500.0, 5700.0),
        QVector3D(0.11, 0.20, 0.29),
        1600.0,
        24000.0,
    )
    assert drew is True
    assert gl.draw_front_faces == [(True, GL_CW), (False, GL_CW)]
    assert gl.cull_enabled is False
    assert gl.front_face == GL_CCW

    # Case 2: GL_CW solid -> mixed barrier (cull=0, front_face=GL_CCW)
    gl2 = _RecordingGL()
    canvas2, groups2 = _make_prop_canvas((sub_cw_solid, sub_mixed_barrier), [])
    draw_mdl_prop_groups_3d(
        canvas2,
        gl2,
        groups2,
        QMatrix4x4(),
        QVector3D(0.28, 0.85, 0.44),
        QVector3D(7400.0, -3500.0, 5700.0),
        QVector3D(0.11, 0.20, 0.29),
        1600.0,
        24000.0,
    )
    assert gl2.draw_front_faces == [(True, GL_CW), (False, GL_CCW)]
    assert gl2.cull_enabled is False
    assert gl2.front_face == GL_CCW

    # Case 3: Ghost / cutaway pass (allow_cull=False) still uses submesh front_face and restores GL_CCW
    gl3 = _RecordingGL()
    draw_mdl_prop_groups_3d(
        canvas,
        gl3,
        groups,
        QMatrix4x4(),
        QVector3D(0.28, 0.85, 0.44),
        QVector3D(7400.0, -3500.0, 5700.0),
        QVector3D(0.11, 0.20, 0.29),
        1600.0,
        24000.0,
        ghost_alpha=0.5,
    )
    assert gl3.draw_front_faces == [(False, GL_CW), (False, GL_CW)]
    assert gl3.cull_enabled is False
    assert gl3.front_face == GL_CCW


def test_accent_lights_frustum_prioritization_prevents_visible_spotlight_popping() -> None:
    """When > 64 lights exist, in-frustum lights in front of the camera beat closer lights behind it."""
    lights: list[StaticAccentLight] = []
    # 50 lights clustered behind the camera in East base (x = +7800..+9400)
    for i in range(50):
        lights.append(
            StaticAccentLight(
                light_id=f"east_behind_{i:02d}",
                x=7800.0 + (i % 5) * 320.0,
                y=-1200.0 + (i // 5) * 260.0,
                z=1920.0,
                pitch_degrees=-90.0,
                yaw_degrees=0.0,
                dir_xyz=(0.0, 0.0, -1.0),
                color_rgb=(255, 224, 172),
                intensity=420,
                inner_cone=32.0,
                outer_cone=62.0,
                fifty_percent_distance=420.0,
                zero_percent_distance=1100.0,
                light_kind="light_spot",
            )
        )
    # 30 lights in the center/west valley IN FRONT of the camera (x = -4500..+2000)
    for i in range(30):
        lights.append(
            StaticAccentLight(
                light_id=f"front_visible_{i:02d}",
                x=1500.0 - (i % 6) * 1100.0,
                y=-1200.0 + (i // 6) * 580.0,
                z=1950.0,
                pitch_degrees=-90.0,
                yaw_degrees=0.0,
                dir_xyz=(0.0, 0.0, -1.0),
                color_rgb=(255, 210, 150),
                intensity=420,
                inner_cone=32.0,
                outer_cone=62.0,
                fifty_percent_distance=420.0,
                zero_percent_distance=1100.0,
                light_kind="light_spot",
            )
        )
    # 20 more off-screen lights far to the North/South (total 100 > 64)
    for i in range(20):
        lights.append(
            StaticAccentLight(
                light_id=f"far_flank_{i:02d}",
                x=6000.0,
                y=8500.0 if i < 10 else -8500.0,
                z=1920.0,
                pitch_degrees=-90.0,
                yaw_degrees=0.0,
                dir_xyz=(0.0, 0.0, -1.0),
                color_rgb=(255, 210, 150),
                intensity=360,
                inner_cone=32.0,
                outer_cone=62.0,
                fifty_percent_distance=420.0,
                zero_percent_distance=900.0,
                light_kind="light_spot",
            )
        )

    state = AccentLights3DState()
    state.set_live_lights(lights, priority_ids=("far_flank_00",))

    # Camera standing on +X (East) looking West toward center (x=0)
    cam = OrbitFlyCamera()
    cam.target_x, cam.target_y, cam.target_z = 0.0, 0.0, 1900.0
    cam.distance_hu, cam.yaw_deg, cam.pitch_deg = 7200.0, 90.0, 22.0
    eye = cam.eye()
    if eye[0] < 0.0:
        cam.yaw_deg = -90.0
        eye = cam.eye()
    assert eye[0] > 5000.0
    mvp = cam.mvp_matrix(16.0 / 9.0)
    planes = extract_frustum_planes(mvp)
    eye_xyz = (float(eye[0]), float(eye[1]), float(eye[2]))

    # Without frustum planes, the 50 behind-the-camera East lights starve the visible front lights!
    no_frustum = {lt.light_id for lt in state.select_budgeted_lights(focus_xyz=eye_xyz)}
    front_ids = {lt.light_id for lt in lights if lt.light_id.startswith("front_visible_")}
    assert len(front_ids - no_frustum) >= 10

    # With frustum planes, ALL in-frustum front lights AND priority selected lights stay lit!
    with_frustum = state.select_budgeted_lights(focus_xyz=eye_xyz, frustum_planes=planes)
    assert len(with_frustum) == MAX_GL_ACCENT_LIGHTS
    with_frustum_ids = {lt.light_id for lt in with_frustum}
    assert "far_flank_00" in with_frustum_ids
    assert front_ids.issubset(with_frustum_ids)


def test_vmf_batches_and_mdl_props_upload_identical_accent_light_focus_and_frustum(monkeypatch) -> None:
    """VMF terrain and StudioMDL props must pass the same eye focus & frustum planes to accent lights."""
    import ui.viewport_3d_gl_passes as gl_passes
    import ui.viewport_3d_vmf_mesh as vmf_mesh

    monkeypatch.setattr(gl_passes, "bind_prop_submesh_vao", lambda *_a, **_k: None)
    monkeypatch.setattr(vmf_mesh, "bind_vmf_batch_vao", lambda *_a, **_k: None)

    accent_calls: list[dict] = []
    sub = GLPropSubmesh(
        vbo=_FakeBuffer(),
        ibo=_FakeBuffer(),
        index_count=12,
        texture=None,
        alpha_test=False,
        no_cull=False,
        tint_rgb=(1.0, 1.0, 1.0),
        cull_front_face=GL_CW,
        front_face=GL_CW,
    )
    canvas, groups = _make_prop_canvas((sub,), accent_calls)
    batch = SimpleNamespace(
        vertex_count=3,
        bounds_min=(-64.0, -64.0, 0.0),
        bounds_max=(64.0, 64.0, 64.0),
        tex0=None,
        tex1=None,
        tex0_inv_size=(1.0 / 512.0, 1.0 / 512.0),
        tex1_inv_size=(1.0 / 512.0, 1.0 / 512.0),
        scale0=1.0,
        scale1=1.0,
        seamless_scale=0.0,
        tint_rgb=(1.0, 1.0, 1.0),
        vbo=_FakeBuffer(),
    )
    canvas._vmf_gl_batches = [batch]

    eye_vec = QVector3D(7406.0, -3526.0, 5702.0)
    planes = ((1.0, 0.0, 0.0, 10000.0),)
    gl = _RecordingGL()
    draw_vmf_material_batches_3d(
        canvas,
        gl,
        q_mvp=QMatrix4x4(),
        sun_vec=QVector3D(0.28, 0.85, 0.44),
        eye_vec=eye_vec,
        fog_vec=QVector3D(0.11, 0.20, 0.29),
        fog2_vec=QVector3D(0.06, 0.13, 0.20),
        fog_dir_vec=QVector3D(0.31, 0.95, 0.0),
        fog_max_d=0.86,
        dyn_fog_start=1600.0,
        dyn_fog_end=24000.0,
        shadows_on=False,
        q_light_mvp=QMatrix4x4(),
        shadow_texel=1.0 / 2048.0,
        frustum_planes=planes,
    )
    draw_mdl_prop_groups_3d(
        canvas,
        gl,
        groups,
        QMatrix4x4(),
        QVector3D(0.28, 0.85, 0.44),
        eye_vec,
        QVector3D(0.11, 0.20, 0.29),
        1600.0,
        24000.0,
        frustum_planes=planes,
    )
    assert len(accent_calls) == 2
    assert accent_calls[0]["focus_xyz"] == accent_calls[1]["focus_xyz"] == (7406.0, -3526.0, 5702.0)
    assert accent_calls[0]["frustum_planes"] == accent_calls[1]["frustum_planes"] == planes
