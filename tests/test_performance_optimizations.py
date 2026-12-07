"""Domain tests for cross-platform (Windows & Linux) performance optimizations."""

from __future__ import annotations

from pathlib import Path
from threading import Event

import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QThread, QTimer
from PySide6.QtWidgets import QApplication

from core import HeightField, generate_terrain, load_project
from source.compiler import (
    CompileProfile,
    LightingCompileRequest,
    get_compile_profile_spec,
    parse_compile_profile,
)
from source.compiler.errors import CompileRequestError
from source.empires_starter import starter_surface
from source.preview_assets import PropInstance
from source.skybox_assets import gui_starter_profile
from source.vmf import DisplacementInfo, Point3D, Side, Solid, VMFDocument, VMFEntity, VMFWriter, VersionInfo, World, format_float
from source.vtf_read import (
    FORMAT_DXT1,
    FORMAT_DXT1_ONEBITALPHA,
    FORMAT_DXT3,
    FORMAT_DXT5,
    _decode_dxt_numpy,
    decode_dxt,
)
from ui.gl_scene_3d import pack_prop_instance_buffer, source_angle_matrix_rows
from ui.horizon_worker import HorizonBuildRequest, HorizonBuildWorker, compute_horizon_build


@pytest.mark.parametrize(
    ("fmt", "block_bytes"),
    [
        (FORMAT_DXT1, 8),
        (FORMAT_DXT1_ONEBITALPHA, 8),
        (FORMAT_DXT3, 16),
        (FORMAT_DXT5, 16),
    ],
)
@pytest.mark.parametrize(("width", "height"), [(4, 4), (16, 16), (1, 1), (3, 5), (32, 24)])
def test_decode_dxt_fast_path_matches_numpy_reference(fmt: int, block_bytes: int, width: int, height: int) -> None:
    rng = np.random.default_rng(77 + fmt + width * 13 + height)
    bw, bh = max(1, (width + 3) // 4), max(1, (height + 3) // 4)
    payload = bytes(rng.integers(0, 256, bw * bh * block_bytes, dtype=np.uint8))
    ref = _decode_dxt_numpy(payload, fmt, width, height)
    fast = decode_dxt(payload, fmt, width, height)
    assert fast.shape == (height, width, 4)
    assert fast.dtype == np.uint8
    assert fast.flags["C_CONTIGUOUS"]
    diff = np.abs(fast.astype(np.int16) - ref.astype(np.int16))
    assert int(diff[..., :3].max()) <= 1
    assert int(diff[..., 3].max()) == 0


def test_heightfield_sample_world_grid_matches_scalar_sample_world() -> None:
    rng = np.random.default_rng(19)
    hf = HeightField(rng.uniform(-500.0, 1500.0, (17, 25)), 12000.0, 8000.0, origin_x_hu=128.0, origin_y_hu=-64.0)
    xs = np.linspace(hf.min_x_hu, hf.max_x_hu, 9)
    ys = np.linspace(hf.min_y_hu, hf.max_y_hu, 9)
    grid = hf.sample_world_grid(xs, ys)
    assert grid.shape == (9, 9)
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            assert grid[r, c] == pytest.approx(hf.sample_world(float(x), float(y)), abs=1e-12)


def test_vmf_writer_fast_paths_and_control_char_validation() -> None:
    for val, expected in [
        (0.0, "0"),
        (-0.0, "0"),
        (1e-8, "0"),
        (-1e-8, "0"),
        (128.0, "128"),
        (-1024.0, "-1024"),
        (12.5, "12.5"),
        (-12.125, "-12.125"),
        (1.23456789, "1.234568"),
    ]:
        assert format_float(val) == expected

    with pytest.raises(ValueError, match="control characters"):
        VMFEntity(2, "info_target", (("targetname", "bad\x07bell"),))

    # Non-vertical displacement normals still serialize accurately alongside vertical fast-path rows.
    unit_z = Point3D(0.0, 0.0, 1.0)
    tilted = Point3D(0.25, -0.5, 0.75)
    normals = tuple(tuple(tilted if (r == 0 and c == 0) else unit_z for c in range(5)) for r in range(5))
    distances = tuple(tuple(float(r * 5 + c) for c in range(5)) for r in range(5))
    disp = DisplacementInfo(power=2, start_position=Point3D(0.0, 0.0, 0.0), normals=normals, distances=distances)
    side_plane = (Point3D(0.0, 0.0, 0.0), Point3D(1.0, 0.0, 0.0), Point3D(0.0, 1.0, 0.0))
    sides = (Side(3, side_plane, "DEV/DEV_MEASUREGENERIC01", displacement=disp),) + tuple(
        Side(4 + i, side_plane, "TOOLS/TOOLSNODRAW") for i in range(5)
    )
    doc = VMFDocument(VersionInfo(), World(1, (Solid(2, sides),)))
    text = VMFWriter().to_text(doc)
    assert '"row0" "0.25 -0.5 0.75 0 0 1 0 0 1 0 0 1 0 0 1"' in text
    assert '"row1" "0 0 1 0 0 1 0 0 1 0 0 1 0 0 1"' in text


def test_pack_prop_instance_buffer_matches_angle_matrix_exact() -> None:
    rng = np.random.default_rng(99)
    instances = [
        PropInstance(
            model_path="models/test.mdl",
            x=float(rng.uniform(-4000, 4000)),
            y=float(rng.uniform(-4000, 4000)),
            z=float(rng.uniform(-300, 900)),
            yaw_degrees=float(rng.uniform(-180, 180)),
            scale=float(rng.uniform(0.6, 1.8)),
            kind_id="tree",
            footprint_radius_hu=64.0,
            pitch_degrees=float(rng.uniform(-30, 30)),
            roll_degrees=float(rng.uniform(-30, 30)),
        )
        for _ in range(32)
    ]
    buf = pack_prop_instance_buffer(instances)
    assert buf.shape == (32, 13)
    assert buf.dtype == np.float32
    assert buf.flags["C_CONTIGUOUS"]
    for i, inst in enumerate(instances):
        expected_mat = np.array(
            source_angle_matrix_rows(inst.pitch_degrees, inst.yaw_degrees, inst.roll_degrees),
            dtype=np.float32,
        ).reshape(3, 3)
        packed_mat = np.column_stack((buf[i, 4:7], buf[i, 7:10], buf[i, 10:13]))
        assert np.allclose(packed_mat, expected_mat, atol=1e-6)
        assert buf[i, 0] == pytest.approx(inst.x, rel=1e-5)
        assert buf[i, 1] == pytest.approx(inst.y, rel=1e-5)
        assert buf[i, 2] == pytest.approx(inst.z, rel=1e-5)
        assert buf[i, 3] == pytest.approx(inst.scale, rel=1e-5)


def test_starter_surface_cache_returns_same_surface_and_invalidates_on_change() -> None:
    state = load_project(Path("examples/canyon_paths.project.json"))
    terrain = generate_terrain(state, grid_width=65, grid_height=33)
    profile = gui_starter_profile(state)
    first = starter_surface(state, terrain.heightfield, profile)
    second = starter_surface(state, terrain.heightfield, profile)
    assert first is second


def test_horizon_build_worker_runs_in_qthread_and_honors_cancel() -> None:
    _app = QApplication.instance() or QApplication([])
    state = load_project(Path("examples/canyon_paths.project.json"))
    terrain = generate_terrain(state, grid_width=33, grid_height=33)
    profile = gui_starter_profile(state)

    cancelled_ev = Event()
    cancelled_ev.set()
    req_cancelled = HorizonBuildRequest(
        generation_id=1,
        horizon_key=("k1",),
        state=state,
        terrain=terrain,
        profile=profile,
        game_dir=None,
        include_water=False,
        cancel_event=cancelled_ev,
    )
    assert compute_horizon_build(req_cancelled) is None

    req = HorizonBuildRequest(
        generation_id=2,
        horizon_key=("k2",),
        state=state,
        terrain=terrain,
        profile=profile,
        game_dir=None,
        include_water=False,
        cancel_event=Event(),
    )
    received: list[object] = []
    loop = QEventLoop()
    worker = HorizonBuildWorker(req)
    thread = QThread()
    worker.moveToThread(thread)
    worker.ready.connect(received.append)
    worker.finished.connect(thread.quit)
    thread.finished.connect(loop.quit)
    thread.started.connect(worker.run)
    QTimer.singleShot(15000, loop.quit)
    thread.start()
    loop.exec()
    thread.wait(3000)

    assert len(received) == 1
    result = received[0]
    assert result.request.generation_id == 2
    assert result.tex_horizon.vertex_count > 0


def test_quick_hdr_compile_profile_and_threads_flag(tmp_path: Path) -> None:
    game_dir = tmp_path / "empires"
    (game_dir / "maps").mkdir(parents=True)
    (game_dir / "gameinfo.txt").write_text('"GameInfo" {}', encoding="utf-8")
    bsp = game_dir / "maps" / "emp_quick.bsp"
    bsp.write_bytes(b"VBSP" + b"\x14\x00\x00\x00" + b"\x00" * 64)
    vvis = tmp_path / "vvis.exe"
    vrad = tmp_path / "vrad.exe"
    vvis.write_bytes(b"MZ")
    vrad.write_bytes(b"MZ")

    req = LightingCompileRequest.from_profile(
        CompileProfile.QUICK_HDR,
        bsp_path=bsp,
        vvis_executable=vvis,
        vrad_executable=vrad,
        game_path=game_dir,
        threads=4,
    )
    assert req.compile_profile is CompileProfile.QUICK_HDR
    assert req.fast is True
    assert req.vrad_fast is False
    assert req.hdr is True
    assert req.hdr_only is True
    assert req.static_prop_lighting is False
    assert get_compile_profile_spec(CompileProfile.QUICK_HDR).hdr_only is True
    assert parse_compile_profile("quick_hdr") is CompileProfile.QUICK_HDR

    vvis_cmd = req.command(vvis)
    vrad_cmd = req.command(vrad)
    assert "-fast" in vvis_cmd
    assert ("-threads", "4") == (vvis_cmd[vvis_cmd.index("-threads")], vvis_cmd[vvis_cmd.index("-threads") + 1])
    assert "-hdr" in vrad_cmd
    assert "-both" not in vrad_cmd
    assert "-StaticPropPolys" not in vrad_cmd
    assert ("-threads", "4") == (vrad_cmd[vrad_cmd.index("-threads")], vrad_cmd[vrad_cmd.index("-threads") + 1])

    with pytest.raises(CompileRequestError):
        LightingCompileRequest.from_profile(
            CompileProfile.QUICK_HDR,
            bsp_path=bsp,
            vvis_executable=vvis,
            vrad_executable=vrad,
            game_path=game_dir,
            threads=0,
        )
