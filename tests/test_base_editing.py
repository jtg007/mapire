"""Domain tests for AP 10 — Base editing, terrain-adaptive auto heights, double-ring handles, and RemoveBase (2D & 3D)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from core import (
    Base,
    BuildPlot,
    Faction,
    Junction,
    PadRingRadii,
    Point2D,
    ProjectState,
    RemoveBase,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    StateValidationError,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    UpdateBase,
    UpdateResource,
    deserialize_project,
    ensure_valid,
    generate_terrain,
    harmonic_pad_smoothing_radius_hu,
    pad_ring_radii_for_state,
    serialize_project,
    style_pad_reach_params,
)
from core.navigation import build_graph
from core.terrain.heightfield import GridSampling


def _isolated_bases_state(
    *,
    style: TerrainStyle = TerrainStyle.HIGHLANDS,
    seed: int = 17,
    be_xy: tuple[float, float] = (-3200.0, 2200.0),
    nf_xy: tuple[float, float] = (3200.0, -2200.0),
    be_offset: float = 0.0,
    nf_offset: float = 0.0,
    auto_height: bool = True,
    symmetry_mode: SymmetryMode = SymmetryMode.POINT_180,
    include_plot: bool = False,
) -> ProjectState:
    plots = (
        (BuildPlot("plot-be", be_xy[0] + 640.0, be_xy[1], radius_hu=768.0, faction=Faction.BE),)
        if include_plot
        else ()
    )
    return ensure_valid(
        ProjectState(
            map_name="base_editing_test",
            map_width_hu=12288.0,
            map_height_hu=12288.0,
            seed=seed,
            be_base=Base(Faction.BE, be_xy[0], be_xy[1], base_height=be_offset, auto_height=auto_height),
            nf_base=Base(Faction.NF, nf_xy[0], nf_xy[1], base_height=nf_offset, auto_height=auto_height),
            build_plots=plots,
            symmetry_mode=symmetry_mode,
            terrain_settings=TerrainSettings(
                style=style,
                terrain_height_hu=1400.0,
                base_pad_radius_hu=1536.0,
            ),
        )
    )


def _ring_max_slope_deg(terrain, cx: float, cy: float, r_inner: float, r_outer: float) -> float:
    hf = terrain.heightfield
    h = hf.values
    rows, cols = h.shape
    sx = hf.world_width_hu / max(cols - 1, 1)
    sy = hf.world_height_hu / max(rows - 1, 1)
    gy, gx = np.gradient(h, sy, sx)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    xs = np.linspace(-hf.world_width_hu * 0.5, hf.world_width_hu * 0.5, cols)
    ys = np.linspace(-hf.world_height_hu * 0.5, hf.world_height_hu * 0.5, rows)
    xx, yy = np.meshgrid(xs, ys)
    dist = np.hypot(xx - cx, yy - cy)
    ring = (dist >= r_inner) & (dist <= r_outer)
    assert bool(ring.any())
    return float(np.percentile(slope[ring], 95))


def test_ap10a_auto_base_height_adapts_across_seeds_with_symmetry_averaging_and_no_craters() -> None:
    """Isolated auto bases track raw terrain dynamically across seeds, average NF/BE under symmetry, and stay gentle."""

    for style in (TerrainStyle.HIGHLANDS, TerrainStyle.CANYON, TerrainStyle.MESA):
        z_by_seed: list[float] = []
        for seed in (11, 73, 219):
            sym_state = _isolated_bases_state(
                style=style,
                seed=seed,
                be_xy=(-3400.0, 2400.0),
                nf_xy=(3400.0, -2400.0),
                symmetry_mode=SymmetryMode.POINT_180,
                include_plot=True,
            )
            no_base = replace(sym_state, be_base=None, nf_base=None, build_plots=())
            raw_t = generate_terrain(no_base, sampling=GridSampling(65, 65))
            sym_t = generate_terrain(sym_state, sampling=GridSampling(65, 65))

            raw_be = float(raw_t.heightfield.sample_world(-3400.0, 2400.0))
            raw_nf = float(raw_t.heightfield.sample_world(3400.0, -2400.0))
            z_be = float(sym_t.heightfield.sample_world(-3400.0, 2400.0))
            z_nf = float(sym_t.heightfield.sample_world(3400.0, -2400.0))

            # Active symmetry averages NF/BE base heights identically and tracks raw terrain (no crater/tower).
            assert z_be == pytest.approx(z_nf, abs=12.0)
            expected_mid = 0.5 * (raw_be + raw_nf)
            assert abs(z_be - expected_mid) < 180.0, f"{style} seed={seed}: base diverged from raw terrain"

            # Overlapping BuildPlot inherits the resolved adaptive base height instead of cutting a Z=0 hole.
            z_plot = float(sym_t.heightfield.sample_world(-3400.0 + 640.0, 2400.0))
            assert z_plot == pytest.approx(z_be, abs=24.0)

            # Soft slope transition around isolated base: never steeper than the surrounding natural terrain
            # (and dramatically gentler than old fixed-valley crater walls on Highlands/Canyon).
            raw_p95 = _ring_max_slope_deg(raw_t, -3400.0, 2400.0, 1536.0, 2600.0)
            auto_p95 = _ring_max_slope_deg(sym_t, -3400.0, 2400.0, 1536.0, 2600.0)
            assert auto_p95 <= max(raw_p95 + 6.0, 28.0), (
                f"{style} seed={seed}: isolated base outer slope p95 ({auto_p95:.1f} deg) "
                f"exceeded raw terrain ({raw_p95:.1f} deg)"
            )
            if style in (TerrainStyle.HIGHLANDS, TerrainStyle.CANYON):
                fixed_state = replace(
                    sym_state,
                    be_base=replace(sym_state.be_base, auto_height=False),
                    nf_base=replace(sym_state.nf_base, auto_height=False),
                )
                fixed_t = generate_terrain(fixed_state, sampling=GridSampling(65, 65))
                fixed_p95 = _ring_max_slope_deg(fixed_t, -3400.0, 2400.0, 1536.0, 2600.0)
                assert auto_p95 < fixed_p95 - 15.0
            z_by_seed.append(z_be)

        # Manual height offset shifts the adaptive reference cleanly and round-trips through JSON.
        offset_state = _isolated_bases_state(
            style=style,
            seed=11,
            be_offset=192.0,
            nf_offset=192.0,
            symmetry_mode=SymmetryMode.POINT_180,
        )
        restored = deserialize_project(serialize_project(offset_state))
        assert restored.be_base is not None and restored.be_base.auto_height is True
        assert restored.be_base.base_height == pytest.approx(192.0)
        base_t = generate_terrain(_isolated_bases_state(style=style, seed=11), sampling=GridSampling(65, 65))
        off_t = generate_terrain(restored, sampling=GridSampling(65, 65))
        delta_be = float(off_t.heightfield.sample_world(-3200.0, 2200.0)) - float(
            base_t.heightfield.sample_world(-3200.0, 2200.0)
        )
        assert delta_be == pytest.approx(192.0, abs=16.0)
        assert len(z_by_seed) == 3


def test_ap10a_asymmetric_coast_and_islands_bases_stay_dry_without_crater_cap() -> None:
    """Asymmetric isolated bases on Coast/Islands stay dry and adapt independently when SymmetryMode.OFF."""

    coast_state = _isolated_bases_state(
        style=TerrainStyle.COAST,
        seed=29,
        be_xy=(-3600.0, 3600.0),   # inland highlands
        nf_xy=(3600.0, -1200.0),   # coastal lowlands
        symmetry_mode=SymmetryMode.OFF,
    )
    coast_t = generate_terrain(coast_state, sampling=GridSampling(65, 65))
    assert coast_t.water_level_hu is not None
    z_inland = float(coast_t.heightfield.sample_world(-3600.0, 3600.0))
    z_shore = float(coast_t.heightfield.sample_world(3600.0, -1200.0))
    assert z_shore >= coast_t.water_level_hu + 80.0
    assert z_inland > z_shore + 120.0  # independent inland elevation, not crater-capped or forced-averaged

    islands_state = _isolated_bases_state(
        style=TerrainStyle.ISLANDS,
        seed=29,
        be_xy=(-3400.0, 1800.0),
        nf_xy=(3400.0, -1800.0),
        symmetry_mode=SymmetryMode.POINT_180,
    )
    islands_t = generate_terrain(islands_state, sampling=GridSampling(65, 65))
    assert islands_t.water_level_hu is not None
    z_be_i = float(islands_t.heightfield.sample_world(-3400.0, 1800.0))
    z_nf_i = float(islands_t.heightfield.sample_world(3400.0, -1800.0))
    assert z_be_i >= islands_t.water_level_hu + 80.0
    assert z_be_i == pytest.approx(z_nf_i, abs=12.0)


def test_ap10c_remove_base_command_cascade_undo_and_single_base_safety() -> None:
    """RemoveBase supports cascade_routes, single-step Undo/Redo, and 1-base/0-base terrain & navigation safety."""

    from ui.project_controller import ProjectController
    from ui.tools import Selection

    be = Base(Faction.BE, -3200.0, 0.0, base_height=64.0, auto_height=True)
    nf = Base(Faction.NF, 3200.0, 0.0, base_height=64.0, auto_height=True)
    res = Resource("res-mid", 0.0, 0.0)
    r_be = Route(
        "route-be",
        RouteType.MAIN,
        (Point2D(-3200.0, 0.0), Point2D(0.0, 0.0)),
        1024.0,
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.resource("res-mid"),
    )
    r_nf = Route(
        "route-nf",
        RouteType.MAIN,
        (Point2D(0.0, 0.0), Point2D(3200.0, 0.0)),
        1024.0,
        RouteEndpoint.resource("res-mid"),
        RouteEndpoint.base(Faction.NF),
    )
    state = ensure_valid(
        ProjectState(
            map_name="remove_base_test",
            map_width_hu=10240.0,
            map_height_hu=8192.0,
            seed=7,
            be_base=be,
            nf_base=nf,
            resources=(res,),
            routes=(r_be, r_nf),
            terrain_settings=TerrainSettings(style=TerrainStyle.HIGHLANDS, terrain_height_hu=1024.0),
        )
    )

    # Without cascade_routes, attached route raises base_in_use.
    with pytest.raises(StateValidationError) as exc:
        RemoveBase(Faction.BE, cascade_routes=False).apply(state)
    assert any(issue.code == "base_in_use" for issue in exc.value.issues)

    # With cascade_routes=True via controller: removes BE + route-be, keeps NF + route-nf.
    ctrl = ProjectController(state)
    ctrl.delete_selection(Selection.base("BE"), cascade_routes=True, symmetry_mode=SymmetryMode.OFF)
    assert ctrl.state.be_base is None
    assert ctrl.state.nf_base == nf
    assert [r.route_id for r in ctrl.state.routes] == ["route-nf"]

    # 1-base terrain generation & navigation graph must NOT crash (regression guard for StopIteration).
    t_one = generate_terrain(ctrl.state, sampling=GridSampling(33, 33))
    assert t_one.heightfield.values.shape == (33, 33)
    nav_one = build_graph(ctrl.state, t_one.heightfield, map_name="remove_base_one")
    assert nav_one is not None

    # Undo restores BE base + route-be atomically.
    ctrl.undo()
    assert ctrl.state.be_base == be
    assert {r.route_id for r in ctrl.state.routes} == {"route-be", "route-nf"}

    # Deleting BE with active POINT_180 symmetry removes BOTH bases & BOTH attached routes in one Undo step.
    ctrl.delete_selection(Selection.base("BE"), cascade_routes=True, symmetry_mode=SymmetryMode.POINT_180)
    assert ctrl.state.be_base is None
    assert ctrl.state.nf_base is None
    assert ctrl.state.routes == ()

    # 0-base terrain generation, analysis, and minimap stay safe; 0-route nav graph raises clean ValueError.
    from core import MinimapSettings, analyze_layout, analyze_terrain, render_minimap

    t_zero = generate_terrain(ctrl.state, sampling=GridSampling(33, 33))
    assert t_zero.heightfield.values.shape == (33, 33)
    assert analyze_layout(ctrl.state) is not None
    assert analyze_terrain(ctrl.state, t_zero) is not None
    assert render_minimap(ctrl.state, t_zero, MinimapSettings(128, 128)) is not None
    with pytest.raises(ValueError, match="no usable route centerline"):
        build_graph(ctrl.state, t_zero.heightfield, map_name="remove_base_zero")

    # Undo restores both bases and both routes in one step.
    ctrl.undo()
    assert ctrl.state.be_base == be
    assert ctrl.state.nf_base == nf
    assert len(ctrl.state.routes) == 2

    # UpdateBase updates auto_height cleanly and round-trips.
    updated = UpdateBase(Faction.BE, auto_height=False).apply(ctrl.state)
    assert updated.be_base is not None and updated.be_base.auto_height is False
    reloaded = deserialize_project(serialize_project(updated))
    assert reloaded.be_base is not None and reloaded.be_base.auto_height is False


def test_ap10c_delete_base_in_2d_and_3d_with_confirmation_and_undo(monkeypatch) -> None:
    """Bases can be deleted via 2D/3D context bar, shortcuts, and Delete tool with route-cascade confirmation."""

    from PySide6.QtWidgets import QApplication, QMessageBox

    from ui.main_window import MainWindow
    from ui.map_overlay import VIEW_3D
    from ui.project_controller import ProjectController
    from ui.tools import Selection

    app = QApplication.instance() or QApplication([])
    state = ensure_valid(
        ProjectState(
            map_name="delete_base_ui",
            map_width_hu=8192.0,
            map_height_hu=8192.0,
            seed=9,
            be_base=Base(Faction.BE, -2400.0, 0.0),
            nf_base=Base(Faction.NF, 2400.0, 0.0),
            resources=(Resource("res-1", 0.0, 0.0),),
            routes=(
                Route(
                    "route-1",
                    RouteType.MAIN,
                    (Point2D(-2400.0, 0.0), Point2D(0.0, 0.0)),
                    1024.0,
                    RouteEndpoint.base(Faction.BE),
                    RouteEndpoint.resource("res-1"),
                ),
            ),
            terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
        )
    )
    t0 = generate_terrain(state, sampling=GridSampling(33, 33))
    ctrl = ProjectController(state)
    ctrl.replace_terrain(t0)

    prompts: list[tuple[str, str]] = []

    def _accept_question(_parent, title: str, body: str, *_args, **_kwargs):
        prompts.append((title, body))
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", _accept_question)

    win = MainWindow(ctrl, game_dir=None, settings=None)
    win._confirm_discard_if_dirty = lambda: True
    win.show()
    app.processEvents()
    try:
        # 2D: Select BE base -> identity chip visible (Duplicate & red Delete button absent) -> Del deletes BE + route-1.
        win.map_editor.set_symmetry_mode(SymmetryMode.OFF)
        win.map_editor._set_selection(Selection.base("BE"))
        app.processEvents()
        bar_2d = win.map_editor.tool_options_bar.selection_bar
        assert bar_2d.selection_chip.isVisible()
        assert not hasattr(bar_2d, "delete_selection_button")
        assert not bar_2d.duplicate_button.isVisible()

        win.map_editor._delete_selection()
        app.processEvents()
        assert ctrl.state.be_base is None
        assert ctrl.state.routes == ()
        assert prompts and "BE Base" in prompts[-1][1] and "base" in prompts[-1][1].lower()
        assert win.map_editor.selection is None

        # Undo restores BE base + route-1 + terrain.
        ctrl.undo()
        app.processEvents()
        assert ctrl.state.be_base is not None and len(ctrl.state.routes) == 1

        # 3D: Switch to 3D, select NF base (unconnected -> no dialog needed), delete via 3D selection delete.
        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        vp = win.viewport_3d
        assert vp is not None
        vp.set_symmetry_mode(SymmetryMode.OFF, emit=False)
        vp._set_selection_3d(Selection.base("NF"))
        app.processEvents()
        bar_3d = vp.tool_options_bar.selection_bar
        assert bar_3d.selection_chip.isVisible()
        assert not hasattr(bar_3d, "delete_selection_button")
        assert not bar_3d.duplicate_button.isVisible()

        prompts_before = len(prompts)
        vp._delete_selected_3d()
        app.processEvents()
        assert ctrl.state.nf_base is None
        assert len(prompts) == prompts_before  # no attached routes on NF -> no confirmation dialog
        assert vp.selection is None

        # 3D: Delete BE base with attached route via 3D delete confirmation + Undo.
        vp._set_selection_3d(Selection.base("BE"))
        vp._delete_selected_3d()
        app.processEvents()
        assert ctrl.state.be_base is None
        assert ctrl.state.routes == ()
        assert len(prompts) == prompts_before + 1
        assert "BE Base" in prompts[-1][1]

        ctrl.undo()
        app.processEvents()
        assert ctrl.state.be_base is not None and len(ctrl.state.routes) == 1
        assert math.isfinite(ctrl.state.be_base.x)
    finally:
        win.close()
        app.processEvents()


def _ap10b_rich_state(
    *,
    style: TerrainStyle = TerrainStyle.HIGHLANDS,
    connected_bases: bool = True,
    symmetry_mode: SymmetryMode = SymmetryMode.POINT_180,
) -> ProjectState:
    be = Base(Faction.BE, -4096.0, 0.0)
    nf = Base(Faction.NF, 4096.0, 0.0)
    res1 = Resource("res-1", -1536.0, 1536.0)
    res2 = Resource("res-2", 1536.0, -1536.0)
    j1 = Junction("j-1", -1536.0, -1536.0, radius=1024.0)
    j2 = Junction("j-2", 1536.0, 1536.0, radius=1024.0)
    plot1 = BuildPlot("plot-1", -3200.0, 1400.0, radius_hu=1280.0, faction=Faction.BE)
    plot2 = BuildPlot("plot-2", 3200.0, -1400.0, radius_hu=1280.0, faction=Faction.NF)
    routes = (
        (
            Route(
                "r-be",
                RouteType.MAIN,
                (Point2D(-4096.0, 0.0), Point2D(-1536.0, -1536.0)),
                1024.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.junction("j-1"),
            ),
            Route(
                "r-nf",
                RouteType.MAIN,
                (Point2D(4096.0, 0.0), Point2D(1536.0, 1536.0)),
                1024.0,
                RouteEndpoint.base(Faction.NF),
                RouteEndpoint.junction("j-2"),
            ),
        )
        if connected_bases
        else ()
    )
    return ensure_valid(
        ProjectState(
            map_name="ap10b_double_rings",
            map_width_hu=14336.0,
            map_height_hu=12288.0,
            seed=23,
            be_base=be,
            nf_base=nf,
            resources=(res1, res2),
            junctions=(j1, j2),
            build_plots=(plot1, plot2),
            routes=routes,
            symmetry_mode=symmetry_mode,
            terrain_settings=TerrainSettings(
                style=style,
                terrain_height_hu=1280.0,
                base_pad_radius_hu=1792.0,
                resource_pad_radius_hu=512.0,
                junction_basin_radius_hu=1400.0,
            ),
        )
    )


def test_ap10b_double_ring_geometry_flat_core_vs_harmonic_smoothing_reach_scale() -> None:
    """Concentric pad radii match exact 100% flat core vs real harmonic reach_scale run-out & per-object overrides."""

    for style in (
        TerrainStyle.CANYON,
        TerrainStyle.HIGHLANDS,
        TerrainStyle.MESA,
        TerrainStyle.COAST,
        TerrainStyle.ISLANDS,
    ):
        conn_state = _ap10b_rich_state(style=style, connected_bases=True)
        iso_state = _ap10b_rich_state(style=style, connected_bases=False)

        conn_base = pad_ring_radii_for_state(conn_state, "BASE", "BE")
        iso_base = pad_ring_radii_for_state(iso_state, "BASE", "BE")
        assert isinstance(conn_base, PadRingRadii) and isinstance(iso_base, PadRingRadii)
        assert conn_base.flat_radius_hu == pytest.approx(1792.0)
        assert iso_base.flat_radius_hu == pytest.approx(1792.0)
        assert conn_base.smoothing_radius_hu > conn_base.flat_radius_hu
        # Isolated auto bases embed with softer reach_scale (2.2-2.4) -> wider smoothing run-out ring.
        assert iso_base.reach_scale > conn_base.reach_scale
        assert iso_base.smoothing_radius_hu > conn_base.smoothing_radius_hu

        # BuildPlot overlapping an isolated auto base inherits its wider reach_scale; otherwise uses standard reach_scale.
        iso_plot = pad_ring_radii_for_state(iso_state, "BUILD_PLOT", "plot-1")
        conn_plot = pad_ring_radii_for_state(conn_state, "BUILD_PLOT", "plot-1")
        assert iso_plot is not None and conn_plot is not None
        assert iso_plot.flat_radius_hu == pytest.approx(1280.0)
        assert iso_plot.reach_scale == pytest.approx(iso_base.reach_scale)
        assert iso_plot.smoothing_radius_hu > conn_plot.smoothing_radius_hu

        # Resource & Junction both expose exact inner flat core + outer harmonic run-out.
        res_r = pad_ring_radii_for_state(conn_state, "RESOURCE", "res-1")
        junc_r = pad_ring_radii_for_state(conn_state, "JUNCTION", "j-1")
        assert res_r is not None and res_r.flat_radius_hu == pytest.approx(512.0)
        assert res_r.smoothing_radius_hu > res_r.flat_radius_hu
        assert junc_r is not None and junc_r.flat_radius_hu == pytest.approx(1024.0)
        assert junc_r.smoothing_radius_hu > junc_r.flat_radius_hu

        rs_std, os_std = style_pad_reach_params(style, isolated_auto=False)
        assert junc_r.smoothing_radius_hu == pytest.approx(
            harmonic_pad_smoothing_radius_hu(1024.0, reach_scale=rs_std, outward_scale=os_std)
        )

    # Non-layout FLAT style has no harmonic smoothing run-out beyond the flat pad.
    flat_state = _ap10b_rich_state(style=TerrainStyle.FLAT, connected_bases=True)
    flat_base = pad_ring_radii_for_state(flat_state, "BASE", "BE")
    assert flat_base is not None
    assert flat_base.smoothing_radius_hu == pytest.approx(flat_base.flat_radius_hu)

    # Per-object Base.radius_hu & Resource.radius_hu omit None in legacy JSON, round-trip when set, and reshape terrain.
    default_state = _ap10b_rich_state(style=TerrainStyle.HIGHLANDS, connected_bases=False)
    default_json = serialize_project(default_state)
    assert '"BE":{"faction":"BE","x":-4096.0,"y":0.0}' in default_json

    custom_state = UpdateBase(Faction.BE, radius_hu=2560.0).apply(default_state)
    custom_state = UpdateResource("res-1", radius_hu=1024.0).apply(custom_state)
    restored = deserialize_project(serialize_project(custom_state))
    assert restored.be_base is not None and restored.be_base.radius_hu == pytest.approx(2560.0)
    assert restored.nf_base is not None and restored.nf_base.radius_hu is None
    assert restored.resources[0].radius_hu == pytest.approx(1024.0)
    assert restored.resources[1].radius_hu is None

    # Validate invalid non-positive radius_hu is rejected.
    with pytest.raises(StateValidationError):
        UpdateBase(Faction.BE, radius_hu=0.0).apply(default_state)
    with pytest.raises(StateValidationError):
        UpdateResource("res-1", radius_hu=-64.0).apply(default_state)

    # Generated terrain honors per-base custom radius: r=1024 lets terrain rise at 2200 HU while r=2560 stays flat.
    conn_state = _ap10b_rich_state(style=TerrainStyle.HIGHLANDS, connected_bases=True)
    t_small = generate_terrain(UpdateBase(Faction.BE, radius_hu=1024.0).apply(conn_state), sampling=GridSampling(65, 65))
    t_big = generate_terrain(UpdateBase(Faction.BE, radius_hu=2560.0).apply(conn_state), sampling=GridSampling(65, 65))
    zc_small = float(t_small.heightfield.sample_world(-4096.0, 0.0))
    zc_big = float(t_big.heightfield.sample_world(-4096.0, 0.0))
    for ox, oy in ((2200.0, 0.0), (-2200.0, 0.0), (0.0, 2200.0), (0.0, -2200.0)):
        z_big = float(t_big.heightfield.sample_world(-4096.0 + ox, oy))
        assert abs(z_big - zc_big) < 8.0
    assert abs(float(t_small.heightfield.sample_world(-4096.0 - 2200.0, 0.0)) - zc_small) > 200.0


def test_ap10b_2d_double_rings_drag_handle_live_preview_and_commit_on_release() -> None:
    """2D drag handles for Base, Plot, Resource, and Junction live-preview double rings and commit only on release."""

    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    from ui.map_editor import MapEditor
    from ui.project_controller import ProjectController
    from ui.tools import Selection

    app = QApplication.instance() or QApplication([])
    state = _ap10b_rich_state(style=TerrainStyle.HIGHLANDS, connected_bases=True, symmetry_mode=SymmetryMode.POINT_180)
    ctrl = ProjectController(state)
    editor = MapEditor(ctrl)
    editor.resize(1000, 800)
    editor.show()
    editor.fit_map()
    editor.set_symmetry_mode(SymmetryMode.POINT_180)
    app.processEvents()

    layout_edits: list[int] = []
    editor.layout_edited.connect(lambda: layout_edits.append(1))
    state_changes: list[int] = []
    ctrl.subscribe(lambda _s, _a: state_changes.append(1))

    def _send_mouse(ev_type: QEvent.Type, sx: float, sy: float, button: Qt.MouseButton, buttons: Qt.MouseButton) -> None:
        pos = QPointF(sx, sy)
        ev = QMouseEvent(ev_type, pos, pos, button, buttons, Qt.KeyboardModifier.NoModifier)
        if ev_type == QEvent.Type.MouseButtonPress:
            editor.mousePressEvent(ev)
        elif ev_type == QEvent.Type.MouseMove:
            editor.mouseMoveEvent(ev)
        elif ev_type == QEvent.Type.MouseButtonRelease:
            editor.mouseReleaseEvent(ev)

    try:
        cases = (
            (Selection.base("BE"), Point2D(-4096.0, 0.0), 1792.0, 2304.0),
            (Selection.build_plot("plot-1"), Point2D(-3200.0, 1400.0), 1280.0, 1792.0),
            (Selection.resource("res-1"), Point2D(-1536.0, 1536.0), 512.0, 896.0),
            (Selection.junction("j-1"), Point2D(-1536.0, -1536.0), 1024.0, 1536.0),
        )
        for sel, center, orig_r, target_r in cases:
            editor._set_selection(sel)
            app.processEvents()

            sc_c = editor.transform.world_to_screen(center)
            sc_handle_x = sc_c.x + max(8.0 if sel.kind.value == "BUILD_PLOT" else 4.0, orig_r * editor.transform.scale_px_per_hu)
            assert editor._pad_resize_handle_at(editor.transform.world_to_screen(Point2D(center.x + orig_r, center.y))) is not None

            edits_before = len(layout_edits)
            commits_before = len(state_changes)
            rev_before = ctrl.state_revision

            # 1) Press on east rim handle
            _send_mouse(QEvent.Type.MouseButtonPress, sc_handle_x, sc_c.y, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
            assert editor._pad_resize is not None
            assert editor._pad_resize.selection == sel

            # 2) Drag outward -> live preview updates both rings & symmetric partner with 0 commits / 0 layout_edited
            sc_drag = editor.transform.world_to_screen(Point2D(center.x + target_r, center.y))
            _send_mouse(QEvent.Type.MouseMove, sc_drag.x, sc_drag.y, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton)
            assert editor._pad_resize is not None
            assert abs(editor._pad_resize.radius_hu - target_r) <= 64.0
            assert ctrl.state_revision == rev_before  # NO commit during drag!
            assert len(state_changes) == commits_before
            assert len(layout_edits) == edits_before  # NO terrain rebuild during drag!

            # Exercise 2D double-ring & resize-handle painting while dragging
            editor.grab()

            # 3) Release -> single atomic commit + symmetry sync + 1 layout_edited
            live_r = editor._pad_resize.radius_hu
            _send_mouse(QEvent.Type.MouseButtonRelease, sc_drag.x, sc_drag.y, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton)
            assert editor._pad_resize is None
            assert len(state_changes) == commits_before + 1
            assert ctrl.state_revision > rev_before
            assert len(layout_edits) == edits_before + 1

            # Verify primary AND symmetric partner both received live_r
            if sel == Selection.base("BE"):
                assert ctrl.state.be_base is not None and ctrl.state.be_base.radius_hu == pytest.approx(live_r)
                assert ctrl.state.nf_base is not None and ctrl.state.nf_base.radius_hu == pytest.approx(live_r)
            elif sel == Selection.build_plot("plot-1"):
                assert ctrl.build_plot("plot-1").radius_hu == pytest.approx(live_r)
                assert ctrl.build_plot("plot-2").radius_hu == pytest.approx(live_r)
            elif sel == Selection.resource("res-1"):
                assert ctrl.resource("res-1").radius_hu == pytest.approx(live_r)
                assert ctrl.resource("res-2").radius_hu == pytest.approx(live_r)
            elif sel == Selection.junction("j-1"):
                assert ctrl.junction("j-1").radius == pytest.approx(live_r)
                assert ctrl.junction("j-2").radius == pytest.approx(live_r)

            # Single Undo reverts primary & partner atomically
            ctrl.undo()
            assert not ctrl.can_undo
            if sel == Selection.base("BE"):
                assert ctrl.state.be_base is not None and ctrl.state.be_base.radius_hu is None
                assert ctrl.state.nf_base is not None and ctrl.state.nf_base.radius_hu is None
            elif sel == Selection.build_plot("plot-1"):
                assert ctrl.build_plot("plot-1").radius_hu == pytest.approx(orig_r)
                assert ctrl.build_plot("plot-2").radius_hu == pytest.approx(orig_r)
            elif sel == Selection.resource("res-1"):
                assert ctrl.resource("res-1").radius_hu is None
                assert ctrl.resource("res-2").radius_hu is None
            elif sel == Selection.junction("j-1"):
                assert ctrl.junction("j-1").radius == pytest.approx(orig_r)
                assert ctrl.junction("j-2").radius == pytest.approx(orig_r)
    finally:
        editor.close()
        app.processEvents()


def test_ap10b_3d_double_rings_junctions_gizmo_handles_live_preview_and_commit_on_release() -> None:
    """3D markers include Junction double rings; PadGizmoController3D handles ray-pick, live drag, z_scale & release commit."""

    from PySide6.QtWidgets import QApplication

    from ui.main_window import MainWindow
    from ui.map_overlay import VIEW_3D
    from ui.mesh_3d import build_gameplay_markers_mesh
    from ui.pad_gizmo_3d import PadGizmoController3D, pad_handle_positions_3d, pick_pad_handle_ray
    from ui.project_controller import ProjectController
    from ui.tools import Selection

    state = _ap10b_rich_state(style=TerrainStyle.HIGHLANDS, connected_bases=True, symmetry_mode=SymmetryMode.POINT_180)
    t0 = generate_terrain(state, sampling=GridSampling(65, 65))
    hf = t0.heightfield

    # 1) 3D gameplay markers emit concentric double rings for Bases, BuildPlots, Resources, AND Junctions.
    markers_with_j = build_gameplay_markers_mesh(state, hf, include_scale_boxes=False)
    markers_no_j = build_gameplay_markers_mesh(replace(state, junctions=()), hf, include_scale_boxes=False)
    assert markers_with_j.vertex_count > markers_no_j.vertex_count  # Junctions now rendered in 3D!

    # Verify outer dashed smoothing ring vertices exist beyond base flat_radius_hu (1792 HU).
    verts = markers_with_j.vertices
    be_dist = np.hypot(verts[:, 0] - (-4096.0), verts[:, 1] - 0.0)
    be_radii = pad_ring_radii_for_state(state, "BASE", "BE")
    assert be_radii is not None
    assert np.any((be_dist >= be_radii.flat_radius_hu - 60.0) & (be_dist <= be_radii.flat_radius_hu + 10.0))
    assert np.any((be_dist >= be_radii.smoothing_radius_hu - 60.0) & (be_dist <= be_radii.smoothing_radius_hu + 10.0))

    # 2) Headless PadGizmoController3D ray picking & horizontal-plane drag with Elevation Scale = 2.0x.
    gizmo = PadGizmoController3D()
    for z_scale in (1.0, 2.0):
        sel = Selection.base("BE")
        h_pos = pad_handle_positions_3d(hf, Point2D(-4096.0, 0.0), 1792.0, z_scale=z_scale)
        east_handle = np.array([h_pos[0][0], h_pos[0][1], h_pos[0][2] * z_scale], dtype=np.float64)
        cam_origin = east_handle + np.array([0.0, -1800.0, 2400.0], dtype=np.float64)
        ray_dir = east_handle - cam_origin
        ray_dir /= np.linalg.norm(ray_dir)

        picked = pick_pad_handle_ray(cam_origin, ray_dir, hf, state, sel, z_scale=z_scale)
        assert picked is not None and picked[0] == 0

        assert gizmo.begin_drag(cam_origin, ray_dir, hf, state, sel, z_scale=z_scale)
        assert gizmo.is_dragging
        drag_target = np.array([-4096.0 + 2432.0, 0.0, gizmo.active_resize.plane_z_hu * z_scale], dtype=np.float64)
        drag_dir = drag_target - cam_origin
        drag_dir /= np.linalg.norm(drag_dir)
        new_r = gizmo.update_drag(cam_origin, drag_dir, z_scale=z_scale)
        assert new_r == pytest.approx(2432.0)
        finished = gizmo.finish_drag()
        assert finished == (sel, pytest.approx(1792.0), pytest.approx(2432.0))
        assert not gizmo.is_dragging

    # 3) Full TerrainViewport3D live-preview drag + commit-on-release + Undo + Symmetry sync.
    app = QApplication.instance() or QApplication([])
    ctrl = ProjectController(state)
    ctrl.replace_terrain(t0)
    win = MainWindow(ctrl, game_dir=None, settings=None)
    win._confirm_discard_if_dirty = lambda: True
    win.show()
    app.processEvents()
    try:
        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        vp = win.viewport_3d
        assert vp is not None
        vp.set_symmetry_mode(SymmetryMode.POINT_180, emit=False)

        edits_3d: list[int] = []
        vp.layout_edited.connect(lambda: edits_3d.append(1))

        vp._set_selection_3d(Selection.junction("j-1"))
        app.processEvents()
        assert vp.canvas._pending_colored.get("tool_overlay") is not None

        h_pos = pad_handle_positions_3d(hf, Point2D(-1536.0, -1536.0), 1024.0, z_scale=vp.canvas.z_scale)
        east_h = np.array([h_pos[0][0], h_pos[0][1], h_pos[0][2] * vp.canvas.z_scale], dtype=np.float64)
        origin = east_h + np.array([0.0, -1600.0, 2200.0], dtype=np.float64)
        d0 = (east_h - origin) / np.linalg.norm(east_h - origin)

        rev_before = ctrl.state_revision
        assert vp._pad_gizmo_3d.begin_drag(origin, d0, hf, ctrl.draft_state, Selection.junction("j-1"), z_scale=vp.canvas.z_scale)
        drag_pt = np.array([-1536.0 + 1600.0, -1536.0, vp._pad_gizmo_3d.active_resize.plane_z_hu * vp.canvas.z_scale])
        d1 = (drag_pt - origin) / np.linalg.norm(drag_pt - origin)
        live_r = vp._pad_gizmo_3d.update_drag(origin, d1, z_scale=vp.canvas.z_scale)
        vp._refresh_tool_overlay()
        assert live_r == pytest.approx(1600.0)
        assert ctrl.state_revision == rev_before  # NO commit during drag!
        assert len(edits_3d) == 0  # NO generator trigger during drag!

        vp._pad_gizmo_3d.finish_viewport_drag(vp)
        assert ctrl.state_revision == rev_before + 1
        assert len(edits_3d) == 1
        assert ctrl.junction("j-1").radius == pytest.approx(1600.0)
        assert ctrl.junction("j-2").radius == pytest.approx(1600.0)

        ctrl.undo()
        assert ctrl.junction("j-1").radius == pytest.approx(1024.0)
        assert ctrl.junction("j-2").radius == pytest.approx(1024.0)
    finally:
        win.close()
        app.processEvents()


def test_ap10b_selection_context_bar_per_object_radius_scrub_sliders_2d_and_3d() -> None:
    """SelectionContextBar exposes per-object radius ScrubSliders + Auto reset for Base & Resource in 2D and 3D."""

    from PySide6.QtWidgets import QApplication

    from ui.main_window import MainWindow
    from ui.map_overlay import VIEW_3D
    from ui.project_controller import ProjectController
    from ui.tools import Selection

    app = QApplication.instance() or QApplication([])
    state = _ap10b_rich_state(style=TerrainStyle.HIGHLANDS, connected_bases=True, symmetry_mode=SymmetryMode.POINT_180)
    t0 = generate_terrain(state, sampling=GridSampling(33, 33))
    ctrl = ProjectController(state)
    ctrl.replace_terrain(t0)

    win = MainWindow(ctrl, game_dir=None, settings=None)
    win._confirm_discard_if_dirty = lambda: True
    win.show()
    app.processEvents()
    try:
        # 2D BaseInspector radius ScrubSlider: live preview without commit, commit + symmetry sync + Auto reset + Undo
        win.map_editor.set_symmetry_mode(SymmetryMode.POINT_180)
        win.map_editor._set_selection(Selection.base("BE"))
        app.processEvents()
        binsp = win.base_inspector
        assert binsp.isVisible() and binsp.radius_slider is not None and binsp.radius_auto_button is not None
        assert not binsp.radius_auto_button.isEnabled()

        rev0 = ctrl.state_revision
        binsp.radius_previewed.emit(2560.0)
        assert ctrl.state_revision == rev0
        be_prev = [r for _pt, r, _c, s in win.map_editor._pad_footprints_with_selection() if s == Selection.base("BE")]
        nf_prev = [r for _pt, r, _c, s in win.map_editor._pad_footprints_with_selection() if s == Selection.base("NF")]
        assert be_prev == [pytest.approx(2560.0)]
        assert nf_prev == [pytest.approx(2560.0)]

        binsp.radius_committed.emit(2560.0)
        app.processEvents()
        assert ctrl.state.be_base is not None and ctrl.state.be_base.radius_hu == pytest.approx(2560.0)
        assert ctrl.state.nf_base is not None and ctrl.state.nf_base.radius_hu == pytest.approx(2560.0)
        assert binsp.radius_auto_button.isEnabled()

        binsp.radius_auto_button.click()
        app.processEvents()
        assert ctrl.state.be_base.radius_hu is None and ctrl.state.nf_base.radius_hu is None

        # 2D ResourceInspector radius ScrubSlider + symmetry sync + Auto reset
        win.map_editor._set_selection(Selection.resource("res-1"))
        app.processEvents()
        rinsp = win.resource_inspector
        assert rinsp.isVisible() and rinsp.radius_slider is not None and rinsp.radius_auto_button is not None
        rinsp.radius_committed.emit(960.0)
        app.processEvents()
        assert ctrl.resource("res-1").radius_hu == pytest.approx(960.0)
        assert ctrl.resource("res-2").radius_hu == pytest.approx(960.0)
        rinsp.radius_auto_button.click()
        app.processEvents()
        assert ctrl.resource("res-1").radius_hu is None and ctrl.resource("res-2").radius_hu is None

        # 3D parity: Base & Resource ScrubSliders in 3D SelectionContextBar
        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        vp = win.viewport_3d
        assert vp is not None
        vp.set_symmetry_mode(SymmetryMode.POINT_180, emit=False)

        vp._set_selection_3d(Selection.base("BE"))
        app.processEvents()
        bar_3d = vp.tool_options_bar.selection_bar
        rev_3d = ctrl.state_revision
        bar_3d.base_inspector.radius_previewed.emit(2304.0)
        assert ctrl.state_revision == rev_3d
        assert vp._pad_gizmo_3d.preview_radius_hu == pytest.approx(2304.0)

        bar_3d.base_inspector.radius_committed.emit(2304.0)
        app.processEvents()
        assert ctrl.state.be_base is not None and ctrl.state.be_base.radius_hu == pytest.approx(2304.0)
        assert ctrl.state.nf_base is not None and ctrl.state.nf_base.radius_hu == pytest.approx(2304.0)

        ctrl.undo()
        assert ctrl.state.be_base.radius_hu is None and ctrl.state.nf_base.radius_hu is None

        vp._set_selection_3d(Selection.resource("res-1"))
        app.processEvents()
        bar_3d.resource_inspector.radius_committed.emit(896.0)
        app.processEvents()
        assert ctrl.resource("res-1").radius_hu == pytest.approx(896.0)
        assert ctrl.resource("res-2").radius_hu == pytest.approx(896.0)
    finally:
        win.close()
        app.processEvents()


# ==============================================================================
# AP 10 Checkpoint 3 (10d): Starter Buildings & Command Vehicle Individual Editing
# ==============================================================================


def _ap10d_starter_state(
    *,
    seed: int = 41,
    style: TerrainStyle = TerrainStyle.HIGHLANDS,
    terrain_height_hu: float = 1024.0,
    symmetry_mode: SymmetryMode = SymmetryMode.POINT_180,
) -> ProjectState:
    be = Base(Faction.BE, -4096.0, 0.0)
    nf = Base(Faction.NF, 4096.0, 0.0)
    route = Route(
        "r-main",
        RouteType.MAIN,
        (Point2D(-4096.0, 0.0), Point2D(4096.0, 0.0)),
        1024.0,
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
    )
    state = ensure_valid(
        ProjectState(
            map_name="ap10d_starters",
            map_width_hu=14336.0,
            map_height_hu=12288.0,
            seed=seed,
            be_base=be,
            nf_base=nf,
            routes=(route,),
            symmetry_mode=symmetry_mode,
            terrain_settings=TerrainSettings(
                style=style,
                terrain_height_hu=terrain_height_hu,
                base_pad_radius_hu=2048.0,
            ),
        )
    )
    terrain = generate_terrain(state, sampling=GridSampling(65, 65))
    return replace(state, terrain_result=terrain)


def _entity_prop(entity, key: str) -> str | None:
    for k, v in entity.properties:
        if k == key:
            return v
    return None


def _parse_origin(text: str) -> tuple[float, float, float]:
    parts = [float(p) for p in text.split()]
    return (parts[0], parts[1], parts[2])


def test_ap10d_starter_overrides_survive_terrain_regen_and_preserve_legacy_json_parity() -> None:
    """StarterBuildingOverride omits empty legacy JSON, survives terrain regen with re-grounding, and preserves Preview=Export."""

    from core import (
        ClearStarterBuildingOverrides,
        RemoveStarterBuildingOverride,
        SetSeed,
        SetStarterBuildingOverride,
        StarterBuildingKind,
        StarterBuildingOverride,
        generation_inputs,
    )
    from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE, build_empires_starter_document, resolve_starter_buildings
    from source.preview_assets import resolve_gameplay_model_instances

    base_state = _ap10d_starter_state(seed=41)
    # 1) Legacy canonical JSON omits starter_building_overrides when empty.
    raw_json = serialize_project(base_state)
    assert "starter_building_overrides" not in raw_json

    # 2) Applying overrides does NOT alter generation_inputs (keeps committed terrain fresh!).
    cmd_ov = StarterBuildingOverride(Faction.BE, StarterBuildingKind.COMMANDER, x=-3700.0, y=220.0, yaw_degrees=45.0, z_offset_hu=12.0)
    bar_ov = StarterBuildingOverride(Faction.BE, StarterBuildingKind.BARRACKS, x=-4500.0, y=560.0, yaw_degrees=90.0, z_offset_hu=-4.0)
    ref_ov = StarterBuildingOverride(Faction.BE, StarterBuildingKind.REFINERY, x=-4480.0, y=-600.0, yaw_degrees=135.0, z_offset_hu=8.0)
    vf_ov = StarterBuildingOverride(Faction.BE, StarterBuildingKind.VEHICLE_FACTORY, x=-5100.0, y=100.0, yaw_degrees=180.0, z_offset_hu=0.0)
    edited = base_state
    for ov in (cmd_ov, bar_ov, ref_ov, vf_ov):
        edited = SetStarterBuildingOverride(ov).apply(edited)
    assert generation_inputs(edited) == generation_inputs(base_state)
    assert edited.terrain_result is base_state.terrain_result

    # Round-trip JSON serialization & validation errors.
    restored = deserialize_project(serialize_project(edited))
    assert restored.starter_building_overrides == edited.starter_building_overrides
    with pytest.raises(StateValidationError):
        SetStarterBuildingOverride(StarterBuildingOverride(Faction.BE, StarterBuildingKind.COMMANDER, x=-3500.0, y=None)).apply(base_state)
    with pytest.raises(StateValidationError):
        SetStarterBuildingOverride(StarterBuildingOverride(Faction.BE, StarterBuildingKind.COMMANDER, z_offset_hu=float("nan"))).apply(base_state)

    # 3) Regenerate terrain with a new seed AND different style/height -> overrides survive and re-ground cleanly!
    regen_state = SetSeed(99).apply(edited)
    regen_state = replace(
        regen_state,
        terrain_settings=replace(regen_state.terrain_settings, style=TerrainStyle.MESA, terrain_height_hu=1536.0),
    )
    new_terrain = generate_terrain(regen_state, sampling=GridSampling(65, 65))
    regen_state = replace(regen_state, terrain_result=new_terrain)
    assert regen_state.starter_building_overrides == edited.starter_building_overrides

    # Preview = Export parity on regenerated terrain!
    profile = replace(DEFAULT_EMPIRES_STARTER_PROFILE, z_offset_hu=0.0, prop_density=0.0)
    built = build_empires_starter_document(regen_state, new_terrain, profile)
    assert built.success and built.document is not None
    preview_items = {item.building_id: item for item in resolve_starter_buildings(regen_state, new_terrain.heightfield, profile)}
    preview_models = resolve_gameplay_model_instances(regen_state, new_terrain.heightfield, profile)

    ent_by_name = {_entity_prop(e, "targetname"): e for e in built.document.entities}
    for bid, targetname, expected_x, expected_y, expected_yaw in (
        ("BE:commander", "tg_be_commander", -3700.0, 220.0, 45.0),
        ("BE:barracks", "tg_be_barracks", -4500.0, 560.0, 90.0),
        ("BE:refinery", "tg_be_refinery", -4480.0, -600.0, 135.0),
        ("BE:vehicle_factory", "tg_be_vehiclefactory", -5100.0, 100.0, 180.0),
    ):
        ent = ent_by_name[targetname]
        ox, oy, oz = _parse_origin(_entity_prop(ent, "origin") or "")
        p_item = preview_items[bid]
        assert ox == pytest.approx(expected_x) and oy == pytest.approx(expected_y)
        assert (p_item.x, p_item.y, p_item.z) == pytest.approx((ox, oy, oz), abs=1e-2)
        assert p_item.yaw_degrees == pytest.approx(expected_yaw)
        assert _entity_prop(ent, "angles") == f"0 {int(expected_yaw)} 0"
        assert any(
            abs(m.x - ox) < 1e-2 and abs(m.y - oy) < 1e-2 and abs(m.z - oz) < 1e-2 and abs(m.yaw_degrees - expected_yaw) < 1e-2
            for m in preview_models
        )

    # 4) RemoveStarterBuildingOverride & ClearStarterBuildingOverrides reset cleanly.
    after_one = RemoveStarterBuildingOverride(Faction.BE, StarterBuildingKind.COMMANDER).apply(regen_state)
    assert len(after_one.starter_building_overrides) == 3
    after_clear = ClearStarterBuildingOverrides(Faction.BE).apply(after_one)
    assert after_clear.starter_building_overrides == ()


def test_ap10d_deleted_commander_cv_less_export_asymmetry_warning_and_refinery_barracks_links() -> None:
    """Deleting Commander yields clean CV-less team + asymmetry warning; moved/deleted Barracks & Refinery keep spawns/nodes valid."""

    from core import (
        SetStarterBuildingOverride,
        StarterBuildingKind,
        StarterBuildingOverride,
        commander_asymmetry_warning,
    )
    from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE, build_empires_starter_document

    state = _ap10d_starter_state(seed=17)
    profile = replace(DEFAULT_EMPIRES_STARTER_PROFILE, z_offset_hu=0.0, prop_density=0.25)

    # 1) Delete only BE Command Vehicle -> clean CV-less BE export + subtle asymmetry warning.
    no_be_cv = SetStarterBuildingOverride(
        StarterBuildingOverride(Faction.BE, StarterBuildingKind.COMMANDER, deleted=True)
    ).apply(state)
    warn = commander_asymmetry_warning(no_be_cv)
    assert warn is not None and "commander_asymmetry" in warn and "NF" in warn

    res_one_cv = build_empires_starter_document(no_be_cv, no_be_cv.terrain_result, profile)
    assert res_one_cv.success and res_one_cv.document is not None
    classes = [e.classname for e in res_one_cv.document.entities]
    assert "emp_imp_commander" not in classes
    assert "emp_nf_commander" in classes
    assert any("commander_asymmetry" in w for w in res_one_cv.warnings)
    assert res_one_cv.placements[0].commander_origin is None
    assert res_one_cv.placements[1].commander_origin is not None

    # 2) Delete BOTH Command Vehicles -> clean dual CV-less export with NO asymmetry warning.
    no_both_cv = SetStarterBuildingOverride(
        StarterBuildingOverride(Faction.NF, StarterBuildingKind.COMMANDER, deleted=True)
    ).apply(no_be_cv)
    assert commander_asymmetry_warning(no_both_cv) is None
    res_no_cv = build_empires_starter_document(no_both_cv, no_both_cv.terrain_result, profile)
    assert res_no_cv.success and res_no_cv.document is not None
    classes_both = [e.classname for e in res_no_cv.document.entities]
    assert "emp_imp_commander" not in classes_both and "emp_nf_commander" not in classes_both
    assert not any("commander_asymmetry" in w for w in res_no_cv.warnings)

    # 3) Move BE Barracks & BE Refinery -> spawns follow moved Barracks; emp_resource_point follows moved Refinery.
    moved = SetStarterBuildingOverride(
        StarterBuildingOverride(Faction.BE, StarterBuildingKind.BARRACKS, x=-3500.0, y=900.0, yaw_degrees=30.0)
    ).apply(state)
    moved = SetStarterBuildingOverride(
        StarterBuildingOverride(Faction.BE, StarterBuildingKind.REFINERY, x=-3600.0, y=-850.0, yaw_degrees=330.0)
    ).apply(moved)
    res_moved = build_empires_starter_document(moved, moved.terrain_result, profile)
    assert res_moved.success and res_moved.document is not None
    by_tn = {_entity_prop(e, "targetname"): e for e in res_moved.document.entities}
    be_spawns = [e for e in res_moved.document.entities if e.classname == "emp_info_player_imp"]
    assert len(be_spawns) == profile.spawn_count_per_faction
    for sp in be_spawns:
        sx, sy, _sz = _parse_origin(_entity_prop(sp, "origin") or "")
        assert math.hypot(sx - (-3500.0), sy - 900.0) == pytest.approx(200.0, abs=1.0)
    ref_x, ref_y, _ = _parse_origin(_entity_prop(by_tn["tg_be_refinery"], "origin") or "")
    node_x, node_y, _ = _parse_origin(_entity_prop(by_tn["tg_be_resource_01"], "origin") or "")
    prop_x, prop_y, _ = _parse_origin(_entity_prop(by_tn["tg_be_resource_01_prop"], "origin") or "")
    assert (ref_x, ref_y) == pytest.approx((-3600.0, -850.0))
    assert (node_x, node_y) == pytest.approx((-3600.0, -850.0))
    assert (prop_x, prop_y) == pytest.approx((-3600.0, -850.0))
    assert _entity_prop(by_tn["tg_be_refinery"], "target") == "tg_be_resource_01"
    assert _entity_prop(by_tn["tg_be_resource_01_prop"], "Enabled") == "0"

    # 4) Delete BE Barracks, BE Refinery, AND BE Vehicle Factory -> spawns fall back cleanly, refinery node becomes buildable (Enabled=1), no VF skipped warning.
    deleted = SetStarterBuildingOverride(StarterBuildingOverride(Faction.BE, StarterBuildingKind.BARRACKS, deleted=True)).apply(state)
    deleted = SetStarterBuildingOverride(StarterBuildingOverride(Faction.BE, StarterBuildingKind.REFINERY, deleted=True)).apply(deleted)
    deleted = SetStarterBuildingOverride(StarterBuildingOverride(Faction.BE, StarterBuildingKind.VEHICLE_FACTORY, deleted=True)).apply(deleted)
    res_del = build_empires_starter_document(deleted, deleted.terrain_result, profile)
    assert res_del.success and res_del.document is not None
    del_by_tn = {_entity_prop(e, "targetname"): e for e in res_del.document.entities}
    assert "tg_be_barracks" not in del_by_tn
    assert "tg_be_refinery" not in del_by_tn
    assert "tg_be_vehiclefactory" not in del_by_tn
    assert not any(link.faction is Faction.BE for link in res_del.resource_links)
    assert not any("vehicle_factory_skipped" in w and "BE" in w for w in res_del.warnings)
    # Base resource point remains available and rock prop is visible (Enabled=1) because no pre-built refinery occupies it!
    assert "tg_be_resource_01" in del_by_tn
    assert _entity_prop(del_by_tn["tg_be_resource_01_prop"], "Enabled") == "1"
    # Spawns still exist cleanly around BE commander!
    be_spawns_fb = [e for e in res_del.document.entities if e.classname == "emp_info_player_imp"]
    assert len(be_spawns_fb) == profile.spawn_count_per_faction


def test_ap10d_starter_symmetry_sync_3d_raycast_pick_drag_rotate_delete_and_context_bar() -> None:
    """Shared 3D Ghost/Gizmo layer supports OBB raycast picking, drag ghosts, yaw rotate, Del/Reset Auto, and symmetry sync."""

    import numpy as np
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from core import StarterBuildingKind, commander_asymmetry_warning
    from ui.ghost_gizmo_3d import build_obb_wireframe_mesh, build_prop_placement_ghosts, build_starter_scale_boxes_mesh
    from ui.map_layers import MapOverlayFlags
    from ui.project_controller import ProjectController
    from ui.tools import EditorTool, Selection
    from ui.viewport_3d import TerrainViewport3D

    app = QApplication.instance() or QApplication([])
    state = _ap10d_starter_state(seed=31, symmetry_mode=SymmetryMode.POINT_180)
    ctrl = ProjectController(state)
    vp = TerrainViewport3D(ctrl)
    vp.resize(960, 640)
    vp.show()
    vp.set_symmetry_mode(SymmetryMode.POINT_180, emit=False)
    vp.set_scene(ctrl.state, ctrl.state.terrain_result, MapOverlayFlags())
    app.processEvents()

    layout_edits: list[int] = []
    vp.layout_edited.connect(lambda: layout_edits.append(1))

    try:
        gizmo = vp._ghost_gizmo_3d
        assert len(gizmo.starter_boxes) >= 6  # BE & NF Commander, Barracks, Refinery (+ VF)
        be_cv = gizmo.starter_box("BE:commander")
        nf_cv = gizmo.starter_box("NF:commander")
        assert be_cv is not None and nf_cv is not None

        # 1) Exact 3D OBB raycast pick at both z_scale=1.0 and z_scale=2.0!
        for zs in (1.0, 2.0):
            ray_origin = np.array([be_cv.x, be_cv.y, (be_cv.z + be_cv.height_hu + 400.0) * zs], dtype=np.float64)
            ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            picked = gizmo.pick_starter_3d(ray_origin, ray_dir, z_scale=zs)
            assert picked == Selection.starter_building("BE:commander")

        # Scale box & wireframe cage builders emit valid non-empty ColoredMesh geometry (also shared with AP 11).
        scale_mesh = build_starter_scale_boxes_mesh(gizmo.starter_boxes)
        cage_mesh = build_obb_wireframe_mesh((be_cv,))
        assert scale_mesh.vertex_count > 0 and cage_mesh.vertex_count > 0
        ap11_ghosts = build_prop_placement_ghosts(
            "models/props/test.mdl", Point2D(-1000.0, 500.0), 30.0, 0.0, ctrl.state.terrain_result.heightfield,
            symmetry_mode=SymmetryMode.POINT_180,
        )
        assert len(ap11_ghosts) == 2 and ap11_ghosts[1].is_symmetry_mirror

        # 2) Select BE Commander -> context bar shows StarterBuildingInlineEditor (Duplicate & red Delete button absent).
        vp._set_selection_3d(Selection.starter_building("BE:commander"))
        app.processEvents()
        sel_bar = vp.tool_options_bar.selection_bar
        assert sel_bar.starter_building_editor.isVisible()
        assert not hasattr(sel_bar, "delete_selection_button")
        assert not sel_bar.duplicate_button.isVisible()
        assert not sel_bar.starter_building_editor.reset_button.isEnabled()  # not overridden yet

        # 3) Live 3D drag-to-move: populates primary + mirrored NF GhostInstance3D with 0 commits during drag, commits both on release!
        rev_before = ctrl.state_revision
        start_pt = Point2D(be_cv.x, be_cv.y)
        dest_pt = Point2D(be_cv.x + 320.0, be_cv.y + 256.0)
        vp._on_terrain_pressed(start_pt, Qt.KeyboardModifier.NoModifier, Selection.starter_building("BE:commander"))
        vp._on_terrain_dragged(dest_pt)
        assert ctrl.state_revision == rev_before
        assert len(gizmo.active_ghosts) == 2
        assert gizmo.active_ghosts[0].is_symmetry_mirror is False
        assert gizmo.active_ghosts[1].is_symmetry_mirror is True

        vp._on_terrain_released(dest_pt)
        vp.set_scene(ctrl.state, ctrl.state.terrain_result, MapOverlayFlags())
        app.processEvents()
        assert len(layout_edits) == 0  # Moving starter building must NOT trigger terrain rebuild!
        be_ov = ctrl.starter_building_override(Faction.BE, StarterBuildingKind.COMMANDER)
        nf_ov = ctrl.starter_building_override(Faction.NF, StarterBuildingKind.COMMANDER)
        assert be_ov is not None and nf_ov is not None
        assert be_ov.x == pytest.approx(dest_pt.x, abs=32.0) and be_ov.y == pytest.approx(dest_pt.y, abs=32.0)
        assert nf_ov.x == pytest.approx(-be_ov.x, abs=1.0) and nf_ov.y == pytest.approx(-be_ov.y, abs=1.0)

        # Single Undo reverts BOTH BE & NF atomically!
        ctrl.undo()
        vp.set_scene(ctrl.state, ctrl.state.terrain_result, MapOverlayFlags())
        assert ctrl.state.starter_building_overrides == ()

        # 4) Yaw rotation ([ / ] nudge + context bar slider) & Z-offset slider with symmetry sync!
        vp._set_selection_3d(Selection.starter_building("BE:barracks"))
        app.processEvents()
        orig_bar = gizmo.starter_box("BE:barracks")
        assert orig_bar is not None
        assert gizmo.nudge_selected_yaw(vp, 15.0)
        vp.set_scene(ctrl.state, ctrl.state.terrain_result, MapOverlayFlags())
        be_bar_ov = ctrl.starter_building_override(Faction.BE, StarterBuildingKind.BARRACKS)
        nf_bar_ov = ctrl.starter_building_override(Faction.NF, StarterBuildingKind.BARRACKS)
        assert be_bar_ov is not None and nf_bar_ov is not None
        assert be_bar_ov.yaw_degrees == pytest.approx((orig_bar.yaw_degrees + 15.0) % 360.0)
        assert nf_bar_ov.yaw_degrees == pytest.approx((be_bar_ov.yaw_degrees + 180.0) % 360.0)

        sel_bar.starter_z_offset_committed.emit(16.0)
        vp.set_scene(ctrl.state, ctrl.state.terrain_result, MapOverlayFlags())
        assert ctrl.starter_building_override(Faction.BE, StarterBuildingKind.BARRACKS).z_offset_hu == pytest.approx(16.0)
        assert ctrl.starter_building_override(Faction.NF, StarterBuildingKind.BARRACKS).z_offset_hu == pytest.approx(16.0)

        # Reset Auto restores BOTH under symmetry!
        sel_bar.starter_reset_requested.emit()
        vp.set_scene(ctrl.state, ctrl.state.terrain_result, MapOverlayFlags())
        assert ctrl.state.starter_building_overrides == ()

        # 5) Delete single Command Vehicle with Symmetry OFF -> triggers CV asymmetry warning & BaseInspector Reset Bldgs button!
        vp.set_symmetry_mode(SymmetryMode.OFF, emit=False)
        vp._set_selection_3d(Selection.starter_building("BE:commander"))
        app.processEvents()
        vp._delete_selected_3d()
        vp.set_scene(ctrl.state, ctrl.state.terrain_result, MapOverlayFlags())
        app.processEvents()
        assert len(layout_edits) == 0
        assert gizmo.starter_box("BE:commander") is None
        assert gizmo.starter_box("NF:commander") is not None
        assert commander_asymmetry_warning(ctrl.state) is not None

        vp._set_selection_3d(Selection.base("BE"))
        app.processEvents()
        assert sel_bar.base_inspector.reset_buildings_button.isVisible()
        assert "commander_asymmetry" in sel_bar.base_inspector.warning_label.text() or "commander_asymmetry" in sel_bar.base_inspector.warning_label.toolTip()

        # Clicking Reset Bldgs restores the deleted Command Vehicle cleanly!
        sel_bar.base_starter_buildings_reset_requested.emit()
        vp.set_scene(ctrl.state, ctrl.state.terrain_result, MapOverlayFlags())
        app.processEvents()
        assert gizmo.starter_box("BE:commander") is not None
        assert commander_asymmetry_warning(ctrl.state) is None
    finally:
        vp.close()
        app.processEvents()
