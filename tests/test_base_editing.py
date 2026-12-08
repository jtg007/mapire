"""Domain tests for AP 10 — Base editing, terrain-adaptive auto heights, and RemoveBase (2D & 3D)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from core import (
    Base,
    BuildPlot,
    Faction,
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
    deserialize_project,
    ensure_valid,
    generate_terrain,
    serialize_project,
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
        # 2D: Select BE base -> Delete button visible (Duplicate hidden) -> click deletes BE + route-1.
        win.map_editor.set_symmetry_mode(SymmetryMode.OFF)
        win.map_editor._set_selection(Selection.base("BE"))
        app.processEvents()
        bar_2d = win.map_editor.tool_options_bar.selection_bar
        assert bar_2d.delete_selection_button.isVisible()
        assert not bar_2d.duplicate_button.isVisible()

        bar_2d.delete_selection_button.click()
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
        assert bar_3d.delete_selection_button.isVisible()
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
