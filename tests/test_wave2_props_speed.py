"""Wave 2 optimization tests: bit-exact prop & footprint determinism and speed."""

from __future__ import annotations

import os
from pathlib import Path
import time

import pytest

from core.analysis.footprints import (
    FootprintContext,
    measure_footprints,
    solid_prop_obstacles,
)
from core.props import (
    PropSettings,
    _cliff_rock_has_ground_contact,
    _make_fast_sampler,
    all_prop_placements,
    propose_props,
)
from core.serialization import load_project
from core.terrain.generator import generate_terrain
from source.skybox_assets import gui_starter_profile
from tests.digests import rounded_sha256

EXAMPLE_PATH = Path("examples/canyon_paths.project.json")
EXPECTED_PROPS_COUNT = 600
# Updated after adding PropPlacement.scale (default 1.0) in Etappe 2C; non-scale fields remain bit-identical to LEGACY_PROPS_SHA256.
LEGACY_PROPS_SHA256 = "4dd3fec2f0f9e4cd2d1b31b08aba9ed281b56f8eb7ed27cb76b651271b6fc9f1"
EXPECTED_PROPS_SHA256 = "14189f1ccf51c33ce65496dcd516068c699ddaebf798a2293db5dac6b7db236a"
EXPECTED_FP_ALL_SHA256 = "0ed45cd1efe8d7ef8fd77c50d102cf7fb0cfc493bd2a7b848adbfbb9b1de1a8f"
EXPECTED_FP_ALL_OBS_SHA256 = "0ed45cd1efe8d7ef8fd77c50d102cf7fb0cfc493bd2a7b848adbfbb9b1de1a8f"
EXPECTED_FP_BASES_SHA256 = "746b2ace9d5a4becf84e7289f2fda8d05d7f5752d3dc63bc138fc6cc0147d459"
EXPECTED_FP_SHIFTED_ALL_SHA256 = "9469e0bf9c2eba72ae524f75e33ca547c9227bc5db1b0f537c7409475a6c17f6"
EXPECTED_FP_SHIFTED_BASES_SHA256 = "869d6f995ca8b1d3e63bf57445cac9f7c2c520abf91e4fc85780d5191852d39c"
EXPECTED_FP_SMALL_SHIFT_BASES_SHA256 = "0eb3901068849855b7cde5ea44cf7150871d9750b58bc24cf8fa66bacbd4ffdd"


@pytest.fixture(scope="module")
def canyon_fixture():
    state = load_project(EXAMPLE_PATH)
    terrain = generate_terrain(state)
    profile = gui_starter_profile(state)
    settings = PropSettings(
        density=float(profile.prop_density),
        seed_offset=int(profile.prop_seed_offset),
    )
    return state, terrain.heightfield, settings


def test_canyon_props_reference_digest(canyon_fixture):
    from dataclasses import fields
    import hashlib
    from tests.digests import _rounded

    state, field, settings = canyon_fixture
    props = propose_props(state, field, settings)
    assert len(props) == EXPECTED_PROPS_COUNT
    assert all(p.scale == 1.0 for p in props)
    assert rounded_sha256(props) == EXPECTED_PROPS_SHA256
    # Verify non-scale fields are 100% bit-identical to the pre-Etappe-2C legacy digest.
    legacy_view = tuple(
        tuple((f.name, _rounded(getattr(p, f.name))) for f in fields(p) if f.name != "scale")
        for p in props
    )
    assert hashlib.sha256(repr(legacy_view).encode("utf-8")).hexdigest() == LEGACY_PROPS_SHA256

    resolved = all_prop_placements(state, field, settings)
    assert len(resolved) == EXPECTED_PROPS_COUNT
    assert resolved == props


def test_measure_footprints_digest_with_and_without_obstacles(canyon_fixture):
    state, field, _settings = canyon_fixture

    report_all = measure_footprints(state, field)
    assert len(report_all.fits) == 12
    assert report_all.all_fit
    assert rounded_sha256(report_all) == EXPECTED_FP_ALL_SHA256

    report_bases = measure_footprints(state, field, bases_only=True)
    assert len(report_bases.fits) == 4
    assert report_bases.all_fit
    assert rounded_sha256(report_bases) == EXPECTED_FP_BASES_SHA256

    solid_obs = solid_prop_obstacles(state, field)
    report_all_obs = measure_footprints(state, field, obstacles=solid_obs)
    assert report_all_obs.all_fit
    assert rounded_sha256(report_all_obs) == EXPECTED_FP_ALL_OBS_SHA256

    report_bases_obs = measure_footprints(state, field, obstacles=solid_obs, bases_only=True)
    assert report_bases_obs.all_fit
    assert rounded_sha256(report_bases_obs) == EXPECTED_FP_BASES_SHA256


def test_measure_footprints_shifted_obstacles_and_incremental_session_exactness(canyon_fixture):
    state, field, _settings = canyon_fixture
    baseline = measure_footprints(state, field)

    blocking_obs = tuple(
        (item.centre_x_hu, item.centre_y_hu, 400.0)
        for item in baseline.fits
        if item.fits and item.building == "vehicle_factory"
    )
    shifted_all = measure_footprints(state, field, obstacles=blocking_obs)
    shifted_bases = measure_footprints(state, field, obstacles=blocking_obs, bases_only=True)
    assert rounded_sha256(shifted_all) == EXPECTED_FP_SHIFTED_ALL_SHA256
    assert rounded_sha256(shifted_bases) == EXPECTED_FP_SHIFTED_BASES_SHA256

    small_obs = tuple(
        (float(item.centre_x_hu), float(item.centre_y_hu), 100.0)
        for item in baseline.fits
        if item.fits and item.anchor.startswith("base-") and item.building == "vehicle_factory"
    )
    small_shift_bases = measure_footprints(state, field, obstacles=small_obs, bases_only=True)
    assert rounded_sha256(small_shift_bases) == EXPECTED_FP_SMALL_SHIFT_BASES_SHA256

    # Incremental FootprintContext / FootprintSession must match one-shot measure_footprints bit-for-bit
    # and must not mutate earlier sessions when adding obstacles.
    ctx = FootprintContext(state, field)
    assert ctx.measure() == baseline
    base_session = ctx.with_obstacles(small_obs[:1], bases_only=True)
    before_second = base_session.measure()
    combined_session = base_session.with_added_obstacles(small_obs[1:])
    assert combined_session.measure() == small_shift_bases
    assert combined_session.all_fit() == small_shift_bases.all_fit
    # Earlier session and context remain unmutated.
    assert base_session.measure() == before_second
    assert ctx.measure() == baseline


def test_footprint_context_respects_angle_step_monkeypatch(canyon_fixture, monkeypatch):
    import core.analysis.footprints as fp_mod

    state, field, _settings = canyon_fixture
    ctx = FootprintContext(state, field)
    default_report = ctx.measure(bases_only=True)
    monkeypatch.setattr(fp_mod, "ANGLE_STEP_DEGREES", 90.0)
    axis_report = ctx.measure(bases_only=True)
    assert axis_report == measure_footprints(state, field, bases_only=True)
    assert all(
        item.angle_degrees in (0.0, 90.0) for item in axis_report.fits if item.fits
    )
    assert default_report.all_fit


def test_fast_sampler_matches_heightfield_cliff_contact_exact(canyon_fixture):
    state, field, _settings = canyon_fixture
    low, high = float(field.values.min()), float(field.values.max())
    if state.terrain_settings.edge_ridge_hu > 0.0:
        high = min(high, low + float(state.terrain_settings.terrain_height_hu))
    span = high - low
    fast = _make_fast_sampler(field)

    half_w = field.world_width_hu / 2.0 - 256.0
    half_h = field.world_height_hu / 2.0 - 256.0
    for ix in range(-12, 13, 3):
        for iy in range(-8, 9, 2):
            x = half_w * (ix / 12.0) + 17.3
            y = half_h * (iy / 8.0) - 23.7
            if abs(x) <= half_w and abs(y) <= half_h:
                assert _cliff_rock_has_ground_contact(field, x, y, low, span) == _cliff_rock_has_ground_contact(
                    field, x, y, low, span, _sample=fast
                )


def test_canyon_props_and_footprints_speed_budget(canyon_fixture):
    state, field, settings = canyon_fixture

    # Warm up once
    all_prop_placements(state, field, settings)

    t0 = time.perf_counter()
    props = all_prop_placements(state, field, settings)
    props_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    report = measure_footprints(state, field)
    fp_ms = (time.perf_counter() - t1) * 1000.0

    assert len(props) == EXPECTED_PROPS_COUNT
    assert report.all_fit
    # Baseline before Wave 2 was ~1226 ms for all_prop_placements and ~229 ms for measure_footprints.
    # Shared 2-vCPU CI runners executing 4 xdist workers in parallel have higher wall-clock jitter
    # (especially with the expanded MAX_PROPS = 3200 forest candidate pool).
    is_ci = bool(os.environ.get("CI"))
    props_limit_ms = 1600.0 if is_ci else 500.0
    fp_limit_ms = 350.0 if is_ci else 150.0
    assert props_ms < props_limit_ms, f"all_prop_placements regressed: {props_ms:.1f} ms"
    assert fp_ms < fp_limit_ms, f"measure_footprints regressed: {fp_ms:.1f} ms"
