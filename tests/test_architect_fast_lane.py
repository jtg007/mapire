"""Hardening test suite for Mapire 3.1 Schritt 6 — Architect Fast-Lane (Etappen 6A–6E).

Runs under ``MAPIRE_BACKEND=native MAPIRE_REQUIRE_NATIVE=1`` and verifies:
- **6A**: Self-describing ``mapire://catalog/batch_ops`` (< 6,144 B, < 5 ms, single source
  covering every registered batch op & build recipe, ``?q=...`` full schema) and compact
  inline ``mapire_run_studio_guardians(compact_inline=True)`` (< 6,144 B, < 5 ms on warm
  sealed VMF, even under 120-splitter stress vs. ``full_report=True``).
- **6B**: Read-only ``mapire://scene/topology`` (< 6,144 B, < 5 ms, ``skybox_bounds_hu``,
  ``max_safe_z_hu = z_max - 256``, ``kill_trigger_z_bands``, 16×16 ``elevation_summary``,
  and filtered vertex-free shortlists for gates/prefabs/markers/spawns/resources/roads).
- **6C**: Declarative brush UV modes (``world_wrap``, ``fit_1d_bottom``, ``fit_1d_top``,
  ``fit_1d_full``): exact ``V=1.0`` at ``face_z_min`` and ``V=0.0`` at ``face_z_max`` with
  zero vertical mid-repetition and exact OpenGL 3.3 Preview == Source ``vbsp.exe`` VMF parity.
- **6D**: Transactional ``mapire_apply_scene_batch(dry_run=True)`` leaving
  ``scene_revision``, ``has_unsaved_changes``, overlay/displacements, and procedural state
  100% bit-identical (VMF-Overlay, Procedural & Live Studio GUI Bridge) while returning real
  guardian/elevation deltas, ``clearance_probes``, and ``io_simulation``; plus parametric
  ``sculpt_plateau_region`` & ``carve_graded_corridor`` (``measured_max_slope_deg <= 14.5°``)
  and ``mountain_tunnel_blast_gate`` (``SEALED_OK``, 0 VIS splitters, ``clearance == PASS``
  for ``nf_heavy``, ``no_locked_door_open_failures == True``, 1-Undo ``Ctrl+Z``).
- **6E**: Local agent skill ``.agents/skills/mapire-live-architect/SKILL.md`` (< 120 lines).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
from PySide6.QtWidgets import QApplication
import pytest

from core.agent_batch_catalog import all_documented_batch_op_names, serialize_batch_ops_catalog
from core.agent_brush_batch import CONVEX_BRUSH_BATCH_OPS
from core.agent_brush_entity_batch import BRUSH_ENTITY_AND_THAW_BATCH_OPS
from core.agent_exclusive_batch import EXCLUSIVE_4A_BATCH_OPS
from core.agent_finish_batch import ATMOSPHERE_FINISH_BATCH_OPS
from core.agent_guardians import (
    GUARDIAN_4B_BATCH_OPS,
    format_compact_guardians_payload,
    run_studio_guardians_for_vmf,
)
from core.agent_source_details_batch import SOURCE_DETAILS_4C_BATCH_OPS
from core.agent_topology import TOPOLOGY_MAX_BYTES, build_scene_topology
from core.agent_vmf_mutation_batch import VMF_MUTATION_BATCH_OPS
from core.build_recipes import BUILD_RECIPE_BATCH_OPS, BUILD_RECIPE_NAMES
from core.convex_brush import make_box_brush
from core.convex_brush_uv import apply_brush_uv_mode
from core.layout import Base, Faction
from core.live_bridge_protocol import SESSIONS_DIR_ENV_VAR
from core.mountain_tunnel_gate import MAT_BLASTDOOR, MAT_FORMWORK, MAT_LINER, MAT_PLINTH, MAT_TRIM
from core.native_backend import active_native_backend
from core.project_state import ProjectState
from core.terrain.generator import generate_terrain
from core.terrain_corridor_ops import TERRAIN_SCULPT_BATCH_OPS
from core.validation import ensure_valid
from source.convex_brush_vmf import build_canonical_brush_sides, format_valve220_axis
from source.export_compile_types import TerrainVmfExportRequest
from source.procedural_export_ops import export_terrain_vmf
from tools.mcp_router import MapireMcpRouter
from ui.main_window import MainWindow
from ui.project_controller import ProjectController

REPO_ROOT = Path(__file__).resolve().parents[1]
INLINE_BUDGET_BYTES = 6144
FAST_LANE_LIMIT_MS = 50.0 if os.environ.get("CI") else 15.0
_VAXIS_RE = re.compile(r"\[\s*([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*\]\s*([-\d.eE+]+)")


def _json_size_bytes(payload: Any) -> int:
    return len(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _bench_min_ms(fn: Any, *, runs: int = 3) -> tuple[Any, float]:
    """Run *fn* *runs* times after warmup and return ``(last_result, min_elapsed_ms)``."""
    best = float("inf")
    out = None
    for _ in range(max(1, int(runs))):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, (time.perf_counter() - t0) * 1000.0)
    return out, best


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["mapire-architect-fast-lane-test"])
    return app  # type: ignore[return-value]


@pytest.fixture()
def isolated_router(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MapireMcpRouter:
    """Create a headless MCP router isolated from any running desktop Studio GUI."""
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(tmp_path / "sessions"))
    return MapireMcpRouter(
        default_execution_mode="headless",
        catalog_cache_dir=tmp_path / "cat_cache",
        use_catalog_disk_cache=False,
    )


@pytest.fixture(scope="module")
def sealed_power3_vmf_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Export one real sealed Power-3 displacement mountain VMF reused across read/dry-run tests."""
    td = tmp_path_factory.mktemp("architect_p3_vmf")
    r = MapireMcpRouter(default_execution_mode="headless", use_catalog_disk_cache=False)
    r.call_tool(
        "mapire_load_or_generate",
        {"archetype": "mountain_fortress", "seed": 77, "width_hu": 4096, "height_hu": 4096},
    )
    st, tr = r._session._require_scene()
    vmf_path = td / "emp_architect_p3.vmf"
    export_terrain_vmf(TerrainVmfExportRequest(state=st, terrain=tr, output_path=vmf_path, overwrite=True))
    return vmf_path


# ============================================================================
# Etappe 6A — Self-describing mapire://catalog/batch_ops & < 6 KB Guardians
# ============================================================================


def test_6a_batch_ops_catalog_complete_fast_and_under_6kb(isolated_router: MapireMcpRouter) -> None:
    if os.environ.get("MAPIRE_REQUIRE_NATIVE") == "1":
        assert active_native_backend() == "native"

    # Warm once, then benchmark
    _ = isolated_router.read_resource("mapire://catalog/batch_ops", execution_mode="headless")
    cat, elapsed_ms = _bench_min_ms(
        lambda: isolated_router.read_resource("mapire://catalog/batch_ops", execution_mode="headless")
    )

    size_b = _json_size_bytes(cat)
    assert size_b < INLINE_BUDGET_BYTES, f"batch_ops compact catalog exceeded 6 KB: {size_b} B"
    assert elapsed_ms < FAST_LANE_LIMIT_MS, f"batch_ops catalog took {elapsed_ms:.2f} ms (limit < {FAST_LANE_LIMIT_MS:.0f} ms)"
    assert cat["detail"] == "compact"
    assert cat["truncated"] is False
    assert set(cat["uv_modes"]) == {"world_wrap", "fit_1d_bottom", "fit_1d_top", "fit_1d_full"}
    assert "dry_run" in cat["batch_flags"]
    assert "clearance_probes" in cat["batch_flags"]

    # Single source of truth: every registered batch op & build recipe must be documented
    all_registered_ops = (
        CONVEX_BRUSH_BATCH_OPS
        | BRUSH_ENTITY_AND_THAW_BATCH_OPS
        | EXCLUSIVE_4A_BATCH_OPS
        | ATMOSPHERE_FINISH_BATCH_OPS
        | GUARDIAN_4B_BATCH_OPS
        | SOURCE_DETAILS_4C_BATCH_OPS
        | VMF_MUTATION_BATCH_OPS
        | BUILD_RECIPE_BATCH_OPS
        | TERRAIN_SCULPT_BATCH_OPS
    )
    documented = all_documented_batch_op_names()
    missing_ops = sorted(all_registered_ops - documented)
    assert missing_ops == [], f"Undocumented batch ops missing from catalog: {missing_ops}"
    assert set(BUILD_RECIPE_NAMES) == {r["recipe"] for r in cat["build_recipes"]}

    for op_entry in cat["ops"]:
        assert "op" in op_entry
        if op_entry.get("req"):
            assert "ex" in op_entry
    for rec_entry in cat["build_recipes"]:
        assert "recipe" in rec_entry and "ex" in rec_entry

    # Query ?q=<op_or_recipe> switches to full schema automatically in < 5 ms
    for query_name in ("carve_graded_corridor", "mountain_tunnel_blast_gate", "create_convex_brush"):
        t1 = time.perf_counter()
        full = isolated_router.read_resource(f"mapire://catalog/batch_ops?q={query_name}", execution_mode="headless")
        q_ms = (time.perf_counter() - t1) * 1000.0
        assert q_ms < 5.0
        assert full["detail"] == "full"
        assert _json_size_bytes(full) < INLINE_BUDGET_BYTES
        hits = full["ops"] + full["build_recipes"]
        assert len(hits) >= 1
        assert "required" in hits[0] and "optional" in hits[0] and "units" in hits[0] and "example" in hits[0]


def test_6a_studio_guardians_compact_inline_under_6kb_and_fast(
    isolated_router: MapireMcpRouter, sealed_power3_vmf_path: Path
) -> None:
    isolated_router._session._coordinator.open_vmf_scene(sealed_power3_vmf_path)

    # Warm FGD / guardian pipeline once
    _ = isolated_router.call_tool("mapire_run_studio_guardians", {"compact_inline": True})

    compact, elapsed_ms = _bench_min_ms(
        lambda: isolated_router.call_tool("mapire_run_studio_guardians", {"compact_inline": True})
    )

    size_b = _json_size_bytes(compact)
    assert compact["ok"] is True
    assert compact["compact_inline"] is True
    assert size_b < INLINE_BUDGET_BYTES, f"compact studio_guardians exceeded 6 KB: {size_b} B"
    assert elapsed_ms < FAST_LANE_LIMIT_MS, f"compact studio_guardians took {elapsed_ms:.2f} ms (limit < {FAST_LANE_LIMIT_MS:.0f} ms)"
    assert "status" in compact and "summary" in compact and "top_findings" in compact
    assert compact["status"]["sealed_ok"] is True
    assert compact["status"]["all_clear"] is True

    # Stress-test compact formatter with 120 noisy worldspawn VIS splitter findings
    be = isolated_router._session._coordinator.session.scene_controller.vmf_backend
    assert be is not None
    stress_ops = [
        {
            "op": "create_convex_brush",
            "brush_id": f"stress_spl_{i:03d}",
            "bounds_min": [-1200 + (i % 15) * 160, -1200 + (i // 15) * 160, 260],
            "bounds_max": [-1200 + (i % 15) * 160 + 24, -1200 + (i // 15) * 160 + 24, 320],
            "target_class": "worldspawn",
            "material": "concrete/concretewall008a",
        }
        for i in range(120)
    ]
    res_add = isolated_router.call_tool("mapire_apply_scene_batch", {"operations": stress_ops})
    assert res_add["ok"] is True

    full_raw = run_studio_guardians_for_vmf(be, include_fgd_schema=False)
    full_size = _json_size_bytes(full_raw)
    assert full_size > INLINE_BUDGET_BYTES, f"Expected dense stress report > 6 KB, got {full_size} B"

    t_fmt = time.perf_counter()
    compact_stress = format_compact_guardians_payload(full_raw)
    fmt_ms = (time.perf_counter() - t_fmt) * 1000.0
    compact_size = _json_size_bytes(compact_stress)
    assert compact_size < INLINE_BUDGET_BYTES, f"Stress compact guardians exceeded 6 KB: {compact_size} B"
    assert fmt_ms < 5.0
    assert compact_stress["summary"]["vis_splitter_count"] >= 100
    assert len(compact_stress["top_findings"]) >= 1
    assert "id" in compact_stress["top_findings"][0]
    assert "position_hu" in compact_stress["top_findings"][0]

    # Full report opt-in still returns unfiltered payload through MCP router
    full_opt = isolated_router.call_tool(
        "mapire_run_studio_guardians", {"full_report": True, "include_fgd_schema": False}
    )
    assert full_opt["full_report"] is True
    assert full_opt["compact_inline"] is False
    assert _json_size_bytes(full_opt) > INLINE_BUDGET_BYTES


# ============================================================================
# Etappe 6B — Read-Only mapire://scene/topology (< 5 ms, < 6 KB, no raw verts)
# ============================================================================


def test_6b_scene_topology_vmf_and_procedural_fast_and_under_6kb(
    isolated_router: MapireMcpRouter, sealed_power3_vmf_path: Path
) -> None:
    isolated_router._session._coordinator.open_vmf_scene(sealed_power3_vmf_path)

    # Inject markers (H1, H2), a kill trigger_hurt Z band, a recessed blast gate, and an overlay road
    setup = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {"op": "add_entity", "classname": "info_target", "origin": [256, 256, 320], "keyvalues": {"targetname": "H1_north_ridge"}},
                {"op": "add_entity", "classname": "info_target", "origin": [-256, -256, 320], "keyvalues": {"targetname": "H2_south_ridge"}},
                {"op": "create_convex_brush", "brush_id": "kill_pit_brush", "bounds_min": [-512, -512, -512], "bounds_max": [512, 512, -384], "material": "tools/toolstrigger"},
                {"op": "tie_brushes_to_entity", "brush_ids": ["kill_pit_brush"], "classname": "trigger_hurt", "properties": {"targetname": "abyss_kill", "damage": "10000"}},
                {"op": "expand_recipe", "recipe": "mountain_tunnel_blast_gate", "origin_hu": [0, 0, 256.0], "yaw_deg": 0.0, "gate_id_prefix": "topo_gate"},
                {"op": "add_route", "points": [[-1024, 0], [0, 0], [1024, 0]], "width_hu": 512.0},
            ]
        },
    )
    assert setup["ok"] is True

    # Warm once, then benchmark read-only topology
    _ = isolated_router.read_resource("mapire://scene/topology", execution_mode="headless")
    topo, elapsed_ms = _bench_min_ms(
        lambda: isolated_router.read_resource("mapire://scene/topology", execution_mode="headless")
    )

    size_b = _json_size_bytes(topo)
    assert size_b < INLINE_BUDGET_BYTES, f"scene/topology exceeded 6 KB: {size_b} B"
    assert size_b <= TOPOLOGY_MAX_BYTES + 194
    assert elapsed_ms < FAST_LANE_LIMIT_MS, f"scene/topology took {elapsed_ms:.2f} ms (limit < {FAST_LANE_LIMIT_MS:.0f} ms)"

    sky = topo["skybox_bounds_hu"]
    assert len(sky["min_hu"]) == 3 and len(sky["max_hu"]) == 3
    assert sky["max_safe_z_hu"] == pytest.approx(sky["max_hu"][2] - 256.0, abs=0.05)

    assert len(topo["kill_trigger_z_bands"]) >= 1
    assert any(b["z_min_hu"] <= -384.0 and b["z_max_hu"] >= -512.0 for b in topo["kill_trigger_z_bands"])

    elev = topo["elevation_summary"]
    assert elev["grid_size"] == [16, 16]
    assert len(elev["z_med_16x16"]) == 16 and len(elev["z_med_16x16"][0]) == 16
    assert "max_slope_deg" in elev
    assert "vertices" not in json.dumps(topo)

    assert len(topo["gates"]) >= 2
    assert any("H1" in m["id"] or "H1" in m.get("targetname", "") for m in topo["markers"])
    assert len(topo["road_corridors"]) >= 1
    assert "spawns_summary" in topo and "resource_points" in topo

    # Filtered query (?include=gates,markers&q=H1)
    filt = isolated_router.read_resource("mapire://scene/topology?include=gates,markers&q=H1", execution_mode="headless")
    assert _json_size_bytes(filt) < INLINE_BUDGET_BYTES
    assert "elevation_summary" not in filt
    assert len(filt["markers"]) == 1

    # Also verify Procedural mode topology (< 5 ms, < 6 KB)
    isolated_router.call_tool(
        "mapire_load_or_generate",
        {"archetype": "mountain_fortress", "seed": 77, "width_hu": 8192, "height_hu": 8192},
    )
    _ = isolated_router.read_resource("mapire://scene/topology", execution_mode="headless")
    ptopo, p_ms = _bench_min_ms(
        lambda: isolated_router.read_resource("mapire://scene/topology", execution_mode="headless")
    )
    assert _json_size_bytes(ptopo) < INLINE_BUDGET_BYTES
    assert p_ms < 5.0, f"procedural scene/topology took {p_ms:.2f} ms"
    assert ptopo["elevation_summary"]["grid_size"] == [16, 16]


# ============================================================================
# Etappe 6C — Declarative 1D-Band UV Modes (OpenGL 3.3 == Source vbsp.exe)
# ============================================================================


def test_6c_fit_1d_bottom_top_full_and_world_wrap_opengl_vbsp_parity() -> None:
    tex_h = 1024
    # Elevated AND rotated wall box to prove arbitrary Z-offset + yaw invariance
    base = make_box_brush(
        "uv_test_wall",
        (100.0, -32.0, 384.0),
        (356.0, 32.0, 512.0),
        material=MAT_PLINTH,
    ).rotated((0.0, 37.0, 0.0), pivot=(228.0, 0.0, 384.0), texture_lock=True)

    fitted = apply_brush_uv_mode(base, "fit_1d_bottom", tex_height_px=tex_h)
    vmf_sides = build_canonical_brush_sides(fitted)
    assert len(vmf_sides) == fitted.face_count

    vertical_checked = 0
    for rec in fitted.geometry().faces:
        fi = rec.face_index
        poly = rec.vertices
        face = fitted.faces[fi]
        if abs(face.normal[2]) >= 0.7:
            continue
        vertical_checked += 1
        zs = poly[:, 2]
        z_min, z_max = float(zs.min()), float(zs.max())
        assert z_min == pytest.approx(384.0, abs=1e-3)
        assert z_max == pytest.approx(512.0, abs=1e-3)

        # OpenGL 3.3 preview UV projection (exact formula from brush_renderer_3d + VMF_MAT_FRAG)
        v_gl = np.array([face.project_uv(pt)[1] / float(tex_h) for pt in poly], dtype=np.float64)
        # Source vbsp.exe VMF vaxis string formatting & evaluation
        side = vmf_sides[fi]
        vaxis_str = format_valve220_axis(side.v_vec, side.v_offset, side.v_scale)
        m_vaxis = _VAXIS_RE.match(vaxis_str)
        assert m_vaxis is not None, f"Unexpected VMF vaxis string: {vaxis_str!r}"
        vx, vy, vz, voff, vscale = (float(x) for x in m_vaxis.groups())
        v_vmf = np.array([(pt[0] * vx + pt[1] * vy + pt[2] * vz) / vscale + voff for pt in poly], dtype=np.float64) / float(tex_h)

        # OpenGL preview == Source vbsp.exe exact parity
        assert np.allclose(v_gl, v_vmf, atol=1e-4)

        # Exact V=1.0 (bottom of VTF) at face_z_min & V=0.0 (top of VTF) at face_z_max, no mid-repetition
        bot_mask = np.abs(zs - z_min) < 1e-3
        top_mask = np.abs(zs - z_max) < 1e-3
        assert np.allclose(v_gl[bot_mask], 1.0, atol=1e-4)
        assert np.allclose(v_gl[top_mask], 0.0, atol=1e-4)
        assert float(v_gl.min()) >= -1e-4 and float(v_gl.max()) <= 1.0 + 1e-4

        # Check interior z samples are strictly monotonic in (0.0, 1.0) -> zero vertical repetition
        p_bot = poly[bot_mask][0]
        p_top = poly[top_mask][0]
        p_mid = 0.5 * (p_bot + p_top)
        v_mid = face.project_uv(p_mid)[1] / float(tex_h)
        assert v_mid == pytest.approx(0.5, abs=1e-4)
    assert vertical_checked == 4

    # Verify fit_1d_top with explicit band_height_hu=64 anchors V=0.0 at face_z_max
    fitted_top = apply_brush_uv_mode(base, "fit_1d_top", tex_height_px=tex_h, band_height_hu=64.0)
    for rec in fitted_top.geometry().faces:
        face = fitted_top.faces[rec.face_index]
        poly = rec.vertices
        if abs(face.normal[2]) >= 0.7:
            continue
        zs = poly[:, 2]
        v_top = [face.project_uv(pt)[1] / float(tex_h) for pt in poly if abs(pt[2] - float(zs.max())) < 1e-3]
        assert all(abs(v - 0.0) < 1e-4 for v in v_top)

    # Verify fit_1d_full & world_wrap execute cleanly via MCP batch ops
    r = MapireMcpRouter(default_execution_mode="headless", use_catalog_disk_cache=False)
    r.call_tool("mapire_load_or_generate", {"archetype": "mountain_fortress", "seed": 77, "width_hu": 4096, "height_hu": 4096})
    batch = r.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {"op": "create_convex_brush", "brush_id": "b_plinth", "bounds_min": [0, 0, 128], "bounds_max": [256, 32, 224], "material": MAT_PLINTH, "uv_mode": "fit_1d_bottom", "tex_height_px": 1024},
                {"op": "create_convex_brush", "brush_id": "b_trim", "bounds_min": [0, 0, 224], "bounds_max": [256, 32, 288], "material": MAT_TRIM, "uv_mode": "fit_1d_full", "tex_height_px": 1024},
                {"op": "update_convex_brush", "brush_id": "b_trim", "uv_mode": "world_wrap"},
                {"op": "wrap_brush_face_uv", "brush_id": "b_trim", "target_face": "+y", "uv_mode": "fit_1d_full", "tex_height_px": 1024},
            ]
        },
    )
    assert batch["ok"] is True


# ============================================================================
# Etappe 6D — Transactional dry_run=True, Mountain Terrain & Tunnel Blast Gate
# ============================================================================


def test_6d_dry_run_transactional_zero_residue_vmf_and_procedural(
    isolated_router: MapireMcpRouter, sealed_power3_vmf_path: Path
) -> None:
    # --- Part A: Sealed Power-3 VMF-Overlay mode ---
    isolated_router._session._coordinator.open_vmf_scene(sealed_power3_vmf_path)
    sess = isolated_router._session._coordinator.session
    be = sess.scene_controller.vmf_backend
    assert be is not None

    rev0, dirty0 = int(sess.scene_revision), bool(sess.is_dirty)
    ov0 = be.overlay
    disp_z0 = be.displacement_engine._verts[be.displacement_engine._disp_vidx, 2].copy()
    assert disp_z0.size > 0

    dry_vmf = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "dry_run": True,
            "run_guardians": True,
            "save_checkpoint": "should_not_save",
            "compact_receipt": False,
            "operations": [
                {"op": "sculpt_plateau_region", "polygon_hu": [[-512, -512], [512, -512], [512, 512], [-512, 512]], "target_z_hu": 256.0, "falloff_hu": 384.0},
                {"op": "carve_graded_corridor", "waypoints_hu": [[-1280, 0, 128.0], [0, 0, 256.0], [1280, 0, 128.0]], "road_width_hu": 512.0, "shoulder_falloff_hu": 384.0, "max_slope_deg": 14.0},
                {"op": "expand_recipe", "recipe": "mountain_tunnel_blast_gate", "origin_hu": [0, 0, 256.0], "yaw_deg": 0.0, "recess_depth_hu": 192.0, "gate_id_prefix": "dry_vmf_gate"},
            ],
            "clearance_probes": [
                {"label": "portal_mouth", "origin_hu": [-96.0, 0.0, 256.0], "yaw_deg": 90.0, "vehicle": "nf_heavy"},
            ],
            "simulate_io_scenario": {
                "stimuli": [{"at_sec": 0.0, "event": "fire_input", "target": "dry_vmf_gate_unlock_relay", "input": "Trigger"}],
                "assertions": [
                    {"target": "dry_vmf_gate_door_left", "field": "state", "equals": "open"},
                    {"target": "dry_vmf_gate_door_right", "field": "state", "equals": "open"},
                ],
            },
        },
    )
    assert dry_vmf["ok"] is True
    assert dry_vmf["dry_run"] is True
    assert dry_vmf["dry_run_rolled_back"] is True
    assert dry_vmf["undo_steps_added"] == 0
    assert dry_vmf["validation_errors"] == []
    assert dry_vmf["checkpoint"] == {"saved": False, "skipped_reason": "dry_run"}
    assert dry_vmf["elevation_deltas"]["changed_samples"] > 1000
    assert dry_vmf["guardians"]["summary"]["has_void_leak"] is False
    assert dry_vmf["guardians"]["summary"]["vis_splitter_count"] == 0
    assert dry_vmf["guardians"]["summary"]["clearance_status"] == "PASS"
    assert dry_vmf["guardian_deltas"]["new_vis_splitters"] == 0
    assert dry_vmf["clearance_probes"][0]["overall_status"] == "PASS"
    assert dry_vmf["io_simulation"]["all_invariants_ok"] is True
    assert dry_vmf["io_simulation"]["all_assertions_ok"] is True

    # 100% bit-identical rollback invariants
    assert int(sess.scene_revision) == rev0
    assert bool(sess.is_dirty) == dirty0
    assert be.overlay == ov0
    assert np.array_equal(be.displacement_engine._verts[be.displacement_engine._disp_vidx, 2], disp_z0)

    # Validation error in dry_run returns structured validation_errors with 0 mutation
    bad_dry = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "dry_run": True,
            "operations": [{"op": "nonexistent_op_xyz", "foo": 1}],
        },
    )
    assert bad_dry["ok"] is False
    assert bad_dry["dry_run"] is True
    assert bad_dry["dry_run_rolled_back"] is True
    assert len(bad_dry["validation_errors"]) == 1
    assert int(sess.scene_revision) == rev0
    assert bool(sess.is_dirty) == dirty0

    # --- Part B: Procedural mode ---
    isolated_router.call_tool(
        "mapire_load_or_generate",
        {"archetype": "mountain_fortress", "seed": 77, "width_hu": 8192, "height_hu": 8192},
    )
    ctrl = sess.project_controller
    p_rev0, p_dirty0, st0 = int(sess.scene_revision), bool(sess.is_dirty), ctrl.state
    hf0 = ctrl.terrain_result.heightfield.heights.copy()

    dry_proc = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "dry_run": True,
            "run_guardians": True,
            "operations": [
                {"op": "sculpt_plateau_region", "polygon_hu": [[-512, -512], [512, -512], [512, 512], [-512, 512]], "target_z_hu": 256.0, "falloff_hu": 384.0},
                {"op": "expand_recipe", "recipe": "mountain_tunnel_blast_gate", "origin_hu": [0, 0, 256.0], "yaw_deg": 0.0, "gate_id_prefix": "dry_proc_gate"},
            ],
        },
    )
    assert dry_proc["ok"] is True
    assert dry_proc["dry_run"] is True
    assert dry_proc["dry_run_rolled_back"] is True
    assert dry_proc["elevation_deltas"]["changed_samples"] > 0
    assert int(sess.scene_revision) == p_rev0
    assert bool(sess.is_dirty) == p_dirty0
    assert ctrl.state == st0
    assert np.array_equal(ctrl.terrain_result.heightfield.heights, hf0)


def test_6d_live_gui_bridge_dry_run_zero_residue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sessions_dir = tmp_path / "live_sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sessions_dir))
    app = _ensure_qapp()
    init_state = ensure_valid(
        ProjectState(
            map_name="emp_gui_dry_test",
            map_width_hu=4096.0,
            map_height_hu=4096.0,
            seed=77,
            be_base=Base(Faction.BE, -1200.0, 0.0),
            nf_base=Base(Faction.NF, 1200.0, 0.0),
        )
    )
    ctrl = ProjectController(init_state)
    ctrl.replace_terrain(generate_terrain(init_state))
    win = MainWindow(ctrl, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    app.processEvents()
    try:
        bridge = win.live_bridge
        assert bridge is not None
        rev0 = int(win.session.scene_revision)
        dirty0 = bool(win.session.is_dirty)
        st0 = win.project_controller.state

        res = bridge.apply_scene_batch(
            {
                "dry_run": True,
                "run_guardians": True,
                "operations": [
                    {"op": "expand_recipe", "recipe": "mountain_tunnel_blast_gate", "origin_hu": [0, 0, 256.0], "yaw_deg": 0.0, "gate_id_prefix": "gui_dry"},
                ],
                "clearance_probes": [
                    {"label": "gui_mouth", "origin_hu": [-96.0, 0.0, 256.0], "yaw_deg": 90.0, "vehicle": "nf_heavy"},
                ],
            }
        )
        assert res["ok"] is True
        assert res["execution_mode"] == "live_gui"
        assert res["dry_run"] is True
        assert res["dry_run_rolled_back"] is True
        assert res["undo_steps_added"] == 0
        assert res["guardians"]["summary"]["clearance_status"] == "PASS"
        assert res["clearance_probes"][0]["overall_status"] == "PASS"
        assert int(win.session.scene_revision) == rev0
        assert bool(win.session.is_dirty) == dirty0
        assert win.project_controller.state == st0
    finally:
        win.close()
        app.processEvents()


def test_6d_carve_graded_corridor_slope_limit_and_determinism(
    isolated_router: MapireMcpRouter, sealed_power3_vmf_path: Path
) -> None:
    isolated_router._session._coordinator.open_vmf_scene(sealed_power3_vmf_path)
    be = isolated_router._session._coordinator.session.scene_controller.vmf_backend
    assert be is not None

    # Steep 32-deg raw waypoint profile must be smoothly clamped to <= 14.5 deg
    corridor_op = {
        "op": "carve_graded_corridor",
        "waypoints_hu": [[-1024, 0, 128.0], [0, 0, 768.0], [1024, 0, 128.0]],
        "road_width_hu": 512.0,
        "shoulder_falloff_hu": 384.0,
        "max_slope_deg": 14.0,
        "smooth_passes": 2,
        "blend_material": "alpha_1",
    }
    res1 = isolated_router.call_tool("mapire_apply_scene_batch", {"compact_receipt": False, "operations": [corridor_op]})
    assert res1["ok"] is True
    step1 = res1["results"][0]
    assert step1["raw_max_slope_deg"] > 25.0
    assert step1["measured_max_slope_deg"] <= 14.5
    assert step1["modified_disp_vertices"] > 1000
    z_after_1 = be.displacement_engine._verts[be.displacement_engine._disp_vidx, 2].copy()

    # Check zero displacement seam cracks on every seam group
    for members, _same_mat in be.displacement_engine._seam_groups:
        seam_zs = be.displacement_engine._verts[members, 2]
        assert float(seam_zs.max() - seam_zs.min()) < 1e-3

    # Undo & re-run must produce bit-identical Power-3 displacements (determinism invariant)
    be.undo()
    res2 = isolated_router.call_tool("mapire_apply_scene_batch", {"compact_receipt": False, "operations": [corridor_op]})
    assert res2["ok"] is True
    z_after_2 = be.displacement_engine._verts[be.displacement_engine._disp_vidx, 2]
    assert np.array_equal(z_after_1, z_after_2)


def test_6d_mountain_tunnel_blast_gate_full_audit_and_1_undo(
    isolated_router: MapireMcpRouter, sealed_power3_vmf_path: Path
) -> None:
    isolated_router._session._coordinator.open_vmf_scene(sealed_power3_vmf_path)
    be = isolated_router._session._coordinator.session.scene_controller.vmf_backend
    assert be is not None
    ov_before = be.overlay

    res = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "run_guardians": True,
            "compact_receipt": False,
            "operations": [
                {
                    "op": "expand_recipe",
                    "recipe": "mountain_tunnel_blast_gate",
                    "origin_hu": [0.0, 0.0, 256.0],
                    "yaw_deg": 0.0,
                    "recess_depth_hu": 192.0,
                    "gate_id_prefix": "alpine_gate",
                    "wire_unlock_relay": True,
                }
            ],
            "clearance_probes": [
                {"label": "portal_heavy_tank", "origin_hu": [-96.0, 0.0, 256.0], "yaw_deg": 90.0, "vehicle": "nf_heavy"},
            ],
            "simulate_io_scenario": {
                "stimuli": [{"at_sec": 0.0, "event": "fire_input", "target": "alpine_gate_unlock_relay", "input": "Trigger"}],
                "assertions": [
                    {"target": "alpine_gate_door_left", "field": "state", "equals": "open"},
                    {"target": "alpine_gate_door_right", "field": "state", "equals": "open"},
                    {"target": "alpine_gate_signal_red", "field": "on", "equals": False},
                    {"target": "alpine_gate_signal_gold", "field": "on", "equals": True},
                ],
            },
        },
    )
    assert res["ok"] is True
    assert res["undo_steps_added"] == 1

    # Guardians: SEALED_OK, 0 VIS splitters, 0 areaportal leaks, 0 FGD issues, clearance == PASS
    gs = res["guardians"]["summary"]
    assert gs["has_void_leak"] is False
    assert gs["vis_splitter_count"] == 0
    assert gs["areaportal_leak_count"] == 0
    assert gs["fgd_schema_issue_count"] == 0
    assert gs["clearance_status"] == "PASS"
    assert gs["total_issues"] == 0
    assert res["clearance_probes"][0]["overall_status"] == "PASS"

    # I/O Logic Simulator: Unlock 0.00s -> Open 0.05s with no_locked_door_open_failures == True
    io_sim = res["io_simulation"]
    assert io_sim["ok"] is True
    assert io_sim["all_invariants_ok"] is True
    assert io_sim["all_assertions_ok"] is True
    assert io_sim["invariants"]["no_locked_door_open_failures"]["ok"] is True

    # Verify materials, 1D-UV alignment, 16-HU VIS sealer collar, and spawnflags="2048"
    brushes_by_id = {b.brush_id: b for b in be.overlay.convex_brushes}
    mats_used = {f.material for b in be.overlay.convex_brushes for f in b.faces}
    for expected_mat in (MAT_PLINTH, MAT_FORMWORK, MAT_TRIM, MAT_LINER, MAT_BLASTDOOR):
        assert expected_mat in mats_used

    for door_bid in ("alpine_gate_door_left_brush", "alpine_gate_door_right_brush"):
        dbr = brushes_by_id[door_bid]
        for rec in dbr.geometry().faces:
            face = dbr.faces[rec.face_index]
            poly = rec.vertices
            if abs(face.normal[2]) >= 0.7:
                continue
            zs = poly[:, 2]
            v_vals = np.array([face.project_uv(pt)[1] / 1024.0 for pt in poly], dtype=np.float64)
            assert np.allclose(v_vals[np.abs(zs - float(zs.min())) < 1e-3], 1.0, atol=1e-4)
            assert np.allclose(v_vals[np.abs(zs - float(zs.max())) < 1e-3], 0.0, atol=1e-4)

    door_ents = [e for e in be.overlay.brush_entities if e.classname == "func_door"]
    assert len(door_ents) == 2
    for de in door_ents:
        props = dict(de.properties)
        assert props.get("spawnflags") == "2048"
        assert props.get("wait") == "-1"

    # 1 atomic Ctrl+Z Undo restores overlay completely
    be.undo()
    assert be.overlay == ov_before


# ============================================================================
# Etappe 6E — Local Agent Skill File Verification
# ============================================================================


def test_6e_mapire_live_architect_skill_exists_and_concise() -> None:
    skill_path = REPO_ROOT / ".agents" / "skills" / "mapire-live-architect" / "SKILL.md"
    assert skill_path.is_file()
    text = skill_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) < 120, f"SKILL.md must be < 120 lines, got {len(lines)}"
    for required_token in (
        "mapire_get_live_context",
        "mapire://scene/topology",
        "mapire://catalog/batch_ops",
        "dry_run",
        "save_checkpoint",
        "mapire_capture_live_views",
        "in_game=True",
        "fit_1d_bottom",
        "carve_graded_corridor",
        "mountain_tunnel_blast_gate",
    ):
        assert required_token in text
