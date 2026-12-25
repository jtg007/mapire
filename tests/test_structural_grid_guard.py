"""Tests for Structural Grid Guard and Leak Radar unverified-seed status (Blank VMF Stage 1B)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.agent_guardians import format_compact_guardians_payload, run_studio_guardians_for_vmf
from core.agent_scene_batch import BatchValidationError, validate_and_build_vmf_batch
from core.convex_brush import make_box_brush
from core.live_leak_radar import scan_live_leaks, scan_live_leaks_for_vmf
from core.scene.bvh_composite import CompositeBVH
from core.scene.interfaces import SceneAnchors, SceneBounds, TriangleMeshData
from core.scene.overlay import AddedEntity, VmfOverlayDocument, load_overlay_sidecar, save_overlay_sidecar
from core.scene.vmf_backend import VmfOverlaySceneBackend
from core.scene.vmf_surface_store import VmfBaseSceneData, VmfLoadStats
from core.structural_grid_guard import (
    DEFAULT_BLANK_VMF_GRID_HU,
    VALID_STRUCTURAL_GRID_HU,
    normalize_structural_grid_hu,
)


def _make_blank_backend(grid_hu: int | None = 16) -> VmfOverlaySceneBackend:
    empty_mesh = TriangleMeshData(
        vertices=np.zeros((0, 3), dtype=np.float32),
        indices=np.zeros((0, 3), dtype=np.int32),
        surface_kinds=np.zeros((0,), dtype=np.uint8),
        source_ids=np.zeros((0,), dtype=np.int32),
        face_colors=np.zeros((0, 3), dtype=np.float32),
        vertex_normals=np.zeros((0, 3), dtype=np.float32),
        vertex_uvs=np.zeros((0, 2), dtype=np.float32),
        vertex_alphas=np.zeros((0,), dtype=np.float32),
        material_ids=np.zeros((0,), dtype=np.int32),
        material_names=(),
    )
    bvh = CompositeBVH.from_mesh(empty_mesh)
    bounds = SceneBounds(-1024.0, 1024.0, -1024.0, 1024.0, 0.0, 0.0)
    hf = bvh.derive_primary_heightfield(bounds, grid_width=33, grid_height=33)
    base = VmfBaseSceneData(
        scene_name="emp_grid_test",
        source_vmf_path="/virtual/emp_grid_test.vmf",
        source_vmf_sha256="a" * 64,
        bounds=bounds,
        mesh=empty_mesh,
        primary_heightfield=hf,
        objects=(),
        anchors=SceneAnchors(),
        inspection_volumes=(),
        warnings=(),
        stats=VmfLoadStats(),
        bvh=bvh,
    )
    init_doc = VmfOverlayDocument(
        source_vmf="emp_grid_test.vmf",
        source_vmf_sha256=base.source_vmf_sha256,
        structural_grid_hu=grid_hu,
    )
    return VmfOverlaySceneBackend(base, initial_overlay=init_doc)


def test_structural_grid_hu_validation_and_sidecar_roundtrip(tmp_path: Path) -> None:
    assert DEFAULT_BLANK_VMF_GRID_HU == 16
    assert VALID_STRUCTURAL_GRID_HU == (16, 32, 64)
    assert normalize_structural_grid_hu(None) is None
    assert normalize_structural_grid_hu(0) is None
    for g in (16, 32, 64):
        assert normalize_structural_grid_hu(g) == g
    with pytest.raises(ValueError):
        normalize_structural_grid_hu(5)
    with pytest.raises(ValueError):
        normalize_structural_grid_hu(-16)

    doc_none = VmfOverlayDocument(source_vmf="a.vmf", source_vmf_sha256="0" * 64)
    assert "structural_grid_hu" not in doc_none.to_dict()

    doc_16 = doc_none.with_structural_grid_hu(16)
    sc = tmp_path / "a.mapire.json"
    save_overlay_sidecar(doc_16, sc)
    reloaded = load_overlay_sidecar(sc)
    assert reloaded.structural_grid_hu == 16


def test_worldspawn_snapping_and_rotation_guard_in_batch() -> None:
    be = _make_blank_backend(grid_hu=16)

    # Off-grid worldspawn box snaps cleanly onto 16-HU grid; thin 5-HU wall expands to 16 HU.
    doc, _ = validate_and_build_vmf_batch(
        be,
        [
            {
                "op": "create_convex_brush",
                "brush_id": "wall_north",
                "target_class": "worldspawn",
                "bounds_min": [1.3, 255.6, -0.4],
                "bounds_max": [511.7, 260.1, 127.8],
            },
            {
                "op": "push_pull_brush_face",
                "brush_id": "wall_north",
                "face_selector": "+z",
                "delta_hu": 19.2,
            },
            # func_detail stays freely off-grid and rotatable!
            {
                "op": "create_convex_brush",
                "brush_id": "angled_prop_pillar",
                "target_class": "func_detail",
                "origin": [13.5, 17.25, 0.0],
                "size_hu": [25.0, 25.0, 93.0],
                "yaw_degrees": 37.5,
            },
        ],
    )
    be.apply_overlay(doc)

    wall = next(b for b in be.overlay.convex_brushes if b.brush_id == "wall_north")
    g_wall = wall.geometry()
    assert g_wall.bounds_min == (0.0, 256.0, 0.0)
    assert g_wall.bounds_max == (512.0, 272.0, 144.0)  # 128 + snapped 16 HU push

    # Non-90° rotation on worldspawn must be rejected with clear error code.
    with pytest.raises(BatchValidationError) as ei:
        validate_and_build_vmf_batch(
            be,
            [
                {
                    "op": "create_convex_brush",
                    "target_class": "worldspawn",
                    "origin": [0, 0, 0],
                    "size_hu": [128, 16, 128],
                    "yaw_degrees": 37.0,
                }
            ],
        )
    assert ei.value.code == "OFF_GRID_WORLDSPAWN_ROTATION"

    # Non-90° update rotate on worldspawn is also rejected unless explicitly overridden.
    with pytest.raises(BatchValidationError) as ei2:
        validate_and_build_vmf_batch(
            be,
            [{"op": "update_convex_brush", "brush_id": "wall_north", "rotate": [0.0, 22.5, 0.0]}],
        )
    assert ei2.value.code == "OFF_GRID_WORLDSPAWN_ROTATION"

    # Explicit opt-out allows off-grid worldspawn when intentionally requested.
    doc_opt, _ = validate_and_build_vmf_batch(
        be,
        [
            {
                "op": "create_convex_brush",
                "brush_id": "custom_angled_sealer",
                "target_class": "worldspawn",
                "origin": [0, 0, 0],
                "size_hu": [128, 16, 128],
                "yaw_degrees": 45.0,
                "allow_off_grid_worldspawn": True,
            }
        ],
    )
    assert any(b.brush_id == "custom_angled_sealer" for b in doc_opt.convex_brushes)

    # Per-step override to 64-HU grid works deterministically.
    doc_64, _ = validate_and_build_vmf_batch(
        be,
        [
            {
                "op": "create_convex_brush",
                "brush_id": "coarse_floor",
                "target_class": "worldspawn",
                "bounds_min": [10.0, 10.0, -50.0],
                "bounds_max": [250.0, 250.0, -5.0],
                "grid_snap_hu": 64,
            }
        ],
    )
    coarse = next(b for b in doc_64.convex_brushes if b.brush_id == "coarse_floor")
    assert coarse.geometry().bounds_min == (0.0, 0.0, -64.0)
    assert coarse.geometry().bounds_max == (256.0, 256.0, 0.0)


def test_leak_radar_unverified_status_on_empty_and_seedless_sealed_room() -> None:
    be = _make_blank_backend(grid_hu=16)

    # 1) Empty scene (0 solids, 0 entities): NOT verified, NOT a leak (so first wall batch won't roll back).
    rep_empty = scan_live_leaks_for_vmf(be)
    assert rep_empty.code == "NO_SEALING_GEOMETRY"
    assert rep_empty.has_leak is False
    assert rep_empty.seal_verified is False
    assert "Unverified" in rep_empty.message

    g_empty = run_studio_guardians_for_vmf(be, include_clearance=False)
    assert g_empty["summary"]["seal_verified"] is False
    assert g_empty["summary"]["leak_radar_code"] == "NO_SEALING_GEOMETRY"
    c_empty = format_compact_guardians_payload(g_empty)
    assert c_empty["leak_radar"]["seal_verified"] is False
    assert "Unverified" in c_empty["leak_radar"].get("message", "")

    # 2) Build a 100% sealed box (floor, 4 walls, skybox ceiling) with 0 entities.
    t = 32.0
    sealed_brushes = (
        make_box_brush("b_floor", (-256, -256, -t), (256, 256, 0), target_class="worldspawn"),
        make_box_brush("b_ceil", (-256, -256, 256), (256, 256, 256 + t), material="tools/toolsskybox", target_class="worldspawn"),
        make_box_brush("b_north", (-256, 256 - t, 0), (256, 256, 256), target_class="worldspawn"),
        make_box_brush("b_south", (-256, -256, 0), (256, -256 + t, 256), target_class="worldspawn"),
        make_box_brush("b_east", (256 - t, -256 + t, 0), (256, 256 - t, 256), target_class="worldspawn"),
        make_box_brush("b_west", (-256, -256 + t, 0), (-256 + t, 256 - t, 256), target_class="worldspawn"),
    )
    be.apply_overlay(be.overlay.with_convex_brushes(sealed_brushes))

    rep_noseed = scan_live_leaks_for_vmf(be)
    assert rep_noseed.code == "NO_ENTITIES"
    assert rep_noseed.has_leak is False
    assert rep_noseed.seal_verified is False
    assert "no seed entity" in rep_noseed.message.lower()

    g_noseed = run_studio_guardians_for_vmf(be, include_clearance=False)
    assert g_noseed["summary"]["seal_verified"] is False
    assert g_noseed["summary"]["leak_radar_code"] == "NO_ENTITIES"

    # 3) Place an interior seed entity -> now flood-fill actively verifies SEALED_OK!
    spawn = AddedEntity(entity_id="add_0001", classname="emp_info_player_imp", origin=(0.0, 0.0, 64.0))
    be.apply_overlay(be.overlay.with_added_entity(spawn))
    rep_ok = scan_live_leaks_for_vmf(be)
    assert rep_ok.code == "SEALED_OK"
    assert rep_ok.has_leak is False
    assert rep_ok.seal_verified is True

    g_ok = run_studio_guardians_for_vmf(be, include_clearance=False)
    assert g_ok["summary"]["seal_verified"] is True
    assert g_ok["summary"]["leak_radar_code"] == "SEALED_OK"


def test_direct_scan_live_leaks_empty_solids_with_entity_still_reports_leak() -> None:
    from core.live_leak_radar import LeakEntitySeed

    rep = scan_live_leaks(entities=(LeakEntitySeed("e1", "info_player_start", (0.0, 0.0, 32.0)),))
    assert rep.code == "NO_SEALING_GEOMETRY"
    assert rep.has_leak is True
    assert rep.seal_verified is False


def test_studio_guardians_ui_badge_is_warn_when_unverified_and_accent_when_sealed() -> None:
    from types import SimpleNamespace
    from ui.studio_guardians_ops import run_studio_guardians_scan_ui

    be = _make_blank_backend(grid_hu=16)
    captured: list[dict[str, object]] = []

    class _FakeCard:
        def set_scan_results(self, **kwargs: object) -> None:
            captured.append(dict(kwargs))

    class _FakeStatusBar:
        def showMessage(self, *_a: object, **_kw: object) -> None:
            pass

    win = SimpleNamespace(
        session=SimpleNamespace(is_vmf_overlay_mode=True),
        scene_controller=SimpleNamespace(vmf_backend=be),
        vmf_inspector_panel=SimpleNamespace(check_tab=SimpleNamespace(guardians_card=_FakeCard())),
        procedural_check_tab=None,
        _viewport_3d=None,
        statusBar=lambda: _FakeStatusBar(),
    )

    # Empty -> Unverified (Empty), warn tone (NOT green All Clear)
    run_studio_guardians_scan_ui(win, show_overlays=False)  # type: ignore[arg-type]
    assert captured[-1]["badge_text"] == "Unverified (Empty)"
    assert captured[-1]["badge_tone"] == "warn"

    # Sealed room, 0 entities -> Unverified (No Seed), warn tone
    t = 32.0
    sealed = (
        make_box_brush("b_floor", (-256, -256, -t), (256, 256, 0), target_class="worldspawn"),
        make_box_brush("b_ceil", (-256, -256, 256), (256, 256, 256 + t), material="tools/toolsskybox", target_class="worldspawn"),
        make_box_brush("b_north", (-256, 256 - t, 0), (256, 256, 256), target_class="worldspawn"),
        make_box_brush("b_south", (-256, -256, 0), (256, -256 + t, 256), target_class="worldspawn"),
        make_box_brush("b_east", (256 - t, -256 + t, 0), (256, 256 - t, 256), target_class="worldspawn"),
        make_box_brush("b_west", (-256, -256 + t, 0), (-256 + t, 256 - t, 256), target_class="worldspawn"),
    )
    be.apply_overlay(be.overlay.with_convex_brushes(sealed))
    run_studio_guardians_scan_ui(win, show_overlays=False)  # type: ignore[arg-type]
    assert captured[-1]["badge_text"] == "Unverified (No Seed)"
    assert captured[-1]["badge_tone"] == "warn"

    # Add interior seed entity -> All Clear, accent tone
    be.apply_overlay(be.overlay.with_added_entity(AddedEntity("add_0001", "emp_info_player_imp", (0.0, 0.0, 64.0))))
    run_studio_guardians_scan_ui(win, show_overlays=False)  # type: ignore[arg-type]
    assert captured[-1]["badge_text"] == "All Clear"
    assert captured[-1]["badge_tone"] == "accent"
