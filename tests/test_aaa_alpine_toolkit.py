"""Empirical hardening test suite for Mapire 3.2 Triple-A Engine & MCP Toolkit (Etappen 7A–7E).

Runs strictly inside ``tmp_path`` (never mutates ``saves/``, ``.cache/``, or ``TODO.md``) under
``QT_QPA_PLATFORM=offscreen MAPIRE_BACKEND=native MAPIRE_REQUIRE_NATIVE=1`` and verifies:

- **7A**: Intra-batch BVH invalidation after ``sculpt_plateau_region`` so subsequent
  ``place_mprefab`` / ``place_entity`` with ``drop_to_ground=True`` land on the exact new
  post-sculpt Z while explicit non-zero ``origin[2]`` is preserved; immediate live
  ``.mprefab`` GL mesh + ``.phy`` collision hull autoload with zero fallback boxes;
  4-way ``mirror_x`` symmetry invariants (outward normals / 0 inverted solids, reflected
  ``func_door`` ``movedir``, and ``0.000 HU`` mirror error on brushes, doors & spline overlays).
- **7B**: ``sculpt_alpine_ridge`` high crest curvature vs. smooth plateau with ``0.000 HU``
  cross-patch displacement seam error; ``erode_terrain_region`` with structure/polygon
  protection; physical ``recompute_displacement_alpha`` (``> 36° -> alpha >= 220`` rock,
  ``< 18° -> alpha <= 35`` snow).
- **7C**: Gapless chained 4-corner ``place_spline_overlay_ribbon`` segments with valid
  displacement ``sides`` (``1..64``) and continuous ``V`` tiling; ``stitch_structure_to_terrain``
  collar embedding with road protection and ``0.000 HU`` seams.
- **7D**: 0-edict ``place_abyss_cloud_sea`` (0 ``func_dustcloud``), genuine non-binary soft
  alpha VTFs (``alpha == 0`` on all edges, ``TextureScroll`` VMTs), OpenGL 3.3 transparent &
  additive pass ordering + ``glDepthMask(False)`` + GL state restoration, 1:16
  ``sync_3d_skybox_horizon`` (undivided ``sky_camera`` fog distances + ``mirror_x`` massifs),
  VRAD ``FINAL_HDR`` flags (``-StaticPropLighting -StaticPropPolys -TextureShadows``), and
  ``.mprefab`` ``prop_static`` vertex-lighting / foliage Hard Rules.
- **7E**: Complete ``mapire://catalog/batch_ops`` registration (``< 6,144 B``,
  ``truncated == False``) and compact ``.agents/skills/mapire-live-architect/SKILL.md``
  (``< 115`` lines).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
from types import SimpleNamespace
import zipfile

import numpy as np
from PySide6.QtGui import QMatrix4x4, QVector3D
import pytest
from srctools.vmf import VMF

from core import (
    Base,
    Faction,
    HeightField,
    MprefabDefinition,
    ProjectState,
    TerrainMetadata,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
    VmfMprefabInstance,
)
from core.abyss_cloud_ops import ABYSS_AND_SKYBOX_BATCH_OPS
from core.agent_batch_catalog import (
    BATCH_OPS_CATALOG_BUDGET_BYTES,
    all_documented_batch_op_names,
    serialize_batch_ops_catalog,
)
from core.live_bridge_protocol import SESSIONS_DIR_ENV_VAR
from core.native_backend import active_native_backend
from core.scene.vmf_displacements import VmfDisplacementEngine
from core.spline_overlay_ribbon import SPLINE_AND_STITCH_BATCH_OPS
from core.symmetry_transform import verify_brush_outward_normals
from core.terrain_alpine_math import (
    compute_patch_laplacian_curvature,
    compute_welded_disp_normals,
    measure_max_seam_error,
)
from core.terrain_alpine_ops import ALPINE_TERRAIN_BATCH_OPS
from source.cloud_abyss_fog import (
    canyon_mist_card_vmt_text,
    cloud_abyss_sea_vmt_text,
    generate_canyon_mist_card_vtf_bytes,
    generate_cloud_abyss_sea_vtf_bytes,
)
from source.compiler.lighting import LightingCompileRequest
from source.compiler.profiles import CompileProfile
from source.export_compile_types import TerrainVmfExportRequest
from source.mdl_read import _parse_model_vmt, _parse_model_vmt_transparency
from source.mprefab_bundle import load_mprefab_bundle
from source.mprefab_export import export_vmf_mprefabs_to_vmf
from source.procedural_export_ops import export_terrain_vmf
from source.vmf_scene._locale import c_numeric_locale
from source.vtf_read import FORMAT_DXT5, read_vtf_mip
from tools.mcp_router import MapireMcpRouter
from ui.gl_scene_3d import (
    GL_BLEND,
    GL_ONE,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_SRC_ALPHA,
    GLPropModel,
    GLPropSubmesh,
)
from ui.mprefab_batch_autoload import autoload_batch_mprefabs_for_window
from ui.mprefab_service import MPREFAB_GL_SCOPE, MprefabLibraryService
from ui.project_controller import ProjectController
from ui.viewport_3d_gl_passes import draw_mdl_prop_groups_3d
from ui.vmf_mprefab_bridge import build_vmf_mprefab_placed_render_3d

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Self-contained synthetic VMF & .mprefab builders (strictly inside tmp_path)
# ---------------------------------------------------------------------------


def _unit_box_mesh(
    bmin: tuple[float, float, float], bmax: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    verts = np.asarray(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    norms = verts - center
    norms /= np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-6)
    tris = np.asarray(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.uint32,
    )
    return verts, norms.astype(np.float32), tris


def _make_dxt5_vtf(width: int = 8, height: int = 8) -> bytes:
    header = bytearray(80)
    header[0:4] = b"VTF\0"
    struct.pack_into("<3I", header, 4, 7, 2, 80)
    struct.pack_into("<2HIH", header, 16, width, height, 0, 1)
    struct.pack_into("<i", header, 52, FORMAT_DXT5)
    header[56] = 1
    struct.pack_into("<i", header, 57, -1)
    struct.pack_into("<H", header, 63, 1)
    payload = (b"\xff\x80\x00\x00\x00\x00\x00\x00" + b"\x00\xf8\x1f\x00\x00\x00\x00\x00") * (
        (width // 4) * (height // 4)
    )
    return bytes(header) + payload


def _build_valid_mprefab_archive(
    out_path: Path,
    *,
    asset_id: str = "alpine_bunker_7a",
    bmin: tuple[float, float, float] = (-96.0, -64.0, 0.0),
    bmax: tuple[float, float, float] = (96.0, 64.0, 128.0),
) -> Path:
    """Create a real `.mprefab` zip with valid v48 MDL, VVD, DX90 VTX, VPHY/IVPS `.phy`, VMT & VTF."""
    checksum = 0x7A202632
    model_stem = f"models/mapire_custom/{asset_id}/{asset_id}"
    vmt_rel = f"materials/models/mapire_custom/{asset_id}/testmat.vmt"
    vtf_rel = f"materials/models/mapire_custom/{asset_id}/testmat.vtf"

    # 1) Minimal v48 MDL header + texture + bodypart/model/mesh
    bp_off = 512
    mod_off = bp_off + 16
    mesh_off = mod_off + 148
    mdl = bytearray(mesh_off + 116)
    mdl[0:4] = b"IDST"
    struct.pack_into("<ii", mdl, 4, 48, checksum)
    name_b = f"{model_stem}.mdl".encode("ascii")[:63]
    mdl[12 : 12 + len(name_b)] = name_b
    struct.pack_into("<i", mdl, 76, len(mdl))
    struct.pack_into("<3f", mdl, 104, *bmin)
    struct.pack_into("<3f", mdl, 116, *bmax)
    struct.pack_into("<3f", mdl, 128, *bmin)
    struct.pack_into("<3f", mdl, 140, *bmax)
    struct.pack_into("<i", mdl, 152, 0x10)
    struct.pack_into("<2i", mdl, 204, 1, 416)
    struct.pack_into("<2i", mdl, 212, 1, 480)
    struct.pack_into("<3i", mdl, 220, 1, 1, 488)
    struct.pack_into("<2i", mdl, 232, 1, bp_off)
    struct.pack_into("<i", mdl, 416, 492 - 416)
    struct.pack_into("<i", mdl, 480, 500)
    struct.pack_into("<h", mdl, 488, 0)
    mdl[492:499] = b"testmat"
    cd_b = f"models/mapire_custom/{asset_id}/".encode("ascii")
    if 500 + len(cd_b) + 1 <= bp_off:
        mdl[500 : 500 + len(cd_b)] = cd_b
    else:
        cd_off = len(mdl)
        mdl.extend(cd_b + b"\x00")
        struct.pack_into("<i", mdl, 480, cd_off)
        struct.pack_into("<i", mdl, 76, len(mdl))
    struct.pack_into("<4i", mdl, bp_off, 0, 1, 1, mod_off - bp_off)
    struct.pack_into("<4i", mdl, mod_off + 72, 1, mesh_off - mod_off, 8, 0)
    struct.pack_into("<4i", mdl, mesh_off, 0, 0, 8, 0)

    # 2) VVD
    verts_f64, norms_f32, tris = _unit_box_mesh(bmin, bmax)
    vvd_hdr = bytearray(64)
    vvd_hdr[0:4] = b"IDSV"
    struct.pack_into("<2i", vvd_hdr, 4, 4, checksum)
    struct.pack_into("<i", vvd_hdr, 12, 1)
    struct.pack_into("<i", vvd_hdr, 16, verts_f64.shape[0])
    struct.pack_into("<3i", vvd_hdr, 48, 0, 64, 64)
    vvd_v = bytearray()
    for i in range(verts_f64.shape[0]):
        vvd_v.extend(struct.pack("<3f3BB", 1.0, 0.0, 0.0, 0, 0, 0, 1))
        vvd_v.extend(struct.pack("<3f", *(float(v) for v in verts_f64[i])))
        vvd_v.extend(struct.pack("<3f", *(float(n) for n in norms_f32[i])))
        vvd_v.extend(struct.pack("<2f", 0.25, 0.75))
    vvd = bytes(vvd_hdr) + bytes(vvd_v)

    # 3) DX90 VTX
    vtx = bytearray()
    bp_v, mod_v, lod_v, mesh_v, sg_v = 36, 44, 52, 64, 73
    vert_v = sg_v + 25
    idx_v = vert_v + verts_f64.shape[0] * 9
    strip_v = idx_v + tris.size * 2
    vtx.extend(struct.pack("<iihhiiiiii", 7, 0, 0, 0, 3, checksum, 1, 0, 1, bp_v))
    vtx.extend(struct.pack("<2i", 1, mod_v - bp_v))
    vtx.extend(struct.pack("<2i", 1, lod_v - mod_v))
    vtx.extend(struct.pack("<2if", 1, mesh_v - lod_v, 0.0))
    vtx.extend(struct.pack("<2iB", 1, sg_v - mesh_v, 0))
    vtx.extend(struct.pack("<6iB", verts_f64.shape[0], vert_v - sg_v, tris.size, idx_v - sg_v, 1, strip_v - sg_v, 0))
    for i in range(verts_f64.shape[0]):
        vtx.extend(struct.pack("<4BH3B", 0, 0, 0, 1, i, 0, 0, 0))
    for vi in tris.reshape(-1):
        vtx.extend(struct.pack("<H", int(vi)))
    vtx.extend(struct.pack("<4ihB2i", tris.size, 0, verts_f64.shape[0], 0, 1, 1, 0, 0))

    # 4) VPHY / IVPS `.phy` collision box
    inv = 0.0254
    ivp_v = np.stack([verts_f64[:, 0] * inv, -verts_f64[:, 2] * inv, verts_f64[:, 1] * inv], axis=1).astype(np.float32)
    tri_b = bytearray()
    for t in tris:
        tri_b.extend(struct.pack("<I", 0))
        for vi in t:
            tri_b.extend(struct.pack("<Hh", int(vi), 0))
    pts_b = bytearray()
    for p in ivp_v:
        pts_b.extend(struct.pack("<4f", float(p[0]), float(p[1]), float(p[2]), 0.0))
    ledge = struct.pack("<iiiHH", 16 + len(tri_b), 0, 0, int(tris.shape[0]), 0) + bytes(tri_b) + bytes(pts_b)
    node = struct.pack("<ii3ff4B", 0, 28, 0.0, 0.0, 0.0, 10.0, 1, 1, 1, 0)
    cs = struct.pack("<3f3ffii8s4s", 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 10.0, 0, 48, b"\x00" * 8, b"IVPS")
    surf_body = cs + node + ledge
    surf_hdr = struct.pack("<4sHHi3fi", b"VPHY", 0x0100, 0, len(surf_body), 1.0, 1.0, 1.0, 0)
    solid_payload = surf_hdr + surf_body
    phy = (
        struct.pack("<4i", 16, 0, 1, checksum)
        + struct.pack("<i", len(solid_payload))
        + solid_payload
        + b'solid {\n"index" "0"\n"surfaceprop" "concrete"\n}\n\x00'
    )

    pak_files = sorted([
        f"{model_stem}.mdl", f"{model_stem}.vvd", f"{model_stem}.dx90.vtx",
        f"{model_stem}.phy", vmt_rel, vtf_rel,
    ])
    manifest = {
        "schema_version": 1,
        "asset_id": asset_id,
        "kind": "prefab",
        "model_path": f"{model_stem}.mdl",
        "bounds_hu": {"min": list(bmin), "max": list(bmax)},
        "ground_origin_hu": [0.0, 0.0, 0.0],
        "collision": {"mode": "concave", "solid_count": 1, "surfaceprop": "concrete"},
        "materials": [vmt_rel],
        "pak_files": pak_files,
        "vis_blockers": [],
        "zones": [],
    }
    vmt_text = f'"VertexLitGeneric"\n{{\n\t"$basetexture" "models/mapire_custom/{asset_id}/testmat"\n}}\n'
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2).encode("utf-8"))
        zf.writestr(f"game/{model_stem}.mdl", bytes(mdl))
        zf.writestr(f"game/{model_stem}.vvd", vvd)
        zf.writestr(f"game/{model_stem}.dx90.vtx", bytes(vtx))
        zf.writestr(f"game/{model_stem}.phy", phy)
        zf.writestr(f"game/{vmt_rel}", vmt_text.encode("utf-8"))
        zf.writestr(f"game/{vtf_rel}", _make_dxt5_vtf())
    return out_path


@pytest.fixture(scope="module")
def flat_power3_vmf_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Export one real 4096x4096 multi-patch Power-3 VMF at flat Z=1536 HU (16 tiles)."""
    td = tmp_path_factory.mktemp("alpine_toolkit_p3")
    hf = HeightField(np.full((33, 33), 512.0, dtype=np.float32), world_width_hu=4096.0, world_height_hu=4096.0)
    tr = TerrainResult(
        heightfield=hf,
        style=TerrainStyle.HIGHLANDS,
        metadata=TerrainMetadata(min_height_hu=512.0, max_height_hu=512.0),
    )
    st = ProjectState(
        map_name="emp_alpine_toolkit_test",
        map_width_hu=4096.0,
        map_height_hu=4096.0,
        seed=77,
        be_base=Base(Faction.BE, -1200.0, 0.0, 512.0),
        nf_base=Base(Faction.NF, 1200.0, 0.0, 512.0),
        terrain_settings=TerrainSettings(style=TerrainStyle.HIGHLANDS),
        terrain_result=tr,
    )
    vmf_path = td / "emp_alpine_toolkit_flat1536.vmf"
    export_terrain_vmf(TerrainVmfExportRequest(state=st, terrain=tr, output_path=vmf_path, overwrite=True))
    return vmf_path


@pytest.fixture()
def isolated_router(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MapireMcpRouter:
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(tmp_path / "sessions"))
    return MapireMcpRouter(
        default_execution_mode="headless",
        catalog_cache_dir=tmp_path / "cat_cache",
        use_catalog_disk_cache=False,
    )


def _open_fresh_flat_vmf(router: MapireMcpRouter, flat_vmf: Path, tmp_path: Path, stem: str) -> Any:
    """Copy the module VMF into tmp_path so every test starts with a clean sidecar."""
    dst = tmp_path / f"{stem}.vmf"
    dst.write_bytes(flat_vmf.read_bytes())
    router._session._coordinator.open_vmf_scene(dst)
    be = router._session._coordinator.session.scene_controller.vmf_backend
    assert be is not None
    return be


def _overlay_world_corners(ent: Any) -> list[tuple[float, float, float]]:
    kvs = dict(ent.keyvalues)
    ox, oy, oz = (float(v) for v in ent.origin)
    ux, uy, uz = (float(v) for v in kvs["BasisU"].split())
    vx, vy, vz = (float(v) for v in kvs["BasisV"].split())
    nx, ny, nz = (float(v) for v in kvs["BasisNormal"].split())
    pts: list[tuple[float, float, float]] = []
    for key in ("uv0", "uv1", "uv2", "uv3"):
        lu, lv, ln = (float(v) for v in kvs[key].split())
        pts.append((ox + lu * ux + lv * vx + ln * nx, oy + lu * uy + lv * vy + ln * ny, oz + lu * uz + lv * vz + ln * nz))
    return pts


# ---------------------------------------------------------------------------
# ETAPPE 7A — Intra-Batch BVH Sync, .mprefab Autoload & mirror_x Invariants
# ---------------------------------------------------------------------------


def test_7a_intra_batch_bvh_sync_and_mprefab_live_autoload(
    isolated_router: MapireMcpRouter, flat_power3_vmf_path: Path, tmp_path: Path
) -> None:
    if os.environ.get("MAPIRE_REQUIRE_NATIVE") == "1":
        assert active_native_backend() == "native"

    be = _open_fresh_flat_vmf(isolated_router, flat_power3_vmf_path, tmp_path, "stage7a_bvh")
    pre_hit = be.surface.sample_ground(0.0, 0.0)
    assert pre_hit is not None
    assert pre_hit.z == pytest.approx(1536.0, abs=1.0)

    mp_archive = _build_valid_mprefab_archive(tmp_path / "alpine_bunker_7a.mprefab", asset_id="alpine_bunker_7a")
    target_z = 1920.0
    explicit_z = 2240.0

    # Single batch: sculpt plateau from 1536 -> 1920, then immediately snap .mprefab + entity
    res = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {
                    "op": "sculpt_plateau_region",
                    "polygon_hu": [[-512, -512], [512, -512], [512, 512], [-512, 512]],
                    "target_z_hu": target_z,
                    "falloff_hu": 384.0,
                },
                {
                    "op": "place_mprefab",
                    "mprefab_path": str(mp_archive),
                    "origin": [0.0, 0.0, 0.0],
                    "drop_to_ground": True,
                },
                {
                    "op": "place_mprefab",
                    "mprefab_path": str(mp_archive),
                    "origin": [320.0, 320.0, explicit_z],
                },
                {
                    "op": "place_entity",
                    "classname": "info_target",
                    "origin": [160.0, 0.0, 0.0],
                    "drop_to_ground": True,
                },
            ]
        },
    )
    assert res["ok"] is True, res

    mps = be.overlay.mprefab_instances()
    assert len(mps) == 2
    snapped_mp = next(m for m in mps if abs(m.origin[0]) < 1.0 and abs(m.origin[1]) < 1.0)
    explicit_mp = next(m for m in mps if abs(m.origin[0] - 320.0) < 1.0)
    assert snapped_mp.origin[2] == pytest.approx(target_z, abs=1.5), (
        f"Expected intra-batch drop_to_ground to hit post-sculpt Z={target_z}, got {snapped_mp.origin[2]}"
    )
    assert explicit_mp.origin[2] == pytest.approx(explicit_z, abs=0.5), (
        f"Explicit origin[2]={explicit_z} was overwritten to {explicit_mp.origin[2]}"
    )

    ent_snapped = next(e for e in be.overlay.added_entities if e.classname == "info_target")
    assert ent_snapped.origin[2] == pytest.approx(target_z, abs=1.5)

    # Verify .phy collision hull was synced into CompositeBVH.mprefab_bvh immediately!
    assert be.surface.bvh is not None and be.surface.bvh.mprefab_bvh is not None
    phy_hit = be.surface.bvh.mprefab_bvh.raycast((0.0, 0.0, target_z + 512.0), (0.0, 0.0, -1.0), 1024.0)
    assert phy_hit is not None, "Expected .mprefab .phy hull in CompositeBVH.mprefab_bvh"
    assert phy_hit.z == pytest.approx(target_z + 128.0, abs=2.0)

    # Verify live viewport autoload registers unregistered .mprefab & decodes real MDL (0 fallback box!)
    ctrl = ProjectController(ProjectState(map_name="emp_autoload_test", map_width_hu=4096.0, map_height_hu=4096.0))
    staged_models: dict[tuple[str, int, str], Any] = {}
    refreshed = {"count": 0}

    class _FakeCanvas:
        def has_cached_prop_model(self, model_path: str, skin: int = 0, *, scope: str = "") -> bool:
            return (model_path.lower(), int(skin), str(scope)) in staged_models

        def stage_parsed_prop_model(
            self, model_path: str, parsed: Any, *, skin: int = 0, scope: str = "", force_replace: bool = False
        ) -> None:
            staged_models[(model_path.lower(), int(skin), str(scope))] = parsed

        def refresh_mprefab_render(self) -> None:
            refreshed["count"] += 1

    fake_canvas = _FakeCanvas()
    # First verify VMF-overlay mode stages the real MDL mesh WITHOUT dirtying dormant procedural ProjectController!
    vmf_fake_window = SimpleNamespace(
        session=SimpleNamespace(is_vmf_overlay_mode=True),
        project_controller=ctrl,
        _mprefab_service=MprefabLibraryService(),
        _mprefab_prefetcher=None,
        viewport_3d=SimpleNamespace(canvas=fake_canvas),
    )
    loaded_def = load_mprefab_bundle(mp_archive).definition
    auto_vmf = autoload_batch_mprefabs_for_window(
        vmf_fake_window, loaded_defs=(loaded_def,), vmf_instances=mps
    )
    assert auto_vmf["registered_definitions"] == 0
    assert auto_vmf["staged_models"] == 1
    assert ctrl.dirty is False, "VMF-overlay .mprefab autoload must never dirty dormant procedural ProjectController!"

    # And procedural mode registers the definition onto ProjectController cleanly
    fake_window = SimpleNamespace(
        session=SimpleNamespace(is_vmf_overlay_mode=False),
        project_controller=ctrl,
        _mprefab_service=MprefabLibraryService(),
        _mprefab_prefetcher=None,
        viewport_3d=SimpleNamespace(canvas=fake_canvas),
    )
    auto_rep = autoload_batch_mprefabs_for_window(
        fake_window, loaded_defs=(loaded_def,), vmf_instances=mps
    )
    assert auto_rep["registered_definitions"] == 1
    assert refreshed["count"] == 1
    assert any(d.asset_id == "alpine_bunker_7a" for d in ctrl.state.mprefab_definitions)
    norm_mdl = snapped_mp.model_path.lower()
    assert fake_canvas.has_cached_prop_model(norm_mdl, 0, scope=MPREFAB_GL_SCOPE)
    parsed_staged = staged_models[(norm_mdl, 0, MPREFAB_GL_SCOPE)]
    assert len(parsed_staged.submeshes) >= 1 and sum(int(s.indices.size) for s in parsed_staged.submeshes) >= 36

    # Build 3D render groups: with autoloaded cache present, fallback OBB mesh MUST be None!
    groups, fallback_mesh = build_vmf_mprefab_placed_render_3d(
        be,
        has_cached_fn=lambda mp, sk: fake_canvas.has_cached_prop_model(mp, sk, scope=MPREFAB_GL_SCOPE),
    )
    assert snapped_mp.model_path in groups and len(groups[snapped_mp.model_path]) == 2
    assert fallback_mesh is None, "Autoloaded .mprefab must render real MDL mesh with zero fallback box!"


def test_7a_mirror_x_invariants_brush_func_door_and_spline_overlay(
    isolated_router: MapireMcpRouter, flat_power3_vmf_path: Path, tmp_path: Path
) -> None:
    be = _open_fresh_flat_vmf(isolated_router, flat_power3_vmf_path, tmp_path, "stage7a_mirrorx")

    res = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {
                    "op": "create_convex_brush",
                    "brush_id": "asym_wedge_e",
                    "shape": "wedge",
                    "origin": [448.0, 128.0, 1536.0],
                    "size_hu": [192.0, 128.0, 160.0],
                    "yaw_degrees": 30.0,
                    "ramp_dir": "+u",
                    "material": "concrete/concretewall008a",
                    "symmetry_mode": "mirror_x",
                },
                {
                    "op": "create_convex_brush",
                    "brush_id": "door_leaf_e",
                    "bounds_min": [512.0, -64.0, 1536.0],
                    "bounds_max": [544.0, 192.0, 1792.0],
                    "material": "metal/metaldoor028a",
                },
                {
                    "op": "tie_brushes_to_entity",
                    "brush_ids": ["door_leaf_e"],
                    "classname": "func_door",
                    "properties": {"targetname": "seeder_gate_e", "movedir": "0 35 0", "wait": "-1"},
                    "symmetry_mode": "mirror_x",
                },
                {
                    "op": "place_spline_overlay_ribbon",
                    "waypoints_hu": [[384.0, -384.0], [640.0, 0.0], [512.0, 384.0]],
                    "width_hu": 256.0,
                    "segment_length_hu": 256.0,
                    "symmetry_mode": "mirror_x",
                },
            ]
        },
    )
    assert res["ok"] is True, res

    # 1) Asymmetric ConvexBrushes: 0 inverted solids + 0.000 HU mirror error
    brushes = list(be.overlay.convex_brushes)
    assert len(brushes) == 4  # 2 wedges + 2 door leaves
    for br in brushes:
        ok_nrm, err = verify_brush_outward_normals(br)
        assert ok_nrm, f"Inverted solid detected on {br.brush_id}: {err}"
        geom = br.geometry()
        c = np.mean(np.asarray(geom.vertices, dtype=np.float64), axis=0)
        for f in geom.faces:
            fc = np.mean(np.asarray(f.vertices, dtype=np.float64), axis=0)
            dot = float(np.dot(np.asarray(f.normal, dtype=np.float64), fc - c))
            assert dot > 1e-3, f"Face {f.face_index} on {br.brush_id} has inward normal (dot={dot})"

    w_orig = next(b for b in brushes if b.brush_id == "asym_wedge_e")
    w_mir = next(b for b in brushes if b.brush_id != "asym_wedge_e" and len(b.faces) == len(w_orig.faces))
    v_exp = sorted((round(-v[0], 3), round(v[1], 3), round(v[2], 3)) for v in w_orig.geometry().vertices)
    v_got = sorted((round(v[0], 3), round(v[1], 3), round(v[2], 3)) for v in w_mir.geometry().vertices)
    assert len(v_exp) == len(v_got)
    max_brush_err = max(math.dist(a, b) for a, b in zip(v_exp, v_got))
    assert max_brush_err <= 1e-3, f"mirror_x asymmetric wedge error={max_brush_err} HU"

    # 2) func_door movedir reflection: (0, 35, 0) -> (0, 145, 0)
    doors = [e for e in be.overlay.brush_entities if e.classname == "func_door"]
    assert len(doors) == 2
    door_dirs = sorted(float(dict(d.properties)["movedir"].split()[1]) % 360.0 for d in doors)
    assert door_dirs[0] == pytest.approx(35.0, abs=1e-4)
    assert door_dirs[1] == pytest.approx(145.0, abs=1e-4)

    # 3) Spline info_overlays: exact mirror_x pairing with 0.000 HU mirror error
    overlays = [e for e in be.overlay.added_entities if e.classname == "info_overlay"]
    assert len(overlays) >= 4 and len(overlays) % 2 == 0
    pos_ovs = [e for e in overlays if e.origin[0] > 0.0]
    neg_ovs = [e for e in overlays if e.origin[0] < 0.0]
    assert len(pos_ovs) == len(neg_ovs)
    for orig_ov in pos_ovs:
        partner = min(
            neg_ovs,
            key=lambda m: math.dist((-orig_ov.origin[0], orig_ov.origin[1], orig_ov.origin[2]), m.origin),
        )
        orig_err = math.dist((-orig_ov.origin[0], orig_ov.origin[1], orig_ov.origin[2]), partner.origin)
        assert orig_err <= 1e-2, f"mirror_x overlay origin error={orig_err} HU"
        c_exp = sorted((round(-p[0], 2), round(p[1], 2), round(p[2], 2)) for p in _overlay_world_corners(orig_ov))
        c_got = sorted((round(p[0], 2), round(p[1], 2), round(p[2], 2)) for p in _overlay_world_corners(partner))
        corner_err = max(math.dist(a, b) for a, b in zip(c_exp, c_got))
        assert corner_err <= 0.1, f"mirror_x overlay corner error={corner_err} HU"


# ---------------------------------------------------------------------------
# ETAPPE 7B — Alpine Ridge Erosion & Physical Slope/Curvature Alpha
# ---------------------------------------------------------------------------


def test_7b_alpine_ridge_erosion_and_physical_slope_alpha(
    isolated_router: MapireMcpRouter, flat_power3_vmf_path: Path, tmp_path: Path
) -> None:
    # 1) Compare smooth plateau vs sculpt_alpine_ridge on identical multi-patch Power-3 VMFs
    be_plat = _open_fresh_flat_vmf(isolated_router, flat_power3_vmf_path, tmp_path, "stage7b_plateau")
    r_plat = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {
                    "op": "sculpt_plateau_region",
                    "polygon_hu": [[-1024, -256], [1024, -256], [1024, 256], [-1024, 256]],
                    "target_z_hu": 2496.0,
                    "falloff_hu": 768.0,
                }
            ]
        },
    )
    assert r_plat["ok"] is True
    eng_plat = VmfDisplacementEngine(be_plat.base_data.mesh, be_plat.base_data.displacement_patches)
    eng_plat.load_overlay_deltas(be_plat.overlay.displacement_deltas)
    plat_curv = float(np.mean(np.abs(compute_patch_laplacian_curvature(eng_plat)[eng_plat._disp_vidx])))

    be_ridge = _open_fresh_flat_vmf(isolated_router, flat_power3_vmf_path, tmp_path, "stage7b_ridge")
    r_ridge = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {
                    "op": "sculpt_alpine_ridge",
                    "ridge_polyline_hu": [[-1280.0, -320.0], [0.0, 256.0], [1280.0, -256.0]],
                    "amplitude_hu": 1050.0,
                    "width_hu": 1600.0,
                    "ridge_sharpness": 2.9,
                    "asymmetry": 0.28,
                    "couloir_depth_hu": 130.0,
                    "talus_iterations": 4,
                    "seed": 77,
                }
            ]
        },
    )
    assert r_ridge["ok"] is True, r_ridge
    step_ridge = r_ridge["results"][0]
    assert step_ridge["seam_max_error_hu"] == pytest.approx(0.0, abs=1e-6)
    assert step_ridge["mean_abs_curvature_hu"] > plat_curv * 1.5, (
        f"Ridge curvature {step_ridge['mean_abs_curvature_hu']} should significantly exceed smooth plateau {plat_curv}"
    )

    # 2) erode_terrain_region with exclude_polygons protection + 0.000 HU seam error
    eng_pre = VmfDisplacementEngine(be_ridge.base_data.mesh, be_ridge.base_data.displacement_patches)
    eng_pre.load_overlay_deltas(be_ridge.overlay.displacement_deltas)
    prot_mask = (
        (np.abs(eng_pre._verts[eng_pre._disp_vidx, 0] - 1280.0) <= 256.0)
        & (np.abs(eng_pre._verts[eng_pre._disp_vidx, 1] - 1280.0) <= 256.0)
    )
    z_pre_prot = eng_pre._verts[eng_pre._disp_vidx[prot_mask], 2].copy()

    r_erode = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {
                    "op": "erode_terrain_region",
                    "couloir_depth_hu": 150.0,
                    "couloir_steps": 14,
                    "talus_iterations": 8,
                    "exclude_polygons": [[[1024, 1024], [1536, 1024], [1536, 1536], [1024, 1536]]],
                },
                {
                    "op": "recompute_displacement_alpha",
                    "slope_snow_full_deg": 22.0,
                    "slope_rock_full_deg": 34.0,
                    "protect_road_blends": True,
                },
            ]
        },
    )
    assert r_erode["ok"] is True, r_erode
    assert r_erode["results"][0]["seam_max_error_hu"] == pytest.approx(0.0, abs=1e-6)
    assert r_erode["results"][1]["seam_max_error_hu"] == pytest.approx(0.0, abs=1e-6)

    eng_post = VmfDisplacementEngine(be_ridge.base_data.mesh, be_ridge.base_data.displacement_patches)
    eng_post.load_overlay_deltas(be_ridge.overlay.displacement_deltas)
    assert measure_max_seam_error(eng_post) == pytest.approx(0.0, abs=1e-6)
    z_post_prot = eng_post._verts[eng_post._disp_vidx[prot_mask], 2]
    assert float(np.max(np.abs(z_post_prot - z_pre_prot))) <= 1e-4

    # 3) Physical slope/curvature alpha guarantees: > 36° -> >= 220 (rock), < 18° -> <= 35 (snow)
    nrm = compute_welded_disp_normals(eng_post)[eng_post._disp_vidx]
    slope_deg = np.degrees(np.arccos(np.clip(np.abs(nrm[:, 2]), 0.0, 1.0)))
    alpha_255 = eng_post._alphas[eng_post._disp_vidx].astype(np.float64) * 255.0

    steep = slope_deg > 36.0
    flat = slope_deg < 18.0
    assert int(np.sum(steep)) >= 20, "Alpine ridge must produce >= 20 steep (>36°) rock vertices"
    assert int(np.sum(flat)) >= 20, "Alpine terrain must retain >= 20 flat (<18°) snow plateau vertices"
    assert float(np.min(alpha_255[steep])) >= 220.0, (
        f"Steep >36° faces must be rock (alpha >= 220), got min={float(np.min(alpha_255[steep])):.1f}"
    )
    assert float(np.max(alpha_255[flat])) <= 35.0, (
        f"Flat <18° plateaus must be snow (alpha <= 35), got max={float(np.max(alpha_255[flat])):.1f}"
    )


# ---------------------------------------------------------------------------
# ETAPPE 7C — Spline info_overlay Ribbons & Structure-to-Terrain Stitching
# ---------------------------------------------------------------------------


def test_7c_spline_overlay_ribbon_and_structure_stitching(
    isolated_router: MapireMcpRouter, flat_power3_vmf_path: Path, tmp_path: Path
) -> None:
    be = _open_fresh_flat_vmf(isolated_router, flat_power3_vmf_path, tmp_path, "stage7c_ribbon")
    disp_side_ids = {int(p.side_id) for p in be.base_data.displacement_patches}
    road_excl = [[-128.0, -1400.0], [128.0, -1400.0], [128.0, 1400.0], [-128.0, 1400.0]]

    res = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {
                    "op": "carve_graded_corridor",
                    "waypoints_hu": [[-1024.0, -1024.0, 1536.0], [-384.0, -256.0, 1600.0], [384.0, 256.0, 1664.0], [1024.0, 1024.0, 1728.0]],
                    "road_width_hu": 384.0,
                    "shoulder_falloff_hu": 320.0,
                    "max_slope_deg": 12.0,
                },
                {
                    "op": "place_spline_overlay_ribbon",
                    "waypoints_hu": [[-1024.0, -1024.0], [-384.0, -256.0], [384.0, 256.0], [1024.0, 1024.0]],
                    "width_hu": 384.0,
                    "segment_length_hu": 256.0,
                },
                {
                    "op": "create_convex_brush",
                    "brush_id": "flank_bunker_7c",
                    "bounds_min": [-960.0, 512.0, 1680.0],
                    "bounds_max": [-640.0, 832.0, 1872.0],
                    "material": "concrete/concretewall008a",
                },
                {
                    "op": "stitch_structure_to_terrain",
                    "brush_ids": ["flank_bunker_7c"],
                    "collar_width_hu": 320.0,
                    "collar_alpha_mode": "snowdrift",
                    "exclude_polygons": [road_excl],
                },
            ]
        },
    )
    assert res["ok"] is True, res

    # 1) Gaplessly chained 4-corner info_overlays with valid displacement sides (1..64) & continuous V
    overlays = [e for e in be.overlay.added_entities if e.classname == "info_overlay"]
    assert len(overlays) >= 6
    prev_corners: list[tuple[float, float, float]] | None = None
    prev_end_v: float | None = None
    for ov in overlays:
        kvs = dict(ov.keyvalues)
        sides = [int(tok) for tok in kvs.get("sides", "").split() if tok.strip()]
        assert 1 <= len(sides) <= 64, f"info_overlay sides count must be in 1..64, got {len(sides)}"
        assert all(sid in disp_side_ids for sid in sides), "Every overlay side_id must bind a valid displacement side"
        corners = _overlay_world_corners(ov)
        start_v, end_v = float(kvs["StartV"]), float(kvs["EndV"])
        assert end_v > start_v
        if prev_corners is not None and prev_end_v is not None:
            # Shared mitered seam in XY (< 0.5 HU) & projected tangent-plane Z (< 4.0 HU << 96 HU projection depth)
            assert math.hypot(prev_corners[1][0] - corners[0][0], prev_corners[1][1] - corners[0][1]) < 0.5
            assert math.hypot(prev_corners[2][0] - corners[3][0], prev_corners[2][1] - corners[3][1]) < 0.5
            assert abs(prev_corners[1][2] - corners[0][2]) < 4.0
            assert abs(prev_corners[2][2] - corners[3][2]) < 4.0
            assert abs(start_v - prev_end_v) < 1e-3
        prev_corners, prev_end_v = corners, end_v

    # 2) Structure stitch embedded surrounding terrain with 0.000 HU seam error
    stitch_rep = res["results"][3]
    assert stitch_rep["stitched_target_count"] == 1
    assert stitch_rep["modified_disp_vertices"] > 0
    assert stitch_rep["seam_max_error_hu"] == pytest.approx(0.0, abs=1e-6)
    hit_collar = be.surface.sample_ground(-800.0, 672.0)
    assert hit_collar is not None and hit_collar.z >= 1640.0


# ---------------------------------------------------------------------------
# ETAPPE 7D — Soft-Alpha Clouds, OpenGL 3.3 Transparency, 3D Skybox & VRAD
# ---------------------------------------------------------------------------


class _AlphaStateGL:
    """Pure-Python OpenGL 3.3 state recorder verifying blend/depthMask pass ordering."""

    def __init__(self) -> None:
        self.blend_enabled = False
        self.depth_mask = True
        self.blend_func: tuple[int, int] = (GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        self.uniforms: dict[int, float] = {}
        self.draws: list[dict[str, object]] = []

    def glEnable(self, cap: int) -> None:
        if cap == GL_BLEND:
            self.blend_enabled = True

    def glDisable(self, cap: int) -> None:
        if cap == GL_BLEND:
            self.blend_enabled = False

    def glCullFace(self, _mode: int) -> None:
        pass

    def glFrontFace(self, _mode: int) -> None:
        pass

    def glBlendFunc(self, s: int, d: int) -> None:
        self.blend_func = (int(s), int(d))

    def glDepthMask(self, flag: bool) -> None:
        self.depth_mask = bool(flag)

    def glUniform1i(self, loc: int, val: int) -> None:
        self.uniforms[int(loc)] = int(val)

    def glUniform1f(self, loc: int, val: float) -> None:
        self.uniforms[int(loc)] = float(val)

    def glUniform2f(self, *_a) -> None:
        pass

    def glUniform3f(self, *_a) -> None:
        pass

    def glUniform4f(self, *_a) -> None:
        pass

    def glDrawElements(self, *_a) -> None:
        self.draws.append(
            {
                "blend": self.blend_enabled,
                "depth_mask": self.depth_mask,
                "blend_func": self.blend_func,
                "uTranslucent": self.uniforms.get(101, 0),
                "uAdditive": self.uniforms.get(102, 0),
                "uAlphaScale": self.uniforms.get(103, 1.0),
            }
        )


class _TaggedProgram:
    _LOCS = {"uTranslucent": 101, "uAdditive": 102, "uAlphaScale": 103}

    def programId(self) -> int:
        return 0

    def bind(self) -> None:
        pass

    def release(self) -> None:
        pass

    def uniformLocation(self, name: str) -> int:
        return self._LOCS.get(name, 1)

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


def test_7d_abyss_clouds_soft_alpha_gl_state_skybox_horizon_and_vrad(
    isolated_router: MapireMcpRouter, flat_power3_vmf_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    be = _open_fresh_flat_vmf(isolated_router, flat_power3_vmf_path, tmp_path, "stage7d_clouds")

    # 1) 0-edict place_abyss_cloud_sea & 1:16 sync_3d_skybox_horizon
    res = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {
                    "op": "place_abyss_cloud_sea",
                    "bounds_xy": [-2048.0, -2048.0, 2048.0, 2048.0],
                    "layer_heights_hu": [1000.0, 1200.0, 1400.0],
                    "cliff_clearance_hu": 192.0,
                    "add_canyon_mist_cards": True,
                    "mist_card_count": 4,
                    "symmetry_mode": "mirror_x",
                },
                {
                    "op": "sync_3d_skybox_horizon",
                    "half_extent_hu": 12288.0,
                    "north_profile": "cloud_abyss",
                    "south_profile": "mountain_massif",
                    "east_profile": "mountain_massif",
                    "fog_start_hu": 2400.0,
                    "fog_end_hu": 26000.0,
                    "symmetry_mode": "mirror_x",
                },
            ]
        },
    )
    assert res["ok"] is True, res
    cloud_rep, sky_rep = res["results"]
    assert cloud_rep["dynamic_edicts_added"] == 0
    assert len(cloud_rep["cloud_brush_ids"]) >= 1
    assert len(cloud_rep["mist_card_brush_ids"]) >= 4
    assert all(e.classname.lower() != "func_dustcloud" for e in be.overlay.added_entities)
    assert all(e.classname.lower() != "func_dustcloud" for e in be.overlay.brush_entities)

    # Hard Source Engine Rule: sky_camera fogstart/fogend MUST stay undivided world units!
    sky_cam = next(e for e in be.overlay.added_entities if e.classname == "sky_camera")
    cam_kvs = dict(sky_cam.keyvalues)
    assert cam_kvs["scale"] == "16"
    assert int(cam_kvs["fogstart"]) == 2400
    assert int(cam_kvs["fogend"]) == 26000
    assert sky_rep["border_profiles"]["north"] == "cloud_abyss"
    assert sky_rep["border_profiles"]["south"] == "mountain_massif"
    assert sky_rep["border_profiles"]["west"] == "mountain_massif"
    sky_brushes = [b for b in be.overlay.convex_brushes if b.group_id == "skybox_3d"]
    assert len(sky_brushes) >= 6
    assert all(verify_brush_outward_normals(b)[0] for b in sky_brushes)

    # 2) Verify genuine non-binary soft alpha VTFs (alpha == 0 on borders, never black opaque squares) + VMT scroll
    for label, vtf_bytes, vmt_text, expected_flag in (
        ("cloud_abyss_sea", generate_cloud_abyss_sea_vtf_bytes(160, 185, 210, "deep"), cloud_abyss_sea_vmt_text("160 185 210", 0), '"$translucent" "1"'),
        ("canyon_mist_card", generate_canyon_mist_card_vtf_bytes(160, 185, 210), canyon_mist_card_vmt_text("160 185 210"), '"$additive" "1"'),
    ):
        assert expected_flag in vmt_text, f"{label} VMT missing {expected_flag}"
        assert '"TextureScroll"' in vmt_text, f"{label} VMT missing TextureScroll proxy"
        rgba = read_vtf_mip(vtf_bytes, max_size=128)
        assert rgba is not None and rgba.ndim == 3 and rgba.shape[2] == 4
        a = rgba[:, :, 3]
        assert int(a[0, :].max()) == 0 and int(a[-1, :].max()) == 0, f"{label} top/bottom border must fade to alpha=0"
        assert int(a[:, 0].max()) == 0 and int(a[:, -1].max()) == 0, f"{label} left/right border must fade to alpha=0"
        interior_levels = np.unique(a[(a > 0) & (a < 255)])
        assert interior_levels.size >= 20, f"{label} must have soft non-binary alpha gradient, got {interior_levels.size} levels"

    # 3) Verify VMT transparency flag parser & OpenGL 3.3 pass order + GL state restore
    vmt_trans = '"UnlitGeneric"\n{\n\t"$translucent" "1"\n\t"$alpha" "0.65"\n}\n'
    vmt_add = '"UnlitGeneric"\n{\n\t"$additive" "1"\n\t"$vertexalpha" "1"\n}\n'
    assert _parse_model_vmt(vmt_trans)[2] is True
    assert _parse_model_vmt_transparency(vmt_trans) == (False, False, pytest.approx(0.65))
    assert _parse_model_vmt_transparency(vmt_add) == (True, True, pytest.approx(1.0))

    import ui.viewport_3d_gl_passes as gl_passes
    monkeypatch.setattr(gl_passes, "bind_prop_submesh_vao", lambda *_a, **_k: None)

    buf = SimpleNamespace(bind=lambda: None, release=lambda: None)
    sub_opaque = GLPropSubmesh(vbo=buf, ibo=buf, index_count=36, texture=None, alpha_test=False, no_cull=False, tint_rgb=(1.0, 1.0, 1.0), translucent=False, additive=False)
    sub_cloud = GLPropSubmesh(vbo=buf, ibo=buf, index_count=24, texture=None, alpha_test=False, no_cull=True, tint_rgb=(1.0, 1.0, 1.0), translucent=True, additive=False, alpha_scale=0.8)
    sub_mist = GLPropSubmesh(vbo=buf, ibo=buf, index_count=12, texture=None, alpha_test=False, no_cull=True, tint_rgb=(1.0, 1.0, 1.0), translucent=False, additive=True, alpha_scale=0.55)
    model = GLPropModel(model_path="models/test/alpine_cloud_bank_01.mdl", submeshes=(sub_cloud, sub_opaque, sub_mist), bounds_min=(-64.0, -64.0, 0.0), bounds_max=(64.0, 64.0, 64.0))
    inst = SimpleNamespace(x=0.0, y=0.0, z=0.0, pitch_degrees=0.0, yaw_degrees=0.0, roll_degrees=0.0, scale=1.0, skin=0)
    canvas = SimpleNamespace(
        _prop_prog=_TaggedProgram(), _prog_cache=None, resolved_graphics_profile=None, z_scale=1.0,
        _world_size_hu=(4096.0, 4096.0), _gpu_sun_rgb=(0.8, 0.85, 0.98), _gpu_sun_gain=1.0,
        _gpu_ambient_rgb=(0.3, 0.4, 0.5), _gpu_ambient_gain=0.8,
        _accent_lights=SimpleNamespace(upload_uniforms=lambda *_a, **_k: None),
        _fog_color2=(0.1, 0.15, 0.2), _fog_dir=(0.0, 1.0, 0.0), _fog_max_density=0.8,
        show_fog=True, _gpu_light_tex=None, _scene_backend=object(), show_shadows=False,
        _shadow_map=SimpleNamespace(available=False, light_mvp=np.eye(4, dtype=np.float32), texel_size=1.0 / 2048.0, bind_texture=lambda *_a: True, release_texture=lambda *_a: None),
        _prop_instance_cache=SimpleNamespace(get_skin_buckets=lambda _s, _m, ins: {0: list(ins)}, get_skin_world_bounds=lambda *_a: None, get_or_upload=lambda *_a: None),
        _prop_cache=SimpleNamespace(get_or_upload=lambda *_a, **_k: model, get_cached_by_scope=lambda *_a, **_k: model),
        _get_model_library=lambda: SimpleNamespace(scope_id="test"), _active_prop_scope=lambda: "test",
        effective_cutaway_z=lambda: None,
    )
    gl = _AlphaStateGL()
    draw_mdl_prop_groups_3d(
        canvas, gl, {model.model_path: [inst]}, QMatrix4x4(), QVector3D(0, 0, 1), QVector3D(0, -500, 300),
        QVector3D(0.5, 0.6, 0.7), 1000.0, 20000.0, group_slot="test_cloud", cache_only=True,
    )
    assert len(gl.draws) == 3
    # Opaque submesh MUST draw FIRST with depth write ON and blend OFF
    assert gl.draws[0]["blend"] is False and gl.draws[0]["depth_mask"] is True
    # Translucent & additive submeshes MUST draw AFTER opaque with blend ON and glDepthMask(False)
    trans_draws = gl.draws[1:]
    assert all(d["blend"] is True and d["depth_mask"] is False for d in trans_draws)
    assert any(d["blend_func"] == (GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA) and d["uTranslucent"] == 1 and d["uAdditive"] == 0 for d in trans_draws)
    assert any(d["blend_func"] == (GL_SRC_ALPHA, GL_ONE) and d["uAdditive"] == 1 for d in trans_draws)
    # Clean GL state restoration on exit
    assert gl.blend_enabled is False and gl.depth_mask is True
    assert gl.blend_func == (GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    # 4) VRAD Quality/HDR args contain -StaticPropLighting -StaticPropPolys -TextureShadows
    vrad_exe = tmp_path / "vrad.exe"
    req = LightingCompileRequest.from_profile(
        CompileProfile.FINAL_HDR,
        bsp_path=tmp_path / "emp_alpine_citadel.bsp",
        vvis_executable=tmp_path / "vvis.exe",
        vrad_executable=vrad_exe,
        game_path=tmp_path / "empires",
    )
    vrad_args_lower = {a.lower() for a in req.command(vrad_exe)}
    assert "-staticproplighting" in vrad_args_lower
    assert "-staticproppolys" in vrad_args_lower
    assert "-textureshadows" in vrad_args_lower

    # 5) .mprefab prop_static export: per-vertex lighting & self-shadowing enabled on hero structures, foliage Hard Rules preserved
    hero_def = MprefabDefinition(asset_id="citadel_wall_01", bundle_path="", model_path="models/mapire_custom/citadel_wall_01/citadel_wall_01.mdl", bounds_min_hu=(-128.0, -64.0, 0.0), bounds_max_hu=(128.0, 64.0, 256.0))
    pine_def = MprefabDefinition(asset_id="tree_pine_01", bundle_path="", model_path="models/mapire_custom/tree_pine_01/tree_pine_01.mdl", bounds_min_hu=(-64.0, -64.0, 0.0), bounds_max_hu=(64.0, 64.0, 256.0))
    hero_inst = VmfMprefabInstance.from_definition("mp_hero_1", hero_def, (0.0, 0.0, 1536.0))
    pine_inst = VmfMprefabInstance.from_definition("mp_pine_1", pine_def, (256.0, 0.0, 1536.0))
    with c_numeric_locale():
        vmf = VMF()
        export_vmf_mprefabs_to_vmf(vmf, (hero_inst, pine_inst))
    props = {e["model"]: e for e in vmf.by_class["prop_static"]}
    hero_ent = props[hero_def.model_path]
    assert hero_ent["disablevertexlighting"] == "0"
    assert hero_ent["disableselfshadowing"] == "0"
    pine_ent = props[pine_def.model_path]
    assert pine_ent["disableselfshadowing"] == "1"
    assert pine_ent["ignorenormals"] == "1"


# ---------------------------------------------------------------------------
# ETAPPE 7E — Batch Catalog & Architect Skill Registration
# ---------------------------------------------------------------------------


def test_7e_catalog_and_architect_skill_register_all_mapire_32_ops() -> None:
    expected_new_ops = ALPINE_TERRAIN_BATCH_OPS | SPLINE_AND_STITCH_BATCH_OPS | ABYSS_AND_SKYBOX_BATCH_OPS
    documented = all_documented_batch_op_names()
    assert expected_new_ops.issubset(documented), f"Missing ops from catalog: {sorted(expected_new_ops - documented)}"

    compact = serialize_batch_ops_catalog(detail="compact")
    raw = json.dumps(compact, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert len(raw) <= BATCH_OPS_CATALOG_BUDGET_BYTES < 6144
    assert compact["truncated"] is False
    assert set(compact["symmetry_modes"]) == {"none", "point_180", "mirror_x", "mirror_y"}

    for op_name in sorted(expected_new_ops):
        full = serialize_batch_ops_catalog(query=op_name, detail="full")
        assert any(o["op"] == op_name for o in full["ops"]), f"Query ?q={op_name} missing full schema"

    skill_path = REPO_ROOT / ".agents" / "skills" / "mapire-live-architect" / "SKILL.md"
    skill_text = skill_path.read_text(encoding="utf-8")
    skill_lines = skill_text.splitlines()
    assert len(skill_lines) < 115, f"SKILL.md must stay < 115 lines, got {len(skill_lines)}"
    for token in ("symmetry_mode", *sorted(expected_new_ops)):
        assert token in skill_text, f"SKILL.md missing {token!r}"


def test_7f_skybox_single_camera_radial_cloud_uvs_and_overlay_decal_audit(
    isolated_router: MapireMcpRouter, flat_power3_vmf_path: Path, tmp_path: Path
) -> None:
    """Guard against duplicate sky_camera, missing nature/cliff01, u_scale=0.25 cloud seams, and non-$decal Z-fighting."""
    from core.abyss_cloud_ops import ALPINE_SKYBOX_PEAK_MATERIAL, DEFAULT_SKYBOX_PEAK_MATERIAL
    from core.scene.vmf_audit import SkyCameraFogSnapshot, VmfAuditInput, evaluate_vmf_audit
    from core.scene.vmf_atmosphere import resolve_vmf_atmosphere
    from source.vmf_scene.audit import audit_vmf_scene
    from source.vmf_scene.exporter import export_vmf_with_overlay, parse_vmf_file

    # Build a synthetic base VMF that ALREADY has a 3D skybox chamber, sky_camera @ Z=-8192, and tg_cloud_sea_sky_l0
    vmf_copy = tmp_path / "base_with_sky3d.vmf"
    with c_numeric_locale():
        base_vmf = parse_vmf_file(flat_power3_vmf_path)
        base_vmf.spawn["skyname"] = "mapire_alpine_moon"
        cam = base_vmf.create_ent(classname="sky_camera", origin="0 0 -8192", angles="0 0 0", scale="16")
        cam["fogenable"] = "1"
        cam["fogstart"] = "1600"
        cam["fogend"] = "24000"
        fb = base_vmf.create_ent(classname="func_brush", targetname="tg_cloud_sea_sky_l0", origin="0 0 -8180")
        fb.solids.append(base_vmf.make_prism((-1200, -1200, -8181), (1200, 1200, -8180), mat="tools/toolsnodraw").solid)
        vmf_copy.write_text(base_vmf.export(), encoding="utf-8")

    isolated_router._session._coordinator.open_vmf_scene(vmf_copy)
    be = isolated_router._session._coordinator.session.scene_controller.vmf_backend
    assert be is not None
    assert be.base_data.sky_camera_origin == pytest.approx((0.0, 0.0, -8192.0))

    # 1) sync_3d_skybox_horizon auto-reuses base sky_camera origin, never emits nature/cliff01, and maps cloud UVs to [0, 256]^2
    res = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {
                    "op": "place_abyss_cloud_sea",
                    "bounds_xy": [-2048.0, -2048.0, 2048.0, 2048.0],
                    "layer_heights_hu": [1000.0, 1200.0],
                    "cliff_clearance_hu": 192.0,
                    "add_canyon_mist_cards": True,
                    "mist_card_count": 2,
                    "symmetry_mode": "none",
                },
                {
                    "op": "sync_3d_skybox_horizon",
                    "half_extent_hu": 12288.0,
                    "north_profile": "cloud_abyss",
                    "south_profile": "mountain_massif",
                    "fog_start_hu": 1800.0,
                    "fog_end_hu": 26000.0,
                },
            ]
        },
    )
    assert res["ok"] is True, res
    cloud_rep, sky_rep = res["results"]
    assert sky_rep["reuses_base_sky_camera_origin"] is True
    assert sky_rep["sky_origin_hu"] == [0.0, 0.0, -8192.0]
    assert sky_rep["peak_material"] in (ALPINE_SKYBOX_PEAK_MATERIAL, DEFAULT_SKYBOX_PEAK_MATERIAL)
    assert sky_rep["peak_material"] != "nature/cliff01"

    # Verify radial cloud deck & mist card UVs span [0, 256] (never clamped at u_scale=0.25!)
    for br in be.overlay.convex_brushes:
        if br.label == "cloud_abyss_deck":
            top_f = max(br.faces, key=lambda f: f.normal[2])
            assert top_f.u_scale > 1.0 and top_f.v_scale > 1.0, f"Cloud deck {br.brush_id} has tiny UV scale {top_f.u_scale}"
            if br.group_id == "cloud_abyss":
                geom = br.geometry()
                top_rec = max(geom.faces, key=lambda f: f.normal[2])
                assert float(top_rec.uvs[:, 0].min()) == pytest.approx(0.0, abs=0.5)
                assert float(top_rec.uvs[:, 0].max()) == pytest.approx(256.0, abs=0.5)
                assert float(top_rec.uvs[:, 1].min()) == pytest.approx(0.0, abs=0.5)
                assert float(top_rec.uvs[:, 1].max()) == pytest.approx(256.0, abs=0.5)
        elif br.label == "canyon_mist_card":
            geom = br.geometry()
            vis_faces = [f for f in geom.faces if "canyon_mist_card" in f.material]
            assert vis_faces
            for frec in vis_faces:
                assert float(frec.uvs[:, 0].min()) == pytest.approx(0.0, abs=0.5)
                assert float(frec.uvs[:, 0].max()) == pytest.approx(256.0, abs=0.5)
                assert float(frec.uvs[:, 1].min()) == pytest.approx(0.0, abs=0.5)
                assert float(frec.uvs[:, 1].max()) == pytest.approx(256.0, abs=0.5)
        elif br.label == "skybox_alpine_peak":
            assert "nature/cliff01" not in br.materials

    # 2) Exported VMF MUST contain EXACTLY ONE sky_camera and 0 stacked tg_cloud_sea_sky_* base brushes!
    exported_vmf_path = tmp_path / "exported_single_skycam.vmf"
    export_vmf_with_overlay(vmf_copy, be.overlay, output_vmf_path=exported_vmf_path)
    with c_numeric_locale():
        exp_vmf = parse_vmf_file(exported_vmf_path)
    sky_cams = [e for e in exp_vmf.entities if str(e.get("classname", "")).strip().lower() == "sky_camera"]
    assert len(sky_cams) == 1, f"Expected exactly 1 sky_camera, got {len(sky_cams)}"
    assert sky_cams[0]["origin"] == "0 0 -8192"
    base_cloud_brushes = [
        e for e in exp_vmf.entities
        if str(e.get("classname", "")).strip().lower() == "func_brush"
        and str(e.get("targetname", "")).strip().lower().startswith("tg_cloud_sea_sky_")
    ]
    assert len(base_cloud_brushes) == 0, "Old base tg_cloud_sea_sky_* must be replaced, not stacked!"

    # 3) place_spline_overlay_ribbon rejects blend_* shaders immediately
    bad_ribbon = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {
                    "op": "place_spline_overlay_ribbon",
                    "waypoints_hu": [[-512.0, 0.0], [512.0, 0.0]],
                    "material": "mapire_alpine_moon/alpine_glacier_ice_blend",
                }
            ]
        },
    )
    assert bad_ribbon["ok"] is False
    assert "INVALID_OVERLAY_MATERIAL" in str(bad_ribbon)

    # 4) Pre-compile audit catches missing overlay brush VMTs AND non-$decal info_overlay Z-fighting VMTs
    fake_game = tmp_path / "fake_empires"
    mat_dir = fake_game / "materials" / "test_audit"
    mat_dir.mkdir(parents=True)
    (mat_dir / "opaque_ice.vmt").write_text(
        '"LightmappedGeneric"\n{\n\t"$basetexture" "test_audit/opaque_ice"\n\t"$envmap" "env_cubemap"\n}\n',
        encoding="utf-8",
    )
    (mat_dir / "safe_decal.vmt").write_text(
        '"LightmappedGeneric"\n{\n\t"$basetexture" "test_audit/safe_decal"\n\t"$translucent" "1"\n\t"$decal" "1"\n}\n',
        encoding="utf-8",
    )
    res_ov = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {
                    "op": "create_convex_brush",
                    "brush_id": "missing_mat_brush",
                    "bounds_min": [0.0, 0.0, 1024.0],
                    "bounds_max": [128.0, 128.0, 1152.0],
                    "material": "nature/cliff01",
                },
                {
                    "op": "place_spline_overlay_ribbon",
                    "waypoints_hu": [[-256.0, 0.0], [256.0, 0.0]],
                    "material": "test_audit/opaque_ice",
                },
                {
                    "op": "place_spline_overlay_ribbon",
                    "waypoints_hu": [[-256.0, 256.0], [256.0, 256.0]],
                    "material": "test_audit/safe_decal",
                },
            ]
        },
    )
    assert res_ov["ok"] is True, res_ov
    audit_rep = audit_vmf_scene(be, game_dir=fake_game, use_disk_cache=False)
    codes = {iss.code: iss for iss in audit_rep.issues}
    assert "nature/cliff01" in audit_rep.missing_materials
    assert "missing_vmt_assets" in codes
    assert "overlay_missing_decal_flag" in codes
    assert "test_audit/opaque_ice" in codes["overlay_missing_decal_flag"].message
    assert "test_audit/safe_decal" not in codes["overlay_missing_decal_flag"].message

    # 5) Pure-core audit flags duplicate sky_cameras as a hard error
    dup_rep = evaluate_vmf_audit(
        VmfAuditInput(
            scene_name="dup_sky",
            brushes=10,
            brush_sides=60,
            displacements=0,
            displacement_powers=(),
            all_entity_classnames=("sky_camera", "sky_camera"),
            active_objects=(),
            atmosphere=resolve_vmf_atmosphere(be),
            sky_cameras=(
                SkyCameraFogSnapshot(1, 16.0, True, "28 51 73", 1600.0, 24000.0, 0.85),
                SkyCameraFogSnapshot(2, 16.0, True, "28 51 73", 1600.0, 24000.0, 0.85),
            ),
        )
    )
    assert any(iss.code == "duplicate_sky_camera" and iss.severity == "error" for iss in dup_rep.issues)


def test_7g_set_keyvalues_origin_syncs_scene_object_and_rescue_audit(
    isolated_router: MapireMcpRouter, flat_power3_vmf_path: Path, tmp_path: Path
) -> None:
    """Editing origin/angles via set_keyvalues must update SceneObject.origin so Preview, Rescue Audit & Export stay identical."""
    from core.scene.vmf_bsp_rescue import analyze_vmf_bsp_rescue
    from source.vmf_scene.exporter import parse_vmf_file

    vmf_copy = tmp_path / "spawn_set_kv.vmf"
    with c_numeric_locale():
        base_vmf = parse_vmf_file(flat_power3_vmf_path)
        base_vmf.create_ent(classname="emp_info_player_imp", origin="-512 0 1200", angles="0 0 0")
        vmf_copy.write_text(base_vmf.export(), encoding="utf-8")

    isolated_router._session._coordinator.open_vmf_scene(vmf_copy)
    be = isolated_router._session._coordinator.session.scene_controller.vmf_backend
    assert be is not None
    spawn_obj = next(o for o in be.objects.active_objects() if o.classname == "emp_info_player_imp")
    # Starts stuck below floor Z=1536
    assert spawn_obj.object_id in analyze_vmf_bsp_rescue(be).stuck_spawn_ids

    # Moving via set_keyvalues(origin=...) must update SceneObject.origin AND clear stuck_spawn_ids immediately
    res = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {
                    "op": "set_keyvalues",
                    "object_id": spawn_obj.object_id,
                    "keyvalues": {"origin": "256 256 1552", "angles": "0 45 0"},
                }
            ]
        },
    )
    assert res["ok"] is True, res
    moved_obj = be.objects.get(spawn_obj.object_id)
    assert moved_obj is not None
    assert moved_obj.origin == pytest.approx((256.0, 256.0, 1552.0))
    assert moved_obj.angles == pytest.approx((0.0, 45.0, 0.0))
    assert analyze_vmf_bsp_rescue(be).stuck_spawn_ids == ()


def test_7h_sculpted_cloud_abyss_syncs_skybox_rim_and_world_cloud_sea(
    isolated_router: MapireMcpRouter, tmp_path: Path
) -> None:
    """Sculpting a clean_canvas cloud_abyss border below Z=1024 must lower the 3D-skybox rim and emit matching world cloud sea."""
    from source.vmf_scene.exporter import export_vmf_with_overlay, parse_vmf_file

    # 1) Create a real clean_canvas alpine_moon_env VMF (flat Z=1024, static 3D skybox + tg_cloud_sea_sky_l0..l3, 0 world clouds)
    gen = isolated_router.call_tool(
        "mapire_load_or_generate",
        {
            "clean_canvas": True,
            "map_name": "emp_skybox_sync_qa",
            "atmosphere": "alpine_moon_env",
            "width_hu": 8192,
            "height_hu": 8192,
            "saves_root": str(tmp_path),
        },
    )
    assert gen["ok"] is True, gen
    be = isolated_router._session._coordinator.session.scene_controller.vmf_backend
    assert be is not None
    base_vmf_path = Path(be.base_data.source_vmf_path)
    with c_numeric_locale():
        base_vmf = parse_vmf_file(base_vmf_path)
    base_world_clouds = [e for e in base_vmf.entities if str(e.get("targetname", "")).startswith("tg_cloud_sea_world_")]
    assert len(base_world_clouds) == 0

    # 2) Carve the NW corner down to Z=-480 HU (deep abyss chasm below Z=1024 clean_canvas floor)
    carve = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {
                    "op": "sculpt_plateau_region",
                    "polygon_hu": [[-4096.0, 1024.0], [-1024.0, 1024.0], [-1024.0, 4096.0], [-4096.0, 4096.0]],
                    "target_z_hu": -480.0,
                    "falloff_hu": 512.0,
                }
            ]
        },
    )
    assert carve["ok"] is True, carve

    # 3) Export VMF and prove: NW skybox3d rim dropped well below +1024, underlay sank, and tg_cloud_sea_world_l0..l3 were emitted with bit-exact UVs
    out_vmf = tmp_path / "synced_export.vmf"
    export_vmf_with_overlay(base_vmf_path, be.overlay, output_vmf_path=out_vmf)
    with c_numeric_locale():
        ev = parse_vmf_file(out_vmf)

    sky_cam = next(e for e in ev.entities if str(e.get("classname", "")).lower() == "sky_camera")
    sky_z = float(str(sky_cam["origin"]).split()[2])
    scale = float(sky_cam.get("scale", "16"))

    # NW skybox3d inner tiles must now drop to ~ -480 HU world-eq (NOT stuck at +1024 HU!)
    nw_max_world_z = float("-inf")
    for solid in ev.brushes:
        for side in solid.sides:
            if side.is_disp and "skybox3d" in str(side.mat).lower():
                mn, mx = solid.get_bbox()
                if mn.x < -200.0 and mx.y > 200.0 and mx.x < 0.0 and mn.y > 0.0:
                    sz = side.disp_size
                    for j in range(sz):
                        for i in range(sz):
                            dv = side[i, j]
                            wz = (float(side.disp_pos.z) + float(dv.normal.z) * float(dv.distance) - sky_z) * scale
                            nw_max_world_z = max(nw_max_world_z, wz)
    assert nw_max_world_z < 0.0, f"NW 3D-skybox rim stayed high ({nw_max_world_z:.1f} HU) instead of syncing to carved abyss!"

    # Matching tg_cloud_sea_world_l0..l3 emitted with exact 16x UV scale continuity vs tg_cloud_sea_sky_l0..l3
    sky_clouds = {str(e["targetname"]): e for e in ev.entities if str(e.get("targetname", "")).startswith("tg_cloud_sea_sky_l")}
    world_clouds = {str(e["targetname"]): e for e in ev.entities if str(e.get("targetname", "")).startswith("tg_cloud_sea_world_l")}
    assert len(world_clouds) == len(sky_clouds) >= 4
    for idx in range(len(sky_clouds)):
        se = sky_clouds[f"tg_cloud_sea_sky_l{idx}"]
        we = world_clouds[f"tg_cloud_sea_world_l{idx}"]
        s_top = next(s for s in se.solids[0].sides if "cloud_abyss_sea" in s.mat.lower())
        w_top = next(s for s in we.solids[0].sides if "cloud_abyss_sea" in s.mat.lower())
        assert w_top.uaxis.scale == pytest.approx(s_top.uaxis.scale * scale, rel=1e-4)
        assert w_top.vaxis.scale == pytest.approx(s_top.vaxis.scale * scale, rel=1e-4)
        assert w_top.uaxis.offset == pytest.approx(s_top.uaxis.offset, abs=1e-3)
        assert w_top.lightmap == 256
        assert we.solids[0].get_bbox()[1].z == pytest.approx((se.solids[0].get_bbox()[1].z - sky_z) * scale, abs=0.5)


def test_7i_paint_displacement_material_seamless_biomes_and_skybox_vistas(
    isolated_router: MapireMcpRouter, flat_power3_vmf_path: Path, tmp_path: Path
) -> None:
    """Verify paint_displacement_material locks heterogeneous tile borders to alpha=0 and skybox_sync populates 1:16 vistas."""
    from core.scene.vmf_displacements import VmfDisplacementEngine
    from core.terrain_material_ops import effective_patch_material_map
    from source.alpine_env_pack import ALPINE_SKYBOX_MPREFAB_IDS, discover_alpine_mprefab_bundles
    from source.vmf_scene.compile_staging import collect_referenced_alpine_mprefab_bundle_paths
    from source.vmf_scene.exporter import export_vmf_with_overlay, parse_vmf_file

    be = _open_fresh_flat_vmf(isolated_router, flat_power3_vmf_path, tmp_path, "stage7i_biomes")
    res = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {
                    "op": "paint_displacement_material",
                    "material": "mapire_alpine_moon/blend_alpine_snow_gravel_01",
                    "polygon_hu": [[-1024.0, -1024.0], [1024.0, -1024.0], [1024.0, 1024.0], [-1024.0, 1024.0]],
                    "paint_alpha": 0.90,
                    "noise_amplitude": 0.12,
                    "symmetry_mode": "point_180",
                }
            ]
        },
    )
    assert res["ok"] is True, res
    rep = res["results"][0]
    assert rep["swapped_tiles"] >= 1
    assert rep["locked_seam_vertices"] >= 1
    assert rep["seam_max_error_hu"] == pytest.approx(0.0, abs=1e-4)

    # Every shared seam vertex between differing effective materials MUST be strictly alpha == 0.0!
    eng = VmfDisplacementEngine(be.base_data.mesh, be.base_data.displacement_patches)
    eng.load_overlay_deltas(be.overlay.displacement_deltas)
    eff_mats = effective_patch_material_map(eng._patches, be.overlay.face_material_overrides)
    hetero_checked = 0
    for members, _ in eng._seam_groups:
        p_set = {int(eng._vert_to_patch[int(v)]) for v in members if int(eng._vert_to_patch[int(v)]) >= 0}
        if len({eff_mats.get(pi, "") for pi in p_set}) > 1:
            hetero_checked += 1
            for v in members:
                assert float(eng._alphas[int(v)]) == pytest.approx(0.0, abs=1e-3)
    assert hetero_checked > 0

    # Verify recompute_displacement_alpha preserves painted gravel tiles & heterogeneous seam lock!
    res2 = isolated_router.call_tool(
        "mapire_apply_scene_batch",
        {"operations": [{"op": "recompute_displacement_alpha", "slope_snow_full_deg": 22.0, "slope_rock_full_deg": 34.0}]},
    )
    assert res2["ok"] is True, res2
    eng2 = VmfDisplacementEngine(be.base_data.mesh, be.base_data.displacement_patches)
    eng2.load_overlay_deltas(be.overlay.displacement_deltas)
    for members, _ in eng2._seam_groups:
        p_set = {int(eng2._vert_to_patch[int(v)]) for v in members if int(eng2._vert_to_patch[int(v)]) >= 0}
        if len({eff_mats.get(pi, "") for pi in p_set}) > 1:
            for v in members:
                assert float(eng2._alphas[int(v)]) == pytest.approx(0.0, abs=1e-3)

    # Verify skybox_sync populates 1:16 alpine_vista_peak_01 & alpine_cloud_bank_01 and compile_staging discovers them!
    if discover_alpine_mprefab_bundles(ALPINE_SKYBOX_MPREFAB_IDS):
        gen = isolated_router.call_tool(
            "mapire_load_or_generate",
            {
                "clean_canvas": True,
                "map_name": "emp_vista_sync_qa",
                "atmosphere": "alpine_moon_env",
                "width_hu": 8192,
                "height_hu": 8192,
                "saves_root": str(tmp_path),
            },
        )
        assert gen["ok"] is True, gen
        be2 = isolated_router._session._coordinator.session.scene_controller.vmf_backend
        assert be2 is not None
        assert isolated_router.call_tool(
            "mapire_apply_scene_batch",
            {"operations": [{"op": "sculpt_plateau_region", "polygon_hu": [[-2048, -2048], [2048, -2048], [2048, 2048], [-2048, 2048]], "target_z_hu": 1152.0}]},
        )["ok"] is True
        out_vmf = tmp_path / "vista_export.vmf"
        export_vmf_with_overlay(Path(be2.base_data.source_vmf_path), be2.overlay, output_vmf_path=out_vmf)
        with c_numeric_locale():
            ev = parse_vmf_file(out_vmf)
        vista_props = [e for e in ev.entities if str(e.get("classname", "")).lower() == "prop_static" and "alpine_vista_peak_01" in str(e.get("model", "")).lower()]
        assert len(vista_props) >= 4
        bundles = collect_referenced_alpine_mprefab_bundle_paths(out_vmf)
        assert any("alpine_vista_peak_01" in p.name.lower() for p in bundles)




