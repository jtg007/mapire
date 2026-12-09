"""Fast synthetic offline invariant gate for VMF overlay, 3D skybox, Hard Source Engine rules, and environment policy.

Designed as an offline, sub-second-per-test safety net before structural
refactorings (Stage 2 of ``AUDIT_REPORT.md``):
- Non-destructive VMF overlay lifecycle (Entity-Edit + Displacement-Delta +
  Block-Zone + sidecar roundtrip + deterministic merge + ``compare_vmf_structure``)
- Active 3D skybox export and interior underlay
- All 4 Hard Source Engine rules from ``AGENTS.md``:
  1. Undivided ``sky_camera`` fog distances matching ``env_fog_controller``
  2. ``env_fog_controller`` master/enable flags and safe positive ``farz >= 49152``
  3. Versioned ``_vN`` synthesized terrain textures with isotropic rock grading
  4. VRAD ``-StaticPropPolys`` foliage flags and permanently banned prop models
- Cross-platform Windows/Linux doctor & dependency policy parity
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import importlib
import json
import math
from pathlib import Path
import re
import sys
import tomllib
from types import SimpleNamespace

import numpy as np
import pytest
from srctools import VMF
from srctools.keyvalues import Keyvalues

from core import (
    Base,
    CLIP_MATERIAL_ALL,
    CLIP_MATERIAL_PLAYER,
    Faction,
    GridSampling,
    HeightField,
    Point2D,
    ProjectState,
    Route,
    RouteEndpoint,
    RouteType,
    TerrainSettings,
    TerrainStyle,
    generate_terrain,
)
from core.props import PropPlacement
from core.scene import default_sidecar_path, load_overlay_sidecar, save_overlay_sidecar
from source.compiler.lighting import (
    DEFAULT_SAFE_FARZ_HU,
    build_synced_atmosphere_setup,
    build_synced_lighting_entities,
    compute_safe_farz_hu,
)
from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE, build_empires_starter_document
from source.prop_catalog import (
    ECOLOGY_PROP_MODELS,
    ECOLOGY_TREE_CLUSTER_MODELS,
    FOLIAGE_KINDS,
    build_prop_entities,
    is_banned_prop_model,
    prop_model_names,
)
from source.skybox_2d import SkyboxAtmosphere
from source.skybox_3d import build_skybox_3d
from source.texture_synthesis import (
    CANYON_ROCK_TEXTURE,
    SYNTHESIZED_SSBUMP_TO_ALBEDO,
    SYNTHESIZED_TEXTURES,
    grade_canyon_rock,
    grade_terrain_albedo,
    ssbump_texture_name,
    synthesized_cache_filename,
)
from source.vmf.ids import DeterministicIdAllocator
from source.vmf_scene import (
    VISGROUP_MAPIRE_BLOCK_ZONES,
    VISGROUP_MAPIRE_EDITS,
    compare_vmf_structure,
    export_vmf_with_overlay,
    load_vmf_scene,
)
from source.vmf_skybox_patch import patch_vmf_skybox_text
from tools import v2_environment


REPO_ROOT = Path(__file__).resolve().parents[1]


def _disp_rows(power: int, *, normal: str = "0 0 1", dist: str = "0", alpha: str = "0") -> tuple[str, str, str]:
    size = (1 << power) + 1
    n_lines, d_lines, a_lines = [], [], []
    for r in range(size):
        n_lines.append(f'\t\t\t\t"row{r}" "{" ".join([normal] * size)}"')
        d_lines.append(f'\t\t\t\t"row{r}" "{" ".join([dist] * size)}"')
        a_lines.append(f'\t\t\t\t"row{r}" "{" ".join([alpha] * size)}"')
    return "\n".join(n_lines), "\n".join(d_lines), "\n".join(a_lines)


def _write_combined_synthetic_vmf(path: Path) -> Path:
    """Write a clean synthetic VMF with 2 shared-seam displacements, a building roof brush, props, and mixed-case I/O."""

    n_txt, d_txt, a_txt = _disp_rows(2)

    def _tile_solid(solid_id: int, side_base: int, x0: int, x1: int) -> str:
        return f"""\tsolid
\t{{
\t\t"id" "{solid_id}"
\t\tside
\t\t{{
\t\t\t"id" "{side_base}"
\t\t\t"plane" "({x0} 512 0) ({x1} 512 0) ({x1} -512 0)"
\t\t\t"material" "NATURE/BLENDGRASSGRAVEL001A"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t\tdispinfo
\t\t\t{{
\t\t\t\t"power" "2"
\t\t\t\t"startposition" "[{x0} -512 0]"
\t\t\t\t"elevation" "0"
\t\t\t\t"subdiv" "0"
\t\t\t\tnormals
\t\t\t\t{{
{n_txt}
\t\t\t\t}}
\t\t\t\tdistances
\t\t\t\t{{
{d_txt}
\t\t\t\t}}
\t\t\t\toffsets
\t\t\t\t{{
{n_txt.replace('0 0 1', '0 0 0')}
\t\t\t\t}}
\t\t\t\toffset_normals
\t\t\t\t{{
{n_txt}
\t\t\t\t}}
\t\t\t\talphas
\t\t\t\t{{
{a_txt}
\t\t\t\t}}
\t\t\t\ttriangle_tags
\t\t\t\t{{
\t\t\t\t}}
\t\t\t\tallowed_verts
\t\t\t\t{{
\t\t\t\t\t"10" "-1 -1 -1 -1 -1 -1 -1 -1 -1 -1"
\t\t\t\t}}
\t\t\t}}
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 1}"
\t\t\t"plane" "({x0} -512 -64) ({x1} -512 -64) ({x1} 512 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 2}"
\t\t\t"plane" "({x0} 512 0) ({x0} -512 0) ({x0} -512 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 3}"
\t\t\t"plane" "({x1} -512 0) ({x1} 512 0) ({x1} 512 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 4}"
\t\t\t"plane" "({x1} 512 0) ({x0} 512 0) ({x0} 512 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 5}"
\t\t\t"plane" "({x0} -512 0) ({x1} -512 0) ({x1} -512 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t}}"""

    roof_solid = """\tsolid
\t{
\t\t"id" "12"
\t\tside
\t\t{
\t\t\t"id" "300"
\t\t\t"plane" "(-768 384 288) (-384 384 288) (-384 128 288)"
\t\t\t"material" "CONCRETE/CONCRETEFLOOR001A"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"lightmapscale" "16"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "301"
\t\t\t"plane" "(-768 128 256) (-384 128 256) (-384 384 256)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"lightmapscale" "16"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "302"
\t\t\t"plane" "(-768 384 288) (-768 128 288) (-768 128 256)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"lightmapscale" "16"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "303"
\t\t\t"plane" "(-384 128 288) (-384 384 288) (-384 384 256)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"lightmapscale" "16"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "304"
\t\t\t"plane" "(-384 384 288) (-768 384 288) (-768 384 256)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"lightmapscale" "16"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "305"
\t\t\t"plane" "(-768 128 288) (-384 128 288) (-384 128 256)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"lightmapscale" "16"
\t\t}
\t}"""

    text = f"""versioninfo
{{
\t"editorversion" "400"
\t"editorbuild" "8864"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}}
world
{{
\t"id" "1"
\t"classname" "worldspawn"
\t"skyname" "empsky_day3_"
{_tile_solid(10, 100, -1024, 0)}
{_tile_solid(11, 200, 0, 1024)}
{roof_solid}
}}
entity
{{
\t"id" "401"
\t"classname" "prop_static"
\t"model" "models/canyonrocks/rockcliff_cluster03a.mdl"
\t"origin" "384 -192 0"
\t"angles" "0 45 0"
\t"skin" "2"
\t"solid" "6"
}}
entity
{{
\t"id" "402"
\t"classname" "emp_info_player_NF"
\t"spawnEnabled" "1"
\t"pointNumber" "0"
\t"origin" "512 0 16"
\t"angles" "0 180 0"
}}
entity
{{
\t"id" "403"
\t"classname" "emp_resource_point"
\t"targetname" "res_invariant_A"
\t"ResourcesSecond" "1.5"
\t"origin" "-512 -256 8"
\tconnections
\t{{
\t\t"OnEnable" "prop_res_A,InputEnable,,0,-1"
\t\t"OnDisable" "prop_res_A,InputDisable,,0,-1"
\t}}
}}
"""
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def test_non_destructive_vmf_overlay_combined_invariant(tmp_path: Path) -> None:
    """Entity-Edit + Displacement-Delta + Block-Zone + sidecar + compare_vmf_structure stay lossless offline."""

    src_vmf = _write_combined_synthetic_vmf(tmp_path / "emp_offline_invariant.vmf")
    orig_sha = hashlib.sha256(src_vmf.read_bytes()).hexdigest()

    backend = load_vmf_scene(src_vmf, use_disk_cache=False, load_sidecar=False)
    assert backend.displacement_engine.patch_count == 2
    assert backend.displacement_engine.seam_group_count == 5

    # 1) Entity-Edit: move + KV update on existing prop_static, plus add new ground-snapped prop_static.
    prop = next(o for o in backend.objects.active_objects() if o.classname == "prop_static")
    moved = backend.move_object(prop.object_id, origin=(448.0, -128.0, 48.0), angles=(0.0, 120.0, 0.0), ground_snap=True)
    assert moved is not None
    kv_updated = backend.set_object_kv(prop.object_id, {"fademaxdist": "4200", "disableshadows": "1"})
    assert kv_updated is not None and dict(kv_updated.kv)["fademaxdist"] == "4200"

    added = backend.add_entity(
        "prop_static",
        (256.0, 256.0, 128.0),
        angles=(0.0, 90.0, 0.0),
        model="models/canyonrocks/rockcliff_cluster03b.mdl",
        keyvalues=(("skin", "2"), ("solid", "6")),
        ground_snap=True,
    )
    assert added.origin_layer == "added"

    # 2) Displacement-Delta: sculpt height and paint blend alpha right across the X=0 seam.
    assert backend.apply_displacement_stroke("raise", ((0.0, 0.0),), radius_hu=640.0, strength=140.0)
    assert backend.apply_displacement_stroke("alpha_raise", ((0.0, 0.0),), radius_hu=640.0, strength=90.0)
    assert len(backend.overlay.displacement_deltas) == 2

    verts, _norms, alphas = backend.displacement_engine.current_channels_readonly()
    for members, same_mat in backend.displacement_engine._seam_groups:
        assert float(verts[members, 2].max() - verts[members, 2].min()) < 1e-4
        if same_mat:
            assert float(alphas[members].max() - alphas[members].min()) < 1e-4
    sculpted_hit = backend.surface.sample_ground(0.0, 0.0)
    assert sculpted_hit is not None and sculpted_hit.z > 30.0

    # 3) Block-Zone: Roof->Sky toolsclip on building roof + Full-Height playerclip elsewhere.
    roof_vol = backend.add_block_volume_box(-740.0, 150.0, -400.0, 360.0, ref_z=288.0, full_height=False)
    full_vol = backend.add_block_volume_box(640.0, 128.0, 896.0, 384.0, full_height=True, material=CLIP_MATERIAL_PLAYER)
    assert roof_vol.material == CLIP_MATERIAL_ALL
    assert full_vol.material == CLIP_MATERIAL_PLAYER
    assert len(backend.overlay.block_volumes()) == 2

    # 4) Sidecar JSON roundtrip.
    sidecar_path = default_sidecar_path(src_vmf)
    save_overlay_sidecar(backend.overlay, sidecar_path)
    reloaded_overlay = load_overlay_sidecar(sidecar_path)
    assert reloaded_overlay == backend.overlay

    # 5) Non-destructive guard: refusing to overwrite source VMF.
    with pytest.raises(ValueError, match="refuses to overwrite"):
        export_vmf_with_overlay(src_vmf, reloaded_overlay, output_vmf_path=src_vmf)

    # 6) Deterministic merged export & lossless structure comparison.
    out1 = tmp_path / "emp_offline_invariant_mapire_1.vmf"
    out2 = tmp_path / "emp_offline_invariant_mapire_2.vmf"
    rep1 = export_vmf_with_overlay(src_vmf, reloaded_overlay, output_vmf_path=out1)
    rep2 = export_vmf_with_overlay(src_vmf, reloaded_overlay, output_vmf_path=out2)
    assert out1.read_bytes() == out2.read_bytes()
    assert hashlib.sha256(src_vmf.read_bytes()).hexdigest() == orig_sha
    assert rep1.displacements_edited_count == 2
    assert rep1.block_volumes_added_count == 2
    assert rep1.moved_count == 3  # 1 manually moved prop_static + 2 base entities auto-regrounded on sculpt (VMF 3a)
    assert rep1.kv_edited_count == 1
    assert rep1.added_count == 1
    assert VISGROUP_MAPIRE_EDITS in rep1.visgroups_written
    assert VISGROUP_MAPIRE_BLOCK_ZONES in rep1.visgroups_written
    assert rep1.visgroups_written == rep2.visgroups_written

    diff = compare_vmf_structure(src_vmf, out1)
    assert diff.is_lossless, f"Combined VMF overlay export drifted structurally: {diff}"

    # 7) Re-read exported VMF and confirm sculpted Z, clip brushes, and entity edits persisted.
    reloaded_scene = load_vmf_scene(out1, use_disk_cache=False, load_sidecar=False)
    exported_hit = reloaded_scene.surface.sample_ground(0.0, 0.0)
    assert exported_hit is not None
    assert math.isclose(exported_hit.z, sculpted_hit.z, abs_tol=0.25)
    assert float(reloaded_scene.displacement_engine.current_channels_readonly()[2].max()) > 0.15

    clip_categories = sorted(
        v.category for v in reloaded_scene.inspection_volumes() if v.category in ("clip", "playerclip")
    )
    assert clip_categories == ["clip", "playerclip"]

    parsed = VMF.parse(Keyvalues.parse(out1.read_text(encoding="utf-8")))
    static_props = [e for e in parsed.entities if e["classname"] == "prop_static"]
    assert len(static_props) == 2
    assert any(e.get("fademaxdist") == "4200" and e.get("disableshadows") == "1" for e in static_props)
    assert any(e.get("model") == "models/canyonrocks/rockcliff_cluster03b.mdl" for e in static_props)


def test_active_3d_skybox_and_fog_farz_hard_rules_across_export_paths() -> None:
    """Enforce active 3D skybox + Hard Source Engine Rules #1 (undivided sky_camera fog) & #2 (master fog + farz >= 49152)."""

    # Path A: Full Empires starter export with active 3D skybox on a large map.
    width_hu, height_hu = 28672.0, 20480.0
    state = ProjectState(
        map_name="offline_invariant_sky3d",
        map_width_hu=width_hu,
        map_height_hu=height_hu,
        seed=42,
        be_base=Base(Faction.BE, -10000.0, 0.0),
        nf_base=Base(Faction.NF, 10000.0, 0.0),
        routes=(
            Route(
                "r1",
                RouteType.MAIN,
                (Point2D(-10000.0, 0.0), Point2D(10000.0, 0.0)),
                1024.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.base(Faction.NF),
            ),
        ),
        terrain_settings=TerrainSettings(style=TerrainStyle.CANYON),
    )
    terrain = generate_terrain(state, sampling=GridSampling(65, 49))
    committed = replace(state, terrain_result=terrain)
    profile = replace(DEFAULT_EMPIRES_STARTER_PROFILE, enable_3d_skybox=True, prop_density=0.5)
    doc = build_empires_starter_document(committed, terrain, profile).require_document()

    fog = dict(next(e for e in doc.entities if e.classname == "env_fog_controller").properties)
    cam = dict(next(e for e in doc.entities if e.classname == "sky_camera").properties)

    # Active 3D skybox must emit a dedicated 3D-skybox visgroup with solids and scale=16 camera.
    sky3d_vg = next((vg for vg in doc.visgroups if "skybox" in vg.name.lower()), None)
    assert sky3d_vg is not None
    assert any(s.visgroup_id == sky3d_vg.id for s in doc.world.solids)
    assert cam["scale"] == "16"

    # Hard Rule #2: env_fog_controller master, enabled, positive farz >= 49152 beyond 3D diagonal + 8192.
    min_farz = compute_safe_farz_hu(width_hu, height_hu, 4096.0)
    assert min_farz >= DEFAULT_SAFE_FARZ_HU == 49152
    assert fog["fogenable"] == "1"
    assert fog["spawnflags"] == "1"
    assert fog["farz"] != "-1"
    assert int(fog["farz"]) >= min_farz > math.hypot(width_hu, height_hu, 4096.0) + 8192.0

    # Hard Rule #1: sky_camera carries exact undivided world fog distances (never divided by 16).
    assert cam["fogenable"] == "1"
    assert cam["fogstart"] == fog["fogstart"]
    assert cam["fogend"] == fog["fogend"]
    assert float(cam["fogend"]) > 10000.0
    assert "farz" not in cam
    assert "spawnflags" not in cam

    # Path B: Direct build_skybox_3d preserves exact undivided fog distances and interior floor underlay.
    field = HeightField(values=np.full((17, 17), 128.0, dtype=np.float64), world_width_hu=16384.0, world_height_hu=12288.0)
    sky3d = build_skybox_3d(
        field,
        seed=17,
        ids=DeterministicIdAllocator(first_id=1),
        material="common/terrain/blend_grass01a_rock01a",
        visgroup_id=3,
        fog_enabled=True,
        fog_color="174 202 230",
        fog_start_hu=2400.0,
        fog_end_hu=20000.0,
    )
    direct_cam = dict(sky3d.sky_camera.properties)
    assert sky3d.underlay_brush_count == 1
    assert float(direct_cam["fogstart"]) == pytest.approx(2400.0)
    assert float(direct_cam["fogend"]) == pytest.approx(20000.0)

    # Path C: patch_vmf_skybox_text upgrades farz "-1" and enforces master/enable flags.
    raw_vmf = (
        'world\n{\n\t"id" "1"\n\t"classname" "worldspawn"\n\t"skyname" "sky_day01_01"\n}\n'
        'entity\n{\n\t"id" "2"\n\t"classname" "env_fog_controller"\n\t"fogenable" "0"\n'
        '\t"spawnflags" "0"\n\t"fogstart" "1500"\n\t"fogend" "18000"\n\t"farz" "-1"\n'
        '\t"origin" "0 0 64"\n}\n'
    )
    atmosphere = SkyboxAtmosphere(
        sun_pitch_degrees=-45.0,
        sun_yaw_degrees=135.0,
        sun_light="255 225 180 420",
        ambient_light="140 170 205 210",
        env_sun_color="245 215 170",
        fog_color="174 202 230",
    )
    patched = patch_vmf_skybox_text(raw_vmf, "tg_invariant_sky", atmosphere)
    patched_vmf = VMF.parse(Keyvalues.parse(patched.text))
    patched_fog = next(e for e in patched_vmf.entities if e["classname"] == "env_fog_controller")
    assert patched_fog["fogenable"] == "1"
    assert patched_fog["spawnflags"] == "1"
    assert int(patched_fog["farz"]) >= DEFAULT_SAFE_FARZ_HU

    # Path D: build_synced_lighting_entities obeys Hard Rule #2.
    setup = build_synced_atmosphere_setup("sky20", world_width_hu=width_hu, world_height_hu=height_hu)
    synced_entities = build_synced_lighting_entities(setup, ids=DeterministicIdAllocator(first_id=1))
    synced_fog = dict(next(e for e in synced_entities if e.classname == "env_fog_controller").properties)
    assert synced_fog["fogenable"] == "1"
    assert synced_fog["spawnflags"] == "1"
    assert int(synced_fog["farz"]) >= min_farz


def test_texture_synthesis_versioning_and_isotropy_hard_rule() -> None:
    """Enforce Hard Source Engine Rule #3: versioned _vN texture names, cache invalidation, and isotropic rock grading."""

    version_suffix = re.compile(r"_v[1-9]\d*$")
    assert SYNTHESIZED_TEXTURES, "SYNTHESIZED_TEXTURES catalog must not be empty"
    for name in SYNTHESIZED_TEXTURES:
        assert version_suffix.search(name), f"Synthesized texture lacks _vN version suffix: {name}"
        ssbump = ssbump_texture_name(name)
        assert SYNTHESIZED_SSBUMP_TO_ALBEDO.get(ssbump) == name

    # Cache filename must react deterministically to both recipe changes and source bytes.
    recipe = SYNTHESIZED_TEXTURES[CANYON_ROCK_TEXTURE]
    key_a = synthesized_cache_filename(CANYON_ROCK_TEXTURE, recipe, b"stock-vtf-a")
    key_b = synthesized_cache_filename(CANYON_ROCK_TEXTURE, replace(recipe, seed=recipe.seed + 1), b"stock-vtf-a")
    key_c = synthesized_cache_filename(CANYON_ROCK_TEXTURE, recipe, b"stock-vtf-b")
    assert key_a == synthesized_cache_filename(CANYON_ROCK_TEXTURE, recipe, b"stock-vtf-a")
    assert key_a != key_b
    assert key_a != key_c

    # Rock and terrain grading must stay directionally isotropic (no baked horizontal strata).
    rng = np.random.default_rng(12345)
    base_noise = rng.uniform(95.0, 145.0, size=(128, 128, 3)).astype(np.float32)
    detail_noise = rng.uniform(95.0, 145.0, size=(128, 128, 3)).astype(np.float32)
    for graded in (
        grade_canyon_rock(base_noise, detail_noise, seed=104),
        grade_terrain_albedo(base_noise, seed=204, tint=(0.86, 0.81, 0.77), macro_luma_amp=0.24, micro_contrast=0.20),
    ):
        luma = graded @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        gx = float(np.mean(np.abs(np.roll(luma, -1, axis=1) - luma)))
        gy = float(np.mean(np.abs(np.roll(luma, -1, axis=0) - luma)))
        ratio = gy / max(gx, 1e-6)
        assert 0.8 <= ratio <= 1.25, f"Graded rock/terrain texture is anisotropic (gy/gx={ratio:.3f})"


def test_prop_catalog_banned_models_and_vrad_foliage_flags_hard_rule() -> None:
    """Enforce Hard Source Engine Rule #4: banned prop models stay excluded and foliage exports VRAD flags."""

    # 1) Banned model predicate must reject every audited broken model and rockcliff_cluster skin 0.
    for bad_model, skin in (
        ("models/props_foliage/trees/lighttree04a.mdl", 0),
        ("models/props_foliage/trees/lighttree04b.mdl", 0),
        ("models/props_foliage/trees/lighttree04c.mdl", 0),
        ("models/props_foliage/palms/palm01.mdl", 0),
        ("models/props_foliage/palms/palm02.mdl", 0),
        ("models/props_foliage/palms/palm03.mdl", 0),
        ("models/props_foliage/palms/palm04.mdl", 0),
        ("models/canyonrocks/rockcliff_cluster01b.mdl", 0),
        ("models/canyonrocks/rockcliff_cluster02a.mdl", 0),
    ):
        assert is_banned_prop_model(bad_model, skin=skin), f"Expected banned prop to be rejected: {bad_model} skin={skin}"
    assert not is_banned_prop_model("models/canyonrocks/rockcliff_cluster01b.mdl", skin=2)

    # 2) Entire audited catalog contains zero banned models and zero rockcliff_cluster skin=0 entries.
    for ecology, by_kind in ECOLOGY_PROP_MODELS.items():
        for kind_id, entries in by_kind.items():
            for entry in entries:
                assert not is_banned_prop_model(entry.model, skin=entry.skin), (
                    f"Banned prop in catalog ({ecology}/{kind_id}): {entry.model} skin={entry.skin}"
                )
    for ecology, entries in ECOLOGY_TREE_CLUSTER_MODELS.items():
        for entry in entries:
            assert not is_banned_prop_model(entry.model, skin=entry.skin), (
                f"Banned cluster prop in catalog ({ecology}): {entry.model} skin={entry.skin}"
            )
    for model_path in prop_model_names():
        assert not is_banned_prop_model(model_path, skin=2), f"Banned prop in prop_model_names(): {model_path}"

    # 3) Every FOLIAGE_KINDS placement exports disableselfshadowing=1 and ignorenormals=1.
    field = HeightField(values=np.full((17, 17), 64.0, dtype=np.float64), world_width_hu=8192.0, world_height_hu=8192.0)
    placements = tuple(
        PropPlacement(kind_id=kind_id, variant=idx, x=-1000.0 + idx * 500.0, y=0.0, yaw_degrees=30.0 * idx, zone="cover")
        for idx, kind_id in enumerate(sorted(FOLIAGE_KINDS))
    )
    entities = build_prop_entities(placements, field, DeterministicIdAllocator(first_id=1))
    prop_statics = [dict(e.properties) for e in entities if e.classname == "prop_static"]
    assert len(prop_statics) == len(FOLIAGE_KINDS)
    for props in prop_statics:
        assert props.get("disableselfshadowing") == "1"
        assert props.get("ignorenormals") == "1"
        assert not is_banned_prop_model(props["model"], skin=int(props.get("skin", "0")))

    # 4) Starter export with active 3D skybox + props never emits banned models and flags foliage properly.
    state = ProjectState(
        map_name="offline_invariant_props",
        map_width_hu=12288.0,
        map_height_hu=12288.0,
        seed=19,
        be_base=Base(Faction.BE, -4000.0, 0.0),
        nf_base=Base(Faction.NF, 4000.0, 0.0),
        routes=(
            Route(
                "r1",
                RouteType.MAIN,
                (Point2D(-4000.0, 0.0), Point2D(4000.0, 0.0)),
                1024.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.base(Faction.NF),
            ),
        ),
        terrain_settings=TerrainSettings(style=TerrainStyle.CANYON),
    )
    terrain = generate_terrain(state, sampling=GridSampling(65, 65))
    committed = replace(state, terrain_result=terrain)
    profile = replace(DEFAULT_EMPIRES_STARTER_PROFILE, enable_3d_skybox=True, prop_density=0.6)
    doc = build_empires_starter_document(committed, terrain, profile).require_document()
    exported_props = [dict(e.properties) for e in doc.entities if e.classname == "prop_static"]
    assert exported_props, "Starter export with prop_density=0.6 must emit prop_static entities"
    foliage_models = {
        entry.model.lower()
        for table in ECOLOGY_PROP_MODELS.values()
        for kind_id, entries in table.items()
        if kind_id in FOLIAGE_KINDS
        for entry in entries
    } | {
        entry.model.lower()
        for entries in ECOLOGY_TREE_CLUSTER_MODELS.values()
        for entry in entries
    }
    foliage_checked = 0
    for props in exported_props:
        model = props["model"]
        skin = int(props.get("skin", "0"))
        assert not is_banned_prop_model(model, skin=skin), f"Exported banned prop: {model} skin={skin}"
        if model.lower() in foliage_models:
            foliage_checked += 1
            assert props.get("disableselfshadowing") == "1", f"Foliage missing disableselfshadowing=1: {model}"
            assert props.get("ignorenormals") == "1", f"Foliage missing ignorenormals=1: {model}"
    assert foliage_checked > 0, "Expected at least one foliage prop_static in starter export"


def test_cross_platform_environment_and_doctor_policy_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Python 3.11+ and srctools policy parity across v2_environment, pyproject.toml, release.json, and launchers."""

    assert v2_environment.MIN_PYTHON == (3, 11)
    assert set(v2_environment.RUNTIME_IMPORTS) == {"PySide6", "PIL", "numpy", "srctools", "ui"}

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["requires-python"] == ">=3.11"
    assert any(dep.startswith("srctools") for dep in pyproject["project"]["dependencies"])

    release_meta = json.loads((REPO_ROOT / "config" / "release.json").read_text(encoding="utf-8"))
    assert "Python 3.11+" in release_meta["python_compatibility"]

    # Live report on current healthy interpreter.
    report = v2_environment.collect_report()
    assert report["minimum_python"] == "3.11"
    assert report["python_compatible"] is True
    assert report["healthy"] is True
    imports_by_name = {item["name"]: item for item in report["imports"]}  # type: ignore[union-attr]
    assert imports_by_name["srctools"]["status"] == "ok"
    assert imports_by_name["srctools"]["package"] == "srctools"

    # Simulated Python 3.10 interpreter must fail compatibility and health checks.
    monkeypatch.setattr(v2_environment.sys, "version_info", SimpleNamespace(major=3, minor=10, micro=14))
    old_report = v2_environment.collect_report()
    assert old_report["python_compatible"] is False
    assert old_report["healthy"] is False
    monkeypatch.setattr(v2_environment.sys, "version_info", sys.version_info)

    # Simulated missing srctools must mark srctools as missing and environment unhealthy.
    real_import_module = importlib.import_module

    def _missing_srctools(name: str, package: str | None = None):
        if name == "srctools":
            raise ModuleNotFoundError("No module named 'srctools'", name="srctools")
        return real_import_module(name, package)

    monkeypatch.setattr(v2_environment.importlib, "import_module", _missing_srctools)
    missing_report = v2_environment.collect_report()
    assert missing_report["healthy"] is False
    missing_map = {item["name"]: item for item in missing_report["imports"]}  # type: ignore[union-attr]
    assert missing_map["srctools"]["status"] == "missing"

    # Both Linux (terrain.sh) and Windows (terrain.ps1) launchers stay aligned with v2_environment & Python 3.11+.
    sh_text = (REPO_ROOT / "terrain.sh").read_text(encoding="utf-8")
    ps1_text = (REPO_ROOT / "terrain.ps1").read_text(encoding="utf-8")
    assert "tools.v2_environment" in sh_text
    assert 'print_import_status "srctools"' in sh_text
    assert "3.10" not in sh_text
    assert "tools.v2_environment" in ps1_text
    assert "Python 3.11+" in ps1_text
    assert "3.10" not in ps1_text
