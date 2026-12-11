"""Comprehensive tests for VMF 2: Live Atmosphere, Pre-Compile Audit & 3D .lin Leak Viewer.

Covers:
- 2a: ``VmfWorldOverrides`` sidecar roundtrip (schema_version=1 backward compatibility),
      Hard Source Engine Rules (``farz >= 49152`` + Master + ``fogenable=1``; 1:1 unscaled
      ``sky_camera`` fog sync NEVER divided by 16), non-destructive export (base VMF byte-identical,
      deterministic double-export, auto-creation of missing lighting/fog/tonemap entities at
      safe interior anchor origins), live 3D canvas atmosphere updates, and 1-Undo/Redo.
- 2b: Pre-Compile Limit Auditor (brushes, brush sides, displacements, Power-4 warning,
      ``prop_static``, networked edicts ``/ 2048``, missing ``.mdl``/``.vmt`` via 3-tier lookup,
      ``farz <= 0`` trap, ``sky_camera`` fog/divided-by-16 mismatch, banned props &
      ``rockcliff_cluster*`` Skin 0) and 1-Click Prop Optimizer (``.mdl`` binary header bounds
      -> 4-tier fade + VRAD foliage flags as non-destructive 1-Undo overlay overrides).
- 2c: VBSP ``.lin`` pointfile parser, entity matching (standard Valve void->entity order,
      reversed order, VBSP log hint), auto-discovery, 3D red polyline & marker mesh generation,
      and headless Qt integration (``VmfAtmospherePanel``, ``VmfAuditDialog``,
      ``VmfInspectorPanel``, ``VmfToolsPresenter``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from core.scene import (
    DEFAULT_SAFE_FARZ_HU,
    VmfOverlayDocument,
    VmfWorldOverrides,
    apply_prop_optimization_plan,
    apply_rockcliff_skin_fix,
    apply_world_overrides,
    build_prop_optimization_plan,
    build_safe_farz_override,
    build_sync_sky_camera_fog_override,
    compute_prop_fade_from_bounds,
    compute_safe_farz_hu,
    load_overlay_sidecar,
    match_leak_pointfile_entity,
    reset_world_overrides,
    resolve_vmf_atmosphere,
    save_overlay_sidecar,
)
from source.vmf_scene import (
    audit_vmf_scene,
    discover_leak_pointfile,
    export_vmf_with_overlay,
    extract_vbsp_leak_entity_hint,
    load_lin_pointfile,
    load_vmf_scene,
    parse_lin_pointfile_text,
    parse_vmf_file,
)


def _make_fake_mdl_bytes(
    hull_min: tuple[float, float, float],
    hull_max: tuple[float, float, float],
    *,
    version: int = 48,
) -> bytes:
    """Construct a minimal valid Source ``studiohdr_t`` binary header for ``ModelBoundsResolver``."""

    buf = bytearray(256)
    buf[0:4] = b"IDST"
    struct.pack_into("<i", buf, 4, version)
    struct.pack_into(
        "<12f",
        buf,
        104,
        hull_min[0], hull_min[1], hull_min[2],
        hull_max[0], hull_max[1], hull_max[2],
        hull_min[0], hull_min[1], hull_min[2],
        hull_max[0], hull_max[1], hull_max[2],
    )
    return bytes(buf)


def _sample_vmf_text(
    *,
    include_fog: bool = True,
    farz: str = "-1",
    fog_master: str = "0",
    sky_cam_fogstart: str = "250",
    sky_cam_fogend: str = "1500",
    include_power4_disp: bool = False,
    include_banned_and_skin0: bool = False,
    extra_entities: str = "",
) -> str:
    """Build a compact, valid Source VMF with playable brush floor, lighting, sky_camera & props."""

    disp_block = ""
    if include_power4_disp:
        # Minimal valid power-4 displacement (17 rows x 17 verts) on top face
        zeros_17 = " ".join(["0"] * 17)
        vecs_17 = " ".join(["0 0 0"] * 17)
        norms_17 = " ".join(["0 0 1"] * 17)
        tags_32 = " ".join(["0"] * 32)
        norm_rows = "\n".join(f'\t\t\t\t\t"row{r}" "{norms_17}"' for r in range(17))
        dist_rows = "\n".join(f'\t\t\t\t\t"row{r}" "{zeros_17}"' for r in range(17))
        off_rows = "\n".join(f'\t\t\t\t\t"row{r}" "{vecs_17}"' for r in range(17))
        alpha_rows = "\n".join(f'\t\t\t\t\t"row{r}" "{zeros_17}"' for r in range(17))
        tag_rows = "\n".join(f'\t\t\t\t\t"row{r}" "{tags_32}"' for r in range(16))
        disp_block = f"""
			dispinfo
			{{
				"power" "4"
				"startposition" "[-512 -512 0]"
				"elevation" "0"
				"subdiv" "0"
				normals
				{{
{norm_rows}
				}}
				distances
				{{
{dist_rows}
				}}
				offsets
				{{
{off_rows}
				}}
				offset_normals
				{{
{norm_rows}
				}}
				alphas
				{{
{alpha_rows}
				}}
				triangle_tags
				{{
{tag_rows}
				}}
				allowed_verts
				{{
					"10" "-1 -1 -1 -1 -1 -1 -1 -1 -1 -1"
				}}
			}}"""

    fog_ent = ""
    if include_fog:
        fog_ent = f"""
entity
{{
	"id" "12"
	"classname" "env_fog_controller"
	"spawnflags" "{fog_master}"
	"fogenable" "1"
	"fogcolor" "160 180 200"
	"fogstart" "4000"
	"fogend" "24000"
	"fogmaxdensity" "0.8"
	"farz" "{farz}"
	"origin" "0 0 256"
}}"""

    bad_props = ""
    if include_banned_and_skin0:
        bad_props = """
entity
{
	"id" "30"
	"classname" "prop_static"
	"model" "models/common/props_foliage/lighttree04a.mdl"
	"origin" "128 64 0"
	"angles" "0 0 0"
	"solid" "6"
}
entity
{
	"id" "31"
	"classname" "prop_static"
	"model" "models/props/canyonrocks/rockcliff_cluster01b.mdl"
	"skin" "0"
	"origin" "-128 64 0"
	"angles" "0 45 0"
	"solid" "6"
}"""

    return f"""versioninfo
{{
	"editorversion" "400"
	"editorbuild" "8000"
	"mapversion" "1"
	"formatversion" "100"
	"prefab" "0"
}}
world
{{
	"id" "1"
	"classname" "worldspawn"
	"skyname" "sky_day01_01"
	solid
	{{
		"id" "2"
		side
		{{
			"id" "3"
			"plane" "(-512 512 0) (512 512 0) (512 -512 0)"
			"material" "nature/test_ground"
			"uaxis" "[1 0 0 0] 0.25"
			"vaxis" "[0 -1 0 0] 0.25"
			"lightmapscale" "16"{disp_block}
		}}
		side
		{{
			"id" "4"
			"plane" "(-512 -512 -64) (512 -512 -64) (512 512 -64)"
			"material" "tools/toolsnodraw"
			"uaxis" "[1 0 0 0] 0.25"
			"vaxis" "[0 -1 0 0] 0.25"
			"lightmapscale" "16"
		}}
		side
		{{
			"id" "5"
			"plane" "(-512 512 0) (-512 -512 0) (-512 -512 -64)"
			"material" "tools/toolsnodraw"
			"uaxis" "[0 1 0 0] 0.25"
			"vaxis" "[0 0 -1 0] 0.25"
			"lightmapscale" "16"
		}}
		side
		{{
			"id" "6"
			"plane" "(512 512 -64) (512 -512 -64) (512 -512 0)"
			"material" "tools/toolsnodraw"
			"uaxis" "[0 1 0 0] 0.25"
			"vaxis" "[0 0 -1 0] 0.25"
			"lightmapscale" "16"
		}}
		side
		{{
			"id" "7"
			"plane" "(512 512 0) (-512 512 0) (-512 512 -64)"
			"material" "tools/toolsnodraw"
			"uaxis" "[1 0 0 0] 0.25"
			"vaxis" "[0 0 -1 0] 0.25"
			"lightmapscale" "16"
		}}
		side
		{{
			"id" "8"
			"plane" "(512 -512 -64) (-512 -512 -64) (-512 -512 0)"
			"material" "tools/toolsnodraw"
			"uaxis" "[1 0 0 0] 0.25"
			"vaxis" "[0 0 -1 0] 0.25"
			"lightmapscale" "16"
		}}
	}}
}}
entity
{{
	"id" "10"
	"classname" "light_environment"
	"pitch" "-45"
	"angles" "0 120 0"
	"_light" "250 230 190 400"
	"_ambient" "130 160 200 180"
	"origin" "0 0 320"
}}
entity
{{
	"id" "11"
	"classname" "env_sun"
	"use_angles" "1"
	"pitch" "-45"
	"angles" "0 120 0"
	"rendercolor" "255 240 190"
	"origin" "0 64 320"
}}
entity
{{
	"id" "13"
	"classname" "shadow_control"
	"angles" "55 120 0"
	"color" "110 120 130"
	"distance" "120"
	"origin" "0 -64 320"
}}
entity
{{
	"id" "14"
	"classname" "sky_camera"
	"scale" "16"
	"fogenable" "1"
	"fogcolor" "100 100 100"
	"fogstart" "{sky_cam_fogstart}"
	"fogend" "{sky_cam_fogend}"
	"origin" "4096 4096 -1024"
}}
entity
{{
	"id" "20"
	"classname" "emp_info_player_imp"
	"origin" "64 64 32"
	"angles" "0 0 0"
}}
entity
{{
	"id" "21"
	"classname" "prop_static"
	"model" "models/common/trees/test_pine.mdl"
	"origin" "160 128 0"
	"angles" "0 30 0"
	"solid" "6"
}}
entity
{{
	"id" "22"
	"classname" "prop_static"
	"model" "models/common/foliage/small_bush.mdl"
	"origin" "-160 128 0"
	"angles" "0 0 0"
	"solid" "0"
}}
entity
{{
	"id" "23"
	"classname" "prop_static"
	"model" "models/props/crates/test_crate.mdl"
	"origin" "0 -160 0"
	"angles" "0 90 0"
	"solid" "6"
}}{fog_ent}{bad_props}{extra_entities}
"""


# ===========================================================================
# 2a: Atmosphere Sidecar Roundtrip, Hard Rules & Non-Destructive Export
# ===========================================================================


def test_world_overrides_sidecar_roundtrip_and_empty_omission(tmp_path: Path) -> None:
    # Empty overlay omits "world_overrides" to stay 100% schema_version=1 backward-compatible
    empty_doc = VmfOverlayDocument(source_vmf="test.vmf", source_vmf_sha256="a" * 64)
    assert empty_doc.is_empty
    assert "world_overrides" not in empty_doc.to_dict()

    ov = VmfWorldOverrides(
        skyname="empsky_day3_",
        sun_pitch=-38.5,
        sun_yaw=215.0,
        sun_light="255 210 150 520",
        ambient_light="120 155 210 240",
        env_sun_enabled=True,
        env_sun_color="255 220 160",
        shadow_color="96 108 124",
        shadow_distance=160.0,
        fog_enabled=True,
        fog_master=True,
        fog_color="180 198 220",
        fog_start=3200.0,
        fog_end=22000.0,
        fog_max_density=0.78,
        farz=65536,
        sync_sky_camera_fog=True,
        tonemap_min_exposure=0.75,
        tonemap_max_exposure=1.15,
        tonemap_bloom_scale=0.25,
    )
    doc = empty_doc.with_world_overrides(ov)
    assert not doc.is_empty

    sidecar = tmp_path / "test.mapire.json"
    save_overlay_sidecar(doc, sidecar)
    raw = json.loads(sidecar.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1
    assert raw["world_overrides"]["skyname"] == "empsky_day3_"
    assert raw["world_overrides"]["farz"] == 65536
    assert raw["world_overrides"]["sync_sky_camera_fog"] is True

    reloaded = load_overlay_sidecar(sidecar)
    assert reloaded == doc
    assert reloaded.world_overrides == ov

    # Resetting world_overrides returns cleanly to empty document
    cleared = reloaded.without_world_overrides()
    assert cleared.is_empty
    assert "world_overrides" not in cleared.to_dict()


def test_atmosphere_hard_rules_farz_and_unscaled_sky_camera_export(tmp_path: Path) -> None:
    vmf_path = tmp_path / "emp_atm_test.vmf"
    vmf_path.write_text(_sample_vmf_text(farz="-1", fog_master="0", sky_cam_fogstart="250", sky_cam_fogend="1500"), encoding="utf-8")
    orig_sha = hashlib.sha256(vmf_path.read_bytes()).hexdigest()

    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)
    atm0 = resolve_vmf_atmosphere(backend)
    assert atm0.skyname == "sky_day01_01"
    assert atm0.farz_hu == -1
    assert not atm0.farz_is_safe
    assert atm0.has_sky_camera

    # 1-Click Fix farz + Sync sky_camera Fog + custom sky/sun/tonemap overrides
    ov_farz = build_safe_farz_override(backend)
    assert ov_farz.farz is not None and ov_farz.farz >= DEFAULT_SAFE_FARZ_HU
    assert ov_farz.fog_enabled is True
    assert ov_farz.fog_master is True
    apply_world_overrides(backend, ov_farz, record_history=True)
    assert resolve_vmf_atmosphere(backend).farz_is_safe

    ov_sync = build_sync_sky_camera_fog_override(backend).merged_with(
        skyname="sky20",
        sun_pitch=-32.0,
        sun_yaw=260.0,
        sun_light="255 200 140 500",
        ambient_light="110 140 190 210",
        fog_start=3500.0,
        fog_end=21000.0,
        tonemap_min_exposure=0.72,
        tonemap_max_exposure=1.18,
        tonemap_bloom_scale=0.24,
    )
    apply_world_overrides(backend, ov_sync, record_history=True)

    # Export twice to assert byte-identical determinism AND untouched base VMF
    out1 = tmp_path / "emp_atm_test_mapire.vmf"
    out2 = tmp_path / "emp_atm_test_mapire_2.vmf"
    rep1 = export_vmf_with_overlay(vmf_path, backend.overlay, output_vmf_path=out1)
    rep2 = export_vmf_with_overlay(vmf_path, backend.overlay, output_vmf_path=out2)
    assert rep1.atmosphere_changes_count > 0
    assert out1.read_bytes() == out2.read_bytes()
    assert hashlib.sha256(vmf_path.read_bytes()).hexdigest() == orig_sha

    exported_vmf = parse_vmf_file(out1)
    assert exported_vmf.spawn["skyname"] == "sky20"

    by_cls = {str(e.get("classname", "")).lower(): e for e in exported_vmf.entities}
    le = by_cls["light_environment"]
    assert float(le["pitch"]) == pytest.approx(-32.0)
    assert le["angles"].split()[1] == "260"
    assert le["_light"] == "255 200 140 500"
    assert le["_ambient"] == "110 140 190 210"

    sh = by_cls["shadow_control"]
    assert sh["angles"] == "55 260 0"

    fog = by_cls["env_fog_controller"]
    assert fog["fogenable"] == "1"
    assert int(fog["spawnflags"]) & 1 == 1
    assert int(fog["farz"]) >= DEFAULT_SAFE_FARZ_HU
    assert float(fog["fogstart"]) == pytest.approx(3500.0)
    assert float(fog["fogend"]) == pytest.approx(21000.0)

    # HARD SOURCE ENGINE RULE: sky_camera carries EXACT UNDIVIDED world-unit fog distances (NEVER /16!)
    sky_cam = by_cls["sky_camera"]
    assert float(sky_cam["fogstart"]) == pytest.approx(3500.0)
    assert float(sky_cam["fogend"]) == pytest.approx(21000.0)
    assert sky_cam["fogenable"] == "1"
    assert sky_cam["fogcolor"] == fog["fogcolor"]

    # Tonemap controller + logic_auto OnMapSpawn I/O auto-created at safe interior origin
    assert "env_tonemap_controller" in by_cls
    assert "logic_auto" in by_cls
    la = by_cls["logic_auto"]
    tm_name = by_cls["env_tonemap_controller"]["targetname"]
    out_inputs = {(o.output, o.target, o.input, o.params) for o in la.outputs}
    assert ("OnMapSpawn", tm_name, "SetAutoExposureMin", "0.72") in out_inputs
    assert ("OnMapSpawn", tm_name, "SetAutoExposureMax", "1.18") in out_inputs
    assert ("OnMapSpawn", tm_name, "SetBloomScale", "0.24") in out_inputs

    # Undo/Redo and reset_world_overrides work atomically
    assert backend.undo()
    assert resolve_vmf_atmosphere(backend).skyname == "sky_day01_01"
    assert backend.redo()
    assert resolve_vmf_atmosphere(backend).skyname == "sky20"
    reset_world_overrides(backend)
    assert resolve_vmf_atmosphere(backend).farz_hu == -1


def test_compute_safe_farz_hu_large_map_diagonal() -> None:
    assert compute_safe_farz_hu(4096.0, 4096.0, 512.0) == DEFAULT_SAFE_FARZ_HU
    large = compute_safe_farz_hu(32768.0, 32768.0, 4096.0)
    assert large >= int(np.hypot(32768.0, 32768.0) + 8192.0)
    assert large % 1024 == 0


# ===========================================================================
# 2b: Pre-Compile Limit Auditor & 1-Click Prop Optimizer
# ===========================================================================


def test_pre_compile_audit_catches_all_hazards_and_prop_optimizer_fixes_in_1_undo(tmp_path: Path) -> None:
    # Build a synthetic Empires game_dir with real .mdl headers and one .vmt material
    game_dir = tmp_path / "empires"
    game_dir.mkdir(parents=True, exist_ok=True)
    (game_dir / "gameinfo.txt").write_text('"GameInfo" { game "Empires" }\n', encoding="utf-8")
    (game_dir / "materials" / "nature").mkdir(parents=True)
    # Deliberately omit nature/test_ground.vmt so missing_materials catches it!
    (game_dir / "models" / "common" / "trees").mkdir(parents=True)
    (game_dir / "models" / "common" / "foliage").mkdir(parents=True)
    (game_dir / "models" / "props" / "crates").mkdir(parents=True)
    (game_dir / "models" / "props" / "canyonrocks").mkdir(parents=True)

    # Large pine tree (diag ~550 HU -> Tier 3c fade + foliage flags)
    (game_dir / "models" / "common" / "trees" / "test_pine.mdl").write_bytes(
        _make_fake_mdl_bytes((-140.0, -140.0, 0.0), (140.0, 140.0, 460.0))
    )
    # Small bush (diag ~85 HU -> Tier 1 2500-3500 fade + foliage flags)
    (game_dir / "models" / "common" / "foliage" / "small_bush.mdl").write_bytes(
        _make_fake_mdl_bytes((-28.0, -28.0, 0.0), (28.0, 28.0, 48.0))
    )
    # Medium crate (diag ~110 HU -> Tier 3a fade, NOT foliage)
    (game_dir / "models" / "props" / "crates" / "test_crate.mdl").write_bytes(
        _make_fake_mdl_bytes((-32.0, -32.0, 0.0), (32.0, 32.0, 64.0))
    )
    # Cliff rock cluster (Tier 4 -> never fades before opaque fog, flagged for skin 0)
    (game_dir / "models" / "props" / "canyonrocks" / "rockcliff_cluster01b.mdl").write_bytes(
        _make_fake_mdl_bytes((-280.0, -240.0, -40.0), (280.0, 240.0, 360.0))
    )
    # Deliberately leave lighttree04a.mdl missing AND banned!

    vmf_path = tmp_path / "emp_audit_test.vmf"
    vmf_path.write_text(
        _sample_vmf_text(
            farz="-1",
            fog_master="0",
            sky_cam_fogstart="250",  # 4000 / 16 -> divided-by-16 bug!
            sky_cam_fogend="1500",   # 24000 / 16 -> divided-by-16 bug!
            include_power4_disp=True,
            include_banned_and_skin0=True,
        ),
        encoding="utf-8",
    )

    backend = load_vmf_scene(vmf_path, game_dir=game_dir, use_disk_cache=False, load_sidecar=False)
    report = audit_vmf_scene(backend, game_dir=game_dir, use_disk_cache=False)

    assert not report.ok
    codes = {iss.code for iss in report.issues}
    assert "power4_displacements" in codes
    assert report.power4_displacement_count == 1
    assert "farz_non_positive_trap" in codes
    assert "fog_controller_not_master_or_disabled" in codes
    assert "sky_camera_fog_mismatch" in codes
    sky_issue = next(i for i in report.issues if i.code == "sky_camera_fog_mismatch")
    assert sky_issue.severity == "error"
    assert "16" in sky_issue.message

    assert "banned_prop_models" in codes
    assert "vmf:30" in report.banned_prop_ids
    assert "rockcliff_cluster_skin0" in codes
    assert "vmf:31" in report.rockcliff_skin0_ids
    assert "missing_mdl_assets" in codes
    assert "models/common/props_foliage/lighttree04a.mdl" in report.missing_models
    assert "missing_vmt_assets" in codes
    assert "nature/test_ground" in report.missing_materials
    assert "foliage_missing_vrad_flags" in codes
    assert "props_without_fade_distance" in codes

    # Edict budget excludes prop_static and light_environment
    assert report.prop_static_count == 5
    assert report.edict_limit == 2048
    assert 1 <= report.edict_used < 20

    # Prop optimizer plan respects .mdl bounds + foliage flags + Tier 4 rockcliff no-fade
    plan = report.optimization_plan
    by_id = {p.object_id: p for p in plan.patches}
    assert "vmf:21" in by_id  # pine tree
    pine_kv = dict(by_id["vmf:21"].values)
    assert pine_kv["disableselfshadowing"] == "1"
    assert pine_kv["ignorenormals"] == "1"
    assert int(pine_kv["fademaxdist"]) > int(pine_kv["fademindist"]) >= 12000

    assert "vmf:22" in by_id  # small bush -> Tier 1 (2500-3500) + foliage flags
    bush_kv = dict(by_id["vmf:22"].values)
    assert bush_kv["fademindist"] == "2500"
    assert bush_kv["fademaxdist"] == "3500"
    assert bush_kv["disableselfshadowing"] == "1"
    assert bush_kv["ignorenormals"] == "1"

    assert "vmf:23" in by_id  # medium crate -> fade, NO foliage flags
    crate_kv = dict(by_id["vmf:23"].values)
    assert "disableselfshadowing" not in crate_kv
    assert int(crate_kv["fademindist"]) >= 7500

    assert "vmf:31" not in by_id  # rockcliff_cluster is Tier 4 (no fade under non-opaque fog)

    # Apply 1-Click Prop Optimizer in ONE atomic Undo step
    applied = apply_prop_optimization_plan(backend, plan, record_history=True)
    assert applied == plan.patch_count
    pine_obj = backend.objects.get("vmf:21")
    assert pine_obj is not None
    assert dict(pine_obj.kv)["disableselfshadowing"] == "1"
    assert dict(pine_obj.kv)["ignorenormals"] == "1"

    # Single Undo reverts ALL optimized props cleanly
    assert backend.undo()
    pine_reverted = backend.objects.get("vmf:21")
    assert pine_reverted is not None
    assert "disableselfshadowing" not in dict(pine_reverted.kv)

    # Redo + fix rockcliff skin 0 + fix farz + sync sky_camera + delete banned prop
    assert backend.redo()
    fixed_skins = apply_rockcliff_skin_fix(backend, report.rockcliff_skin0_ids, safe_skin=2)
    assert fixed_skins == 1
    assert dict(backend.objects.get("vmf:31").kv)["skin"] == "2"  # type: ignore[union-attr]
    apply_world_overrides(backend, build_sync_sky_camera_fog_override(backend))
    backend.delete_object("vmf:30")

    report2 = audit_vmf_scene(backend, game_dir=game_dir, use_disk_cache=False)
    assert report2.ok  # 0 errors left!
    assert report2.optimization_plan.patch_count == 0
    assert not report2.rockcliff_skin0_ids
    assert not report2.banned_prop_ids


def test_compute_prop_fade_from_bounds_tiers() -> None:
    assert compute_prop_fade_from_bounds((-20, -20, 0), (20, 20, 30), model_path="models/foliage/bush01.mdl") == (2500.0, 3500.0)
    assert compute_prop_fade_from_bounds((-10, -10, 0), (10, 10, 20), model_path="models/props/debris_tin.mdl") == (4500.0, 6500.0)
    assert compute_prop_fade_from_bounds((-300, -300, 0), (300, 300, 400), model_path="models/props/canyonrocks/rockcliff_cluster02a.mdl") == (-1.0, 0.0)
    assert compute_prop_fade_from_bounds(
        (-300, -300, 0),
        (300, 300, 400),
        model_path="models/props/canyonrocks/rockcliff_cluster02a.mdl",
        fog_end_hu=20000.0,
        fog_max_density=1.0,
    ) == (20512.0, 22560.0)


# ===========================================================================
# 2c: .lin Leak Pointfile Parser, Discovery, Entity Matching & 3D Overlay Mesh
# ===========================================================================


def test_lin_pointfile_parser_entity_matching_and_discovery(tmp_path: Path) -> None:
    vmf_path = tmp_path / "emp_leak_test.vmf"
    vmf_path.write_text(_sample_vmf_text(), encoding="utf-8")
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    # Standard Valve VBSP .lin order: points[0] = void breach, points[-1] = leaking entity origin (64 64 32)
    lin_text = (
        "# VBSP pointfile\r\n"
        "-600.000000 -600.000000 128.000000\r\n"
        "-200.000000 -100.000000 96.000000\r\n"
        "64.000000 64.000000 32.000000\r\n"
    )
    parsed = parse_lin_pointfile_text(lin_text, source_path="emp_leak_test.lin")
    assert len(parsed.points) == 3
    assert parsed.segment_count == 2
    assert parsed.void_breach_point == (-600.0, -600.0, 128.0)
    assert parsed.entity_point == (64.0, 64.0, 32.0)
    assert parsed.total_length_hu > 800.0

    lin_path = tmp_path / "emp_leak_test.lin"
    lin_path.write_text(lin_text, encoding="utf-8")
    vbsp_log = "**** leaked ****\nEntity emp_info_player_imp (64.00 64.00 32.00) leaked!\n"
    hint_cls, hint_pos = extract_vbsp_leak_entity_hint(vbsp_log)
    assert hint_cls == "emp_info_player_imp"
    assert hint_pos == (64.0, 64.0, 32.0)

    loaded = load_lin_pointfile(lin_path, backend=backend, vbsp_log=vbsp_log)
    assert loaded.entity_object_id == "vmf:20"
    assert loaded.entity_classname == "emp_info_player_imp"
    assert loaded.entity_hammer_id == 20
    assert loaded.entity_point == (64.0, 64.0, 32.0)
    assert loaded.void_breach_point == (-600.0, -600.0, 128.0)

    # Reversed custom pointfile (entity at points[0]) still orients entity vs void breach accurately
    rev_pf = parse_lin_pointfile_text("64 64 32\n0 0 64\n-600 -600 128\n")
    matched_rev = match_leak_pointfile_entity(rev_pf, backend.objects.active_objects())
    assert matched_rev.entity_object_id == "vmf:20"
    assert matched_rev.entity_point == (64.0, 64.0, 32.0)
    assert matched_rev.void_breach_point == (-600.0, -600.0, 128.0)

    # Auto-discovery locates sibling .lin
    discovered = discover_leak_pointfile(vmf_path)
    assert discovered == lin_path

    # Malformed / single-point files raise ValueError cleanly
    with pytest.raises(ValueError):
        parse_lin_pointfile_text("10 20 30\n")
    with pytest.raises(ValueError):
        parse_lin_pointfile_text("not a point\n10 20 30\n")


def test_vmf_leak_overlay_3d_mesh_and_live_canvas_atmosphere(tmp_path: Path) -> None:
    from ui.vmf_leak_overlay_3d import (
        apply_vmf_atmosphere_to_canvas,
        build_vmf_leak_overlay_mesh,
    )

    empty_mesh = build_vmf_leak_overlay_mesh(None)
    assert not empty_mesh.has_geometry

    pf = parse_lin_pointfile_text("-512 -512 128\n0 0 96\n160 128 32\n")
    mesh = build_vmf_leak_overlay_mesh(pf)
    assert mesh.has_geometry
    assert mesh.point_count == 3
    assert mesh.segment_count == 2
    assert mesh.line_vertices.shape[1] == 7
    assert mesh.line_vertices.shape[0] >= 4
    # Red channel dominant along the leak polyline
    assert float(mesh.line_vertices[0, 3]) == pytest.approx(1.0)
    assert float(mesh.line_vertices[0, 4]) < 0.35
    assert mesh.marker_fill_vertices.shape[0] == 2 * 8 * 3  # 2 octahedrons (entity + void breach)
    assert mesh.marker_line_vertices.shape[0] > 0

    # Live atmosphere helper updates canvas lighting/fog fields directly from world_overrides
    vmf_path = tmp_path / "emp_live_canvas.vmf"
    vmf_path.write_text(_sample_vmf_text(), encoding="utf-8")
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)
    apply_world_overrides(
        backend,
        VmfWorldOverrides(
            sun_pitch=-25.0,
            sun_yaw=45.0,
            sun_light="255 180 100 500",
            fog_enabled=True,
            fog_color="200 170 150",
            fog_start=2500.0,
            fog_end=15000.0,
            fog_max_density=0.75,
        ),
    )

    shadow_marked = []
    fake_canvas = SimpleNamespace(
        _sun_dir=np.array([0.0, 0.0, 1.0]),
        _gpu_sun_rgb=(1.0, 1.0, 1.0),
        _gpu_sun_gain=1.0,
        _gpu_ambient_rgb=(0.5, 0.5, 0.5),
        _gpu_ambient_gain=1.0,
        _fog_color=(0.5, 0.5, 0.5),
        _fog_color2=(0.5, 0.5, 0.5),
        _fog_max_density=0.5,
        _zenith_color=(0.3, 0.4, 0.6),
        _fog_start=4000.0,
        _fog_end=24000.0,
        _shadow_map=SimpleNamespace(mark_dirty=lambda: shadow_marked.append(True)),
    )
    apply_vmf_atmosphere_to_canvas(fake_canvas, backend, None, apply_skybox=False)
    assert shadow_marked == [True]
    assert fake_canvas._fog_start == pytest.approx(2500.0)
    assert fake_canvas._fog_end == pytest.approx(15000.0)
    assert fake_canvas._fog_max_density == pytest.approx(0.75)
    assert fake_canvas._fog_color[0] > fake_canvas._fog_color[2]  # warm fog color applied
    assert fake_canvas._gpu_sun_rgb[0] == pytest.approx(1.0)
    assert fake_canvas._gpu_sun_rgb[2] == pytest.approx(100.0 / 255.0, abs=0.01)


# ===========================================================================
# Headless Qt GUI Integration (VMF 2a + 2b + 2c)
# ===========================================================================


def test_vmf2_gui_atmosphere_audit_and_leak_workflow(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController, new_project_state

    app = QApplication.instance() or QApplication([])
    assert app is not None

    vmf_path = tmp_path / "emp_gui_vmf2.vmf"
    vmf_path.write_text(
        _sample_vmf_text(farz="-1", fog_master="0", include_power4_disp=True, include_banned_and_skin0=True),
        encoding="utf-8",
    )
    lin_path = tmp_path / "emp_gui_vmf2.lin"
    lin_path.write_text("-500 -500 120\n0 0 80\n64 64 32\n", encoding="utf-8")

    win = MainWindow(ProjectController(new_project_state()), game_dir=None)
    try:
        assert win._vmf_presenter.open_vmf_scene(vmf_path, use_disk_cache=False)
        win._vmf_presenter.wait_for_io()
        assert win.session.is_vmf_overlay_mode

        # 2a: Atmosphere panel populated & 1-click Fix farz + Sync sky_camera Fog work end-to-end
        atm_panel = win.vmf_inspector_panel.atmosphere_panel
        assert atm_panel.farz_spin.value() == -1
        atm_panel.fix_farz_btn.click()
        resolved = win.workspace.vmf_editing.resolved_atmosphere()
        assert resolved is not None and resolved.farz_is_safe
        assert atm_panel.farz_spin.value() >= DEFAULT_SAFE_FARZ_HU

        atm_panel.sync_sky_cam_btn.click()
        resolved2 = win.workspace.vmf_editing.resolved_atmosphere()
        assert resolved2 is not None and resolved2.sync_sky_camera_fog

        # 2b: Open Pre-Compile Audit dialog off-main-thread, inspect report, 1-click optimize props
        tools = win._vmf_presenter.tools_presenter
        tools.open_audit_dialog()
        tools.wait_for_bg()
        dlg = tools.audit_dialog
        assert dlg is not None and dlg.report is not None
        assert dlg.report.power4_displacement_count == 1
        assert dlg.report.optimization_plan.patch_count >= 2

        dlg.optimize_props_btn.click()
        tools.wait_for_bg()
        assert dlg.report is not None
        assert dlg.report.optimization_plan.patch_count == 0

        # 2c: Auto-detect / load .lin leak pointfile asynchronously + jump navigation + clear
        tools.on_compile_leak_detected(lin_path, "Entity emp_info_player_imp (64 64 32) leaked!")
        tools.wait_for_bg()
        active_pf = win.workspace.vmf_editing.active_leak_pointfile
        assert active_pf is not None
        assert active_pf.entity_object_id == "vmf:20"
        assert not win.vmf_inspector_panel.build_tab.leak_bar.isHidden()

        tools.jump_to_leak_entity()
        assert win.workspace.vmf_editing.selected_object_ids == ("vmf:20",)
        tools.jump_to_leak_void()
        tools.clear_leak_pointfile()
        assert win.workspace.vmf_editing.active_leak_pointfile is None
        assert win.vmf_inspector_panel.build_tab.leak_bar.isHidden()
    finally:
        win.close()


def test_vbsp_service_propagates_fresh_lin_leak_pointfile_path(tmp_path: Path, monkeypatch) -> None:
    import subprocess

    from source.compiler import VBSPCompileRequest, VBSPCompileService

    game_dir = tmp_path / "empires"
    game_dir.mkdir()
    (game_dir / "gameinfo.txt").write_text('"GameInfo" { game "Empires" }\n', encoding="utf-8")
    fake_vbsp = tmp_path / "vbsp.exe"
    fake_vbsp.write_bytes(b"stub")
    vmf_path = tmp_path / "emp_leaker.vmf"
    vmf_path.write_text(_sample_vmf_text(), encoding="utf-8")
    expected_lin = vmf_path.with_suffix(".lin")

    def _fake_run(cmd, **kwargs):
        expected_lin.write_text("-500 -500 120\n64 64 32\n", encoding="utf-8")
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="**** leaked ****\nEntity emp_info_player_imp (64.00 64.00 32.00) leaked!\n",
            stderr="",
        )

    monkeypatch.setattr("source.compiler.service.subprocess.run", _fake_run)
    res = VBSPCompileService().compile(
        VBSPCompileRequest(
            input_vmf_path=vmf_path,
            compiler_executable=fake_vbsp,
            game_path=game_dir,
            reject_leaks=True,
        )
    )
    assert not res.success
    assert res.leak_pointfile_path == expected_lin
    assert any(d.code == "vbsp_leak_detected" for d in res.diagnostics)
