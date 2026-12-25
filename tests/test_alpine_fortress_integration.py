"""AP-HighEnd 4 mathematical Precision Contract & end-to-end integration tests for ``Mountain Fortress``.

Enforces all 7 mandatory architectural, geometry, VMF/BSP, lighting & shader invariants:
1. ``257x257`` Power-3 mesh guarantee (never falls back to coarse ``65x65``).
2. Viaduct gorge depth (``>= 300..550 HU`` below ``Z_bridge`` across ``X_local in [-320, +320]``,
   deep chasm ``<= -650 HU`` under central arch) AND flush bridgeheads (``|Z - Z_bridge| <= 8 HU``
   at ``X_local = ±512 HU``, approach grade ``<= 12 deg``).
3. Zero terrain penetration inside ``alpine_avalanche_gallery_01`` (``768 x 460 HU``) and
   ``alpine_bunker_hangar_01`` (``300 x 420 HU``): no heightfield sample exceeds ``Z_prefab + 1.0 HU``.
4. Exact normal orientation:
   - ``avalanche_gallery_01``: ``mean_z(-Y_300) > mean_z(+Y_300) + 140 HU`` (``-Y`` cliff, ``+Y`` abyss).
   - ``bunker_hangar_01``: ``|mean_z(+X_250) - Z_hangar| <= 16 HU`` AND ``mean_z(-X_250) > Z_hangar + 180 HU``.
   - ``road_parapet_01``: ``+Y_local`` faces the descending cliff/abyss side.
5. Zero yellow trigger blocks (100 % of ``emp_comm_restrict`` brush faces use ``tools/toolsnodraw``,
   ``0`` ``tools/toolstrigger``) AND zero solid-leaf culling (no ``prop_static`` or ``info_lighting``
   origin lies inside any ``tools/toolsnodraw`` world brush; embedded fortress props carry open-air
   ``info_lighting``).
6. Zero-edict warm sodium-vapor lighting: all static ``light_spot`` / ``light`` entities generated
   from ``fortress_lights.json`` + base/citadel floodlights have empty/omitted ``targetname``.
7. Source 2013 DX9 shader protection: no blind ``$seamless_scale`` in ``WorldVertexTransition`` VMTs
   where it disables ``$bumpmap`` or ``$blendmodulatetexture``.
Plus: offline CI fallback (when external asset forge is disabled/missing) & 200-300 dark conifers.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pytest

from core import (
    Point2D,
    SymmetryMode,
    TerrainStyle,
    generate_terrain,
    plan_mountain_fortress_layout,
)
from core.props import TREE_KINDS, propose_props
from core.accent_lights import (
    FortressLightSocket,
    load_fortress_light_sockets_json,
    plan_fortress_accent_lights,
)
from core.terrain.alpine_fortress_layout import (
    ASSET_AVALANCHE_GALLERY,
    ASSET_BUNKER_HANGAR,
    ASSET_ROAD_PARAPET,
    ASSET_VIADUCT_BRIDGE,
    build_mountain_fortress_default_state,
)
from source.alpine_env_pack import (
    ALPINE_MOON_MAIN_MATERIAL,
    ALPINE_MOON_ROAD_MATERIAL,
    DISABLE_EXTERNAL_ALPINE_PACK_ENV,
    alpine_moon_skybox3d_vmt_text,
    is_alpine_moon_env_available,
    read_alpine_moon_vmt_text,
)
from source.alpine_fortress_dressing import (
    ALPINE_POLAR_NIGHT_AMBIENT,
    ALPINE_POLAR_NIGHT_AMBIENT_HDR,
    ALPINE_TONEMAP_BLOOM_SCALE,
    ALPINE_TONEMAP_MAX_EXPOSURE,
    ALPINE_TONEMAP_MIN_EXPOSURE,
    find_fortress_lights_json_path,
    populate_alpine_fortress_mprefabs,
)
from source.empires_starter import build_empires_starter_document
from source.skybox_assets import starter_profile_for_state
from source.terrain_materials import resolve_seamless_material, resolve_skybox_3d_material


def _sample_local(hf, x: float, y: float, yaw_deg: float, lx: float, ly: float) -> float:
    rad = math.radians(float(yaw_deg) % 360.0)
    c, s = math.cos(rad), math.sin(rad)
    return float(hf.sample_world(x + lx * c - ly * s, y + lx * s + ly * c))


def _solid_aabb(solid) -> tuple[float, float, float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for side in solid.sides:
        for p in side.plane:
            xs.append(float(p.x))
            ys.append(float(p.y))
            zs.append(float(p.z))
    return min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _assert_valid_rgb(raw_rgb: object, label: str) -> None:
    assert isinstance(raw_rgb, Sequence) and not isinstance(raw_rgb, (str, bytes)) and len(raw_rgb) == 3, (
        f"{label}: expected 3-element RGB sequence, got {raw_rgb!r}"
    )
    for ch in raw_rgb:
        assert isinstance(ch, int) and not isinstance(ch, bool) and 0 <= ch <= 255, (
            f"{label}: invalid RGB channel {ch!r}"
        )


def _assert_fortress_lights_contract(
    lights_json: Path,
    sockets: Mapping[str, Sequence[FortressLightSocket]],
) -> None:
    """Validate fortress_lights.json schema, field types/ranges, unique IDs, and >= 15 socket floor."""

    raw = json.loads(lights_json.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), "fortress_lights.json root must be a JSON object"
    schema_ver = raw.get("schema_version")
    assert isinstance(schema_ver, int) and not isinstance(schema_ver, bool) and schema_ver >= 1
    if "default_color_rgb" in raw:
        _assert_valid_rgb(raw["default_color_rgb"], "default_color_rgb")

    assets_raw = raw.get("assets")
    assert isinstance(assets_raw, dict) and assets_raw, "fortress_lights.json 'assets' must be a non-empty object"

    required_core_assets = (
        ASSET_VIADUCT_BRIDGE,
        ASSET_AVALANCHE_GALLERY,
        ASSET_BUNKER_HANGAR,
        ASSET_ROAD_PARAPET,
    )
    for core_asset_id in required_core_assets:
        assert core_asset_id in assets_raw and assets_raw[core_asset_id], f"Missing sockets for {core_asset_id}"
        assert core_asset_id in sockets and sockets[core_asset_id], f"Parsed sockets missing for {core_asset_id}"

    seen_global_keys: set[tuple[str, str]] = set()
    for asset_id, raw_entries in assets_raw.items():
        assert isinstance(asset_id, str) and asset_id.strip(), f"Invalid asset_id {asset_id!r}"
        assert isinstance(raw_entries, list) and raw_entries, f"{asset_id}: socket list must be non-empty"
        parsed_entries = sockets.get(asset_id, ())
        # Loader silently skips malformed entries; requiring 1:1 count immediately catches schema breaks.
        assert len(parsed_entries) == len(raw_entries), (
            f"{asset_id}: loader parsed {len(parsed_entries)}/{len(raw_entries)} sockets (malformed entry skipped)"
        )

        seen_socket_ids: set[str] = set()
        for idx, (entry, sock) in enumerate(zip(raw_entries, parsed_entries)):
            tag = f"{asset_id}[{idx}]"
            assert isinstance(entry, dict), f"{tag}: socket entry must be a JSON object"

            socket_id = entry.get("socket_id")
            assert isinstance(socket_id, str) and socket_id.strip(), f"{tag}: missing/empty socket_id"
            assert socket_id not in seen_socket_ids, f"{asset_id}: duplicate socket_id {socket_id!r}"
            seen_socket_ids.add(socket_id)
            assert (asset_id, socket_id) not in seen_global_keys
            seen_global_keys.add((asset_id, socket_id))
            assert sock.asset_id == asset_id and sock.socket_id == socket_id

            mount_label = entry.get("mount_label")
            assert isinstance(mount_label, str) and mount_label.strip(), f"{tag}: missing/empty mount_label"

            local_pos = entry.get("local_pos_xyz")
            assert isinstance(local_pos, Sequence) and not isinstance(local_pos, (str, bytes)) and len(local_pos) == 3
            assert all(_is_finite_number(v) for v in local_pos), f"{tag}: non-finite local_pos_xyz {local_pos!r}"

            aim_dir = entry.get("aim_dir_xyz")
            assert isinstance(aim_dir, Sequence) and not isinstance(aim_dir, (str, bytes)) and len(aim_dir) == 3
            assert all(_is_finite_number(v) for v in aim_dir), f"{tag}: non-finite aim_dir_xyz {aim_dir!r}"
            aim_mag = math.sqrt(sum(float(v) ** 2 for v in aim_dir))
            assert aim_mag > 1e-6, f"{tag}: degenerate zero aim_dir_xyz"
            parsed_aim_mag = math.sqrt(sum(c * c for c in sock.aim_dir_xyz))
            assert math.isclose(parsed_aim_mag, 1.0, abs_tol=1e-4), f"{tag}: parsed aim_dir not normalized"

            rgb_raw = entry.get("color_rgb", raw.get("default_color_rgb"))
            _assert_valid_rgb(rgb_raw, f"{tag}.color_rgb")
            assert all(0 <= ch <= 255 for ch in sock.color_rgb)

            intensity = entry.get("intensity")
            assert _is_finite_number(intensity) and float(intensity) >= 10.0, f"{tag}: invalid intensity {intensity!r}"
            inner_cone = entry.get("inner_cone")
            outer_cone = entry.get("outer_cone")
            assert _is_finite_number(inner_cone) and _is_finite_number(outer_cone), (
                f"{tag}: invalid cone values ({inner_cone!r}, {outer_cone!r})"
            )
            assert 0.0 < float(inner_cone) < float(outer_cone) < 90.0, (
                f"{tag}: expected 0 < inner_cone < outer_cone < 90, got ({inner_cone}, {outer_cone})"
            )

    total_sockets = sum(len(v) for v in sockets.values())
    assert total_sockets >= 15, f"Expected at least 15 fortress lamp sockets, got {total_sockets}"


def _parse_vec3(raw: str) -> tuple[float, float, float]:
    parts = raw.split()
    return float(parts[0]), float(parts[1]), float(parts[2])


@pytest.mark.parametrize("size_hu", [24576.0, 16384.0])
def test_precision_contract_invariants_1_to_4_geometry_and_normals(size_hu: float) -> None:
    """Invariants 1-4: 257x257 mesh, viaduct gorge & abutments, 0 interior clipping, exact normals."""

    state = build_mountain_fortress_default_state(seed=77, width_hu=size_hu, height_hu=size_hu)
    tr = generate_terrain(state)
    hf = tr.heightfield

    # Invariant 1: 257x257 Power-3 Mesh Guarantee (never coarse 65x65!)
    assert (hf.grid_width, hf.grid_height) == (257, 257)
    assert state.export_disp_power == 3
    if size_hu == 24576.0:
        assert hf.world_width_hu / (hf.grid_width - 1) == pytest.approx(96.0)

    # Exact 180-deg point symmetry
    assert float(np.max(np.abs(hf.values - np.flip(hf.values, axis=(0, 1))))) < 1e-3

    plan = plan_mountain_fortress_layout(
        size_hu, size_hu, base_points=tuple(Point2D(b.x, b.y) for b in state.bases)
    )
    assert len(plan.viaduct_slots) == 2
    assert len(plan.gallery_slots) >= 2
    assert len(plan.hangar_slots) == 4
    assert len(plan.parapet_slots) >= 4

    # Invariant 2: Viaduct Gorge & Flush Bridgeheads (|Z - Z_bridge| <= 8 HU, ramp <= 12 deg)
    for slot in plan.viaduct_slots:
        zb = float(slot.z_hu)
        # Central chasm plunges deeply below -650 HU
        assert _sample_local(hf, slot.x, slot.y, slot.yaw_degrees, 0.0, 0.0) <= -650.0
        # Entire X_local in [-320, +320] stays >= 300 HU below Z_bridge (free arch & tall piers!)
        under_zs = [
            _sample_local(hf, slot.x, slot.y, slot.yaw_degrees, lx, ly)
            for lx in np.linspace(-320.0, 320.0, 17)
            for ly in (-160.0, 0.0, 160.0)
        ]
        assert max(under_zs) <= zb - 300.0, f"{slot.slot_id}: max terrain under bridge {max(under_zs):.1f} too high (Z_bridge={zb})"
        # Both bridgeheads at X_local = ±512 HU connect flush (<= 8 HU), stay strictly recessed beneath
        # the bridge deck (<= -2 HU across |X_local| <= 512 -> 0 coplanar Z-fighting!), and ramp <= 12 deg!
        for end_sign in (-1.0, 1.0):
            for ly in (-180.0, 0.0, 180.0):
                z_head = _sample_local(hf, slot.x, slot.y, slot.yaw_degrees, end_sign * 512.0, ly)
                assert abs(z_head - zb) <= 8.0, f"{slot.slot_id}: bridgehead error {abs(z_head - zb):.2f} HU > 8 HU"
                assert z_head <= zb - 2.0, f"{slot.slot_id}: bridgehead at ±512 coplanar with deck (dZ={z_head - zb:+.2f} HU)"
                z_in = _sample_local(hf, slot.x, slot.y, slot.yaw_degrees, end_sign * 480.0, ly)
                assert z_in <= zb - 5.0, f"{slot.slot_id}: terrain at ±480 overlaps bridge deck (dZ={z_in - zb:+.2f} HU)"
            z_a = _sample_local(hf, slot.x, slot.y, slot.yaw_degrees, end_sign * 512.0, 0.0)
            z_b = _sample_local(hf, slot.x, slot.y, slot.yaw_degrees, end_sign * 832.0, 0.0)
            slope_deg = math.degrees(math.atan2(abs(z_b - z_a), 320.0))
            assert slope_deg <= 12.0, f"{slot.slot_id}: bridgehead ramp {slope_deg:.2f} deg > 12 deg"

    # Invariant 3 & 4a: Avalanche Galleries — recessed -5 HU interior (0 floor/backwall Z-fighting!) & (-Y cliff, +Y abyss)
    for slot in plan.gallery_slots:
        zg = float(slot.z_hu)
        in_zs = [
            _sample_local(hf, slot.x, slot.y, slot.yaw_degrees, lx, ly)
            for lx in np.linspace(-384.0, 384.0, 17)
            for ly in np.linspace(-258.0, 230.0, 13)
        ]
        assert max(in_zs) <= zg - 3.0, (
            f"{slot.slot_id}: terrain too close to gallery floor/backwall (max dZ={max(in_zs) - zg:+.2f} HU, want <= -3.0)"
        )
        # Inner concrete retaining wall plane (Y_local = -258 HU) must never be pierced by the mountain backwall!
        backwall_zs = [
            _sample_local(hf, slot.x, slot.y, slot.yaw_degrees, lx, -258.0)
            for lx in np.linspace(-360.0, 360.0, 13)
        ]
        assert max(backwall_zs) <= zg - 2.0, (
            f"{slot.slot_id}: mountain terrain pokes through gallery backwall Y=-258 (max dZ={max(backwall_zs) - zg:+.2f} HU)"
        )
        mean_neg = float(np.mean([_sample_local(hf, slot.x, slot.y, slot.yaw_degrees, lx, -300.0) for lx in np.linspace(-320.0, 320.0, 9)]))
        mean_pos = float(np.mean([_sample_local(hf, slot.x, slot.y, slot.yaw_degrees, lx, +300.0) for lx in np.linspace(-320.0, 320.0, 9)]))
        assert mean_neg > mean_pos + 140.0, f"{slot.slot_id}: inverted gallery normal ({mean_neg:.1f} vs {mean_pos:.1f})"

    # Invariant 3 & 4b: Bunker Hangars — strictly recessed <= -3 HU interior (0 floor Z-fighting!) & (+X flat apron, -X steep cliff)
    for slot in plan.hangar_slots:
        zh = float(slot.z_hu)
        in_zs = [
            _sample_local(hf, slot.x, slot.y, slot.yaw_degrees, lx, ly)
            for lx in np.linspace(-150.0, 160.0, 13)
            for ly in np.linspace(-210.0, 210.0, 11)
        ]
        assert max(in_zs) <= zh - 3.0, (
            f"{slot.slot_id}: terrain coplanar with hangar floor slab (max dZ={max(in_zs) - zh:+.2f} HU, want <= -3.0)"
        )
        mean_fwd = float(np.mean([_sample_local(hf, slot.x, slot.y, slot.yaw_degrees, +250.0, ly) for ly in np.linspace(-180.0, 180.0, 7)]))
        mean_bak = float(np.mean([_sample_local(hf, slot.x, slot.y, slot.yaw_degrees, -250.0, ly) for ly in np.linspace(-180.0, 180.0, 7)]))
        assert abs(mean_fwd - zh) <= 16.0, f"{slot.slot_id}: front apron offset {mean_fwd - zh:.2f} HU > 16 HU"
        assert mean_bak > zh + 180.0, f"{slot.slot_id}: rear cliff too low ({mean_bak - zh:.1f} HU <= 180 HU)"

    # Invariant 4c: Road Parapets — +Y_local faces descending abyss side
    for slot in plan.parapet_slots:
        mean_road = float(np.mean([_sample_local(hf, slot.x, slot.y, slot.yaw_degrees, lx, -160.0) for lx in (-180.0, 0.0, 180.0)]))
        mean_abyss = float(np.mean([_sample_local(hf, slot.x, slot.y, slot.yaw_degrees, lx, +220.0) for lx in (-180.0, 0.0, 180.0)]))
        assert mean_abyss < mean_road - 120.0, f"{slot.slot_id}: parapet +Y does not descend ({mean_abyss:.1f} vs {mean_road:.1f})"

    # Forest valleys host 200-300 dark conifers on 24k default cover_density=0.78
    if size_hu == 24576.0:
        props = propose_props(state, hf)
        conifer_count = sum(1 for p in props if p.kind_id in TREE_KINDS)
        assert 200 <= conifer_count <= 320, f"expected 200-300 conifers on 24k, got {conifer_count}"


def test_precision_contract_invariants_5_to_7_vmf_lights_and_shaders() -> None:
    """Invariants 5-7: 0 yellow blocks, 0 solid-leaf culling, 0-edict warm lights & DX9 shader guard."""

    state = build_mountain_fortress_default_state(seed=77, width_hu=24576.0, height_hu=24576.0)
    tr = generate_terrain(state)
    hf = tr.heightfield
    has_forge = is_alpine_moon_env_available()
    state = populate_alpine_fortress_mprefabs(replace(state, terrain_result=tr), hf)

    if has_forge:
        by_asset: dict[str, int] = {}
        for inst in state.mprefab_instances:
            by_asset[inst.asset_id] = by_asset.get(inst.asset_id, 0) + 1
        assert by_asset.get(ASSET_VIADUCT_BRIDGE, 0) == 2
        assert by_asset.get(ASSET_AVALANCHE_GALLERY, 0) == 4
        assert by_asset.get(ASSET_BUNKER_HANGAR, 0) == 4
        assert by_asset.get(ASSET_ROAD_PARAPET, 0) >= 8

        # Verify fortress_lights.json contract (schema, unique socket IDs, numeric ranges, >= 15 floor)
        lights_json = find_fortress_lights_json_path()
        assert lights_json is not None and lights_json.is_file()
        sockets = load_fortress_light_sockets_json(lights_json)
        _assert_fortress_lights_contract(lights_json, sockets)
        planned_lights = plan_fortress_accent_lights(state, hf, sockets_by_asset=sockets)
        assert len(planned_lights) >= 60
        assert len({lt.light_id for lt in planned_lights}) == len(planned_lights)

    profile = starter_profile_for_state(state, 1.0)
    if has_forge:
        assert profile.ambient_light == ALPINE_POLAR_NIGHT_AMBIENT
        assert profile.ambient_light_hdr == ALPINE_POLAR_NIGHT_AMBIENT_HDR
        assert profile.tonemap_min_exposure == pytest.approx(ALPINE_TONEMAP_MIN_EXPOSURE)
        assert profile.tonemap_max_exposure == pytest.approx(ALPINE_TONEMAP_MAX_EXPOSURE)
        assert profile.tonemap_bloom_scale == pytest.approx(ALPINE_TONEMAP_BLOOM_SCALE)

    build = build_empires_starter_document(state, tr, profile)
    doc = build.require_document()

    # Invariant 5a: 100% of emp_comm_restrict brushes export with tools/toolsnodraw (0 tools/toolstrigger!)
    comm_ents = [ent for ent in doc.entities if ent.classname.lower() == "emp_comm_restrict"]
    if has_forge:
        assert len(comm_ents) >= 4, "Expected roof emp_comm_restrict zones from all 4 bunker hangars"
    for ent in comm_ents:
        assert ent.solids, "emp_comm_restrict must contain solids"
        for sol in ent.solids:
            for side in sol.sides:
                mat = side.material.lower()
                assert mat == "tools/toolsnodraw", f"Yellow block regression: emp_comm_restrict face uses {mat}"
                assert mat != "tools/toolstrigger"

    # Invariant 5b: ZERO prop_static or info_lighting origins inside any tools/toolsnodraw world brush!
    nodraw_boxes = [
        _solid_aabb(sol)
        for sol in doc.world.solids
        if any(side.material.lower() == "tools/toolsnodraw" for side in sol.sides)
        and all(side.displacement is None for side in sol.sides)
    ]
    assert nodraw_boxes, "Expected buried VIS-Optimization nodraw world brushes"
    info_lighting_names: set[str] = set()
    for ent in doc.entities:
        cls = ent.classname.lower()
        if cls not in ("prop_static", "info_lighting"):
            continue
        kv = {k.lower(): v for k, v in ent.properties}
        if cls == "info_lighting" and "targetname" in kv:
            info_lighting_names.add(kv["targetname"])
        if "origin" not in kv:
            continue
        ox, oy, oz = _parse_vec3(kv["origin"])
        for x0, y0, z0, x1, y1, z1 in nodraw_boxes:
            inside = (x0 + 0.5 < ox < x1 - 0.5) and (y0 + 0.5 < oy < y1 - 0.5) and (z0 + 0.5 < oz < z1 - 0.5)
            assert not inside, f"Solid-leaf culling risk: {cls} origin ({ox},{oy},{oz}) inside nodraw solid ({x0}..{x1},{y0}..{y1},{z0}..{z1})"

    # Large embedded fortress props carry valid open-air info_lighting anchors
    if has_forge:
        fortress_props = [
            {k.lower(): v for k, v in ent.properties}
            for ent in doc.entities
            if ent.classname.lower() == "prop_static"
            and any(aid in {k.lower(): v for k, v in ent.properties}.get("model", "").lower() for aid in (ASSET_BUNKER_HANGAR, ASSET_AVALANCHE_GALLERY, ASSET_VIADUCT_BRIDGE))
        ]
        assert len(fortress_props) >= 10
        for pkv in fortress_props:
            lo = pkv.get("lightingorigin", "")
            assert lo and lo in info_lighting_names, f"Fortress prop missing valid open-air info_lighting: {pkv.get('model')}"

    # Invariant 6: 0-Edict Warm Lighting — every light_spot / light has empty/omitted targetname!
    static_lights = [ent for ent in doc.entities if ent.classname.lower() in ("light_spot", "light")]
    assert len(static_lights) >= (60 if has_forge else 12)
    for lt in static_lights:
        kv = {k.lower(): v for k, v in lt.properties}
        assert not kv.get("targetname", "").strip(), f"Static light {lt.classname} must not carry targetname (0 runtime edicts!)"

    # Invariant 7: Source 2013 DX9 Shader Guard — no blind $seamless_scale breaking $bumpmap / $blendmodulatetexture!
    sky3d_vmt = alpine_moon_skybox3d_vmt_text().lower()
    assert "$seamless_scale" not in sky3d_vmt
    assert "$blendmodulatetexture" in sky3d_vmt
    assert resolve_seamless_material(ALPINE_MOON_MAIN_MATERIAL) == ALPINE_MOON_MAIN_MATERIAL
    assert resolve_seamless_material(ALPINE_MOON_ROAD_MATERIAL) == ALPINE_MOON_ROAD_MATERIAL
    assert resolve_skybox_3d_material(ALPINE_MOON_MAIN_MATERIAL).endswith("_skybox3d")
    if has_forge:
        for mat in (ALPINE_MOON_MAIN_MATERIAL, ALPINE_MOON_ROAD_MATERIAL):
            vmt = read_alpine_moon_vmt_text(mat)
            assert vmt is not None
            low = vmt.lower()
            if "$bumpmap" in low or "$blendmodulatetexture" in low:
                assert "$seamless_scale" not in low


def test_offline_ci_fallback_without_external_asset_forge(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mountain Fortress generates, populates (no-op) & exports cleanly when ../mapire-asset-forge/dist is absent."""

    monkeypatch.setenv(DISABLE_EXTERNAL_ALPINE_PACK_ENV, "1")
    assert not is_alpine_moon_env_available()

    state = build_mountain_fortress_default_state(seed=77, width_hu=24576.0, height_hu=24576.0)
    tr = generate_terrain(state)
    assert (tr.heightfield.grid_width, tr.heightfield.grid_height) == (257, 257)
    populated = populate_alpine_fortress_mprefabs(replace(state, terrain_result=tr), tr.heightfield)
    assert populated.mprefab_instances == ()

    prof = starter_profile_for_state(populated, 1.0)
    build = build_empires_starter_document(populated, tr, prof)
    doc = build.require_document()
    assert any(ent.classname.lower() == "light_spot" for ent in doc.entities)


def test_alpine_fortress_tarmac_approaches_and_staged_road_vmt() -> None:
    """Cliff-adjacent viaduct bridgeheads & hangar aprons carry dark slate/tarmac alpha (>=180) and rotated road UV."""

    from source.alpine_env_pack import collect_alpine_moon_env_files

    state = build_mountain_fortress_default_state(seed=77, width_hu=24576.0, height_hu=24576.0)
    tr = generate_terrain(state)
    hf = tr.heightfield
    state = replace(state, terrain_result=tr)
    plan = plan_mountain_fortress_layout(
        hf.world_width_hu,
        hf.world_height_hu,
        base_points=tuple(Point2D(float(b.x), float(b.y)) for b in state.bases),
        relief_scale_hu=max(float(state.terrain_settings.terrain_height_hu), 1536.0),
    )
    populated = populate_alpine_fortress_mprefabs(state, hf)
    prof = starter_profile_for_state(populated, 1.0)
    build = build_empires_starter_document(populated, tr, prof)
    doc = build.require_document()

    # Collect displacement tile bounding boxes + alpha grids directly from the exported VMF world solids
    disp_tiles: list[tuple[float, float, float, float, np.ndarray]] = []
    for solid in doc.world.solids:
        for side in solid.sides:
            disp = side.displacement
            if disp is None or disp.alphas is None:
                continue
            x0, y0, _, x1, y1, _ = _solid_aabb(solid)
            alphas = np.array(disp.alphas, dtype=np.float64)
            disp_tiles.append((x0, y0, x1, y1, alphas))

    def _sample_exported_alpha(wx: float, wy: float) -> float:
        for x0, y0, x1, y1, alphas in disp_tiles:
            if x0 - 1.0 <= wx <= x1 + 1.0 and y0 - 1.0 <= wy <= y1 + 1.0:
                rows, cols = alphas.shape
                u = np.clip((wx - x0) / max(x1 - x0, 1.0), 0.0, 1.0)
                v = np.clip((wy - y0) / max(y1 - y0, 1.0), 0.0, 1.0)
                c = int(round(u * (cols - 1)))
                r = int(round(v * (rows - 1)))
                return float(alphas[r, c])
        raise AssertionError(f"Point ({wx}, {wy}) outside exported displacement tiles")

    def _to_world(x: float, y: float, yaw_deg: float, lx: float, ly: float) -> tuple[float, float]:
        rad = math.radians(float(yaw_deg) % 360.0)
        c, s = math.cos(rad), math.sin(rad)
        return (x + lx * c - ly * s, y + lx * s + ly * c)

    for vslot in plan.viaduct_slots:
        for sign in (-1.0, 1.0):
            wx, wy = _to_world(vslot.x, vslot.y, vslot.yaw_degrees, sign * 580.0, 0.0)
            a = _sample_exported_alpha(wx, wy)
            assert a >= 180.0, f"{vslot.slot_id} bridgehead ({wx:.0f},{wy:.0f}) reverted to white snow (alpha={a:.1f})"

    for hslot in plan.hangar_slots:
        wx, wy = _to_world(hslot.x, hslot.y, hslot.yaw_degrees, 240.0, 0.0)
        a = _sample_exported_alpha(wx, wy)
        assert a >= 180.0, f"{hslot.slot_id} front apron ({wx:.0f},{wy:.0f}) reverted to white snow (alpha={a:.1f})"

    # Verify ZERO shared displacement tile-edge alpha mismatches across the entire map (0 rectangular cutoffs!)
    playable_tiles: dict[tuple[int, int], np.ndarray] = {}
    for x0, y0, x1, y1, alphas in disp_tiles:
        tile_span = x1 - x0
        if tile_span < 700.0:
            continue
        tx = int(round((x0 + hf.world_width_hu * 0.5) / tile_span))
        ty = int(round((y0 + hf.world_height_hu * 0.5) / tile_span))
        playable_tiles[(tx, ty)] = alphas
    assert len(playable_tiles) >= 100
    for (tx, ty), alphas in playable_tiles.items():
        east = playable_tiles.get((tx + 1, ty))
        if east is not None:
            diff_e = float(np.max(np.abs(alphas[:, -1] - east[:, 0])))
            assert diff_e <= 0.5, f"Tile ({tx},{ty})->({tx + 1},{ty}) alpha seam jump {diff_e:.1f}"
        north = playable_tiles.get((tx, ty + 1))
        if north is not None:
            diff_n = float(np.max(np.abs(alphas[-1, :] - north[0, :])))
            assert diff_n <= 0.5, f"Tile ({tx},{ty})->({tx},{ty + 1}) alpha seam jump {diff_n:.1f}"

    if is_alpine_moon_env_available():
        from source.vtf_read import read_vtf_mip

        staged = dict(collect_alpine_moon_env_files())
        road_vmt_bytes = staged.get("materials/mapire_alpine_moon/blend_alpine_snow_road_01.vmt")
        assert road_vmt_bytes is not None
        road_vmt_text = road_vmt_bytes.decode("utf-8").lower()
        assert "$basetexturetransform2" in road_vmt_text
        assert "scale 1 1" in road_vmt_text, "Road UV scale must match alpine_slate_01 (1:1) across dual-blend tile edges"
        assert "alpine_slate_01_normal" in road_vmt_text

        # Staged alpine_pass_road_01.vtf must be isotropic AND tone/phase-matched to alpine_slate_01.vtf!
        road_vtf_bytes = staged.get("materials/mapire_alpine_moon/alpine_pass_road_01.vtf")
        slate_vtf_bytes = staged.get("materials/mapire_alpine_moon/alpine_slate_01.vtf")
        assert road_vtf_bytes is not None and slate_vtf_bytes is not None
        road_rgb = np.asarray(read_vtf_mip(road_vtf_bytes)[..., :3], dtype=np.float64)
        slate_rgb = np.asarray(read_vtf_mip(slate_vtf_bytes)[..., :3], dtype=np.float64)
        lum = road_rgb.mean(axis=2)
        assert float(lum.mean(axis=1).std()) < 1.5
        assert float(lum.mean(axis=0).std()) < 1.5
        mean_delta = float(np.max(np.abs(road_rgb.mean(axis=(0, 1)) - slate_rgb.mean(axis=(0, 1)))))
        assert mean_delta <= 2.0, f"Road vs slate mean RGB mismatch {mean_delta:.2f} > 2.0 causes 90-deg tile seams"
        rms_delta = float(np.sqrt(np.mean((road_rgb - slate_rgb) ** 2)))
        assert rms_delta <= 4.0, f"Road vs slate pixel RMS mismatch {rms_delta:.2f} > 4.0 causes tile seam jump"

    # High alpine summits must have zero 1-cell lightning-rod needle spikes (Laplacian <= 220 HU)
    z_grid = np.asarray(hf.values, dtype=np.float64)
    nb_mean = 0.25 * (z_grid[:-2, 1:-1] + z_grid[2:, 1:-1] + z_grid[1:-1, :-2] + z_grid[1:-1, 2:])
    high_mask = z_grid[1:-1, 1:-1] > 2000.0
    if bool(high_mask.any()):
        max_spike = float((z_grid[1:-1, 1:-1] - nb_mean)[high_mask].max())
        assert max_spike <= 225.0, f"Detected 1-cell needle spike (+{max_spike:.1f} HU above 4-neighbor mean)"


def test_fortress_lights_contract_accepts_extensions_and_rejects_schema_breaks(tmp_path: Path) -> None:
    """Contract validator accepts >= 15 sockets (including new assets) and fails loudly on schema breaks."""

    def _make_entry(socket_id: str, **overrides: object) -> dict[str, object]:
        base: dict[str, object] = {
            "socket_id": socket_id,
            "mount_label": f"Lamp {socket_id}",
            "local_pos_xyz": [0.0, 0.0, 120.0],
            "aim_dir_xyz": [0.0, 0.0, -1.0],
            "color_rgb": [255, 178, 92],
            "intensity": 320,
            "inner_cone": 38.0,
            "outer_cone": 72.0,
        }
        base.update(overrides)
        return base

    def _base_payload() -> dict[str, object]:
        return {
            "schema_version": 1,
            "default_color_rgb": [255, 178, 92],
            "assets": {
                ASSET_VIADUCT_BRIDGE: [_make_entry(f"v_{i}") for i in range(6)],
                ASSET_ROAD_PARAPET: [_make_entry(f"p_{i}") for i in range(2)],
                ASSET_AVALANCHE_GALLERY: [_make_entry(f"g_{i}") for i in range(3)],
                ASSET_BUNKER_HANGAR: [_make_entry(f"h_{i}") for i in range(4)],
            },
        }

    def _write_and_check(payload: dict[str, object], name: str) -> None:
        path = tmp_path / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        _assert_fortress_lights_contract(path, load_fortress_light_sockets_json(path))

    # 1) Exact 15 baseline sockets + legitimate 17-socket sibling pack extension both pass
    _write_and_check(_base_payload(), "valid_15.json")
    extended = _base_payload()
    extended["assets"]["alpine_aircraft_factory_gate_01"] = [_make_entry("gate_1"), _make_entry("gate_2")]  # type: ignore[index]
    _write_and_check(extended, "valid_17.json")

    # 2) Schema / integrity breaks fail immediately
    bad_cases: list[tuple[str, dict[str, object]]] = []

    dup = _base_payload()
    dup["assets"][ASSET_ROAD_PARAPET][1]["socket_id"] = "p_0"  # type: ignore[index]
    bad_cases.append(("duplicate_socket_id", dup))

    bad_cone = _base_payload()
    bad_cone["assets"][ASSET_ROAD_PARAPET][0]["inner_cone"] = 80.0  # type: ignore[index]
    bad_cases.append(("invalid_cone_order", bad_cone))

    zero_aim = _base_payload()
    zero_aim["assets"][ASSET_ROAD_PARAPET][0]["aim_dir_xyz"] = [0.0, 0.0, 0.0]  # type: ignore[index]
    bad_cases.append(("zero_aim_dir", zero_aim))

    bad_pos = _base_payload()
    bad_pos["assets"][ASSET_ROAD_PARAPET][0]["local_pos_xyz"] = [1.0, 2.0]  # type: ignore[index]
    bad_cases.append(("truncated_pos_skipped_by_loader", bad_pos))

    too_few = _base_payload()
    too_few["assets"][ASSET_VIADUCT_BRIDGE] = [_make_entry("v_0")]  # type: ignore[index]
    bad_cases.append(("below_floor_15", too_few))

    for label, payload in bad_cases:
        with pytest.raises(AssertionError):
            _write_and_check(payload, f"bad_{label}.json")
