"""Unit tests for single-project and multi-project texture batch search/replace with Dry-Run."""

from __future__ import annotations

from core import (
    Base,
    Faction,
    ProjectState,
    Resource,
    TerrainSettings,
    TerrainStyle,
    TextureBatchZone,
    TextureReplaceRule,
    TextureSettings,
    TextureSlots,
    apply_batch_projects,
    apply_texture_batch_to_state,
    ensure_valid,
    load_project,
    preview_batch_projects,
    save_project,
)


def _state_with_textures(name: str, textures: TextureSettings | None) -> ProjectState:
    return ensure_valid(
        ProjectState(
            map_name=name,
            map_width_hu=8192.0,
            map_height_hu=4096.0,
            seed=11,
            be_base=Base(Faction.BE, -2000.0, 0.0),
            nf_base=Base(Faction.NF, 2000.0, 0.0),
            resources=(Resource("r1", -1000.0, 0.0), Resource("r2", 1000.0, 0.0)),
            terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
            textures=textures,
        )
    )


def test_single_state_global_and_zone_replacement() -> None:
    tex = TextureSettings(
        slots=TextureSlots(
            main_material="common/terrain/blend_grass01a_rock01a",
            path_material="common/terrain/blend_grass01a_dirt01a",
            border_material="common/terrain/blend_grass01a_rock01a",
        ),
    )
    state = _state_with_textures("batch_one", tex)

    rule_main = TextureReplaceRule(
        find_material="common/terrain/blend_grass01a_rock01a",
        replace_material="common/terrain/blend_sand02a_rock01a",
        zone=TextureBatchZone.MAIN_TERRAIN,
    )
    updated_main, changes_main = apply_texture_batch_to_state(state, rule_main)
    assert len(changes_main) == 1
    assert updated_main.textures is not None
    assert updated_main.textures.slots.main_material == "common/terrain/blend_sand02a_rock01a"
    assert updated_main.textures.slots.border_material == "common/terrain/blend_grass01a_rock01a"

    rule_all = TextureReplaceRule(
        find_material="common/terrain/blend_grass01a_rock01a",
        replace_material="common/terrain/blend_sand02a_rock01a",
        zone=TextureBatchZone.ALL,
    )
    updated_all, changes_all = apply_texture_batch_to_state(state, rule_all)
    assert len(changes_all) == 2
    assert updated_all.textures is not None
    assert updated_all.textures.slots.main_material == "common/terrain/blend_sand02a_rock01a"
    assert updated_all.textures.slots.border_material == "common/terrain/blend_sand02a_rock01a"


def test_multi_project_batch_dry_run_is_readonly_and_apply_is_atomic(tmp_path) -> None:
    p1 = tmp_path / "map_a.project.json"
    p2 = tmp_path / "map_b.project.json"
    p_bad = tmp_path / "broken.project.json"

    save_project(
        _state_with_textures(
            "map_a",
            TextureSettings(slots=TextureSlots(main_material="common/terrain/blend_grass01a_rock01a")),
        ),
        p1,
    )
    save_project(_state_with_textures("map_b", None), p2)
    p_bad.write_text("{not valid json", encoding="utf-8")

    p1_before = p1.read_bytes()
    p2_before = p2.read_bytes()
    bad_before = p_bad.read_bytes()

    rule = TextureReplaceRule(
        find_material="*",
        replace_material="common/terrain/blend_sand02a_rock01a",
        zone=TextureBatchZone.MAIN_TERRAIN,
    )

    previews = preview_batch_projects([p1, p2, p_bad], rule)
    assert len(previews) == 3
    assert previews[0].modified and not previews[0].written
    assert previews[1].modified and not previews[1].written
    assert previews[2].error is not None and not previews[2].written
    assert p1.read_bytes() == p1_before
    assert p2.read_bytes() == p2_before
    assert p_bad.read_bytes() == bad_before

    applied = apply_batch_projects([p1, p2, p_bad], rule)
    assert applied[0].written is True
    assert applied[1].written is True
    assert applied[2].written is False and applied[2].error is not None
    assert p_bad.read_bytes() == bad_before

    assert load_project(p1).textures.slots.main_material == "common/terrain/blend_sand02a_rock01a"
    assert load_project(p2).textures.slots.main_material == "common/terrain/blend_sand02a_rock01a"
