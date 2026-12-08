"""Regression tests for version-proof prop model binding, fixed variant slots, and model_id resolution."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from core import (
    CURRENT_PROP_CATALOG_VERSION,
    GeneratedPropOverride,
    ManualProp,
    PropCategoryModels,
    ReplaceTerrain,
    generate_terrain,
    load_project,
    project_from_dict,
    project_to_dict,
    validate_project_state,
)
from core.props import PropPlacement, all_prop_placements
import source.prop_catalog as prop_catalog
from source import EmpiresStarterProfile, build_empires_starter_document
from source.preview_assets import resolve_prop_instances
from source.prop_catalog import (
    ECOLOGY_PROP_MODELS,
    ECOLOGY_TREE_CLUSTER_MODELS,
    PROP_MODELS,
    PropModel,
    audited_prop_catalog_entries,
    build_prop_entities,
    canonical_prop_model_id,
    is_banned_prop_model,
    maybe_promote_tree_cluster,
    parse_prop_model_id,
    resolve_prop_model,
    resolve_prop_model_by_id,
    variant_slot_count,
)
import source.skybox_3d as skybox_3d
from source.vmf.ids import DeterministicIdAllocator

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"

SMALL_AND_LARGE_VARIANTS: tuple[int, ...] = (
    0,
    1,
    2,
    3,
    4,
    5,
    17,
    1024,
    32794,
    39043,
    65535,
)


def test_every_catalog_entry_has_unique_canonical_model_id_and_contiguous_slots() -> None:
    for ecology, table in ECOLOGY_PROP_MODELS.items():
        for kind_id, entries in table.items():
            assert entries, f"{ecology}.{kind_id} must not be empty"
            slots = [entry.slot for entry in entries]
            assert slots == list(range(len(entries))), f"{ecology}.{kind_id} slots must be 0..N-1"
            for entry in entries:
                assert entry.model_id == canonical_prop_model_id(entry.model, entry.skin)
                assert not is_banned_prop_model(entry.model, entry.skin)
                resolved = resolve_prop_model_by_id(entry.model_id, ecology=ecology, kind_id=kind_id)
                assert resolved is not None
                assert resolved.model == entry.model
                assert resolved.skin == entry.skin

    for entry in audited_prop_catalog_entries():
        assert entry.model_id == canonical_prop_model_id(entry.model_path, entry.skin)


@pytest.mark.parametrize("ecology", tuple(ECOLOGY_PROP_MODELS.keys()))
def test_catalog_extension_and_reordering_keep_small_and_large_variants_identical(
    monkeypatch: pytest.MonkeyPatch,
    ecology: str,
) -> None:
    """Growing or reordering the catalog must NEVER shift existing props (variants 0..5, 32794, 39043)."""

    table = ECOLOGY_PROP_MODELS[ecology]
    baseline: dict[tuple[str, int], tuple[str, int]] = {}
    for kind_id in table:
        for variant in SMALL_AND_LARGE_VARIANTS:
            pm = resolve_prop_model(kind_id, variant, ecology=ecology, catalog_version=1)
            baseline[(kind_id, variant)] = (pm.model, pm.skin)

    # Simulate a future app update that:
    # 1. Reorders existing baseline entries in the catalog tuple,
    # 2. Appends new unslotted models (slot=None), AND
    # 3. Appends new higher-slot models (slot=len(orig), len(orig)+1).
    extended_table: dict[str, tuple[PropModel, ...]] = {}
    for kind_id, entries in table.items():
        extra_unslotted = PropModel(f"models/custom/future/{kind_id}_extra_a.mdl", -12.0, skin=0)
        extra_v2_slot = PropModel(
            f"models/custom/future/{kind_id}_extra_b.mdl",
            -12.0,
            skin=0,
            slot=len(entries),
        )
        reordered = tuple(reversed(entries)) + (extra_unslotted, extra_v2_slot)
        extended_table[kind_id] = reordered

    extended_ecologies = dict(ECOLOGY_PROP_MODELS)
    extended_ecologies[ecology] = extended_table
    monkeypatch.setattr(prop_catalog, "ECOLOGY_PROP_MODELS", extended_ecologies)
    if ecology == "temperate_canyon":
        monkeypatch.setattr(prop_catalog, "PROP_MODELS", extended_table)

    for kind_id in table:
        assert variant_slot_count(kind_id, ecology=ecology, catalog_version=1) == len(table[kind_id])
        for variant in SMALL_AND_LARGE_VARIANTS:
            pm = resolve_prop_model(kind_id, variant, ecology=ecology, catalog_version=1)
            assert (pm.model, pm.skin) == baseline[(kind_id, variant)], (
                f"Drift detected on {ecology}.{kind_id} variant={variant}: "
                f"expected {baseline[(kind_id, variant)]}, got {(pm.model, pm.skin)}"
            )


def test_retiring_middle_slot_does_not_shift_other_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    """Removing/retiring slot 1 in a 4-slot category must keep slots 0, 2, 3 unchanged."""

    before = {
        v: resolve_prop_model("cliff_rock", v, ecology="temperate_canyon", catalog_version=1).model
        for v in SMALL_AND_LARGE_VARIANTS
    }
    orig = PROP_MODELS["cliff_rock"]
    retired = tuple(entry for entry in orig if entry.slot != 1)
    patched = dict(PROP_MODELS)
    patched["cliff_rock"] = retired
    patched_ecos = dict(ECOLOGY_PROP_MODELS)
    patched_ecos["temperate_canyon"] = patched
    monkeypatch.setattr(prop_catalog, "PROP_MODELS", patched)
    monkeypatch.setattr(prop_catalog, "ECOLOGY_PROP_MODELS", patched_ecos)

    for v in SMALL_AND_LARGE_VARIANTS:
        after = resolve_prop_model("cliff_rock", v, ecology="temperate_canyon", catalog_version=1)
        assert not is_banned_prop_model(after.model, after.skin)
        if v % 4 != 1:
            assert after.model == before[v], f"Slot {v % 4} shifted for variant {v}"


def test_tree_cluster_and_skybox_model_growth_do_not_shift_existing_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_entry = resolve_prop_model("tree", 0, ecology="temperate_canyon")
    before_cluster = maybe_promote_tree_cluster(
        base_entry,
        kind_id="tree",
        zone="plateau",
        variant=39040,  # divisible by 4
        slope=0.05,
        px_clamped=0.0,
        py_clamped=0.0,
        half_w=8000.0,
        half_h=8000.0,
        ecology="temperate_canyon",
        catalog_version=1,
    )
    extended_clusters = dict(ECOLOGY_TREE_CLUSTER_MODELS)
    extended_clusters["temperate_canyon"] = ECOLOGY_TREE_CLUSTER_MODELS["temperate_canyon"] + (
        PropModel("models/custom/future/cluster_extra.mdl", -40.0, skin=0, slot=1),
    )
    monkeypatch.setattr(prop_catalog, "ECOLOGY_TREE_CLUSTER_MODELS", extended_clusters)
    after_cluster = maybe_promote_tree_cluster(
        base_entry,
        kind_id="tree",
        zone="plateau",
        variant=39040,
        slope=0.05,
        px_clamped=0.0,
        py_clamped=0.0,
        half_w=8000.0,
        half_h=8000.0,
        ecology="temperate_canyon",
        catalog_version=1,
    )
    assert after_cluster.model == before_cluster.model

    before_sky = {
        (kind, v): skybox_3d.resolve_skybox_prop_model(kind, v)
        for kind in ("skybox_tree", "skybox_card")
        for v in SMALL_AND_LARGE_VARIANTS
    }
    monkeypatch.setattr(
        skybox_3d,
        "SKYBOX_TREE_MODELS",
        skybox_3d.SKYBOX_TREE_MODELS + ("models/custom/future/sky_tree_extra.mdl",),
    )
    monkeypatch.setattr(
        skybox_3d,
        "SKYBOX_CARD_MODELS",
        skybox_3d.SKYBOX_CARD_MODELS + ("models/custom/future/sky_card_extra.mdl",),
    )
    for (kind, v), expected in before_sky.items():
        assert skybox_3d.resolve_skybox_prop_model(kind, v) == expected


def test_model_id_resolution_skin_pinning_and_banned_rejection() -> None:
    # Exact canonical model_id with @skin pin
    pm_s2 = resolve_prop_model("cliff_rock", 0, model_id="canyonrocks/rockcliff_cluster02a@skin2")
    assert pm_s2.model == "models/canyonrocks/rockcliff_cluster02a.mdl"
    assert pm_s2.skin == 2

    # Skinless model_id adapts safely to active biome skin (2 warm sandstone vs 3 cool granite)
    pm_canyon = resolve_prop_model("cliff_rock", 0, ecology="temperate_canyon", model_id="canyonrocks/rockcliff_cluster02a")
    pm_coast = resolve_prop_model("cliff_rock", 0, ecology="maritime_coast", model_id="canyonrocks/rockcliff_cluster02a")
    assert pm_canyon.skin == 2
    assert pm_coast.skin == 3

    # Distinct foliage skin pin on tree_orex_static
    pm_alt = resolve_prop_model("tree", 0, model_id="common/props_foliage/trees/tree_orex_static@skin1")
    assert pm_alt.model == "models/common/props_foliage/trees/tree_orex_static.mdl"
    assert pm_alt.skin == 1

    # Banned models & broken rockcliff skin 0 are strictly rejected
    assert resolve_prop_model_by_id("canyonrocks/rockcliff_cluster01b@skin0") is None
    assert resolve_prop_model_by_id("common/props_foliage/trees/lighttree04a") is None
    assert resolve_prop_model_by_id("palms/palm01") is None
    assert parse_prop_model_id("model_id:canyonrocks/rockcliff_cluster02a@skin2") == (
        "models/canyonrocks/rockcliff_cluster02a.mdl",
        2,
    )


def test_legacy_project_with_large_variants_and_model_id_roundtrip_preview_export_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing JSON maps with large variants (39043, 32794) and new model_id pins keep exact Preview=Export."""

    base = load_project(EXAMPLE)
    terrain = generate_terrain(base, grid_width=65, grid_height=65)
    field = terrain.heightfield
    state = ReplaceTerrain(terrain).apply(base)

    # Simulate an existing map containing:
    # - legacy unpinned ManualProps with large RNG variants (39043, 32794)
    # - a GeneratedPropOverride with variant=39043 and model_path=None
    # - a model_id-pinned ManualProp
    generated = all_prop_placements(state, field)
    first_gen = generated[0]
    edited = replace(
        state,
        manual_props=(
            ManualProp("legacy-cliff-39043", "cliff_rock", -1200.0, 900.0, 45.0, variant=39043),
            ManualProp("legacy-boulder-32794", "rock_large", 1200.0, -900.0, 120.0, variant=32794),
            ManualProp(
                "pinned-cliff-id",
                "cliff_rock",
                0.0,
                400.0,
                15.0,
                variant=0,
                model_id="canyonrocks/rockcliff_cluster01b@skin2",
            ),
        ),
        generated_prop_overrides=(
            GeneratedPropOverride(
                first_gen.placement_id,
                ManualProp(first_gen.placement_id, "cliff_rock", first_gen.x, first_gen.y, 10.0, variant=39043),
            ),
        ),
    )

    # JSON roundtrip: legacy payload without prop_catalog_version defaults cleanly to v1
    payload = project_to_dict(edited)
    assert "prop_catalog_version" not in payload
    assert payload["manual_props"][2]["model_id"] == "canyonrocks/rockcliff_cluster01b@skin2"
    reloaded = project_from_dict(payload)
    assert reloaded.prop_catalog_version == CURRENT_PROP_CATALOG_VERSION == 1
    assert reloaded.manual_props == edited.manual_props
    assert reloaded.generated_prop_overrides == edited.generated_prop_overrides

    # Validation rejects banned model_id and broken rockcliff skin 0
    bad_state = replace(
        reloaded,
        manual_props=(
            ManualProp("bad-1", "cliff_rock", 0.0, 0.0, model_id="canyonrocks/rockcliff_cluster02a@skin0"),
        ),
    )
    assert any(issue.code == "invalid_model_id" for issue in validate_project_state(bad_state))

    # Capture Preview & Export before catalog growth
    placements = all_prop_placements(reloaded, field)
    profile = EmpiresStarterProfile(prop_density=1.0, enable_3d_skybox=False)
    preview_before = resolve_prop_instances(reloaded, field, profile, placements)
    entities_before = [
        e
        for e in build_prop_entities(
            placements,
            field,
            DeterministicIdAllocator(),
            ecology="temperate_canyon",
            include_lighting_origins=False,
            category_models=reloaded.prop_category_models,
            catalog_version=reloaded.prop_catalog_version,
        )
        if e.classname == "prop_static"
    ]
    models_before = [(inst.model_path, inst.skin) for inst in preview_before]
    export_before = [(dict(e.properties)["model"], int(dict(e.properties)["skin"])) for e in entities_before]
    assert models_before == export_before
    assert ("models/canyonrocks/rockcliff_cluster01b.mdl", 2) in models_before

    # Extend catalog with 3 new cliff rocks and 2 new large rocks -> existing map MUST stay 100% identical!
    expanded = dict(PROP_MODELS)
    expanded["cliff_rock"] = PROP_MODELS["cliff_rock"] + (
        PropModel("models/custom/future/cliff_new_1.mdl", -24.0, skin=2),
        PropModel("models/custom/future/cliff_new_2.mdl", -24.0, skin=2, slot=4),
        PropModel("models/custom/future/cliff_new_3.mdl", -24.0, skin=2, slot=5),
    )
    expanded["rock_large"] = PROP_MODELS["rock_large"] + (
        PropModel("models/custom/future/boulder_new_1.mdl", -24.0),
        PropModel("models/custom/future/boulder_new_2.mdl", -24.0, slot=3),
    )
    expanded_ecos = dict(ECOLOGY_PROP_MODELS)
    expanded_ecos["temperate_canyon"] = expanded
    monkeypatch.setattr(prop_catalog, "PROP_MODELS", expanded)
    monkeypatch.setattr(prop_catalog, "ECOLOGY_PROP_MODELS", expanded_ecos)

    preview_after = resolve_prop_instances(reloaded, field, profile, placements)
    entities_after = [
        e
        for e in build_prop_entities(
            placements,
            field,
            DeterministicIdAllocator(),
            ecology="temperate_canyon",
            include_lighting_origins=False,
            category_models=reloaded.prop_category_models,
            catalog_version=reloaded.prop_catalog_version,
        )
        if e.classname == "prop_static"
    ]
    assert [(inst.model_path, inst.skin) for inst in preview_after] == models_before
    assert [(dict(e.properties)["model"], int(dict(e.properties)["skin"])) for e in entities_after] == export_before

    # End-to-end starter VMF export also stays 100% identical
    assert reloaded.terrain_result is not None
    doc = build_empires_starter_document(reloaded, reloaded.terrain_result, profile).require_document()
    exported_models = {dict(e.properties)["model"] for e in doc.entities if e.classname == "prop_static"}
    assert "models/custom/future/cliff_new_1.mdl" not in exported_models
    assert "models/custom/future/boulder_new_1.mdl" not in exported_models
