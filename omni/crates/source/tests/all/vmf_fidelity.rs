//! Paket 3.2 VMF fidelity tests: stable `side` IDs for `info_overlay`, conflict-free ID
//! allocation across edits/duplicates/clips, and lossless roundtrip of `cameras`, `cordon`,
//! Hammer++ `cordons`, `hidden` (world & top-level), `group`, `editor` metadata, nested
//! `visgroups`, `versioninfo`, `viewsettings`, and real official Empires VMFs.

use std::collections::BTreeSet;

use glam::DVec3;
use omni_map::{Block, Map, Plane};
use omni_source::vmf::parser::{ENTRY_BLOCK_BIT, ENTRY_INDEX_MASK, parse_raw_tree};
use omni_source::{discover_empires_game_dir, export_vmf, import_vmf, read_vmf};

fn collect_all_numeric_ids(vmf_text: &str) -> Vec<(String, u64)> {
    let tree = parse_raw_tree(vmf_text).expect("valid exported VMF");
    let mut out = Vec::new();
    let mut stack: Vec<usize> = tree
        .root_entries()
        .iter()
        .filter_map(|&e| ((e & ENTRY_BLOCK_BIT) != 0).then_some((e & ENTRY_INDEX_MASK) as usize))
        .collect();
    while let Some(bidx) = stack.pop() {
        let bname = tree.block_name(bidx).into_owned();
        for &entry in tree.block_entries(bidx) {
            if (entry & ENTRY_BLOCK_BIT) != 0 {
                stack.push((entry & ENTRY_INDEX_MASK) as usize);
            } else {
                let (k, v) = tree.prop_key_val(entry as usize);
                if k.eq_ignore_ascii_case("id")
                    && let Ok(num) = v.trim().parse::<u64>()
                {
                    out.push((bname.clone(), num));
                }
            }
        }
    }
    out
}

fn assert_globally_unique_ids(label: &str, vmf_text: &str) -> (BTreeSet<u64>, BTreeSet<u64>) {
    let ids = collect_all_numeric_ids(vmf_text);
    let mut obj_ids = BTreeSet::new();
    let mut side_ids = BTreeSet::new();
    for (block_kind, id) in ids {
        assert!(id > 0, "{label}: zero numeric ID emitted on `{block_kind}`");
        let target = if block_kind.eq_ignore_ascii_case("side") {
            &mut side_ids
        } else {
            &mut obj_ids
        };
        assert!(
            target.insert(id),
            "{label}: duplicate numeric VMF ID {id} emitted in `{block_kind}` namespace"
        );
    }
    (obj_ids, side_ids)
}

fn collect_side_ids(map: &Map) -> Vec<Option<u64>> {
    map.blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()))
        .flat_map(|b| b.faces.iter().map(|f| f.vmf_side_id))
        .collect()
}

const RICH_OVERLAY_AND_EXTRA_VMF: &str = r#"versioninfo
{
	"editorversion" "400"
	"editorbuild" "6157"
	"mapversion" "42"
	"formatversion" "100"
	"prefab" "0"
}
visgroups
{
	visgroup
	{
		"name" "Architecture"
		"visgroupid" "10"
		"color" "80 180 90"
		visgroup
		{
			"name" "Roofs"
			"visgroupid" "11"
			"color" "120 200 130"
		}
	}
}
viewsettings
{
	"bSnapToGrid" "1"
	"bShowGrid" "1"
	"bShowLogicalGrid" "0"
	"nGridSpacing" "256"
	"bShow3DGrid" "0"
}
palette_plus
{
	"color0" "10 20 30"
}
world
{
	"id" "1"
	"mapversion" "42"
	"classname" "worldspawn"
	"skyname" "sky_day01_01"
	solid
	{
		"id" "14531"
		side
		{
			"id" "35743"
			"plane" "(0 0 0) (256 0 0) (256 256 0)"
			"material" "CONCRETE/CONCRETEFLOOR001A"
			"uaxis" "[1 0 0 0] 0.25"
			"vaxis" "[0 -1 0 0] 0.25"
			"rotation" "0"
			"lightmapscale" "16"
			"smoothing_groups" "0"
		}
		side
		{
			"id" "35744"
			"plane" "(0 256 64) (256 256 64) (256 0 64)"
			"material" "CONCRETE/CONCRETEFLOOR001A"
			"uaxis" "[1 0 0 0] 0.25"
			"vaxis" "[0 -1 0 0] 0.25"
			"rotation" "0"
			"lightmapscale" "16"
			"smoothing_groups" "0"
		}
		side
		{
			"id" "35745"
			"plane" "(0 256 64) (0 0 64) (0 0 0)"
			"material" "DEV/DEV_MEASUREWALL01A"
			"uaxis" "[0 1 0 0] 0.25"
			"vaxis" "[0 0 -1 0] 0.25"
			"rotation" "0"
			"lightmapscale" "16"
			"smoothing_groups" "0"
		}
		side
		{
			"id" "35746"
			"plane" "(256 0 64) (256 256 64) (256 256 0)"
			"material" "DEV/DEV_MEASUREWALL01A"
			"uaxis" "[0 1 0 0] 0.25"
			"vaxis" "[0 0 -1 0] 0.25"
			"rotation" "0"
			"lightmapscale" "16"
			"smoothing_groups" "0"
		}
		side
		{
			"id" "35747"
			"plane" "(256 256 64) (0 256 64) (0 256 0)"
			"material" "DEV/DEV_MEASUREWALL01A"
			"uaxis" "[1 0 0 0] 0.25"
			"vaxis" "[0 0 -1 0] 0.25"
			"rotation" "0"
			"lightmapscale" "16"
			"smoothing_groups" "0"
		}
		side
		{
			"id" "35748"
			"plane" "(0 0 64) (256 0 64) (256 0 0)"
			"material" "DEV/DEV_MEASUREWALL01A"
			"uaxis" "[1 0 0 0] 0.25"
			"vaxis" "[0 0 -1 0] 0.25"
			"rotation" "0"
			"lightmapscale" "16"
			"smoothing_groups" "0"
		}
		editor
		{
			"color" "0 100 105"
			"groupid" "14530"
			"visgroupid" "10"
			"visgroupid" "11"
			"visgroupshown" "1"
			"visgroupautoshown" "1"
			"comments" "Main concrete pad"
		}
	}
	hidden
	{
		solid
		{
			"id" "9001"
			side
			{
				"id" "9002"
				"plane" "(512 0 0) (512 64 0) (576 64 0)"
				"material" "TOOLS/TOOLSNODRAW"
				"uaxis" "[1 0 0 0] 0.25"
				"vaxis" "[0 -1 0 0] 0.25"
				"rotation" "0"
				"lightmapscale" "16"
				"smoothing_groups" "0"
			}
		}
	}
	group
	{
		"id" "14530"
		editor
		{
			"color" "118 187 0"
			"visgroupshown" "1"
			"visgroupautoshown" "1"
		}
	}
}
entity
{
	"id" "14934"
	"classname" "info_overlay"
	"material" "decals/road_stripe01"
	"sides" "35744 35748"
	"origin" "128 128 64"
	editor
	{
		"color" "220 30 220"
		"groupid" "14530"
		"visgroupshown" "1"
		"visgroupautoshown" "1"
		"logicalpos" "[0 2500]"
	}
}
hidden
{
	entity
	{
		"id" "9100"
		"classname" "light"
		"origin" "64 64 96"
		editor
		{
			"color" "220 30 220"
			"visgroupshown" "1"
			"visgroupautoshown" "1"
		}
	}
}
cameras
{
	"activecamera" "1"
	camera
	{
		"position" "[0 -256 192]"
		"look" "[128 128 32]"
	}
	camera
	{
		"position" "[512 512 320]"
		"look" "[128 128 64]"
	}
}
cordon
{
	"mins" "(-512 -512 -128)"
	"maxs" "(512 512 512)"
	"active" "1"
}
"#;

#[test]
fn stable_side_ids_preserve_info_overlay_across_edits_duplicates_and_clips() {
    let mut map = import_vmf(RICH_OVERLAY_AND_EXTRA_VMF).expect("import rich VMF");
    assert_eq!(map.vmf_extra.world_id, Some(1));
    assert_eq!(map.blocks[0].vmf_solid_id, Some(14531));
    assert_eq!(
        collect_side_ids(&map),
        vec![
            Some(35743),
            Some(35744),
            Some(35745),
            Some(35746),
            Some(35747),
            Some(35748),
        ]
    );
    assert_eq!(map.entities[0].vmf_entity_id, Some(14934));

    // Direct roundtrip preserves all numeric IDs and per-namespace uniqueness.
    let exported1 = export_vmf(&map).expect("export1");
    let (objs1, sides1) = assert_globally_unique_ids("direct_roundtrip", &exported1);
    for expected in [1, 9001, 9100, 14530, 14531, 14934] {
        assert!(
            objs1.contains(&expected),
            "missing preserved obj ID {expected}"
        );
    }
    for expected in [9002, 35743, 35744, 35748] {
        assert!(
            sides1.contains(&expected),
            "missing preserved side ID {expected}"
        );
    }

    // Mutate: prepend a brand-new block, duplicate the original block (clearing VMF IDs),
    // and clip the duplicated block. Original `side` IDs MUST stay intact and collision-free!
    let new_block = Block::from_aabb(
        "b-new",
        DVec3::new(-256.0, 0.0, 0.0),
        DVec3::new(-128.0, 128.0, 64.0),
        "DEV/DEV_MEASUREWALL01A",
    )
    .expect("new block");
    let mut dup_block = map.blocks[0].clone();
    dup_block.id = "b-dup".to_owned();
    dup_block.clear_vmf_ids();
    dup_block.translate(DVec3::new(512.0, 0.0, 0.0));
    let clip_plane = Plane::from_vmf_points([
        DVec3::new(512.0, 0.0, 32.0),
        DVec3::new(512.0, 256.0, 32.0),
        DVec3::new(768.0, 256.0, 48.0),
    ])
    .expect("clip plane");
    dup_block
        .clip_by_plane(clip_plane, "DEV/DEV_MEASUREGENERIC01B")
        .expect("clip dup");

    map.blocks.insert(0, new_block);
    map.blocks.push(dup_block);
    // Also force an intentional duplicate side ID on a face to prove IdAllocator still prevents
    // emitting colliding IDs in the VMF.
    map.blocks[0].faces[0].vmf_side_id = Some(35744);

    let exported2 = export_vmf(&map).expect("export2");
    let (objs2, sides2) = assert_globally_unique_ids("mutated_roundtrip", &exported2);
    let rt2 = import_vmf(&exported2).expect("reimport2");

    // `info_overlay` still references `"35744 35748"`, and both sides exist in the VMF!
    let overlay = rt2
        .entities
        .iter()
        .find(|e| e.classname == "info_overlay")
        .expect("info_overlay");
    assert_eq!(
        overlay.properties.get("sides").map(String::as_str),
        Some("35744 35748")
    );
    let all_rt_side_ids: BTreeSet<u64> = rt2
        .blocks
        .iter()
        .flat_map(|b| b.faces.iter().filter_map(|f| f.vmf_side_id))
        .collect();
    assert!(all_rt_side_ids.contains(&35744));
    assert!(all_rt_side_ids.contains(&35748));
    // Preserved hidden/group IDs were never stolen by new blocks!
    assert!(objs2.contains(&9001) && objs2.contains(&9100) && objs2.contains(&14530));
    assert!(sides2.contains(&9002));
}

#[test]
fn lossless_cameras_cordon_cordons_hidden_group_editor_and_nested_visgroups_roundtrip() {
    let map = import_vmf(RICH_OVERLAY_AND_EXTRA_VMF).expect("import rich VMF");
    assert_eq!(map.visgroups.len(), 2);
    assert!(map.vmf_extra.visgroups_raw.is_some());
    assert!(map.vmf_extra.versioninfo_raw.is_some());
    assert!(map.vmf_extra.viewsettings_raw.is_some());
    assert_eq!(map.vmf_extra.world_groups_raw.len(), 1);
    assert_eq!(map.vmf_extra.world_hidden_raw.len(), 1);
    assert_eq!(map.vmf_extra.top_hidden_raw.len(), 1);
    assert_eq!(map.vmf_extra.extra_top_blocks.len(), 1);
    assert!(map.vmf_extra.cameras_raw.is_some());
    assert!(map.vmf_extra.cordon_raw.is_some());
    assert!(map.vmf_extra.cordons_raw.is_none());

    let solid_meta = map.blocks[0].editor_meta.as_ref().expect("solid editor");
    assert_eq!(solid_meta.color.as_deref(), Some("0 100 105"));
    assert_eq!(solid_meta.group_id, Some(14530));
    assert_eq!(solid_meta.comments.as_deref(), Some("Main concrete pad"));
    assert_eq!(map.blocks[0].visgroup_ids, vec![10, 11]);

    let ent_meta = map.entities[0].editor_meta.as_ref().expect("entity editor");
    assert_eq!(ent_meta.color.as_deref(), Some("220 30 220"));
    assert_eq!(ent_meta.group_id, Some(14530));
    assert_eq!(ent_meta.logicalpos.as_deref(), Some("[0 2500]"));

    let exported = export_vmf(&map).expect("export");
    assert!(exported.contains("\"editorbuild\" \"6157\""));
    assert!(exported.contains("\"nGridSpacing\" \"256\""));
    assert!(exported.contains("palette_plus"));
    assert!(exported.contains("\"activecamera\" \"1\""));
    assert!(exported.contains("\"position\" \"[512 512 320]\""));
    assert!(exported.contains("\"mins\" \"(-512 -512 -128)\""));
    assert!(exported.contains("\"active\" \"1\""));
    assert!(exported.contains("\"groupid\" \"14530\""));
    assert!(exported.contains("\"comments\" \"Main concrete pad\""));
    assert!(exported.contains("\"logicalpos\" \"[0 2500]\""));
    assert!(exported.contains("\"id\" \"9001\""));
    assert!(exported.contains("\"id\" \"9100\""));

    let reloaded = import_vmf(&exported).expect("reimport");
    assert_eq!(reloaded.vmf_extra, map.vmf_extra);
    assert_eq!(reloaded.visgroups, map.visgroups);
    assert_eq!(reloaded.blocks[0].editor_meta, map.blocks[0].editor_meta);
    assert_eq!(
        reloaded.entities[0].editor_meta,
        map.entities[0].editor_meta
    );

    // Hammer++ `cordons` (plural) without legacy `cordon` must NOT spuriously emit `cordon`.
    let hammer_pp_vmf = RICH_OVERLAY_AND_EXTRA_VMF.replace(
        "cordon\n{\n\t\"mins\" \"(-512 -512 -128)\"\n\t\"maxs\" \"(512 512 512)\"\n\t\"active\" \"1\"\n}",
        "cordons\n{\n\t\"active\" \"0\"\n\tcordon\n\t{\n\t\t\"name\" \"Alpha\"\n\t\t\"active\" \"1\"\n\t}\n}",
    );
    let hpp_map = import_vmf(&hammer_pp_vmf).expect("import hammer++");
    assert!(hpp_map.vmf_extra.cordon_raw.is_none());
    assert!(hpp_map.vmf_extra.cordons_raw.is_some());
    let hpp_out = export_vmf(&hpp_map).expect("export hammer++");
    assert!(hpp_out.contains("cordons\n{"));
    assert!(hpp_out.contains("\"name\" \"Alpha\""));
    assert!(!hpp_out.contains("\ncordon\n{\n\t\"mins\" \"(-1024"));
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn official_empires_vmfs_preserve_all_side_ids_groups_editors_cameras_and_cordons() {
    let Some(game_dir) = discover_empires_game_dir() else {
        if cfg!(windows) {
            return;
        }
        panic!("Empires game dir must be discoverable on Linux host");
    };
    let mapsrc = game_dir.join("mapsrc");

    for (name, expect_groups, expect_cordons_plural) in [
        ("emp_template.vmf", 5usize, false),
        ("emp_variable_playercount_template.vmf", 7usize, true),
    ] {
        let path = mapsrc.join(name);
        let original = read_vmf(&path).unwrap_or_else(|e| panic!("read {name}: {e}"));
        assert_eq!(
            original.vmf_extra.world_groups_raw.len(),
            expect_groups,
            "{name}: world group count"
        );
        assert!(original.vmf_extra.cameras_raw.is_some(), "{name}: cameras");
        if expect_cordons_plural {
            assert!(original.vmf_extra.cordons_raw.is_some(), "{name}: cordons");
            assert!(
                !original.vmf_extra.extra_top_blocks.is_empty(),
                "{name}: hammer++ top blocks"
            );
        } else {
            assert!(original.vmf_extra.cordon_raw.is_some(), "{name}: cordon");
        }

        let exported = export_vmf(&original).unwrap_or_else(|e| panic!("export {name}: {e}"));
        let _ = assert_globally_unique_ids(name, &exported);
        let reloaded = import_vmf(&exported).unwrap_or_else(|e| panic!("reimport {name}: {e}"));

        assert_eq!(
            collect_side_ids(&reloaded),
            collect_side_ids(&original),
            "{name}: side IDs drifted across roundtrip!"
        );
        assert_eq!(
            reloaded.vmf_extra, original.vmf_extra,
            "{name}: preserved VMF blocks drifted!"
        );
        let orig_group_refs: usize = original
            .blocks
            .iter()
            .filter_map(|b| b.editor_meta.as_ref().and_then(|m| m.group_id))
            .count()
            + original
                .entities
                .iter()
                .filter_map(|e| e.editor_meta.as_ref().and_then(|m| m.group_id))
                .count();
        let rt_group_refs: usize = reloaded
            .blocks
            .iter()
            .filter_map(|b| b.editor_meta.as_ref().and_then(|m| m.group_id))
            .count()
            + reloaded
                .entities
                .iter()
                .filter_map(|e| e.editor_meta.as_ref().and_then(|m| m.group_id))
                .count();
        assert!(orig_group_refs > 0, "{name}: expected real groupid refs");
        assert_eq!(
            rt_group_refs, orig_group_refs,
            "{name}: groupid refs drifted"
        );
    }
}

#[test]
fn a_block_and_an_object_with_one_number_get_their_own_ids() {
    let mut map = Map::default();
    for (i, id) in ["7", "8"].iter().enumerate() {
        let x = i as f64 * 128.0;
        let mut block = Block::from_aabb(
            *id,
            DVec3::new(x, 0.0, 0.0),
            DVec3::new(x + 64.0, 64.0, 64.0),
            "dev/dev_measuregeneric01",
        )
        .unwrap();
        block.vmf_solid_id = id.parse().ok();
        map.blocks.push(block);
    }
    let text = export_vmf(&map).unwrap()
        + "entity\n{\n\t\"id\" \"7\"\n\t\"classname\" \"info_target\"\n}\n"
        + "entity\n{\n\t\"id\" \"9\"\n\t\"classname\" \"info_target\"\n}\n";
    let read = import_vmf(&text).unwrap();
    let ids: Vec<_> = read.entities.iter().map(|e| e.id.as_str()).collect();
    assert_eq!(ids, ["e-7", "9"]);
    assert_eq!(read.entities[0].vmf_entity_id, Some(7));
    assert_eq!(read.blocks[0].id, "7");
}

#[test]
fn emp_info_params_resources_scale_for_empires_default_5x_multiplier() {
    let mut map = Map::default();
    let params = omni_map::Entity::point("params", "emp_info_params")
        .with_property("origin", "0 0 128")
        .with_property("ImpRes", "400")
        .with_property("NFRes", "2000")
        .with_property("ImpReinf", "300")
        .with_property("NFReinf", "300");
    map.entities.push(params);

    let vmf = export_vmf(&map).expect("export vmf");
    assert!(
        vmf.contains("\"ImpRes\" \"80\""),
        "expected 400/5=80 in VMF:\n{vmf}"
    );
    assert!(
        vmf.contains("\"NFRes\" \"400\""),
        "expected 2000/5=400 in VMF:\n{vmf}"
    );
    assert!(
        vmf.contains("\"ImpReinf\" \"300\""),
        "tickets must remain 1x:\n{vmf}"
    );
    assert!(
        vmf.contains("\"NFReinf\" \"300\""),
        "tickets must remain 1x:\n{vmf}"
    );

    let reloaded = import_vmf(&vmf).expect("re-import vmf");
    let ent = reloaded
        .entities
        .iter()
        .find(|e| e.classname == "emp_info_params")
        .expect("emp_info_params");
    assert_eq!(
        ent.properties.get("ImpRes").map(String::as_str),
        Some("400")
    );
    assert_eq!(
        ent.properties.get("NFRes").map(String::as_str),
        Some("2000")
    );
    assert_eq!(
        ent.properties.get("ImpReinf").map(String::as_str),
        Some("300")
    );
    assert_eq!(
        ent.properties.get("NFReinf").map(String::as_str),
        Some("300")
    );
}
