from source.vmf_import import parse_vmf_text
from core import MinimapSettings, MinimapTransform
from tools.map_visual_probe import parse_vmf_point_entities, world_to_image


def test_probe_world_to_image_reuses_aspect_preserving_p9_transform():
    transform = MinimapTransform.for_map(8192, 4096, MinimapSettings(1321, 661))
    be_x, be_y = world_to_image(transform, -3200, 512, panel_origin=(72, 152))
    nf_x, nf_y = world_to_image(transform, 3200, -512, panel_origin=(72, 152))

    assert transform.pixels_per_hu == 660 / 4096
    assert (round(be_x), round(be_y)) == (216, 400)
    assert (round(nf_x), round(nf_y)) == (1248, 564)
    assert be_y < nf_y  # north-up image coordinates invert world Y exactly once


def test_probe_projects_actual_vmF_point_entity_origins():
    source = '''
    entity {
        "classname" "emp_building_imp_barracks"
        "targetname" "tg_be_barracks"
        "origin" "-3200 512 0"
    }
    entity {
        "classname" "emp_building_nf_barracks"
        "targetname" "tg_nf_barracks"
        "origin" "3200 -512 0"
    }
    '''
    entities = parse_vmf_point_entities(source)

    assert [(item.classname, item.targetname, item.origin_hu) for item in entities] == [
        ("emp_building_imp_barracks", "tg_be_barracks", (-3200.0, 512.0, 0.0)),
        ("emp_building_nf_barracks", "tg_nf_barracks", (3200.0, -512.0, 0.0)),
    ]


def test_probe_vmF_entity_extraction_uses_existing_raw_parser():
    document = parse_vmf_text('entity { "classname" "info_target" "origin" "1 2 3" }')
    assert document.blocks[0].name == "entity"
