from __future__ import annotations

from tools import compare_hammer_vmf as tool


def test_ignores_formatting_order_camera_and_editor_metadata():
    left = '''versioninfo { "editorversion" "1" }
    cameras { "activecamera" "-1" }
    world { solid { "id" "10" side { "id" "11" "plane" "(1 2 3) (4 5 6) (7 8 9)" }
    side { "id" "12" "plane" "b" } } }'''
    right = '''world{solid{side {"plane" "b" "id" "12"}
    side {"plane" "(1.0  2 3) (4 5 6)(7 8 9)" "id" "11"} "id" "10"
    editor { "visgroupshown" "1" }}}
    cameras { "activecamera" "2" } versioninfo { "editorversion" "999" }'''
    changed, report = tool.compare_texts(left, right)
    assert not changed
    assert "No structural changes" in report[0]


def test_reports_geometry_entity_reference_and_visgroup_changes():
    left = '''world { solid { "id" "1" } }
    entity { "id" "2" "classname" "target" "targetname" "old" }
    visgroups { visgroup { "visgroupid" "7" "name" "Terrain" } }'''
    right = '''world { solid { "id" "1" "changed" "yes" } }
    entity { "id" "2" "classname" "target" "targetname" "new" }
    visgroups { visgroup { "visgroupid" "7" "name" "Terrain2" } }'''
    changed, report = tool.compare_texts(left, right)
    assert changed
    assert any(line.startswith("Solids:") for line in report)
    assert any(line.startswith("Entities / references:") for line in report)
    assert any(line.startswith("Visgroups:") for line in report)


def test_changed_displacement_and_group_membership_identify_the_owners():
    before = '''world { "id" "1" solid { "id" "2" side { "id" "3"
        dispinfo { distances { "row0" "1 2 3" } } }
        editor { "visgroupid" "7" } } }'''
    after = before.replace('"1 2 3"', '"1 2 4"').replace('"7"', '"8"')
    changed, report = tool.compare_texts(before, after)
    assert changed
    assert report == ["Displacements:", "  changed side id=3", "Visgroups:", "  changed membership of solid id=2"]


def test_repeated_entity_connections_preserve_order():
    prefix = 'entity { "id" "2" connections { "OnTrigger" '
    before = prefix + '"beta,Enable,,0,-1" "OnTrigger" "alpha,Enable,,0,-1" } }'
    after = prefix + '"alpha,Enable,,0,-1" "OnTrigger" "beta,Enable,,0,-1" } }'
    changed, report = tool.compare_texts(before, after)
    assert changed and "Entities / references:" in report


def test_cli_exit_codes_for_equal_changed_and_invalid_maps(tmp_path, capsys):
    original = tmp_path / "original.vmf"
    saved = tmp_path / "saved.vmf"
    original.write_text('world { solid { "id" "1" } }', encoding="utf-8")
    assert tool.main([str(original), str(original)]) == 0
    saved.write_text('world { solid { "id" "2" } }', encoding="utf-8")
    assert tool.main([str(original), str(saved)]) == 1
    saved.write_text('world {', encoding="utf-8")
    assert tool.main([str(original), str(saved)]) == 2
    assert str(saved) in capsys.readouterr().err
