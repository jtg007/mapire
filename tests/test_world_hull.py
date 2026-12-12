"""Product export coverage for sealed map edges and Hammer groups."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from core import BorderStyle, HeightField, ReplaceTerrain, generate_terrain, load_project
from source import EmpiresStarterProfile, build_empires_starter_document
from source.vmf import VMFWriter
from source.world_hull import build_world_hull
from tools.build_map import export_project


def _bounds(solid):
    points = [p for side in solid.sides for p in side.plane]
    return tuple((min(values), max(values)) for values in zip(*((p.x, p.y, p.z) for p in points)))


def _plane(side):
    a, b, c = np.array([(p.x, p.y, p.z) for p in side.plane])
    normal = np.cross(b - a, c - a)
    return a, normal / np.linalg.norm(normal)


def test_perimeter_rims_pair_with_sky_and_cover_all_edges_and_corners() -> None:
    field = HeightField(np.array([[20.0, -150.0, -200.0], [70.0, 650.0, 280.0], [90.0, 50.0, 350.0]]), 4000.0, 6000.0)
    args = dict(first_id=100, visgroup_id=5, tiles_x=2, tiles_y=3)
    # Vista openings replace rim pairs on purpose; tests/test_border_style.py covers them.
    rock = build_world_hull(field, BorderStyle.ROCK_EDGE, procedural_vistas=False, **args)
    wall = build_world_hull(field, BorderStyle.FORTIFIED_WALL, **args)
    assert len(rock) == 2 + 2 * (2 * (args["tiles_x"] + 2) + 2 * args["tiles_y"])
    assert len(wall) == 2 + 2 * 4

    outer_x = (-2064.0, 2064.0)
    outer_y = (-3064.0, 3064.0)
    floor = float(field.values.min()) - 2048.0
    ceiling = float(field.values.max()) + 8192.0
    border_material = "common/terrain/terrain_rock_02"

    def check_pairs(geometry, material, *, flat=False):
        floor_slab, ceiling_slab = geometry[:2]
        assert _bounds(floor_slab)[2] == (floor - 64.0, floor)
        assert _bounds(ceiling_slab)[2] == (ceiling, ceiling + 64.0)
        for slab in (floor_slab, ceiling_slab):
            x, y, _ = _bounds(slab)
            assert x == outer_x and y == outer_y

        pairs = list(zip(geometry[2::2], geometry[3::2], strict=True))
        for lower, upper in pairs:
            x, y, lz = _bounds(lower)
            ux, uy, uz = _bounds(upper)
            assert (x, y) == (ux, uy)
            assert lz[0] == floor and uz[1] == ceiling
            # The two cap faces are coincident, including on sloping rock facets.
            anchor, normal = _plane(lower.sides[0])
            for point in upper.sides[1].plane:
                delta = np.array([point.x, point.y, point.z]) - anchor
                assert abs(np.dot(delta, normal)) < 1e-6
            assert lower.sides[0].material == "tools/toolsnodraw"
            assert upper.sides[1].material == "tools/toolsnodraw"
            lower_faces = [side for side in lower.sides if side.material == material]
            upper_faces = [side for side in upper.sides if side.material == "tools/toolsskybox"]
            assert len(lower_faces) == len(upper_faces) == 1
            assert sum(side.material == "tools/toolsnodraw" for side in lower.sides) == 5
            assert sum(side.material == "tools/toolsnodraw" for side in upper.sides) == 5
            assert lower.visgroup_id == upper.visgroup_id == 5
            # Wherever the visible rim meets the heightfield, sky begins above the terrain.
            face = lower_faces[0].plane
            along_x = face[0].y == face[1].y == face[2].y
            positions = (
                ((sample, face[0].y) for sample in np.linspace(*x, 5)) if along_x
                else ((face[0].x, sample) for sample in np.linspace(*y, 5))
            )
            for px, py in positions:
                if abs(px) <= 2000 and abs(py) <= 3000:
                    cap = (np.dot(normal, anchor) - normal[0] * px - normal[1] * py) / normal[2]
                    assert cap >= field.sample_world(px, py) + 32.0 - 1e-6
            # Most of the shell height above each façade is sky textured.
            assert (ceiling - lz[1]) > (2.0 / 3.0) * (ceiling - floor)
            if flat:
                assert lz[1] == 350.0 + 192.0
        return pairs

    rock_pairs = check_pairs(rock, border_material)
    wall_pairs = check_pairs(wall, "common/ica/icawall04a", flat=True)

    def assert_edge_partition(pairs, *, style):
        # Both styles cover each perimeter side continuously; north/south own the
        # full corner extent, while west/east cover only the map's side strips.
        spans = [(_bounds(lower)[0], _bounds(lower)[1]) for lower, _ in pairs]
        sides = {
            "south": sorted((x for x, y in spans if y == (-3064.0, -3000.0))),
            "north": sorted((x for x, y in spans if y == (3000.0, 3064.0))),
            "west": sorted((y for x, y in spans if x == (-2064.0, -2000.0) and -3000.0 <= y[0] < y[1] <= 3000.0)),
            "east": sorted((y for x, y in spans if x == (2000.0, 2064.0) and -3000.0 <= y[0] < y[1] <= 3000.0)),
        }
        expected = {
            "south": (-2064.0, 2064.0), "north": (-2064.0, 2064.0),
            "west": (-3000.0, 3000.0), "east": (-3000.0, 3000.0),
        }
        for side, intervals in sides.items():
            assert intervals
            assert intervals[0][0] == expected[side][0]
            assert intervals[-1][1] == expected[side][1]
            assert all(a[1] == b[0] for a, b in zip(intervals, intervals[1:]))
        if style == "rock":
            assert len(sides["south"]) == len(sides["north"]) == args["tiles_x"] + 2
            assert len(sides["west"]) == len(sides["east"]) == args["tiles_y"]
        else:
            assert all(len(intervals) == 1 for intervals in sides.values())

    assert_edge_partition(rock_pairs, style="rock")
    assert_edge_partition(wall_pairs, style="wall")

    # The fortress has one continuous crest at the maximum sampled map-edge Z + 192.
    wall_tops = [_bounds(lower)[2][1] for lower, _ in wall_pairs]
    assert set(wall_tops) == {350.0 + 192.0}


def test_canyon_starter_assigns_all_solids_and_entities_and_matches_cli_export(tmp_path: Path) -> None:
    project = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
    state = load_project(project)
    terrain = generate_terrain(state)
    state = ReplaceTerrain(terrain).apply(state)
    profile = EmpiresStarterProfile(prop_density=1.0)
    document = build_empires_starter_document(state, terrain, profile).require_document()
    fortified = build_empires_starter_document(
        replace(state, border_style=BorderStyle.FORTIFIED_WALL), terrain, profile,
    ).require_document()
    names = {group.id: group.name for group in document.visgroups}
    assert set(names.values()) == {
        "Terrain", "Tracks/Overlays", "Props", "Bases/Gameplay", "World-Hull", "Environment", "3D-Skybox", "VIS-Optimization",
    }
    terrain_solids = [solid for solid in document.world.solids if names[solid.visgroup_id] == "Terrain"]
    hull_solids = [solid for solid in document.world.solids if names[solid.visgroup_id] == "World-Hull"]
    assert terrain_solids and all(sum(side.displacement is not None for side in solid.sides) == 1 for solid in terrain_solids)
    assert hull_solids and all(side.displacement is None for solid in hull_solids for side in solid.sides)
    groups_by_class: dict[str, set[str]] = {}
    for entity in document.entities:
        groups_by_class.setdefault(entity.classname, set()).add(names[entity.visgroup_id])
    assert groups_by_class["info_overlay"] == {"Tracks/Overlays", "3D-Skybox"}
    assert groups_by_class["prop_static"] == {"Props", "3D-Skybox"}
    assert groups_by_class["emp_imp_commander"] == {"Bases/Gameplay"}
    assert groups_by_class["light_environment"] == {"Environment"}
    fortified_hull = [solid for solid in fortified.world.solids if names[solid.visgroup_id] == "World-Hull"]
    assert terrain_solids == [solid for solid in fortified.world.solids if names[solid.visgroup_id] == "Terrain"]
    assert len(hull_solids) != len(fortified_hull)
    assert document.entities == fortified.entities
    assert document.visgroups == fortified.visgroups
    assert export_project(project, tmp_path).read_text(encoding="utf-8") == VMFWriter().to_text(document)


def test_export_texture_frames_are_tangent_for_underlays_and_both_hulls() -> None:
    project = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
    state = load_project(project)
    terrain = generate_terrain(state)
    state = ReplaceTerrain(terrain).apply(state)
    for style in (BorderStyle.ROCK_EDGE, BorderStyle.FORTIFIED_WALL):
        document = build_empires_starter_document(
            replace(state, border_style=style), terrain,
        ).require_document()
        for solid in document.world.solids:
            for side in solid.sides:
                _, normal = _plane(side)
                u, v = (np.array([float(value) for value in axis[1:].split()[:3]]) for axis in (side.uaxis, side.vaxis))
                assert abs(np.dot(normal, u)) < 1e-6, f"U axis leaves face plane {side.vmf_id}"
                assert abs(np.dot(normal, v)) < 1e-6, f"V axis leaves face plane {side.vmf_id}"
                assert abs(np.dot(normal, np.cross(u, v))) > 1e-9, f"degenerate texture frame {side.vmf_id}"
                if side.displacement is None:
                    continue
                if solid.visgroup_id == 7:
                    assert any(
                        (side.uaxis, side.vaxis) == (f"[1 0 0 0] {scale}", f"[0 -1 0 0] {scale}")
                        for scale in ("0.015625", "0.03125", "0.0625")
                    )
                elif (side.uaxis, side.vaxis) != ("[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"):
                    # Steep tiles may turn the frame along the wall and tighten V by the arc-length stretch
                    # (at most 8x); U keeps the canonical texel density.
                    u_scale, v_scale = (float(axis.rsplit(" ", 1)[1]) for axis in (side.uaxis, side.vaxis))
                    assert u_scale == 0.25 and 0.25 / 8.0 - 1e-4 <= v_scale < 0.25
                    assert abs(np.linalg.norm(u) - 1.0) < 1e-3 and abs(np.linalg.norm(v) - 1.0) < 1e-3
                    assert abs(np.dot(u, v)) < 1e-3


def test_large_map_world_hull_stays_strictly_below_vbsp_hashvec_limit() -> None:
    from source.world_hull import SOURCE_MAX_COORD_HU

    for size_hu in (32512.0, 32640.0, 32768.0):
        field = HeightField(np.full((9, 9), 256.0, dtype=np.float64), size_hu, size_hu)
        hull = build_world_hull(
            field,
            BorderStyle.ROCK_EDGE,
            first_id=10,
            visgroup_id=5,
            tiles_x=4,
            tiles_y=4,
            seamless_skybox_rim=True,
        )
        assert hull
        for solid in hull:
            xs, ys, zs = _bounds(solid)
            assert -SOURCE_MAX_COORD_HU <= xs[0] < xs[1] <= SOURCE_MAX_COORD_HU < 16384.0
            assert -SOURCE_MAX_COORD_HU <= ys[0] < ys[1] <= SOURCE_MAX_COORD_HU < 16384.0
            assert -SOURCE_MAX_COORD_HU <= zs[0] < zs[1] <= SOURCE_MAX_COORD_HU < 16384.0


def test_starter_export_warns_when_dimension_exceeds_32640_hu() -> None:
    from core import Base, Faction, ProjectState, TerrainSettings, TerrainStyle

    state = ProjectState(
        map_name="huge_32768_warn",
        map_width_hu=32768.0,
        map_height_hu=32768.0,
        seed=11,
        be_base=Base(Faction.BE, -10000.0, -6000.0),
        nf_base=Base(Faction.NF, 10000.0, 6000.0),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
    )
    terrain = generate_terrain(state)
    committed = replace(state, terrain_result=terrain)
    result = build_empires_starter_document(committed, terrain, EmpiresStarterProfile(prop_density=0.0))
    assert result.success
    assert any("32640" in warning and "HashVec" in warning for warning in result.warnings)
