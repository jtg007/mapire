"""Export old Mapire projects as finished maps for the Omni editor.

A ``.tgv2.json`` project only stores the recipe of a landscape. This tool builds the terrain with
the old generator and writes a complete ``.vmf`` that contains everything: terrain, props, roads,
objects and lights. Omni opens that file directly, or turns it into a project folder::

    python -m tools.export_omni_map my_map.tgv2.json
    mapire-cli import my_map_omni.vmf my_map.mapire

The old project is only read. Generated ground and sky textures are written next to the ``.vmf``
into ``materials/``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from core import ReplaceTerrain, generate_terrain, load_project
from source.empires_starter import build_empires_starter_document
from source.errors import SourceExportError
from source.export import build_vmf_document, resolve_gui_export_settings, write_vmf_file
from source.game_paths import find_empires_game_dir, is_empires_game_dir
from source.map_config import sanitize_map_name
from source.material_catalog import MaterialCatalog, MaterialCatalogError
from source.skybox_assets import (
    SKYBOX_GAME_SUBDIR,
    copy_skybox_files,
    ensure_skybox_files,
    starter_profile_for_state,
)
from source.terrain_materials import install_custom_terrain_materials

PROJECT_SUFFIXES = (".tgv2.json", ".project.json", ".json")


def map_name_of(project: Path) -> str:
    """Return the map name that belongs to a project file."""
    for suffix in PROJECT_SUFFIXES:
        if project.name.casefold().endswith(suffix):
            return sanitize_map_name(project.name[: -len(suffix)])
    return sanitize_map_name(project.stem)


def export_project(
    project: Path,
    output: Path | None = None,
    *,
    game_dir: Path | None = None,
    prop_density: float = 1.0,
    overwrite: bool = False,
) -> Path:
    """Write ``project`` as a complete ``.vmf`` and return the path of that file."""
    state = load_project(project)
    target = output or project.with_name(f"{map_name_of(project)}_omni.vmf")
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} exists already (use --overwrite to replace it)")

    terrain = state.terrain_result or generate_terrain(state)
    if state.terrain_result is None:
        state = ReplaceTerrain(terrain).apply(state)
    catalog = None
    if is_empires_game_dir(game_dir):
        try:
            catalog = MaterialCatalog(game_dir)
        except (MaterialCatalogError, OSError) as exc:
            print(f"warning: game materials are not available: {exc}", file=sys.stderr)
    profile = starter_profile_for_state(state, prop_density)
    try:
        document = build_empires_starter_document(state, terrain, profile, catalog=catalog).require_document()
    except SourceExportError as exc:
        # Small or steep maps have no room for two bases. Their terrain is still worth keeping.
        print(f"note: {project.name}: only the terrain was exported, set the bases in Mapire 3 ({exc})", file=sys.stderr)
        document = build_vmf_document(state, terrain, resolve_gui_export_settings(state, terrain))

    target.parent.mkdir(parents=True, exist_ok=True)
    write_vmf_file(document, target, overwrite=overwrite)
    install_custom_terrain_materials(
        target.parent,
        target.read_text(encoding="utf-8"),
        source_game_dir=game_dir if catalog is not None else None,
    )
    if state.skybox is not None:
        copy_skybox_files(tuple(ensure_skybox_files(state.skybox)), target.parent / SKYBOX_GAME_SUBDIR)
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.export_omni_map",
        description="Export old Mapire 2 projects as finished .vmf maps for Mapire 3.",
    )
    parser.add_argument("projects", nargs="+", type=Path, help="Old .tgv2.json project files.")
    parser.add_argument("--out", type=Path, help="Folder for the exported maps (default: beside each project).")
    parser.add_argument("--game", type=Path, help="Empires game folder with gameinfo.txt (found by itself when omitted).")
    parser.add_argument("--props", type=float, default=1.0, help="Prop density of the old generator (default: 1.0).")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing exports.")
    args = parser.parse_args(argv)

    game_dir = args.game or find_empires_game_dir()
    failed = 0
    for project in args.projects:
        output = args.out / f"{map_name_of(project)}_omni.vmf" if args.out else None
        try:
            target = export_project(
                project,
                output,
                game_dir=game_dir,
                prop_density=args.props,
                overwrite=args.overwrite,
            )
        except Exception as exc:  # noqa: BLE001 - one broken project must not stop the others
            print(f"error: {project}: {exc}", file=sys.stderr)
            failed += 1
            continue
        print(f"{target}")
        print(f"  next: mapire-cli import {target.name} {map_name_of(project)}.mapire")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
