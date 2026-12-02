"""Render existing VMF Empires building entities with the cached GodotVMF project.

This is a preview-only helper. It resolves building class models from the
installed Empires FGD, extracts only the models and material dependencies
needed by this VMF, then reuses GodotVMF's MDL importer and VMF transform.

Example:
    python3 -m tools.godotvmf_building_preview \
        --vmf temp/qa-map/mapsource/map.vmf \
        --game-root /path/to/Empires \
        --godot-project /tmp/codex_godotvmf_proof/Project \
        --vpkedit /tmp/codex_godotvmf_proof/VPKEdit/vpkeditcli \
        --output-dir /tmp/codex_godotvmf_proof/building_preview
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import subprocess
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROOF_ROOT = Path("/tmp/codex_godotvmf_proof")
TEXTURE_KEYS = {
    "basetexture",
    "basetexture2",
    "bumpmap",
    "normalmap",
    "detail",
    "envmapmask",
    "selfillummask",
    "blendmodulatetexture",
    "blendmask",
    "phongexponenttexture",
    "lightwarptexture",
    "decaltexture",
    "texture2",
}
VMT_TEXTURE_RE = re.compile(
    r"""["']\$(?:""" + "|".join(sorted(TEXTURE_KEYS)) + r""")["']\s*["']([^"']+)["']""",
    re.IGNORECASE,
)
VMT_INCLUDE_RE = re.compile(r"""["']\$include["']\s*["']([^"']+)["']""", re.IGNORECASE)
FGD_STUDIO_RE = re.compile(
    r"""@(?:PointClass|NPCClass|MoveClass|FilterClass)[^\r\n]*?"""
    r"""studio\(\s*["']([^"']+)["']\s*\)[^\r\n]*?=\s*([A-Za-z0-9_]+)\s*:""",
    re.IGNORECASE,
)


sys.path.insert(0, str(REPO_ROOT))
from source.vmf_import import RawVMFProperty, parse_vmf_text  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_vmf_entities(path: Path) -> list[dict[str, Any]]:
    document = parse_vmf_text(path.read_text(encoding="utf-8", errors="replace"))
    entities = []
    for block in document.blocks:
        if block.name.casefold() != "entity":
            continue
        props = {
            entry.key.casefold(): entry.value
            for entry in block.entries
            if isinstance(entry, RawVMFProperty)
        }
        classname = props.get("classname")
        if not classname:
            continue
        origin = _parse_vector(props.get("origin", "0 0 0"), classname, "origin")
        angles = _parse_vector(props.get("angles", "0 0 0"), classname, "angles")
        entities.append(
            {
                "id": props.get("id", ""),
                "classname": classname,
                "targetname": props.get("targetname", ""),
                "origin_source": origin,
                "angles_source": angles,
            }
        )
    return entities


def parse_vmf_materials(path: Path) -> list[str]:
    """Return unique side materials referenced by the existing VMF."""

    text = path.read_text(encoding="utf-8", errors="replace")
    materials = set()
    for value in re.findall(r'(?mi)^\s*"material"\s+"([^"\r\n]+)"', text):
        asset = _material_asset_path(value.strip())
        if not asset.casefold().endswith(".vmt"):
            asset += ".vmt"
        materials.add(asset)
    return sorted(materials)


def _parse_vector(value: str, classname: str, key: str) -> list[float]:
    try:
        values = [float(part) for part in value.split()]
    except ValueError as error:
        raise ValueError(f"{classname} has invalid {key}: {value!r}") from error
    if len(values) != 3 or not all(math.isfinite(part) for part in values):
        raise ValueError(f"{classname} {key} must contain three finite numbers")
    return values


def parse_fgd_models(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return {
        classname.casefold(): model.replace("\\", "/").strip("/")
        for model, classname in FGD_STUDIO_RE.findall(text)
    }


def source_mdl_materials(path: Path) -> dict[str, Any]:
    """Read Source MDL texture-directory candidates and its default skin size."""
    data = path.read_bytes()
    if len(data) < 220 or data[:4] != b"IDST":
        raise ValueError(f"not a readable Source MDL: {path}")
    (
        texture_count,
        texture_offset,
        dir_count,
        dir_offset,
        skin_count,
        skin_family_count,
        skin_offset,
    ) = struct.unpack_from("<7i", data, 204)
    if (
        texture_count < 0
        or texture_count > 4096
        or dir_count < 0
        or dir_count > 256
        or skin_count < 0
        or skin_count > 4096
        or skin_family_count < 0
        or skin_family_count > 256
        or texture_offset < 0
        or dir_offset < 0
        or skin_offset < 0
    ):
        raise ValueError(f"unsupported MDL texture table in {path}")

    directories: list[str] = []
    if dir_count:
        if dir_offset + 4 > len(data):
            raise ValueError(f"invalid MDL texture-directory table in {path}")
        cursor = struct.unpack_from("<i", data, dir_offset)[0]
        if cursor < 0 or cursor >= len(data):
            raise ValueError(f"invalid MDL texture-directory address in {path}")
        for _ in range(dir_count):
            directory, cursor = _read_cstring(data, cursor)
            directories.append(directory.replace("\\", "/").strip("/"))

    names: list[str] = []
    for index in range(texture_count):
        record = texture_offset + index * 64
        if record + 4 > len(data):
            raise ValueError(f"truncated MDL texture table in {path}")
        name_offset = struct.unpack_from("<i", data, record)[0]
        name_address = record + name_offset
        name, _ = _read_cstring(data, name_address)
        names.append(name)

    result = []
    for name in names:
        for directory in directories:
            normalized = _asset_path(f"materials/{directory}/{name}.vmt")
            if normalized not in result:
                result.append(normalized)
    if skin_count and skin_family_count:
        skin_end = skin_offset + skin_count * skin_family_count * 2
        if skin_end > len(data):
            raise ValueError(f"truncated MDL skin table in {path}")
        default_skin = [
            struct.unpack_from("<h", data, skin_offset + index * 2)[0]
            for index in range(skin_count)
        ]
        required_material_count = max(default_skin, default=-1) + 1
    else:
        required_material_count = 0
    return {
        "candidate_paths": result,
        "default_skin_material_count": required_material_count,
    }


def _read_cstring(data: bytes, offset: int) -> tuple[str, int]:
    if offset < 0 or offset >= len(data):
        raise ValueError("string address lies outside the MDL")
    end = data.find(b"\0", offset)
    if end < 0:
        raise ValueError("unterminated string in MDL")
    return data[offset:end].decode("utf-8", errors="replace"), end + 1


def _asset_path(path: str) -> str:
    normalized = path.replace("\\", "/").strip("/")
    normalized = str(PurePosixPath(normalized)).casefold()
    if normalized.startswith("../") or normalized == "..":
        raise ValueError(f"asset path escapes its root: {path!r}")
    return normalized


def _material_asset_path(path: str) -> str:
    normalized = path.replace("\\", "/").strip("/")
    if not normalized.casefold().startswith("materials/"):
        normalized = "materials/" + normalized
    return _asset_path(normalized)


def _model_archives(game_root: Path) -> list[Path]:
    return [
        game_root / "empires" / "models_legacy_dir.vpk",
        game_root / "empires" / "models_dir.vpk",
    ]


def _material_archives(game_root: Path) -> list[Path]:
    return [
        game_root / "empires" / "materials_legacy_dir.vpk",
        game_root / "empires" / "materials_dir.vpk",
        game_root / "hl2" / "hl2_textures_dir.vpk",
        game_root / "hl2" / "hl2_misc_dir.vpk",
    ]


def extract_asset(
    asset: str,
    project_dir: Path,
    game_root: Path,
    archives: list[Path],
    vpkedit: Path,
) -> tuple[Path | None, str]:
    asset = _asset_path(asset)
    destination = project_dir / asset.split("/", 1)[0] / Path(*asset.split("/")[1:])
    if destination.is_file() and destination.stat().st_size:
        return destination, "cached"

    for loose_root in (game_root, game_root / "empires", game_root / "hl2"):
        loose = loose_root / asset
        if loose.is_file() and loose.stat().st_size:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(loose, destination)
            return destination, f"loose:{loose_root.name}"

    destination.parent.mkdir(parents=True, exist_ok=True)
    messages = []
    for archive in archives:
        if not archive.is_file():
            continue
        result = subprocess.run(
            [str(vpkedit), "--extract", asset, "--output", str(destination), str(archive)],
            capture_output=True,
            text=True,
            check=False,
            timeout=90,
        )
        if destination.is_file() and destination.stat().st_size:
            return destination, f"extracted:{archive.name}"
        tail = (result.stderr or result.stdout).strip().splitlines()
        if tail:
            messages.append(f"{archive.name}: {tail[-1][:240]}")
    if destination.exists() and not destination.stat().st_size:
        destination.unlink()
    detail = "; ".join(messages) if messages else "not found in configured loose files or VPKs"
    return None, detail


def vmt_dependencies(text: str) -> tuple[list[str], list[str]]:
    uncommented = re.sub(r"//[^\r\n]*", "", text)
    textures = []
    for value in VMT_TEXTURE_RE.findall(uncommented):
        value = value.strip().replace("\\", "/")
        if not value or value.casefold() == "env_cubemap":
            continue
        path = _material_asset_path(value)
        if not path.casefold().endswith(".vtf"):
            path += ".vtf"
        if path not in textures:
            textures.append(path)
    includes = []
    for value in VMT_INCLUDE_RE.findall(uncommented):
        path = _material_asset_path(value)
        if not path.casefold().endswith(".vmt"):
            path += ".vmt"
        if path not in includes:
            includes.append(path)
    return textures, includes


def discover_models(
    vmf_entities: list[dict[str, Any]], fgd_models: dict[str, str]
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    present_buildings = {
        entity["classname"].casefold()
        for entity in vmf_entities
        if entity["classname"].casefold().startswith("emp_building_")
    }
    class_models: dict[str, str] = {}
    unsupported = []
    for classname in sorted(present_buildings):
        model = fgd_models.get(classname)
        if model:
            class_models[classname] = _asset_path(model)
        else:
            unsupported.append(
                {"classname": classname, "reason": "no studio model in installed Empires FGD"}
            )
    return class_models, unsupported


def _write_preview_scene(project_dir: Path) -> None:
    (project_dir / "building_preview_auto.gd").write_text(
        (REPO_ROOT / "tools" / "godotvmf_building_preview.gd").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    scene = (
        '[gd_scene load_steps=2 format=3]\n\n'
        '[ext_resource type="Script" path="res://building_preview_auto.gd" id="1"]\n\n'
        '[node name="BuildingPreview" type="Node3D"]\n'
        'script = ExtResource("1")\n'
    )
    (project_dir / "building_preview_auto.tscn").write_text(scene, encoding="utf-8")


def _force_model_reimport(project_dir: Path, model_path: str) -> None:
    """Rebuild MDL scenes after this run has staged their VMT/VTF dependencies."""
    source = project_dir / _asset_path(model_path)
    sidecar = Path(str(source) + ".import")
    if not sidecar.is_file():
        return
    text = sidecar.read_text(encoding="utf-8", errors="replace")
    match = re.search(r'^path="(res://[^"]+)"', text, re.MULTILINE)
    if match:
        imported = (project_dir / match.group(1)[len("res://") :]).resolve()
        if imported.is_relative_to((project_dir / ".godot" / "imported").resolve()):
            imported.unlink(missing_ok=True)
    sidecar.unlink()


def _run(command: list[str], log_path: Path, *, timeout: int, env: dict[str, str] | None = None) -> None:
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
        env=env,
    )
    log_path.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        tail = (result.stdout + result.stderr).strip().splitlines()[-30:]
        raise RuntimeError(
            f"command failed with exit {result.returncode}: {command[0]}\n"
            + "\n".join(tail)
            + f"\nFull log: {log_path}"
        )


def build(args: argparse.Namespace) -> dict[str, Any]:
    vmf_path = args.vmf.resolve()
    game_root = args.game_root.resolve()
    fgd_path = (args.fgd or (game_root / "bin" / "empires.fgd")).resolve()
    project_dir = args.godot_project.resolve()
    output_dir = args.output_dir.resolve()
    vpkedit = args.vpkedit.resolve()
    scenario_manifest_path = args.scenario_manifest
    if scenario_manifest_path is None:
        candidate_manifest = vmf_path.parent.parent / f"{vmf_path.stem}.scenario.json"
        scenario_manifest_path = candidate_manifest if candidate_manifest.is_file() else None
    scenario_manifest: dict[str, Any] = {}
    if scenario_manifest_path is not None:
        scenario_manifest = json.loads(scenario_manifest_path.read_text(encoding="utf-8"))
    godot = shutil.which(args.godot) or args.godot
    for required in (vmf_path, fgd_path, project_dir / "project.godot", vpkedit):
        if not required.exists():
            raise FileNotFoundError(required)
    addon_dir = project_dir / "addons" / "godotvmf"
    if not addon_dir.is_dir():
        raise FileNotFoundError(f"GodotVMF addon missing from cached project: {addon_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    staged_map = project_dir / "maps" / f"{vmf_path.stem}.vmf"
    staged_map.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(vmf_path, staged_map)

    entities = parse_vmf_entities(vmf_path)
    world_materials = parse_vmf_materials(vmf_path)
    fgd_models = parse_fgd_models(fgd_path)
    class_models, unsupported = discover_models(entities, fgd_models)
    if not class_models and not unsupported:
        raise RuntimeError("the VMF contains no emp_building_* entities")

    asset_records: dict[str, dict[str, str]] = {}
    asset_errors: list[dict[str, str]] = []

    def ensure_asset(
        asset: str, archives: list[Path], *, required: bool = True
    ) -> Path | None:
        normalized = _asset_path(asset)
        if normalized in asset_records:
            return project_dir / normalized
        resolved, status = extract_asset(normalized, project_dir, game_root, archives, vpkedit)
        if resolved is None:
            if required:
                asset_errors.append({"asset": normalized, "reason": status})
            return None
        asset_records[normalized] = {"status": status, "project_path": str(resolved)}
        return resolved

    model_materials: dict[str, list[str]] = {}
    for classname, model in class_models.items():
        model_asset = _asset_path(model)
        stem = model_asset[:-4] if model_asset.casefold().endswith(".mdl") else model_asset
        required_model_files = [
            model_asset,
            stem + ".vvd",
            stem + ".dx90.vtx",
            stem + ".phy",
        ]
        model_file_results = [
            ensure_asset(asset, _model_archives(game_root))
            for asset in required_model_files
        ]
        model_files_available = all(path is not None for path in model_file_results)
        mdl_path = project_dir / model_asset
        if not model_files_available or not mdl_path.is_file():
            unsupported.append(
                {
                    "classname": classname,
                    "model": model,
                    "reason": "one or more required MDL companion files could not be extracted",
                }
            )
            continue
        try:
            material_info = source_mdl_materials(mdl_path)
        except ValueError as error:
            unsupported.append(
                {"classname": classname, "model": model, "reason": str(error)}
            )
            continue
        materials = []
        for material in material_info["candidate_paths"]:
            vmt = ensure_asset(
                material, _material_archives(game_root), required=False
            )
            if vmt is None:
                continue
            materials.append(material)

        required_material_count = material_info["default_skin_material_count"]
        if len(materials) < required_material_count:
            asset_errors.append(
                {
                    "asset": model_asset,
                    "reason": (
                        f"default skin needs at least {required_material_count} model materials; "
                        f"only {len(materials)} material files were found"
                    ),
                }
            )
            unsupported.append(
                {
                    "classname": classname,
                    "model": model,
                    "reason": "not all default-skin material slots are available",
                    "expected_material_count": required_material_count,
                    "available_material_count": len(materials),
                }
            )

        model_materials[classname] = materials
        pending_vmt = list(materials)
        inspected_vmt: set[str] = set()
        while pending_vmt:
            material = pending_vmt.pop(0)
            if material in inspected_vmt:
                continue
            inspected_vmt.add(material)
            vmt_path = project_dir / material
            if not vmt_path.is_file():
                continue
            textures, includes = vmt_dependencies(
                vmt_path.read_text(encoding="utf-8", errors="replace")
            )
            for texture in textures:
                ensure_asset(texture, _material_archives(game_root))
            for include in includes:
                included_vmt = ensure_asset(
                    include, _material_archives(game_root), required=False
                )
                if included_vmt is not None:
                    pending_vmt.append(include)

    # VMF world materials have their own VMT/VTF dependencies. Stage those
    # from the installed Empires assets so blended displacement surfaces are
    # rendered by the same GodotVMF material importer as the building models.
    for material in world_materials:
        vmt = ensure_asset(material, _material_archives(game_root))
        if vmt is None:
            continue
        pending_vmt = [material]
        inspected_vmt: set[str] = set()
        while pending_vmt:
            current = pending_vmt.pop(0)
            if current in inspected_vmt:
                continue
            inspected_vmt.add(current)
            vmt_path = project_dir / current
            if not vmt_path.is_file():
                continue
            textures, includes = vmt_dependencies(vmt_path.read_text(encoding="utf-8", errors="replace"))
            for texture in textures:
                ensure_asset(texture, _material_archives(game_root))
            for include in includes:
                included_vmt = ensure_asset(include, _material_archives(game_root), required=False)
                if included_vmt is not None:
                    pending_vmt.append(include)

    for model in class_models.values():
        _force_model_reimport(project_dir, model)

    class_models = {
        classname: model
        for classname, model in class_models.items()
        if (project_dir / _asset_path(model)).is_file()
    }
    image_top = output_dir / f"{vmf_path.stem}_buildings_topdown.png"
    image_perspective = output_dir / f"{vmf_path.stem}_buildings_perspective.png"
    metadata_path = output_dir / f"{vmf_path.stem}_building_preview.json"
    actual_buildings = []
    for entity in entities:
        classname = entity["classname"].casefold()
        if classname in class_models:
            actual_buildings.append({**entity, "model_path": _asset_path(class_models[classname])})

    metadata = {
        "schema_version": 1,
        "map_identity": vmf_path.stem,
        "source_vmf": str(vmf_path),
        "source_vmf_sha256": sha256(vmf_path),
        "fgd": str(fgd_path),
        "world_to_godot": {
            "source_units_per_godot_unit": 50.0,
            "mapping": "Godot(x,y,z) = (Source.x, Source.z, -Source.y) / 50",
            "scale": 0.02,
            "rotation_source": "GodotVMF VMFEntityNode.get_entity_transform",
        },
        "class_to_model_from_fgd": class_models,
        "entities": actual_buildings,
        "runtime_entities": [],
        "materials_by_class": model_materials,
        "world_materials": world_materials,
        "scenario_manifest": str(scenario_manifest_path) if scenario_manifest_path else None,
        "scenario_visualization": scenario_manifest.get("scenario_visualization", {}),
        "asset_cache": list(asset_records.values()),
        "asset_errors": asset_errors,
        "unsupported_entities": unsupported,
        "screenshots": {
            "topdown": str(image_top),
            "perspective": str(image_perspective),
        },
        "camera": {
            "topdown": "orthographic, bounds-fitted",
            "perspective": "perspective, scenario corridor-focused" if scenario_manifest.get("scenario_visualization") else "perspective, full-map bounds-fitted",
        },
        "radar_candidate_instantiated": False,
    }
    (project_dir / "building_preview_manifest.json").write_text(
        json.dumps(
            {
                "map_path": f"res://maps/{staged_map.name}",
                "class_to_model": class_models,
                "scenario_visualization": scenario_manifest.get("scenario_visualization", {}),
                "metadata_path": str(metadata_path),
                "topdown_path": str(image_top),
                "perspective_path": str(image_perspective),
                "metadata": metadata,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _write_preview_scene(project_dir)

    env = os.environ.copy()
    env.setdefault("GODOT_SILENCE_ROOT_WARNING", "1")
    import_command = [godot, "--headless", "--path", str(project_dir), "--editor", "--import", "--quit"]
    _run(import_command, output_dir / "godot_import.log", timeout=300, env=env)

    render_command = [
        godot,
        "--path",
        str(project_dir),
        "--display-driver",
        "wayland",
        "--rendering-method",
        "gl_compatibility",
        "--scene",
        "res://building_preview_auto.tscn",
        "--log-file",
        str(output_dir / "godot_render.log"),
    ]
    _run(render_command, output_dir / "godot_render_stdout.log", timeout=180, env=env)
    if not image_top.is_file() or not image_perspective.is_file():
        raise RuntimeError("Godot exited without producing both requested PNG screenshots")
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vmf", type=Path, required=True, help="Existing generated QA VMF")
    parser.add_argument("--scenario-manifest", type=Path, help="Scenario manifest supplying planned corridor/candidate preview annotations")
    parser.add_argument("--game-root", type=Path, required=True, help="Installed Empires directory")
    parser.add_argument("--fgd", type=Path, help="Empires FGD (defaults to GAME_ROOT/bin/empires.fgd)")
    parser.add_argument(
        "--godot-project",
        type=Path,
        default=DEFAULT_PROOF_ROOT / "Project",
        help="Existing GodotVMF proof project; its imported asset cache is reused",
    )
    parser.add_argument(
        "--vpkedit",
        type=Path,
        default=DEFAULT_PROOF_ROOT / "VPKEdit" / "vpkeditcli",
        help="Existing VPKEdit CLI",
    )
    parser.add_argument("--godot", default="godot", help="Godot 4 executable")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_PROOF_ROOT / "building_preview",
        help="Directory for generated screenshots, metadata, and logs",
    )
    args = parser.parse_args()
    try:
        result = build(args)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"BUILDING_PREVIEW: BLOCKED: {error}", file=sys.stderr)
        return 2
    print(f"BUILDING_PREVIEW: {'PASS' if not result.get('unsupported_entities') and not result.get('asset_errors') else 'PARTIAL'}")
    print(f"TOPDOWN: {result['screenshots']['topdown']}")
    print(f"PERSPECTIVE: {result['screenshots']['perspective']}")
    print(f"METADATA: {args.output_dir.resolve() / (args.vmf.stem + '_building_preview.json')}")
    print(f"RENDERED_ENTITIES: {len(result.get('runtime_entities', []))}")
    print(f"UNSUPPORTED: {json.dumps(result.get('unsupported_entities', []), sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
