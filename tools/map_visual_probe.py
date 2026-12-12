"""Render an offline visual QA probe for a generated Empires QA-map bundle.

The terrain image and World-HU transform reuse the V2/P9 minimap renderer.
VMF point entities and the scenario's static navigation-intent graph are
read-only overlays. The binary native ``.nav`` is identified and hashed, but
is not parsed: its areas are not exposed by an existing repository reader.
No compiler, game process, NAV generator, or map artifact writer is called.

Usage::

    python3 -m tools.map_visual_probe --bundle /path/to/qa-bundle

The bundle must use the generated QA-map filenames and directories. The tool
writes only ``qa_overview.png`` and ``qa_overview.json`` in that bundle (or in
``--output-dir``). Existing outputs are preserved unless ``--overwrite`` is
passed.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.atomic_io import atomic_replace, safe_unlink

from core import MinimapSettings, load_project, render_minimap
from core.minimap.transform import MinimapTransform
from source.vmf import RawVMFProperty, parse_vmf_text


CANVAS_SIZE = (1800, 1000)
MAP_SIZE = (1321, 661)  # 2:1 sample-span ratio for this 8192 x 4096 HU map.
MAP_ORIGIN = (72, 152)
SIDEBAR_X = 1430
GLOBAL_ENTITY_CLASSES = frozenset({"light_environment", "emp_info_params", "emp_info_map_overview"})
COLORS = {
    "background": (13, 18, 25),
    "panel": (22, 29, 39),
    "text": (235, 241, 247),
    "muted": (160, 174, 188),
    "grid": (77, 88, 101),
    "border": (120, 134, 149),
    "planned": (46, 222, 213),
    "candidate": (255, 184, 42),
    "bypass": (49, 206, 129),
    "be": (245, 160, 63),
    "nf": (84, 157, 255),
    "commander": (255, 112, 106),
    "refinery": (182, 138, 255),
    "resource": (112, 231, 151),
    "prop": (248, 248, 255),
    "global": (219, 111, 245),
    "unknown": (205, 211, 219),
}


@dataclass(frozen=True)
class PointEntity:
    classname: str
    targetname: str
    origin_hu: tuple[float, float, float]


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _font(size: int) -> ImageFont.ImageFont:
    candidates = (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def parse_vmf_point_entities(text: str) -> tuple[PointEntity, ...]:
    """Return point entities with finite 3D origins from the existing VMF parser."""

    document = parse_vmf_text(text)
    records: list[PointEntity] = []
    for block in document.blocks:
        if block.name.casefold() != "entity":
            continue
        properties: dict[str, str] = {}
        for entry in block.entries:
            if isinstance(entry, RawVMFProperty):
                properties[entry.key.casefold()] = entry.value
        classname = properties.get("classname")
        origin = properties.get("origin")
        if not classname or origin is None:
            continue
        try:
            coordinates = tuple(float(part) for part in origin.split())
        except ValueError as error:
            raise ValueError(f"VMF entity {classname!r} has an invalid origin {origin!r}") from error
        if len(coordinates) != 3 or not all(math.isfinite(value) for value in coordinates):
            raise ValueError(f"VMF entity {classname!r} origin must contain three finite coordinates")
        records.append(PointEntity(classname, properties.get("targetname", ""), coordinates))
    return tuple(records)


def world_to_image(
    transform: MinimapTransform,
    x_hu: float,
    y_hu: float,
    *,
    panel_origin: tuple[int, int] = MAP_ORIGIN,
) -> tuple[float, float]:
    """Apply the P9 world-to-pixel transform and then its image-panel offset."""

    pixel = transform.world_to_pixel(x_hu, y_hu)
    return pixel.x + panel_origin[0], pixel.y + panel_origin[1]


def _pixel(transform: MinimapTransform, x_hu: float, y_hu: float) -> tuple[int, int]:
    x, y = world_to_image(transform, x_hu, y_hu)
    return int(round(x)), int(round(y))


def _entity_color(entity: PointEntity) -> tuple[int, int, int]:
    name = entity.classname.casefold()
    if "barracks" in name:
        return COLORS["nf"] if "_nf_" in name else COLORS["be"]
    if "refinery" in name:
        return COLORS["refinery"]
    if "commander" in name:
        return COLORS["commander"]
    if name == "emp_resource_point":
        return COLORS["resource"]
    if name == "emp_resource_point_prop":
        return COLORS["prop"]
    if name in GLOBAL_ENTITY_CLASSES:
        return COLORS["global"]
    return COLORS["unknown"]


def _entity_label(entity: PointEntity) -> str | None:
    name = entity.classname.casefold()
    target = entity.targetname
    if "barracks" in name:
        faction = "NF" if "_nf_" in name else "BE"
        return f"{faction} Barracks"
    if "refinery" in name:
        faction = "NF" if "_nf_" in name else "BE"
        return f"{faction} Refinery"
    if "commander" in name:
        return ("NF" if "nf" in name else "BE") + " Commander"
    if name == "emp_resource_point":
        return target.replace("tg_", "").replace("_", " ") or "Resource point"
    return None


def _polygon_pixels(
    transform: MinimapTransform,
    points: list[list[float]] | tuple[tuple[float, float], ...],
) -> list[tuple[int, int]]:
    return [_pixel(transform, float(point[0]), float(point[1])) for point in points]


def _draw_grid(draw: ImageDraw.ImageDraw, transform: MinimapTransform) -> None:
    half_width = transform.map_width_hu / 2.0
    half_height = transform.map_height_hu / 2.0
    x_values = [-half_width, -half_width / 2.0, 0.0, half_width / 2.0, half_width]
    y_values = [-half_height, -half_height / 2.0, 0.0, half_height / 2.0, half_height]
    left, top = MAP_ORIGIN
    right, bottom = left + MAP_SIZE[0] - 1, top + MAP_SIZE[1] - 1
    for x_hu in x_values:
        x, _ = world_to_image(transform, x_hu, 0.0)
        draw.line((round(x), top, round(x), bottom), fill=COLORS["grid"], width=1)
    for y_hu in y_values:
        _, y = world_to_image(transform, 0.0, y_hu)
        draw.line((left, round(y), right, round(y)), fill=COLORS["grid"], width=1)


SCENERY_ENTITY_CLASSES = frozenset({
    "prop_static",
    "infodecal",
    "info_overlay",
    "env_sprite",
    "light_spot",
    "env_soundscape",
    "sky_camera",
    "env_fog_controller",
    "env_sun",
    "env_tonemap_controller",
    "shadow_control",
    "logic_auto",
})


def _entity_draw_priority(entity: PointEntity) -> int:
    """Layer order so scenery/decals never paint over primary gameplay markers."""

    name = entity.classname.casefold()
    if (
        "barracks" in name
        or "refinery" in name
        or "commander" in name
        or "vehiclefactory" in name
        or name == "emp_resource_point"
    ):
        return 2
    if name == "emp_resource_point_prop":
        return 1
    return 0


def _draw_entity(
    draw: ImageDraw.ImageDraw,
    transform: MinimapTransform,
    entity: PointEntity,
    font: ImageFont.ImageFont,
) -> dict[str, Any]:
    x, y = _pixel(transform, entity.origin_hu[0], entity.origin_hu[1])
    color = _entity_color(entity)
    classname = entity.classname.casefold()
    radius = 8
    left, top = MAP_ORIGIN
    right, bottom = left + MAP_SIZE[0] - 1, top + MAP_SIZE[1] - 1
    in_map_panel = left <= x <= right and top <= y <= bottom
    in_skybox_chamber = entity.origin_hu[2] < -4096.0
    if "barracks" in classname:
        draw.rectangle((x - 8, y - 8, x + 8, y + 8), fill=color, outline=COLORS["text"], width=2)
    elif "refinery" in classname:
        draw.polygon(((x, y - 9), (x + 9, y), (x, y + 9), (x - 9, y)), fill=color, outline=COLORS["text"])
    elif "commander" in classname:
        draw.polygon(((x, y - 10), (x + 9, y + 7), (x - 9, y + 7)), fill=color, outline=COLORS["text"])
    elif classname == "emp_resource_point_prop":
        draw.polygon(((x, y - 8), (x + 8, y), (x, y + 8), (x - 8, y)), outline=color, width=2)
    elif classname == "emp_resource_point":
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=COLORS["text"], width=2)
    elif classname in GLOBAL_ENTITY_CLASSES:
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color, outline=COLORS["text"], width=1)
    elif classname in SCENERY_ENTITY_CLASSES:
        if in_map_panel and not in_skybox_chamber and classname == "prop_static":
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
    else:
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color, outline=COLORS["text"], width=1)

    label = _entity_label(entity)
    if label:
        label_x = x + 11
        label_y = y - 18
        draw.text((label_x, label_y), label, font=font, fill=COLORS["text"], stroke_width=2, stroke_fill=COLORS["background"])
    return {
        "classname": entity.classname,
        "targetname": entity.targetname,
        "origin_hu": list(entity.origin_hu),
        "image_px": [x, y],
        "marker_rgb": list(color),
        "marker_kind": (
            "square_building" if "barracks" in classname else
            "diamond_building" if "refinery" in classname else
            "triangle_commander" if "commander" in classname else
            "circle_resource" if classname == "emp_resource_point" else
            "outlined_resource_prop" if classname == "emp_resource_point_prop" else
            "global_or_point_entity"
        ),
    }


def _draw_sidebar(
    image: Image.Image,
    *,
    counts: Counter[str],
    navigation_node_count: int,
    navigation_edge_count: int,
    bypass_clearance_hu: float,
) -> None:
    draw = ImageDraw.Draw(image)
    title = _font(22)
    body = _font(16)
    small = _font(14)
    x = SIDEBAR_X
    draw.rounded_rectangle((x, 144, 1772, 910), radius=12, fill=COLORS["panel"], outline=(58, 70, 84), width=2)
    draw.text((x + 20, 164), "MAP LAYERS", font=title, fill=COLORS["text"])

    sections = [
        ("EXISTING / GENERATED", [
            (COLORS["text"], "Heightfield + layout from P9"),
            (COLORS["be"], "BE entity origins from VMF"),
            (COLORS["nf"], "NF entity origins from VMF"),
            (COLORS["resource"], "Resource point entities"),
        ]),
        ("PLANNED / STATIC", [
            (COLORS["planned"], f"Navigation intent: {navigation_node_count} nodes / {navigation_edge_count} links"),
            (COLORS["candidate"], "Radar candidate; legality unverified"),
            (COLORS["bypass"], f"Open-space clearance: {bypass_clearance_hu:g} HU"),
        ]),
    ]
    y = 210
    for heading, rows in sections:
        draw.text((x + 20, y), heading, font=body, fill=COLORS["muted"])
        y += 30
        for color, text in rows:
            draw.rounded_rectangle((x + 22, y + 2, x + 40, y + 16), radius=3, fill=color)
            draw.text((x + 50, y), text, font=small, fill=COLORS["text"])
            y += 27
        y += 10

    draw.text((x + 20, y), "VMF POINT ENTITY INVENTORY", font=body, fill=COLORS["muted"])
    y += 30
    inventory_lines = (
        f"BE/NF Barracks: {counts.get('emp_building_imp_barracks', 0)} / {counts.get('emp_building_nf_barracks', 0)}",
        f"BE/NF Refineries: {counts.get('emp_building_imp_refinery', 0)} / {counts.get('emp_building_nf_refinery', 0)}",
        f"BE/NF Commanders: {counts.get('emp_imp_commander', 0)} / {counts.get('emp_nf_commander', 0)}",
        f"Resource points / props: {counts.get('emp_resource_point', 0)} / {counts.get('emp_resource_point_prop', 0)}",
    )
    for line in inventory_lines:
        draw.text((x + 22, y), line, font=small, fill=COLORS["text"])
        y += 23
    global_count = sum(counts.get(name, 0) for name in GLOBAL_ENTITY_CLASSES)
    draw.text((x + 22, y), f"Global entities at/near origin: {global_count}", font=small, fill=COLORS["text"])
    y += 32
    draw.line((x + 20, y, 1748, y), fill=(58, 70, 84), width=1)
    y += 16
    draw.text((x + 20, y), "EVIDENCE LABELS", font=body, fill=COLORS["muted"])
    y += 28
    notes = (
        "The cyan line is the scenario's computed static",
        "navigation-intent graph. It is not native .nav area",
        "geometry and does not show observed bot movement.",
        "",
        "Green bands show static open space outside the",
        "candidate polygon. Traversal is unverified.",
        "",
        "VMF symbols mark entity origins, not full model or",
        "building footprints. Radar placement legality is",
        "not established by this offline probe.",
    )
    for line in notes:
        draw.text((x + 20, y), line, font=small, fill=COLORS["text"] if line else COLORS["muted"])
        y += 21


def _atomic_write_bytes(path: Path, content: bytes, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite existing output: {path}")
        atomic_replace(temporary_path, path)
    finally:
        safe_unlink(temporary_path, ignore_errors=True)


def create_visual_probe(
    bundle_dir: str | os.PathLike[str],
    *,
    output_dir: str | os.PathLike[str] | None = None,
    overwrite: bool = False,
) -> tuple[Path, Path, dict[str, Any]]:
    """Create ``qa_overview.png`` and ``qa_overview.json`` from a QA bundle."""

    bundle = Path(bundle_dir).resolve()
    output = Path(output_dir).resolve() if output_dir is not None else bundle
    project_paths = sorted(bundle.glob("*.tgv2.json"))
    if len(project_paths) != 1:
        raise ValueError(f"expected exactly one generated .tgv2.json project in {bundle}")
    state = load_project(project_paths[0])
    map_name = state.map_name
    manifest_path = bundle / f"{map_name}.scenario.json"
    vmf_path = bundle / "mapsource" / f"{map_name}.vmf"
    intent_path = bundle / f"{map_name}.navigation-intent.json"
    nav_path = bundle / f"{map_name}.nav"
    bsp_path = bundle / "compile" / f"{map_name}.bsp"
    for required in (manifest_path, vmf_path, intent_path, nav_path, bsp_path):
        if not required.is_file():
            raise FileNotFoundError(f"required generated QA-map input is missing: {required}")
    if state.terrain_result is None:
        raise ValueError("the saved project has no committed terrain result; probe will not regenerate terrain")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    navigation = json.loads(intent_path.read_text(encoding="utf-8"))
    if manifest.get("map_name") != map_name or navigation.get("map") != map_name:
        raise ValueError("project, scenario manifest, and navigation-intent map identities do not match")
    expected_artifacts = manifest.get("generated_artifacts", {})
    expected_bsp_hash = expected_artifacts.get("bsp_sha256")
    expected_nav_hash = expected_artifacts.get("native_nav_sha256")
    if expected_bsp_hash and _hash(bsp_path) != expected_bsp_hash:
        raise ValueError("compiled BSP hash does not match the scenario manifest")
    if expected_nav_hash and _hash(nav_path) != expected_nav_hash:
        raise ValueError("native NAV hash does not match the scenario manifest")
    if expected_artifacts.get("native_nav_matches_bsp_sha256") and expected_artifacts["native_nav_matches_bsp_sha256"] != _hash(bsp_path):
        raise ValueError("scenario manifest does not associate the saved NAV with this BSP")

    vmf_entities = parse_vmf_point_entities(vmf_path.read_text(encoding="utf-8-sig"))
    counts = Counter(entity.classname for entity in vmf_entities)
    terrain = render_minimap(
        state,
        state.terrain_result,
        MinimapSettings(output_width_px=MAP_SIZE[0], output_height_px=MAP_SIZE[1]),
    )
    transform = terrain.transform
    canvas = Image.new("RGB", CANVAS_SIZE, COLORS["background"])
    canvas.paste(Image.fromarray(terrain.image, mode="RGB"), MAP_ORIGIN)
    draw = ImageDraw.Draw(canvas)
    _draw_grid(draw, transform)

    candidate = manifest["candidate_building_region"]
    polygon = candidate["coordinates_hu"]
    candidate_x = [float(point[0]) for point in polygon]
    candidate_y = [float(point[1]) for point in polygon]
    half_width = state.map_width_hu / 2.0
    half_height = state.map_height_hu / 2.0
    clearance = manifest.get("static_validation", {}).get("exterior_bypass_geometry", {})
    bypass_clearance = float(clearance.get("minimum_clearance_hu", 0.0))
    bypass_status = clearance.get("status") == "PASS" and bypass_clearance > 0

    translucent = Image.new("RGBA", CANVAS_SIZE, (0, 0, 0, 0))
    tint = ImageDraw.Draw(translucent)
    if bypass_status:
        min_x, max_x = min(candidate_x), max(candidate_x)
        north = ((min_x, max(candidate_y)), (max_x, max(candidate_y)), (max_x, half_height), (min_x, half_height))
        south = ((min_x, -half_height), (max_x, -half_height), (max_x, min(candidate_y)), (min_x, min(candidate_y)))
        tint.polygon(_polygon_pixels(transform, north), fill=(*COLORS["bypass"], 46))
        tint.polygon(_polygon_pixels(transform, south), fill=(*COLORS["bypass"], 46))
    tint.polygon(_polygon_pixels(transform, polygon), fill=(*COLORS["candidate"], 78))
    canvas = Image.alpha_composite(canvas.convert("RGBA"), translucent).convert("RGB")
    draw = ImageDraw.Draw(canvas)

    navigation_nodes = {
        int(node["id"]): node
        for node in navigation.get("nodes", [])
        if node.get("kind") == "route"
        and node.get("source") == f"route:{manifest.get('intended_navigation_objective', {}).get('route_id')}"
    }
    route_edges = []
    for edge in navigation.get("edges", []):
        start, end = int(edge["from"]), int(edge["to"])
        if start in navigation_nodes and end in navigation_nodes and start < end:
            route_edges.append((start, end))
    for start, end in route_edges:
        first = navigation_nodes[start]["position"]
        second = navigation_nodes[end]["position"]
        p1 = _pixel(transform, float(first[0]), float(first[1]))
        p2 = _pixel(transform, float(second[0]), float(second[1]))
        draw.line((p1, p2), fill=(8, 47, 56), width=7)
        draw.line((p1, p2), fill=COLORS["planned"], width=3)
    for node in navigation_nodes.values():
        position = node["position"]
        x, y = _pixel(transform, float(position[0]), float(position[1]))
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=COLORS["planned"], outline=(6, 40, 48), width=1)

    draw.polygon(_polygon_pixels(transform, polygon), outline=COLORS["candidate"], width=3)
    candidate_center = (sum(candidate_x) / len(candidate_x), sum(candidate_y) / len(candidate_y))
    center_px = _pixel(transform, *candidate_center)
    draw.rounded_rectangle((center_px[0] - 112, center_px[1] - 31, center_px[0] + 112, center_px[1] + 31), radius=6, fill=(20, 24, 30), outline=COLORS["candidate"], width=2)
    heading_font = _font(15)
    draw.text((center_px[0], center_px[1] - 14), "RADAR CANDIDATE", font=heading_font, fill=COLORS["candidate"], anchor="mm")
    draw.text((center_px[0], center_px[1] + 8), "LEGALITY UNVERIFIED", font=_font(12), fill=COLORS["text"], anchor="mm")

    entity_metadata = []
    # Draw scenery/decals first, then resource prop outlines, and primary gameplay entities
    # last on top so building and resource markers remain visible at their exact VMF origins.
    ordered_entities = sorted(vmf_entities, key=_entity_draw_priority)
    global_entities = []
    for entity in ordered_entities:
        if entity.classname.casefold() in GLOBAL_ENTITY_CLASSES:
            global_entities.append(entity)
            continue
        entity_metadata.append(_draw_entity(draw, transform, entity, _font(12)))
    if global_entities:
        for entity in global_entities:
            entity_metadata.append({
                "classname": entity.classname,
                "targetname": entity.targetname,
                "origin_hu": list(entity.origin_hu),
                "image_px": list(_pixel(transform, entity.origin_hu[0], entity.origin_hu[1])),
                "marker_rgb": list(COLORS["global"]),
                "marker_kind": "inventory_only_global_at_projected_position",
                "visual_note": "listed in the entity inventory; the projected point coincides with the central candidate callout",
            })

    draw = ImageDraw.Draw(canvas)
    left, top = MAP_ORIGIN
    right, bottom = left + MAP_SIZE[0] - 1, top + MAP_SIZE[1] - 1
    draw.rectangle((left, top, right, bottom), outline=COLORS["border"], width=2)
    axis_font = _font(12)
    for x_hu in (-half_width, -half_width / 2.0, 0.0, half_width / 2.0, half_width):
        x, _ = world_to_image(transform, x_hu, 0.0)
        draw.line((round(x), bottom - 4, round(x), bottom + 5), fill=COLORS["text"], width=1)
        label = f"{int(x_hu):+d} HU"
        draw.text((round(x), bottom + 8), label, font=axis_font, fill=COLORS["muted"], anchor="mt")
    for y_hu in (-half_height, -half_height / 2.0, 0.0, half_height / 2.0, half_height):
        _, y = world_to_image(transform, 0.0, y_hu)
        draw.line((left - 4, round(y), left + 5, round(y)), fill=COLORS["text"], width=1)
        draw.text((left - 10, round(y)), f"{int(y_hu):+d}", font=axis_font, fill=COLORS["muted"], anchor="rm")

    title_font = _font(27)
    subtitle_font = _font(15)
    draw.text((72, 34), "OFFLINE QA MAP PROBE", font=title_font, fill=COLORS["text"])
    draw.text((72, 78), f"{map_name}  |  {state.map_width_hu:g} x {state.map_height_hu:g} HU  |  north-up", font=subtitle_font, fill=COLORS["muted"])
    draw.text((72, 110), "Map data and scenario overlays are static; no game, client, compile, or NAV generation was run.", font=subtitle_font, fill=COLORS["muted"])
    draw.polygon(((right - 34, top + 30), (right - 23, top + 54), (right - 45, top + 54)), fill=COLORS["text"])
    draw.text((right - 34, top + 13), "N", font=_font(15), fill=COLORS["text"], anchor="mm")

    entity_counts = Counter(entity.classname for entity in vmf_entities)
    _draw_sidebar(
        canvas,
        counts=entity_counts,
        navigation_node_count=len(navigation_nodes),
        navigation_edge_count=len(route_edges),
        bypass_clearance_hu=bypass_clearance if bypass_status else 0.0,
    )
    # Reopen a fresh draw handle after the sidebar helper modified the same image.
    rendered = canvas

    png_path = output / "qa_overview.png"
    json_path = output / "qa_overview.json"
    if not overwrite and (png_path.exists() or json_path.exists()):
        existing = png_path if png_path.exists() else json_path
        raise FileExistsError(f"refusing to overwrite existing output: {existing}")
    output.mkdir(parents=True, exist_ok=True)
    image_buffer = io.BytesIO()
    rendered.save(image_buffer, format="PNG", optimize=False, compress_level=9)
    png_bytes = image_buffer.getvalue()

    check_targets = (
        ("BE Barracks", "tg_be_barracks"),
        ("NF Barracks", "tg_nf_barracks"),
        ("BE resource point", "tg_be_resource_02"),
    )
    alignment_checks = []
    for label, targetname in check_targets:
        entity = next((item for item in vmf_entities if item.targetname == targetname), None)
        if entity is None:
            raise ValueError(f"coordinate verification entity is missing from VMF: {targetname}")
        x, y = _pixel(transform, entity.origin_hu[0], entity.origin_hu[1])
        expected_color = _entity_color(entity)
        actual_color = rendered.getpixel((x, y))
        alignment_checks.append({
            "label": label,
            "targetname": entity.targetname,
            "world_hu": list(entity.origin_hu[:2]),
            "image_px_continuous": [round(value, 4) for value in world_to_image(transform, *entity.origin_hu[:2])],
            "sample_px": [x, y],
            "expected_center_rgb": list(expected_color),
            "rendered_center_rgb": list(actual_color),
            "matches_rendered_entity_marker": actual_color == expected_color,
        })
    if not all(item["matches_rendered_entity_marker"] for item in alignment_checks):
        raise ValueError("one or more projected VMF entity coordinates do not match rendered marker pixels")

    ppu = transform.pixels_per_hu
    viewport = transform.viewport
    world_x_formula = (
        f"x_image = {MAP_ORIGIN[0]} + {viewport.left_px:g} + "
        f"(x_hu + {state.map_width_hu:g} / 2) * {ppu:.12g}"
    )
    world_y_formula = (
        f"y_image = {MAP_ORIGIN[1]} + {viewport.top_px:g} + "
        f"({state.map_height_hu:g} / 2 - y_hu) * {ppu:.12g}"
    )
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "map_identity": {
            "map_name": map_name,
            "scenario_type": manifest.get("scenario_type"),
            "seed": state.seed,
            "project_schema_version": state.schema_version,
            "project_file": project_paths[0].name,
            "vmf_file": str(vmf_path.relative_to(bundle)),
            "bsp_file": str(bsp_path.relative_to(bundle)),
            "native_nav_file": nav_path.name,
            "bsp_sha256": _hash(bsp_path),
            "native_nav_sha256": _hash(nav_path),
            "vmf_sha256": _hash(vmf_path),
            "scenario_manifest_sha256": _hash(manifest_path),
        },
        "image": {
            "file": png_path.name,
            "width_px": CANVAS_SIZE[0],
            "height_px": CANVAS_SIZE[1],
            "map_panel_origin_px": list(MAP_ORIGIN),
            "map_panel_size_px": list(MAP_SIZE),
            "sha256": hashlib.sha256(png_bytes).hexdigest(),
        },
        "world_to_image_transform": {
            "reused": "core.minimap.MinimapTransform / P9 renderer (D-016)",
            "world_origin": "map center (0, 0); +X east/right, +Y north/up",
            "image_origin": "top-left; +X right, +Y down",
            "map_width_hu": state.map_width_hu,
            "map_height_hu": state.map_height_hu,
            "pixels_per_hu": ppu,
            "panel_origin_px": list(MAP_ORIGIN),
            "viewport": {
                "left_px": viewport.left_px,
                "top_px": viewport.top_px,
                "right_px": viewport.right_px,
                "bottom_px": viewport.bottom_px,
            },
            "x_formula": world_x_formula,
            "y_formula": world_y_formula,
            "sample_coordinate_rule": "marker centers use round(world_to_image(...))",
        },
        "coordinate_alignment_checks": alignment_checks,
        "overlay_layers": {
            "terrain": {
                "source": "stored ProjectState.terrain_result rendered by core.minimap.render_minimap",
                "style": state.terrain_settings.style.value,
                "heightfield_grid": [state.terrain_result.heightfield.grid_width, state.terrain_result.heightfield.grid_height],
                "height_range_hu": [float(np.min(state.terrain_result.heightfield.values)), float(np.max(state.terrain_result.heightfield.values))],
                "vmf_brush_geometry_rendered": False,
                "note": "The background is the existing generated V2 terrain overview, not a BSP surface reconstruction.",
            },
            "layout_route": {
                "source": "ProjectState route rendered by the P9 minimap renderer",
                "route_ids": [route.route_id for route in state.routes],
                "label": "layout intent; not observed bot movement",
            },
            "vmf_entities": {
                "source": "read-only source.vmf raw parser and entity origin keyvalues",
                "point_entity_count": len(vmf_entities),
                "classname_counts": dict(sorted(entity_counts.items())),
                "marker_semantics": "entity origins only; not model or building footprints",
                "global_entities": {
                    "count": len(global_entities),
                    "listed_in_inventory": True,
                    "individual_marker_hidden": True,
                    "reason": "their projected world origin coincides with the central candidate callout",
                },
                "entities": entity_metadata,
            },
            "navigation_intent": {
                "source_file": intent_path.name,
                "source_sha256": _hash(intent_path),
                "kind": "simplified static navigation-intent graph; not native .nav area polygons",
                "route_id": manifest.get("intended_navigation_objective", {}).get("route_id"),
                "route_node_count": len(navigation_nodes),
                "route_edge_count_undirected": len(route_edges),
                "drawn_label": "PLANNED STATIC INTENT; NOT OBSERVED BOT MOVEMENT",
                "full_intent_node_count": len(navigation.get("nodes", [])),
                "full_intent_edge_count_directed": len(navigation.get("edges", [])),
            },
            "candidate_build_region": {
                "coordinates_hu": polygon,
                "required_building_type": manifest.get("required_building_type"),
                "required_faction": manifest.get("required_faction"),
                "native_legality": candidate.get("native_legality", "not_checked; native Empires placement is authoritative"),
                "label": "Radar candidate; legality unverified",
            },
            "exterior_bypass_space": {
                "source": "scenario manifest static exterior clearance",
                "north_clearance_hu": clearance.get("north_clearance_hu"),
                "south_clearance_hu": clearance.get("south_clearance_hu"),
                "minimum_clearance_hu": clearance.get("minimum_clearance_hu"),
                "native_traversal": clearance.get("native_traversal", "not_verified"),
                "visual_region": "north/south strips beside the candidate polygon within its X span",
            },
            "telemetry": {"status": "not_provided", "extension_point": "future optional overlay layer; no telemetry pipeline is implemented"},
        },
        "verification": {
            "inputs_read_only": True,
            "game_or_client_launched": False,
            "map_rebuilt": False,
            "nav_generated": False,
            "alignment_pass": all(item["matches_rendered_entity_marker"] for item in alignment_checks),
            "native_nav_areas_parsed": False,
        },
    }
    json_bytes = (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes(png_path, png_bytes, overwrite=overwrite)
    _atomic_write_bytes(json_path, json_bytes, overwrite=overwrite)
    try:
        with Image.open(png_path) as saved_image:
            saved_image.verify()
        with Image.open(png_path) as saved_image:
            if saved_image.size != CANVAS_SIZE:
                raise ValueError(f"saved image dimensions changed unexpectedly: {saved_image.size}")
            for check in alignment_checks:
                px = tuple(saved_image.getpixel(tuple(check["sample_px"])))
                if list(px) != check["rendered_center_rgb"]:
                    raise ValueError(f"saved PNG marker differs at {check['targetname']}")
    except OSError as error:
        raise ValueError(f"saved PNG cannot be reopened for validation: {error}") from error
    return png_path, json_path, metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="generated QA-map bundle directory")
    parser.add_argument("--output-dir", type=Path, help="directory for qa_overview.png and qa_overview.json; defaults to bundle")
    parser.add_argument("--overwrite", action="store_true", help="replace only the two named probe outputs")
    args = parser.parse_args(argv)
    png_path, json_path, metadata = create_visual_probe(args.bundle, output_dir=args.output_dir, overwrite=args.overwrite)
    print(json.dumps({
        "status": "PASS",
        "png": str(png_path),
        "json": str(json_path),
        "coordinate_alignment_checks": metadata["coordinate_alignment_checks"],
        "nav_overlay": metadata["overlay_layers"]["navigation_intent"]["kind"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
