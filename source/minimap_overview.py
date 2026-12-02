"""Deterministic Empires overview assets for one candidate map.

Empires shows an ingame minimap from three deployed files: a ``.vtf``
image (VTF 7.2, BGR888, 1024x1024) plus ``.vmt`` under
``materials/maps/``, and a ``resource/maps/<map>.txt`` descriptor mapping
image pixels to world bounds.  This module renders all three from core
truth (HeightField, road mask, layout points) without new dependencies.

D-133, measured on the official ``materials/maps/emp_bush.vtf`` (decoded and
compared with its navmesh): the first stored row is the *north* edge, so the
image is written north-up without flipping (V1 flipped the rows).  Official
descriptors use square bounds; so do these (side = the longer map side, the
map centred), so the picture is never stretched.  The ingame orientation is
still confirmed by a manual look, not claimed here.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from core.terrain.heightfield import HeightField

OVERVIEW_SIZE_PX = 1024


@dataclass(frozen=True)
class OverviewPoint:
    kind: str  # "be_base" | "nf_base" | "resource"
    x_hu: float
    y_hu: float


def overview_side_hu(world_width_hu: float, world_height_hu: float) -> float:
    """Side of the square world area the overview shows (the longer map side)."""

    return float(max(world_width_hu, world_height_hu))


def _world_samples(field: HeightField, size_px: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World x, y of every pixel centre (row 0 = north) and whether it lies inside the map."""

    side = overview_side_hu(field.world_width_hu, field.world_height_hu)
    centres = (np.arange(size_px) + 0.5) / size_px * side - side / 2.0
    xs, ys = np.meshgrid(centres, -centres)
    inside = (np.abs(xs) <= field.world_width_hu / 2.0) & (np.abs(ys) <= field.world_height_hu / 2.0)
    return xs, ys, inside


def _sample_grid(values: np.ndarray, field: HeightField, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    rows, cols = values.shape
    gx = np.clip((xs + field.world_width_hu / 2.0) / field.world_width_hu * (cols - 1), 0.0, cols - 1.0)
    gy = np.clip((ys + field.world_height_hu / 2.0) / field.world_height_hu * (rows - 1), 0.0, rows - 1.0)
    x0 = np.minimum(np.floor(gx).astype(int), max(cols - 2, 0))
    y0 = np.minimum(np.floor(gy).astype(int), max(rows - 2, 0))
    x1, y1 = np.minimum(x0 + 1, cols - 1), np.minimum(y0 + 1, rows - 1)
    tx, ty = gx - x0, gy - y0
    top = values[y0, x0] * (1.0 - tx) + values[y0, x1] * tx
    bottom = values[y1, x0] * (1.0 - tx) + values[y1, x1] * tx
    return top * (1.0 - ty) + bottom * ty


def world_to_pixel(field: HeightField, x_hu: float, y_hu: float, size_px: int) -> tuple[float, float]:
    side = overview_side_hu(field.world_width_hu, field.world_height_hu)
    return (x_hu + side / 2.0) / side * size_px, (side / 2.0 - y_hu) / side * size_px


def render_overview_image(
    field: HeightField,
    road_mask: np.ndarray | None,
    points: tuple[OverviewPoint, ...] = (),
    *,
    size_px: int = OVERVIEW_SIZE_PX,
    tracks: tuple[tuple[tuple[float, float], ...], ...] = (),
    track_width_hu: float = 0.0,
) -> Image.Image:
    """Render a north-up overview of the square world area: height grayscale, roads tinted, tracks, markers.

    ``road_mask`` is sampled on the height-field grid (row 0 = south, like the height field).
    """

    values = np.asarray(field.values, dtype=np.float64)
    relief = float(values.max() - values.min())
    xs, ys, inside = _world_samples(field, size_px)
    normalized = (_sample_grid(values, field, xs, ys) - values.min()) / (relief if relief > 0 else 1.0)
    gray = np.clip(normalized, 0.0, 1.0) * 255.0
    pixels = np.repeat(gray[..., np.newaxis], 3, axis=2).astype(np.float32)
    if road_mask is not None:
        road = np.clip(_sample_grid(np.asarray(road_mask, dtype=np.float64), field, xs, ys), 0.0, 1.0) * 0.45
        road = road[..., np.newaxis].astype(np.float32)
        pixels = pixels * (1.0 - road) + np.array([150.0, 60.0, 30.0], dtype=np.float32) * road
    pixels[~inside] = 0.0
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image)
    side = overview_side_hu(field.world_width_hu, field.world_height_hu)
    track_px = max(2, int(round(track_width_hu / side * size_px)))
    for line in tracks:
        draw.line([world_to_pixel(field, x, y, size_px) for x, y in line], fill=(150, 110, 60), width=track_px)
    colors = {"be_base": (70, 140, 255), "nf_base": (255, 220, 60), "resource": (255, 255, 255)}
    for point in points:
        x_px, y_px = (int(v) for v in world_to_pixel(field, float(point.x_hu), float(point.y_hu), size_px))
        color = colors.get(point.kind, (255, 255, 255))
        radius = 10 if point.kind in ("be_base", "nf_base") else 6
        draw.ellipse([x_px - radius, y_px - radius, x_px + radius, y_px + radius], fill=color)
    return image


def write_vtf_72(image: Image.Image, path: Path) -> Path:
    """Write one 1024x1024 BGR888 VTF 7.2 file (row 0 = north)."""

    rgb = image.convert("RGB").resize((OVERVIEW_SIZE_PX, OVERVIEW_SIZE_PX), Image.LANCZOS)
    # First stored row = north edge, like the official overviews (D-133); no flip.
    bgr_data = np.array(rgb)[..., ::-1].tobytes()
    header = struct.pack(
        "<4s 2I I 2H I 2H 4s 3f 4s f I B i 2B H",
        b"VTF\0",
        7,
        2,
        80,
        OVERVIEW_SIZE_PX,
        OVERVIEW_SIZE_PX,
        0x0100 | 0x0200 | 0x2000,
        1,
        0,
        b"\0\0\0\0",
        0.0,
        0.0,
        0.0,
        b"\0\0\0\0",
        1.0,
        3,
        1,
        -1,
        0,
        0,
        1,
    )
    header += b"\0" * (80 - len(header))
    path.write_bytes(header + bgr_data)
    return path


def overview_vmt_text(map_name: str) -> str:
    """Return the UnlitGeneric overview material following deployed maps."""

    if not map_name or any(character in map_name for character in '"\r\n'):
        raise ValueError("map_name must be a non-empty VMT-safe string")
    return f'''"UnlitGeneric"
{{
    "$baseTexture" "maps/{map_name}"
    "$vertexcolor" 1
    "$vertexalpha" 1
    "$no_fullbright" 1
    "$ignorez" 1
    "%keywords" "empires"
}}'''


def overview_txt_text(
    map_name: str,
    map_width_hu: float,
    map_height_hu: float,
) -> str:
    """Return the ``resource/maps`` descriptor: square bounds around the map centre (D-133)."""

    side = overview_side_hu(map_width_hu, map_height_hu)

    def _number(value: float) -> str:
        number = float(value)
        return str(int(number)) if number.is_integer() else str(number)

    min_bounds_x = _number(-side / 2.0)
    min_bounds_y = _number(side / 2.0)
    max_bounds_x = _number(side / 2.0)
    max_bounds_y = _number(-side / 2.0)
    return f'''"{map_name}"
{{
\t"image"\t\t"maps/{map_name}"

\t"min_image_x"\t"0"
\t"min_image_y"\t"0"

\t"max_image_x"\t"1024"
\t"max_image_y"\t"1024"

\t"min_bounds_x"\t"{min_bounds_x}"
\t"min_bounds_y"\t"{min_bounds_y}"

\t"max_bounds_x"\t"{max_bounds_x}"
\t"max_bounds_y"\t"{max_bounds_y}"

\t"sector_width"\t"512"
\t"sector_height"\t"512"

\t"min_zoom"\t"1"
\t"max_zoom"\t"0.25"

\t"nf_description" "V2 generated Classic candidate."
\t"nf_objective" "Build refineries to gain resources and destroy the enemy command vehicle."
\t"imp_description" "V2 generated Classic candidate."
\t"imp_objective" "Build refineries to gain resources and destroy the enemy command vehicle."
}}
'''


def write_overview_assets(state, field: HeightField, map_name: str, game_dir: Path) -> tuple[Path, Path, Path]:
    """Write ``materials/maps/<map>.vtf/.vmt`` and ``resource/maps/<map>.txt`` below ``game_dir``.

    The picture shows the drawn tracks (``core.track_geometry``), bases and resources of ``state``.
    """

    from core.track_geometry import track_polylines

    points = [OverviewPoint(kind, base.x, base.y) for kind, base in (("be_base", state.be_base), ("nf_base", state.nf_base)) if base is not None]
    points += [OverviewPoint("resource", item.x, item.y) for item in state.resources]
    width = float(state.terrain_settings.route_track_width_hu) or 384.0
    image = render_overview_image(field, None, tuple(points), tracks=track_polylines(state), track_width_hu=width * 2.0)
    material_dir = Path(game_dir) / "materials" / "maps"
    resource_dir = Path(game_dir) / "resource" / "maps"
    material_dir.mkdir(parents=True, exist_ok=True)
    resource_dir.mkdir(parents=True, exist_ok=True)
    vtf = write_vtf_72(image, material_dir / f"{map_name}.vtf")
    vmt = material_dir / f"{map_name}.vmt"
    vmt.write_text(overview_vmt_text(map_name) + "\n", encoding="utf-8", newline="\n")
    txt = resource_dir / f"{map_name}.txt"
    txt.write_text(overview_txt_text(map_name, state.map_width_hu, state.map_height_hu), encoding="utf-8", newline="\n")
    return vtf, vmt, txt


__all__ = [
    "OVERVIEW_SIZE_PX",
    "overview_side_hu",
    "write_overview_assets",
    "OverviewPoint",
    "overview_txt_text",
    "overview_vmt_text",
    "render_overview_image",
    "write_vtf_72",
]
