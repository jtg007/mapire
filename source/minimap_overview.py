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

import os
import re
import shutil
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from core.terrain.heightfield import HeightField

OVERVIEW_SIZE_PX = 1024
OVERVIEW_PADDING_RGB = (14, 16, 18)
_UNSAFE_MAP_CHARS = re.compile(r"[^a-z0-9_]+")


def sanitize_map_name(raw_name: str) -> str:
    """Normalize a VMF/map stem into a Source-safe lowercase map name."""

    cleaned = _UNSAFE_MAP_CHARS.sub("_", str(raw_name).strip().lower()).strip("_")
    return cleaned or "mapire_map"


@dataclass(frozen=True)
class ClientDeployResult:
    """Files written into an Empires client game directory (``maps/``, ``materials/maps/``, ``resource/maps/``)."""

    map_name: str
    bsp_path: Path
    vtf_path: Path | None = None
    vmt_path: Path | None = None
    txt_path: Path | None = None

    @property
    def all_paths(self) -> tuple[Path, ...]:
        return tuple(p for p in (self.bsp_path, self.vtf_path, self.vmt_path, self.txt_path) if p is not None)


def _atomic_replace(src: Path, dst: Path) -> None:
    attempts = 6 if sys.platform == "win32" else 1
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= attempts:
                raise
            time.sleep(0.05 * (attempt + 1))


def _atomic_write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        _atomic_replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def _atomic_copy_file(source: Path, target: Path) -> Path:
    source_res = source.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.resolve() == source_res:
        return target
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out_stream, source.open("rb") as in_stream:
            shutil.copyfileobj(in_stream, out_stream, length=1024 * 1024)
        _atomic_replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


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
    return _atomic_write_bytes(path, header + bgr_data)


def render_appearance_overview_image(
    appearance_rgb: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    *,
    size_px: int = OVERVIEW_SIZE_PX,
) -> Image.Image:
    """Fit a north-up textured top-down appearance render into the square Empires overview frame.

    Matches the exact square world bounds written by :func:`overview_txt_text` so
    world coordinates map 1:1 to overview pixels without stretching.
    """

    rgb = np.asarray(appearance_rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("appearance_rgb must be an (H, W, 3) uint8 RGB array")
    src = Image.fromarray(rgb[:, :, :3], mode="RGB")
    side = overview_side_hu(world_width_hu, world_height_hu)
    target_w = max(1, min(size_px, int(round(float(world_width_hu) / side * size_px))))
    target_h = max(1, min(size_px, int(round(float(world_height_hu) / side * size_px))))
    resized = src.resize((target_w, target_h), Image.LANCZOS)
    canvas = Image.new("RGB", (size_px, size_px), OVERVIEW_PADDING_RGB)
    left = (size_px - target_w) // 2
    top = (size_px - target_h) // 2
    canvas.paste(resized, (left, top))
    return canvas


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

\t"sector_width"\t"256"
\t"sector_height"\t"256"

\t"min_zoom"\t"1"
\t"max_zoom"\t"0.25"

\t"nf_description" "Generated with Mapire."
\t"nf_objective" "Build refineries to gain resources and destroy the enemy command vehicle."
\t"imp_description" "Generated with Mapire."
\t"imp_objective" "Build refineries to gain resources and destroy the enemy command vehicle."
}}
'''


def _try_render_appearance_image(
    state,
    terrain,
    texture_game_dir: Path | None,
    profile=None,
) -> np.ndarray | None:
    if terrain is None or texture_game_dir is None:
        return None
    from .game_paths import is_empires_game_dir

    if not is_empires_game_dir(texture_game_dir):
        return None
    try:
        from .skybox_assets import gui_starter_profile
        from .terrain_appearance import AppearanceError, game_texture_source, render_terrain_appearance

        resolved_profile = profile if profile is not None else gui_starter_profile(state)
        rendered = render_terrain_appearance(
            state,
            terrain,
            game_texture_source(str(texture_game_dir)),
            resolved_profile,
            longest_side_px=OVERVIEW_SIZE_PX,
        )
        return rendered.rgb
    except (AppearanceError, OSError, ValueError):
        return None


def write_overview_assets(
    state,
    field: HeightField,
    map_name: str,
    game_dir: Path,
    *,
    terrain=None,
    appearance_rgb: np.ndarray | None = None,
    texture_game_dir: Path | None = None,
    profile=None,
) -> tuple[Path, Path, Path]:
    """Write ``materials/maps/<map>.vtf/.vmt`` and ``resource/maps/<map>.txt`` below ``game_dir``.

    Uses ``appearance_rgb`` directly when provided (matching the Mapire top-down preview 1:1),
    otherwise renders the textured/shaded top-down appearance from ``texture_game_dir`` when
    Empires textures are available, falling back cleanly to the heightmap/tracks renderer.
    """

    rgb = appearance_rgb
    if rgb is None:
        rgb = _try_render_appearance_image(state, terrain, texture_game_dir, profile=profile)
    if rgb is not None:
        image = render_appearance_overview_image(rgb, field.world_width_hu, field.world_height_hu)
    else:
        from core.track_geometry import track_polylines

        points = [OverviewPoint(kind, base.x, base.y) for kind, base in (("be_base", state.be_base), ("nf_base", state.nf_base)) if base is not None]
        points += [OverviewPoint("resource", item.x, item.y) for item in state.resources]
        width = float(state.terrain_settings.route_track_width_hu) or 384.0
        image = render_overview_image(field, None, tuple(points), tracks=track_polylines(state), track_width_hu=width * 2.0)
    root = Path(game_dir)
    material_dir = root / "materials" / "maps"
    resource_dir = root / "resource" / "maps"
    material_dir.mkdir(parents=True, exist_ok=True)
    resource_dir.mkdir(parents=True, exist_ok=True)
    vtf = write_vtf_72(image, material_dir / f"{map_name}.vtf")
    vmt = _atomic_write_bytes(
        material_dir / f"{map_name}.vmt",
        (overview_vmt_text(map_name) + "\n").encode("utf-8"),
    )
    txt = _atomic_write_bytes(
        resource_dir / f"{map_name}.txt",
        overview_txt_text(map_name, state.map_width_hu, state.map_height_hu).encode("utf-8"),
    )
    return vtf, vmt, txt


def deploy_client_map_bundle(
    bsp_path: Path,
    game_dir: Path,
    map_name: str,
    *,
    overview_source_root: Path | None = None,
) -> ClientDeployResult:
    """Copy a compiled BSP and its minimap overview files into Empires' client folders.

    Places:
    - ``<game_dir>/maps/<map_name>.bsp``
    - ``<game_dir>/materials/maps/<map_name>.vtf``
    - ``<game_dir>/materials/maps/<map_name>.vmt``
    - ``<game_dir>/resource/maps/<map_name>.txt``
    """

    clean_name = sanitize_map_name(map_name)
    root = Path(game_dir)
    deployed_bsp = _atomic_copy_file(Path(bsp_path), root / "maps" / f"{clean_name}.bsp")
    vtf_out: Path | None = None
    vmt_out: Path | None = None
    txt_out: Path | None = None
    if overview_source_root is not None:
        src_root = Path(overview_source_root)
        rel_targets = (
            ("vtf", Path("materials") / "maps" / f"{clean_name}.vtf"),
            ("vmt", Path("materials") / "maps" / f"{clean_name}.vmt"),
            ("txt", Path("resource") / "maps" / f"{clean_name}.txt"),
        )
        copied: dict[str, Path] = {}
        for key, rel in rel_targets:
            src_file = src_root / rel
            if src_file.is_file():
                copied[key] = _atomic_copy_file(src_file, root / rel)
        vtf_out = copied.get("vtf")
        vmt_out = copied.get("vmt")
        txt_out = copied.get("txt")
    return ClientDeployResult(
        map_name=clean_name,
        bsp_path=deployed_bsp,
        vtf_path=vtf_out,
        vmt_path=vmt_out,
        txt_path=txt_out,
    )


__all__ = [
    "ClientDeployResult",
    "OVERVIEW_PADDING_RGB",
    "OVERVIEW_SIZE_PX",
    "OverviewPoint",
    "deploy_client_map_bundle",
    "overview_side_hu",
    "overview_txt_text",
    "overview_vmt_text",
    "render_appearance_overview_image",
    "render_overview_image",
    "sanitize_map_name",
    "write_overview_assets",
    "write_vtf_72",
]
