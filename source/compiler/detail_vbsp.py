"""Detail-object table for the default terrain material (D-110, D-125).

``common/terrain/blend_grass01a_rock01a`` declares ``%detailtype "grass02c"``, a name neither
Empires' ``detail.vbsp`` nor any official map defines, so VBSP warns and places no grass.  The
installed ``detail_tg.vbsp`` is the game's own ``detail.vbsp`` plus our ``grass02c`` block: wide,
low tufts in four variants like ``emp_dmz_b1`` (46275 detail props, sprites 40 x 20 HU, measured from
its BSP), drawn from the sprite sheet that ships with the game (dmz uses its own darker sheet, which is
download content and not shipped).  Detail props are baked into the BSP, so only the compile needs the
file.  The write is one new file in the game directory (never an overwrite of game files) and is skipped
when it is already up to date.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import tempfile

from .errors import CompileRequestError
from .fs_utils import atomic_replace, safe_unlink
from ..skybox_detailsprites import SKYBOX_TREES_DETAIL_TYPE, SKYBOX_TREE_SPRITE_SLOTS

DETAIL_VBSP_NAME = "detail_tg.vbsp"
LEGACY_DETAIL_VBSP_NAMES: tuple[str, ...] = (
    "auto_detail.vbsp",
    "materials/vmf_generator_assets/auto_detail.vbsp",
)
_SUPPORTED_DETAIL_VBSP_LOOKUP: dict[str, str] = {
    DETAIL_VBSP_NAME.casefold(): DETAIL_VBSP_NAME,
    **{name.casefold(): name for name in LEGACY_DETAIL_VBSP_NAMES},
}
_DETAILVBSP_KV_RE = re.compile(r'"detailvbsp"\s+"([^"]+)"', re.IGNORECASE)
# %detailtype names referenced by generated grass/valley blend materials.
DETAIL_TYPE_NAMES = ("grass02c", "tropicvendetta_grass01", "auto_grass_profile")
# VBSP places area * density * 1e-6 samples per face and aborts at 65,535 props (64K max!).
# 120 targets lush meadow grass & wildflowers while leaving generous headroom on standard maps;
# larger grass expanses (and 3D-skybox forest slopes) are scaled down to stay under budget.
DETAIL_DENSITY = 120
DETAIL_PROP_SAFE_BUDGET = 48_000
SKYBOX_TREES_DENSITY = 1400
DETAIL_SPRITE_SIZE_HU = (48, 24)
# Verified sprite entries on the official Empires 1024x1024 detail/detailsprites sheet (512px ref):
# (x, y, w_px, h_px, world_w_hu, world_h_hu, rand_scale, amount, orientation)
# Covers lush multi-tone meadow grass tufts, tall field blades, and subtle wildflower clumps.
DETAIL_MEADOW_MODELS: tuple[tuple[int, int, int, int, int, int, float, float, int], ...] = (
    (16, 16, 64, 64, 52, 26, 0.30, 0.20, 2),   # broad olive meadow grass tuft A
    (96, 16, 64, 64, 54, 28, 0.28, 0.18, 2),   # warm sunlit meadow grass tuft B
    (336, 16, 64, 64, 48, 26, 0.28, 0.18, 2),  # bright spring green grass tuft C
    (16, 96, 64, 64, 46, 30, 0.26, 0.14, 2),   # tall lush field grass tuft D
    (416, 96, 64, 64, 46, 24, 0.26, 0.10, 2),  # fine golden-green grass tuft E
    (176, 176, 64, 64, 38, 36, 0.26, 0.08, 2), # crisp tall wild grass clump F
    (16, 176, 64, 64, 34, 32, 0.24, 0.07, 2),  # delicate white meadow wildflowers
    (96, 176, 64, 64, 32, 30, 0.24, 0.05, 2),  # subtle warm meadow wildflowers
)
# Sparse roadside & cliff-foot transition group (alpha 0.30) for soft organic grass feathering.
DETAIL_EDGE_MODELS: tuple[tuple[int, int, int, int, int, int, float, float, int], ...] = (
    (416, 96, 64, 64, 36, 18, 0.25, 0.26, 2),  # shorter golden grass edge tuft
    (96, 16, 64, 64, 32, 16, 0.24, 0.18, 2),   # worn roadside grass tuft
    (256, 176, 64, 64, 26, 16, 0.22, 0.14, 2), # low hardy cliff-foot tuft
)
# Sparse dry desert scrub/tuft profile for Mesa pebble floors (no lush green meadow grass or wildflowers).
MESA_SCRUB_DETAIL_TYPE = "auto_mesa_scrub"
MESA_SCRUB_DENSITY = 45
DETAIL_MESA_SCRUB_MODELS: tuple[tuple[int, int, int, int, int, int, float, float, int], ...] = (
    (416, 96, 64, 64, 34, 18, 0.25, 0.35, 2),   # dry golden scrub tuft
    (256, 176, 64, 64, 26, 16, 0.22, 0.25, 2),  # low hardy desert cliff-foot tuft
)
# Keep legacy 4-corner tuple exported for backwards compatibility.
DETAIL_SPRITE_CORNERS = ((16, 16), (336, 16), (416, 96), (256, 176))


def _format_detail_models(
    specs: tuple[tuple[int, int, int, int, int, int, float, float, int], ...],
) -> str:
    return "".join(
        f'\t\t\tModel{number}\n\t\t\t{{\n'
        f'\t\t\t\t"sprite" "{x} {y} {sw} {sh} 512"\n'
        f'\t\t\t\t"spritesize" "0.5 0.0 {ww} {wh}"\n'
        f'\t\t\t\t"spriterandomscale" "{rscale:.2f}"\n'
        f'\t\t\t\t"amount" "{amount:.2f}"\n'
        f'\t\t\t\t"detailOrientation" "{orient}"\n'
        f'\t\t\t}}\n'
        for number, (x, y, sw, sh, ww, wh, rscale, amount, orient) in enumerate(specs, start=1)
    )


_PLANE_RE = re.compile(
    r'"plane"\s+"\(\s*([^\s)]+)\s+([^\s)]+)\s+([^\s)]+)\s*\)\s*'
    r'\(\s*([^\s)]+)\s+([^\s)]+)\s+([^\s)]+)\s*\)\s*'
    r'\(\s*([^\s)]+)\s+([^\s)]+)\s+([^\s)]+)\s*\)"'
)
_MATERIAL_RE = re.compile(r'"material"\s+"([^"]+)"')
_FLAGS_RE = re.compile(r'"flags"\s+"(-?\d+)"')
_ROW_RE = re.compile(r'"row\d+"\s+"([^"]*)"')
_GRASS_GROUP1_WEIGHT = sum(spec[7] for spec in DETAIL_MEADOW_MODELS)
_GRASS_GROUP2_WEIGHT = sum(spec[7] for spec in DETAIL_EDGE_MODELS)
_MESA_GROUP1_WEIGHT = sum(spec[7] for spec in DETAIL_MESA_SCRUB_MODELS)
_SKYBOX_TREE_GROUP1_WEIGHT = sum(spec[7] for spec in SKYBOX_TREE_SPRITE_SLOTS)
_SKYBOX_TREE_GROUP2_WEIGHT = _SKYBOX_TREE_GROUP1_WEIGHT * 0.45


def _quad_area_from_plane(plane_match: re.Match[str]) -> float:
    """Return the exact rectangle area from any three distinct corner points of a brush face."""

    coords = [float(plane_match.group(idx)) for idx in range(1, 10)]
    v1x, v1y, v1z = coords[3] - coords[0], coords[4] - coords[1], coords[5] - coords[2]
    v2x, v2y, v2z = coords[6] - coords[0], coords[7] - coords[1], coords[8] - coords[2]
    cx = v1y * v2z - v1z * v2y
    cy = v1z * v2x - v1x * v2z
    cz = v1x * v2y - v1y * v2x
    return math.sqrt(cx * cx + cy * cy + cz * cz)


def _detail_weight_from_alphas(alpha_values: list[float], *, is_mesa: bool) -> float:
    """Estimate VBSP's emitted-sprite fraction from displacement vertex alphas (0..255).

    Matches VBSP's nearest-group alpha selection (``detailobjects.cpp``):
    - Grass profiles: Group1 at 0.0 (``alpha < 0.15``), Group2 at 0.30 (``0.15 <= alpha < 0.40``),
      Group3 empty at 0.50 (``alpha >= 0.40``).
    - Mesa scrub profile: Group1 at 0.0 (``alpha < 0.15``), Group2 empty at 0.30 (``alpha >= 0.15``).
    """

    if not alpha_values:
        return _MESA_GROUP1_WEIGHT if is_mesa else _GRASS_GROUP1_WEIGHT
    total = 0.0
    if is_mesa:
        for raw in alpha_values:
            a = raw / 255.0
            if a < 0.15:
                total += _MESA_GROUP1_WEIGHT
    else:
        for raw in alpha_values:
            a = raw / 255.0
            if a < 0.15:
                total += _GRASS_GROUP1_WEIGHT
            elif a < 0.40:
                total += _GRASS_GROUP2_WEIGHT
    return total / len(alpha_values)


def _skybox_tree_weight_from_alphas(alpha_values: list[float]) -> float:
    """Estimate VBSP's emitted-sprite fraction for ``tg_skybox_trees`` on 3D-skybox slopes."""

    if not alpha_values:
        return _SKYBOX_TREE_GROUP1_WEIGHT
    total = 0.0
    for raw in alpha_values:
        a = raw / 255.0
        if a < 0.175:
            total += _SKYBOX_TREE_GROUP1_WEIGHT
        elif a < 0.475:
            total += _SKYBOX_TREE_GROUP2_WEIGHT
    return total / len(alpha_values)


def is_nodetail_material(material_name: str) -> bool:
    """Return True when *material_name* is a ``%detailtype``-free outer-rim mountain material."""

    norm = material_name.strip().replace("\\", "/").lower()
    return norm.endswith("_nodetail") or "_nodetail/" in norm


def estimate_vmf_detail_props(
    vmf_text: str,
    *,
    grass_density: float = DETAIL_DENSITY,
    mesa_density: float = MESA_SCRUB_DENSITY,
    skybox_tree_density: float = SKYBOX_TREES_DENSITY,
) -> float:
    """Estimate total detail sprites VBSP will emit across playable AND 3D-skybox displacements."""

    if not vmf_text or "dispinfo" not in vmf_text:
        return 0.0

    expected = 0.0
    pos = 0
    text_len = len(vmf_text)
    while True:
        disp_idx = vmf_text.find("dispinfo", pos)
        if disp_idx < 0:
            break
        # Locate enclosing `side` block header before `dispinfo`.
        side_idx = vmf_text.rfind("\tside", max(0, disp_idx - 2048), disp_idx)
        if side_idx < 0:
            side_idx = vmf_text.rfind("side", max(0, disp_idx - 2048), disp_idx)
        header = vmf_text[max(0, side_idx) : disp_idx] if side_idx >= 0 else vmf_text[max(0, disp_idx - 1024) : disp_idx]

        # Find end of the `dispinfo` block by brace depth.
        brace_open = vmf_text.find("{", disp_idx)
        if brace_open < 0:
            break
        depth = 1
        scan = brace_open + 1
        while scan < text_len and depth > 0:
            ch = vmf_text[scan]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            scan += 1
        disp_block = vmf_text[brace_open:scan]
        pos = scan

        mat_match = _MATERIAL_RE.search(header)
        if mat_match is None:
            continue
        mat_lower = mat_match.group(1).strip().lower()
        if mat_lower.startswith("tools/") or "water" in mat_lower or is_nodetail_material(mat_lower):
            continue

        is_skybox_forest = "skybox3d_forest" in mat_lower
        if "skybox" in mat_lower and not is_skybox_forest:
            continue

        flags_match = _FLAGS_RE.search(disp_block[:512])
        if not is_skybox_forest and flags_match is not None and (int(flags_match.group(1)) & 14) == 14:
            continue

        plane_match = _PLANE_RE.search(header)
        if plane_match is None:
            continue
        area = _quad_area_from_plane(plane_match)
        if area <= 0.0:
            continue

        alpha_values: list[float] = []
        alphas_idx = disp_block.find("alphas")
        if alphas_idx >= 0:
            a_open = disp_block.find("{", alphas_idx)
            a_close = disp_block.find("}", a_open + 1) if a_open >= 0 else -1
            if a_open >= 0 and a_close > a_open:
                for row_match in _ROW_RE.finditer(disp_block[a_open:a_close]):
                    for token in row_match.group(1).split():
                        try:
                            alpha_values.append(float(token))
                        except ValueError:
                            continue

        if is_skybox_forest:
            weight = _skybox_tree_weight_from_alphas(alpha_values)
            expected += area * weight * float(skybox_tree_density) * 1e-6
        else:
            is_mesa = "mesa" in mat_lower
            weight = _detail_weight_from_alphas(alpha_values, is_mesa=is_mesa)
            density = float(mesa_density if is_mesa else grass_density)
            expected += area * weight * density * 1e-6

    return expected


def compute_detail_density_scale(
    vmf_text: str | None,
    *,
    budget: int = DETAIL_PROP_SAFE_BUDGET,
    grass_density: float = DETAIL_DENSITY,
    mesa_density: float = MESA_SCRUB_DENSITY,
) -> float:
    """Return a multiplier in ``(0, 1]`` keeping estimated detail sprites within ``budget``."""

    if not vmf_text or budget <= 0:
        return 1.0
    estimated = estimate_vmf_detail_props(
        vmf_text,
        grass_density=grass_density,
        mesa_density=mesa_density,
    )
    if estimated <= float(budget):
        return 1.0
    return max(0.01, min(1.0, float(budget) / estimated))


def _format_density(base_density: float, density_scale: float) -> str:
    scaled = float(base_density) * float(density_scale)
    if density_scale < 1.0:
        # Floor to 0.1 so rounding never pushes expected sprites back over budget.
        scaled = max(1.0, math.floor(scaled * 10.0) / 10.0)
    return f"{scaled:.1f}"


def grass_block(name: str, *, density_scale: float = 1.0) -> str:
    meadow_models = _format_detail_models(DETAIL_MEADOW_MODELS)
    edge_models = _format_detail_models(DETAIL_EDGE_MODELS)
    density_str = _format_density(DETAIL_DENSITY, density_scale)
    # VBSP picks the group by displacement alpha (utils/vbsp/detailobjects.cpp): 0 = first blend texture
    # (grass), 1 = second (rock/dirt).  Dense multi-species grass & herbs at alpha 0.0, feathering
    # through shorter roadside scrub & small stones at alpha 0.30, cleanly zero at alpha >= 0.50.
    return (
        f'\t{name}\n\t{{\n\t\t"density" "{density_str}"\n'
        f'\t\tGroup1\n\t\t{{\n\t\t\t"alpha" "0.0"\n{meadow_models}\t\t}}\n'
        f'\t\tGroup2\n\t\t{{\n\t\t\t"alpha" "0.30"\n{edge_models}\t\t}}\n'
        f'\t\tGroup3\n\t\t{{\n\t\t\t"alpha" "0.5"\n\t\t}}\n\t}}\n'
    )


def mesa_scrub_block(name: str = MESA_SCRUB_DETAIL_TYPE, *, density_scale: float = 1.0) -> str:
    """Sparse dry tufts on flat Mesa desert floors (alpha 0.0), cleanly zero on roads/cliffs (alpha >= 0.30)."""

    scrub_models = _format_detail_models(DETAIL_MESA_SCRUB_MODELS)
    density_str = _format_density(MESA_SCRUB_DENSITY, density_scale)
    return (
        f'\t{name}\n\t{{\n\t\t"density" "{density_str}"\n'
        f'\t\tGroup1\n\t\t{{\n\t\t\t"alpha" "0.0"\n{scrub_models}\t\t}}\n'
        f'\t\tGroup2\n\t\t{{\n\t\t\t"alpha" "0.30"\n\t\t}}\n\t}}\n'
    )


def _format_skybox_tree_models(amount_scale: float = 1.0) -> str:
    return "".join(
        f'\t\t\tModel{number}\n\t\t\t{{\n'
        f'\t\t\t\t"sprite" "{x} {y} {sw} {sh} 512"\n'
        f'\t\t\t\t"spritesize" "0.5 0.08 {ww} {wh}"\n'
        f'\t\t\t\t"spriterandomscale" "{rscale:.2f}"\n'
        f'\t\t\t\t"detailOrientation" "2"\n'
        f'\t\t\t\t"amount" "{amount * amount_scale:.3f}"\n'
        f'\t\t\t\t"upright" "1"\n'
        f'\t\t\t\t"minangle" "0"\n'
        f'\t\t\t\t"maxangle" "45"\n'
        f'\t\t\t}}\n'
        for number, (x, y, sw, sh, ww, wh, rscale, amount) in enumerate(SKYBOX_TREE_SPRITE_SLOTS, start=1)
    )


def skybox_trees_block(name: str = SKYBOX_TREES_DETAIL_TYPE, *, density_scale: float = 1.0) -> str:
    """1:16 conifer silhouettes across forested 3D-skybox mountain slopes (``gm_fork`` technique)."""

    dense_models = _format_skybox_tree_models(1.0)
    timberline_models = _format_skybox_tree_models(0.45)
    density_str = _format_density(SKYBOX_TREES_DENSITY, density_scale)
    return (
        f'\t{name}\n\t{{\n\t\t"density" "{density_str}"\n'
        f'\t\tGroup1\n\t\t{{\n\t\t\t"alpha" "0.0"\n{dense_models}\t\t}}\n'
        f'\t\tGroup2\n\t\t{{\n\t\t\t"alpha" "0.35"\n{timberline_models}\t\t}}\n'
        f'\t\tGroup3\n\t\t{{\n\t\t\t"alpha" "0.60"\n\t\t}}\n\t}}\n'
    )


def build_detail_vbsp(base_text: str, *, density_scale: float = 1.0) -> str:
    """Base table plus our blocks, inserted before the final closing brace."""

    end = base_text.rstrip().rfind("}")
    if end < 0:
        raise CompileRequestError("detail_vbsp_invalid", "detail.vbsp has no closing brace")
    scale = max(0.01, min(1.0, float(density_scale)))
    blocks = (
        "".join(grass_block(name, density_scale=scale) for name in DETAIL_TYPE_NAMES)
        + mesa_scrub_block(MESA_SCRUB_DETAIL_TYPE, density_scale=scale)
        + skybox_trees_block(SKYBOX_TREES_DETAIL_TYPE, density_scale=scale)
    )
    return base_text[:end] + "\n" + blocks + base_text[end:]


def build_standalone_detail_vbsp(*, density_scale: float = 1.0) -> str:
    """Build a standalone detail table defining Mapire's managed grass, scrub, and skybox profiles."""

    return build_detail_vbsp("detail\n{\n}\n", density_scale=density_scale)


def _validate_target_relative_path(raw: str | Path) -> Path:
    raw_text = os.fspath(raw).strip()
    if not raw_text:
        raise CompileRequestError("detail_vbsp_invalid_path", "detail.vbsp target path must not be empty")
    normalized = raw_text.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise CompileRequestError(
            "detail_vbsp_invalid_path",
            f"detail.vbsp target path must be relative to game_path: {raw_text!r}",
        )
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise CompileRequestError(
            "detail_vbsp_invalid_path",
            f"detail.vbsp target path must stay inside game_path: {raw_text!r}",
        )
    return Path(*parts)


def extract_worldspawn_detailvbsp(vmf_text: str) -> str | None:
    """Return the normalized ``worldspawn`` ``detailvbsp`` value from the VMF header, if present."""

    if not vmf_text:
        return None
    head = vmf_text[:16384]
    match = _DETAILVBSP_KV_RE.search(head)
    if match is None:
        return None
    cleaned = match.group(1).strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned or None


def resolve_requested_detail_vbsp(vmf_text: str) -> str | None:
    """Return the canonical game-relative detail table path when the VMF requests a managed table.

    Recognizes both modern ``detail_tg.vbsp`` and legacy ``auto_detail.vbsp`` /
    ``materials/vmf_generator_assets/auto_detail.vbsp`` references so older VMFs stage and
    embed detail profiles through ``source.compiler`` without static repository duplicates.
    """

    requested = extract_worldspawn_detailvbsp(vmf_text)
    if not requested:
        return None
    return _SUPPORTED_DETAIL_VBSP_LOOKUP.get(requested.casefold())


def install_detail_vbsp(
    game_path: Path,
    *,
    vmf_text: str | None = None,
    density_scale: float | None = None,
    budget: int = DETAIL_PROP_SAFE_BUDGET,
    target_relative_path: str | Path = DETAIL_VBSP_NAME,
) -> Path | None:
    """Write ``detail_tg.vbsp`` (or a legacy ``auto_detail.vbsp`` path) inside ``game_path``.

    When ``vmf_text`` is provided, estimates the map's playable detail-sprite count and
    proportionally scales down ``density`` whenever it would exceed ``budget`` (default 48,000),
    preventing VBSP's 64K detail-prop abort on maps with large flat grass expanses.

    For the default ``detail_tg.vbsp`` target, returns ``None`` when ``game_path`` has no
    ``detail.vbsp`` (VBSP itself then reports the missing file and places no detail props).
    For legacy ``auto_detail.vbsp`` targets, merges ``detail.vbsp`` when present or writes a
    standalone managed table otherwise.  Never modifies the game's ``detail.vbsp``.
    """

    rel_path = _validate_target_relative_path(target_relative_path)
    is_legacy_auto = rel_path.as_posix().casefold() in {name.casefold() for name in LEGACY_DETAIL_VBSP_NAMES}
    base = game_path / "detail.vbsp"
    resolved_scale = (
        float(density_scale)
        if density_scale is not None
        else compute_detail_density_scale(vmf_text, budget=budget)
    )
    if base.exists():
        try:
            base_text = base.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            raise CompileRequestError("detail_vbsp_unreadable", f"cannot read {base}: {error}") from error
        content = build_detail_vbsp(base_text, density_scale=resolved_scale)
    elif is_legacy_auto:
        content = build_standalone_detail_vbsp(density_scale=resolved_scale)
    else:
        return None
    target = game_path / rel_path
    try:
        if target.is_file() and target.read_text(encoding="utf-8", errors="replace") == content:
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
        temporary_path = Path(temporary)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(content)
            atomic_replace(temporary_path, target)
            temporary_path = None
        finally:
            if temporary_path is not None:
                safe_unlink(temporary_path, ignore_errors=True)
    except OSError as error:
        raise CompileRequestError("detail_vbsp_write_failed", f"cannot write {target}: {error}") from error
    return target
