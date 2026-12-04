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

import os
from pathlib import Path
import tempfile

from .errors import CompileRequestError

DETAIL_VBSP_NAME = "detail_tg.vbsp"
# %detailtype names referenced by generated grass/valley blend materials.
DETAIL_TYPE_NAMES = ("grass02c", "tropicvendetta_grass01", "auto_grass_profile")
# VBSP places area * density * 1e-6 samples per face and aborts at 64K props; 150 targets dense
# lush meadow grass & wildflowers (~50K on Canyon, ~60K on wide 28672 x 20480 Coast) safely below 65,535.
DETAIL_DENSITY = 150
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


def grass_block(name: str) -> str:
    meadow_models = _format_detail_models(DETAIL_MEADOW_MODELS)
    edge_models = _format_detail_models(DETAIL_EDGE_MODELS)
    # VBSP picks the group by displacement alpha (utils/vbsp/detailobjects.cpp): 0 = first blend texture
    # (grass), 1 = second (rock/dirt).  Dense multi-species grass & herbs at alpha 0.0, feathering
    # through shorter roadside scrub & small stones at alpha 0.30, cleanly zero at alpha >= 0.50.
    return (
        f'\t{name}\n\t{{\n\t\t"density" "{DETAIL_DENSITY}.0"\n'
        f'\t\tGroup1\n\t\t{{\n\t\t\t"alpha" "0.0"\n{meadow_models}\t\t}}\n'
        f'\t\tGroup2\n\t\t{{\n\t\t\t"alpha" "0.30"\n{edge_models}\t\t}}\n'
        f'\t\tGroup3\n\t\t{{\n\t\t\t"alpha" "0.5"\n\t\t}}\n\t}}\n'
    )


def mesa_scrub_block(name: str = MESA_SCRUB_DETAIL_TYPE) -> str:
    """Sparse dry tufts on flat Mesa desert floors (alpha 0.0), cleanly zero on roads/cliffs (alpha >= 0.30)."""

    scrub_models = _format_detail_models(DETAIL_MESA_SCRUB_MODELS)
    return (
        f'\t{name}\n\t{{\n\t\t"density" "{MESA_SCRUB_DENSITY}.0"\n'
        f'\t\tGroup1\n\t\t{{\n\t\t\t"alpha" "0.0"\n{scrub_models}\t\t}}\n'
        f'\t\tGroup2\n\t\t{{\n\t\t\t"alpha" "0.30"\n\t\t}}\n\t}}\n'
    )


def build_detail_vbsp(base_text: str) -> str:
    """Base table plus our blocks, inserted before the final closing brace."""

    end = base_text.rstrip().rfind("}")
    if end < 0:
        raise CompileRequestError("detail_vbsp_invalid", "detail.vbsp has no closing brace")
    blocks = "".join(grass_block(name) for name in DETAIL_TYPE_NAMES) + mesa_scrub_block(MESA_SCRUB_DETAIL_TYPE)
    return base_text[:end] + "\n" + blocks + base_text[end:]


def install_detail_vbsp(game_path: Path) -> Path | None:
    """Write ``detail_tg.vbsp`` next to the game's ``detail.vbsp``; return its path.

    Returns ``None`` when the game directory has no ``detail.vbsp`` (VBSP itself then reports the
    missing file and places no detail props); an unreadable or unwritable file is an error.
    """

    base = game_path / "detail.vbsp"
    if not base.exists():
        return None
    try:
        base_text = base.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        raise CompileRequestError("detail_vbsp_unreadable", f"cannot read {base}: {error}") from error
    content = build_detail_vbsp(base_text)
    target = game_path / DETAIL_VBSP_NAME
    try:
        if target.is_file() and target.read_text(encoding="utf-8", errors="replace") == content:
            return target
        descriptor, temporary = tempfile.mkstemp(prefix=f".{DETAIL_VBSP_NAME}.", dir=game_path)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        os.replace(temporary, target)
    except OSError as error:
        raise CompileRequestError("detail_vbsp_write_failed", f"cannot write {target}: {error}") from error
    return target
