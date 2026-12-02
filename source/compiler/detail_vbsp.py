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
# %detailtype of the two terrain blends in use; neither name is in the game's detail.vbsp.
DETAIL_TYPE_NAMES = ("grass02c", "tropicvendetta_grass01")
# VBSP places area * density * 1e-6 samples per face and aborts at 64K props; this value targets about
# half of that on the 28672 x 20480 HU example.
DETAIL_DENSITY = 95
DETAIL_SPRITE_SIZE_HU = (40, 20)
# Top-left corners of four 64 x 64 tufts in the 512 px sheet, the ones emp_dmz_b1 places.
DETAIL_SPRITE_CORNERS = ((16, 16), (336, 16), (416, 96), (256, 176))


def grass_block(name: str) -> str:
    width, height = DETAIL_SPRITE_SIZE_HU
    models = "".join(
        f'\t\t\tModel{number}\n\t\t\t{{\n\t\t\t\t"sprite" "{x} {y} 64 64 512"\n'
        f'\t\t\t\t"spritesize" "0.5 0.0 {width} {height}"\n\t\t\t\t"spriterandomscale" "0.2"\n'
        f'\t\t\t\t"amount" "0.25"\n\t\t\t\t"detailOrientation" "2"\n\t\t\t}}\n'
        for number, (x, y) in enumerate(DETAIL_SPRITE_CORNERS, start=1)
    )
    # VBSP picks the group by displacement alpha (utils/vbsp/detailobjects.cpp): 0 = first blend texture
    # (grass), 1 = second (rock).  Full density on grass, thinning out to nothing half way into the blend.
    return (
        f'\t{name}\n\t{{\n\t\t"density" "{DETAIL_DENSITY}.0"\n'
        f'\t\tGroup1\n\t\t{{\n\t\t\t"alpha" "0.0"\n{models}\t\t}}\n'
        f'\t\tGroup2\n\t\t{{\n\t\t\t"alpha" "0.5"\n\t\t}}\n\t}}\n'
    )


def build_detail_vbsp(base_text: str) -> str:
    """Base table plus our block, inserted before the final closing brace."""

    end = base_text.rstrip().rfind("}")
    if end < 0:
        raise CompileRequestError("detail_vbsp_invalid", "detail.vbsp has no closing brace")
    return base_text[:end] + "\n" + "".join(grass_block(name) for name in DETAIL_TYPE_NAMES) + base_text[end:]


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
