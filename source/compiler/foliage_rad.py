"""Auto-generated VRAD ``.rad`` file enabling alpha-tested foliage shadows (``-textureshadows``).

Source's ``vrad.exe -textureshadows`` ONLY traces alpha-tested texture shadows for models
explicitly declared with ``forcetextureshadow <model_rel_path>`` in ``lights.rad`` or an extra
``-lights <file>.rad`` table.  Empires' stock ``lights.rad`` only lists two legacy HL2 trees
(``tree_deciduous_01a/02a.mdl``), leaving every Empires conifer, broadleaf tree, bush, and fern
casting harsh solid leaf-card polygon shadows under ``-StaticPropPolys``.

This module deterministically writes ``mapire_foliage.rad`` inside the game directory listing
every foliage static prop in the audited catalog (plus optional extra models) so VRAD produces
dappled, natural foliage shadows matching ``gm_fork``'s ``fork.rad`` workflow.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Iterable

from .errors import CompileRequestError
from .fs_utils import atomic_replace, safe_unlink

FOLIAGE_RAD_NAME = "mapire_foliage.rad"


def _normalize_rad_model_path(model_path: str) -> str | None:
    """Normalize a Source model path to VRAD's ``models/``-relative POSIX form."""

    cleaned = model_path.strip().replace("\\", "/").lstrip("/")
    if not cleaned:
        return None
    if cleaned.lower().startswith("models/"):
        cleaned = cleaned[len("models/") :]
    if not cleaned.lower().endswith(".mdl"):
        return None
    return cleaned


def catalog_foliage_model_paths() -> tuple[str, ...]:
    """Return every foliage and 3D-skybox tree model path from Mapire's audited catalogs."""

    from ..prop_catalog import ECOLOGY_PROP_MODELS, ECOLOGY_TREE_CLUSTER_MODELS, FOLIAGE_KINDS
    from ..skybox_3d import SKYBOX_CARD_MODELS, SKYBOX_TREE_MODELS

    found: set[str] = set()
    for table in ECOLOGY_PROP_MODELS.values():
        for kind_id, entries in table.items():
            if kind_id in FOLIAGE_KINDS or kind_id == "tree_cluster":
                for entry in entries:
                    rel = _normalize_rad_model_path(entry.model)
                    if rel:
                        found.add(rel)
    for entries in ECOLOGY_TREE_CLUSTER_MODELS.values():
        for entry in entries:
            rel = _normalize_rad_model_path(entry.model)
            if rel:
                found.add(rel)
    for model in (*SKYBOX_TREE_MODELS, *SKYBOX_CARD_MODELS):
        rel = _normalize_rad_model_path(model)
        if rel:
            found.add(rel)
    return tuple(sorted(found, key=str.lower))


def foliage_rad_model_paths(extra_models: Iterable[str] = ()) -> tuple[str, ...]:
    """Return sorted, deduplicated ``models/``-relative foliage paths for VRAD ``forcetextureshadow``."""

    seen_lower: dict[str, str] = {}
    for path in catalog_foliage_model_paths():
        seen_lower.setdefault(path.lower(), path)
    for raw in extra_models:
        rel = _normalize_rad_model_path(raw)
        if rel:
            seen_lower.setdefault(rel.lower(), rel)
    return tuple(seen_lower[key] for key in sorted(seen_lower))


def build_foliage_rad_text(extra_models: Iterable[str] = ()) -> str:
    """Build deterministic UTF-8 ``.rad`` content with one ``forcetextureshadow`` directive per foliage model.

    Source Engine VRAD's ``ReadLightFile`` does not support ``//`` comments (they trigger
    ``unknown light specifier type``), so only bare ``forcetextureshadow`` directives are emitted.
    """

    lines = [f"forcetextureshadow {rel_path}" for rel_path in foliage_rad_model_paths(extra_models)]
    return "\n".join(lines) + "\n"


def install_foliage_rad(
    game_path: Path,
    *,
    extra_models: Iterable[str] = (),
) -> Path:
    """Atomically write ``<game_path>/mapire_foliage.rad`` if missing or changed."""

    root = Path(game_path)
    target = root / FOLIAGE_RAD_NAME
    content = build_foliage_rad_text(extra_models)
    try:
        if target.is_file() and target.read_text(encoding="utf-8", errors="replace") == content:
            return target
        root.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=f".{FOLIAGE_RAD_NAME}.", dir=root)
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
        raise CompileRequestError("foliage_rad_write_failed", f"cannot write {target}: {error}") from error
    return target


__all__ = [
    "FOLIAGE_RAD_NAME",
    "build_foliage_rad_text",
    "catalog_foliage_model_paths",
    "foliage_rad_model_paths",
    "install_foliage_rad",
]
