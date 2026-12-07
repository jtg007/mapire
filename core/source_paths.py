"""Canonical cross-platform Source Engine / VPK relative asset path normalizers.

Centralizes Windows ``\\`` vs. Source/VPK ``/`` slash normalization, repeated-slash
collapsing, leading/trailing separator trimming, prefix/extension stripping, and
case handling so ``core/``, ``source/``, and ``ui/`` share identical rules.
"""

from __future__ import annotations

import re

_MULTI_SLASH_RE = re.compile(r"/+")


def normalize_source_relpath(path: str, *, lowercase: bool = True) -> str:
    """Normalize a Source/VPK relative path to clean POSIX forward-slash form."""

    cleaned = str(path).strip().replace("\\", "/")
    cleaned = _MULTI_SLASH_RE.sub("/", cleaned).strip("/")
    return cleaned.lower() if lowercase else cleaned


def normalize_material_name(name: str, *, extra_extensions: tuple[str, ...] = ()) -> str:
    """Canonical lowercase Source material name without leading ``materials/`` or ``.vmt``."""

    cleaned = normalize_source_relpath(name, lowercase=True)
    if cleaned.startswith("materials/"):
        cleaned = cleaned[len("materials/") :].lstrip("/")
    for ext in (".vmt", *extra_extensions):
        ext_l = ext.lower()
        if ext_l and cleaned.endswith(ext_l):
            cleaned = cleaned[: -len(ext_l)].rstrip("/")
            break
    return cleaned


def normalize_texture_name(name: str) -> str:
    """Canonical lowercase Source texture reference without leading ``materials/`` or ``.vtf``/``.vmt``."""

    return normalize_material_name(name, extra_extensions=(".vtf",))


def normalize_model_path(
    model_path: str,
    *,
    ensure_mdl_suffix: bool = False,
    strip_models_prefix: bool = False,
    require_mdl_suffix: bool = False,
    lowercase: bool = True,
) -> str:
    """Normalize a Source StudioMDL path across Windows/Linux separators and prefix/suffix rules."""

    cleaned = normalize_source_relpath(model_path, lowercase=lowercase)
    if not cleaned:
        return ""
    if strip_models_prefix and cleaned.lower().startswith("models/"):
        cleaned = cleaned[len("models/") :].lstrip("/")
    if not cleaned:
        return ""
    has_mdl = cleaned.lower().endswith(".mdl")
    if ensure_mdl_suffix and not has_mdl:
        cleaned = f"{cleaned}.mdl"
        has_mdl = True
    if require_mdl_suffix and not has_mdl:
        return ""
    return cleaned


__all__ = [
    "normalize_material_name",
    "normalize_model_path",
    "normalize_source_relpath",
    "normalize_texture_name",
]
