"""Measure a compiled BSP against a configurable map-limit profile (D-098).

The generator should leave room for the mapper: detail props, brushes,
buildings and entities added later in Hammer consume the same BSP limits.
This module reads the lump directory of a compiled Source BSP (version 19-21)
and reports, per limited lump, the measured count, the limit and the share.

Limits are a profile, not verified Empires facts (AGENTS.md section 9).  The
default values are the ``MAX_MAP_*`` constants of the public Source SDK 2013
``bspfile.h``; whether the Empires engine build uses the same values is
UNCERTAIN.  A survey of 32 official Empires BSPs (D-098) is consistent with
dispinfo 2048, brushes 8192 and a 125-luxel displacement lightmap, but shows
lighting data up to 206 % of the SDK ``MAX_MAP_LIGHTING``; that limit is
therefore not part of the default profile.  ``generated_share_max`` is the portion of each limit the
generated map may use; the remainder is reserved for manual detail work.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import struct

BSP_IDENT = b"VBSP"
_HEADER_LUMPS = 64


@dataclass(frozen=True)
class LumpSpec:
    name: str
    index: int
    record_bytes: int  # 1 means the limit is in bytes


# Record sizes follow SDK 2013 bspfile.h (BSP version 20).
LUMP_SPECS: tuple[LumpSpec, ...] = (
    LumpSpec("planes", 1, 20),
    LumpSpec("texdata", 2, 32),
    LumpSpec("vertexes", 3, 12),
    LumpSpec("nodes", 5, 32),
    LumpSpec("texinfo", 6, 72),
    LumpSpec("faces", 7, 56),
    LumpSpec("lighting_bytes", 8, 1),
    LumpSpec("leafs", 10, 32),
    LumpSpec("edges", 12, 4),
    LumpSpec("surfedges", 13, 4),
    LumpSpec("models", 14, 48),
    LumpSpec("brushes", 18, 12),
    LumpSpec("brushsides", 19, 8),
    LumpSpec("dispinfo", 26, 176),
    LumpSpec("disp_verts", 33, 20),
    LumpSpec("disp_tris", 48, 2),
)


@dataclass(frozen=True)
class MapLimitProfile:
    """Named limit hypothesis plus the share the generator may consume."""

    name: str = "sdk2013_bspfile_h_uncertain_for_empires"
    generated_share_max: float = 0.5
    limits: dict[str, int] = field(
        default_factory=lambda: {
            "planes": 65536,
            "texdata": 2048,
            "vertexes": 65536,
            "nodes": 65536,
            "texinfo": 12288,
            "faces": 65536,
            "leafs": 65536,
            "edges": 256000,
            "surfedges": 512000,
            "models": 1024,
            "brushes": 8192,
            "brushsides": 65536,
            "dispinfo": 2048,
            "disp_verts": 2048 * 17 * 17,
            "disp_tris": 2048 * 16 * 16 * 2,
            "entities": 8192,
        }
    )

    def __post_init__(self) -> None:
        if not 0.0 < float(self.generated_share_max) <= 1.0:
            raise ValueError("generated_share_max must lie in (0, 1]")
        for key, value in self.limits.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"limit {key!r} must be a positive integer")


DEFAULT_MAP_LIMIT_PROFILE = MapLimitProfile()


@dataclass(frozen=True)
class LimitUsage:
    name: str
    used: int
    limit: int

    @property
    def share(self) -> float:
        return self.used / self.limit


@dataclass(frozen=True)
class MapLimitReport:
    profile_name: str
    generated_share_max: float
    usages: tuple[LimitUsage, ...]

    @property
    def over_limit(self) -> tuple[LimitUsage, ...]:
        return tuple(usage for usage in self.usages if usage.used > usage.limit)

    @property
    def over_headroom(self) -> tuple[LimitUsage, ...]:
        """Lumps where the generated map leaves less room than reserved."""

        return tuple(usage for usage in self.usages if usage.share > self.generated_share_max)

    @property
    def ok(self) -> bool:
        return not self.over_headroom

    def warnings(self) -> tuple[str, ...]:
        messages = []
        for usage in self.usages:
            if usage.used > usage.limit:
                messages.append(f"{usage.name}: {usage.used} exceeds the profile limit {usage.limit}")
            elif usage.share > self.generated_share_max:
                messages.append(
                    f"{usage.name}: {usage.used} of {usage.limit} ({usage.share:.0%}) leaves less than "
                    f"{1.0 - self.generated_share_max:.0%} for manual detail work"
                )
        return tuple(messages)


class BSPReadError(ValueError):
    """Raised for files that are not a readable Source BSP."""


def read_bsp_lump_lengths(path: str | Path) -> tuple[int, dict[int, bytes | int]]:
    """Return (version, {lump index: length}) and the raw entity lump at key -1."""

    data = Path(path).read_bytes()
    header_size = 8 + _HEADER_LUMPS * 16 + 4
    if len(data) < header_size or data[:4] != BSP_IDENT:
        raise BSPReadError(f"not a Source BSP: {path}")
    (version,) = struct.unpack_from("<i", data, 4)
    if version not in (19, 20, 21):
        raise BSPReadError(f"unsupported BSP version {version}: {path}")
    lengths: dict[int, bytes | int] = {}
    for index in range(_HEADER_LUMPS):
        offset, length, _lump_version, _fourcc = struct.unpack_from("<iiii", data, 8 + index * 16)
        if offset < 0 or length < 0 or offset + length > len(data):
            raise BSPReadError(f"lump {index} lies outside the file: {path}")
        lengths[index] = length
        if index == 0:
            lengths[-1] = data[offset : offset + length]
    return version, lengths


def measure_bsp(path: str | Path, profile: MapLimitProfile = DEFAULT_MAP_LIMIT_PROFILE) -> MapLimitReport:
    """Measure one compiled BSP against ``profile``."""

    _version, lengths = read_bsp_lump_lengths(path)
    usages = []
    for spec in LUMP_SPECS:
        if spec.name not in profile.limits:
            continue
        length = int(lengths[spec.index])
        if length % spec.record_bytes:
            raise BSPReadError(f"lump {spec.name} length {length} is not a multiple of {spec.record_bytes}")
        usages.append(LimitUsage(spec.name, length // spec.record_bytes, profile.limits[spec.name]))
    if "entities" in profile.limits:
        entity_text = bytes(lengths[-1])
        usages.append(LimitUsage("entities", entity_text.count(b'"classname"'), profile.limits["entities"]))
    return MapLimitReport(profile.name, float(profile.generated_share_max), tuple(usages))


def estimate_generated_usage(
    *,
    displacement_count: int,
    vertices_per_displacement: int,
    power: int,
    entity_count: int,
    profile: MapLimitProfile = DEFAULT_MAP_LIMIT_PROFILE,
) -> MapLimitReport:
    """Pre-compile estimate for the lumps the terrain export dominates."""

    estimates = {
        "dispinfo": displacement_count,
        "disp_verts": displacement_count * vertices_per_displacement,
        "disp_tris": displacement_count * (2**power) ** 2 * 2,
        "entities": entity_count,
    }
    usages = tuple(
        LimitUsage(name, used, profile.limits[name]) for name, used in estimates.items() if name in profile.limits
    )
    return MapLimitReport(profile.name, float(profile.generated_share_max), usages)


__all__ = [
    "BSPReadError",
    "DEFAULT_MAP_LIMIT_PROFILE",
    "LimitUsage",
    "MapLimitProfile",
    "MapLimitReport",
    "estimate_generated_usage",
    "measure_bsp",
    "read_bsp_lump_lengths",
]
