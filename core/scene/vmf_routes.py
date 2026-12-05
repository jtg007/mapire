"""Non-destructive overlay route records for VMF Overlay Mode.

Pure Python domain module (zero Qt or Source/srctools imports).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class VmfOverlayRoute:
    """User-drawn road/corridor polyline stored in ``*.mapire.json``."""

    route_id: str
    points: tuple[tuple[float, float], ...]
    width_hu: float = 512.0
    add_decal: bool = True
    paint_blend_alpha: bool = True

    def __post_init__(self) -> None:
        if not self.route_id or not str(self.route_id).strip():
            raise ValueError("VmfOverlayRoute.route_id must be non-empty")
        pts = tuple((float(p[0]), float(p[1])) for p in self.points)
        if len(pts) < 2:
            raise ValueError("VmfOverlayRoute requires at least 2 points")
        for x, y in pts:
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError("VmfOverlayRoute points must be finite")
        width = float(self.width_hu)
        if not math.isfinite(width) or width < 32.0:
            raise ValueError("VmfOverlayRoute.width_hu must be >= 32.0")
        object.__setattr__(self, "route_id", str(self.route_id).strip())
        object.__setattr__(self, "points", pts)
        object.__setattr__(self, "width_hu", width)
        object.__setattr__(self, "add_decal", bool(self.add_decal))
        object.__setattr__(self, "paint_blend_alpha", bool(self.paint_blend_alpha))

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route_id,
            "points": [[float(x), float(y)] for x, y in self.points],
            "width_hu": float(self.width_hu),
            "add_decal": bool(self.add_decal),
            "paint_blend_alpha": bool(self.paint_blend_alpha),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VmfOverlayRoute":
        raw_pts = data.get("points") or ()
        pts = tuple((float(p[0]), float(p[1])) for p in raw_pts if isinstance(p, (list, tuple)) and len(p) >= 2)
        return cls(
            route_id=str(data.get("route_id") or "route_001"),
            points=pts,
            width_hu=float(data.get("width_hu", 512.0)),
            add_decal=bool(data.get("add_decal", True)),
            paint_blend_alpha=bool(data.get("paint_blend_alpha", True)),
        )


__all__ = ["VmfOverlayRoute"]
