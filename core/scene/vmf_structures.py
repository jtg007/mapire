"""Pure-core VMF Structures (``func_detail``) & ``func_instance`` domain model (VMF 6b).

Activates the reserved ``VmfOverlayDocument.brush_group_ops`` and ``prefab_instances`` sidecar
slots while remaining 100% backwards-compatible with unknown/future dicts inside those slots:
- ``VmfBrushStructure`` (``brush_group_ops`` with ``op="add_structure"``): Mapire's architectural
  Structures (``bridge``, ``bunker``, ``retaining_wall``, and concrete tank ``ramp``) sharing one
  exact deterministic world-space ``StructurePrism`` builder for 2D/3D Preview and VMF ``func_detail``
  Export (``Preview = Export``).
- ``VmfPrefabInstance`` (``prefab_instances`` with ``kind="func_instance"``): Hammer/Source
  ``func_instance`` references (``file``, ``origin``, ``angles``, ``fixup_style``, ``targetname``,
  and ``replace01..`` parameter fixups) ready for Track 8b interoperability.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Literal, Sequence

import numpy as np

from ..layout import Faction
from ..structures import (
    MAX_STRUCTURE_DIM_HU,
    MIN_STRUCTURE_DIM_HU,
    StructureGeometry,
    StructureKind,
    StructurePrefab,
    StructurePrism,
    StructurePropAnchor,
    _local_to_world,
    _make_prism,
    build_structure_geometry,
)
from ..terrain.heightfield import HeightField

if TYPE_CHECKING:
    from .interfaces import SurfaceQuery
    from .overlay import VmfOverlayDocument

VmfStructureKind = Literal["bridge", "bunker", "retaining_wall", "ramp"]
VMF_STRUCTURE_KINDS: tuple[VmfStructureKind, ...] = ("bridge", "bunker", "retaining_wall", "ramp")

VMF_STRUCTURE_DEFAULTS: dict[VmfStructureKind, tuple[float, float, float, str]] = {
    "bridge": (768.0, 448.0, 160.0, "Tank Bridge (func_detail)"),
    "bunker": (384.0, 320.0, 176.0, "Fortified Bunker (func_detail)"),
    "retaining_wall": (640.0, 96.0, 224.0, "Retaining Wall (func_detail)"),
    "ramp": (512.0, 320.0, 128.0, "Tank Access Ramp (func_detail)"),
}

FIXUP_STYLE_LABELS: tuple[tuple[int, str], ...] = (
    (0, "0 — Prefix (default)"),
    (1, "1 — Postfix"),
    (2, "2 — None"),
)

_BRUSH_OP_STRUCTURE = "add_structure"
_PREFAB_KIND_INSTANCE = "func_instance"


def _clamp_dim(val: float, default: float) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v) or v <= 0.0:
        return default
    return max(MIN_STRUCTURE_DIM_HU, min(MAX_STRUCTURE_DIM_HU, v))


def normalize_vmf_structure_kind(raw: str | StructureKind | None) -> VmfStructureKind:
    if isinstance(raw, StructureKind):
        val = raw.value
    else:
        val = str(raw or "").strip().lower()
    if val in VMF_STRUCTURE_DEFAULTS:
        return val  # type: ignore[return-value]
    return "bunker"


def normalize_instance_vmf_path(raw_path: str, *, source_vmf_path: str | Path | None = None) -> str:
    """Normalize a ``func_instance`` file path to clean Source-style relative POSIX slashes."""
    cleaned = str(raw_path or "").strip().replace("\\", "/")
    if not cleaned:
        return ""
    if source_vmf_path is not None:
        try:
            src_dir = Path(source_vmf_path).resolve().parent
            cand = Path(raw_path)
            if cand.is_absolute():
                rel = cand.resolve().relative_to(src_dir)
                return rel.as_posix()
        except (OSError, ValueError):
            pass
    return cleaned.lstrip("/")


def _normalize_replace_params(raw: Any) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    if isinstance(raw, dict):
        items = raw.items()
    elif isinstance(raw, (list, tuple)):
        items = raw
    else:
        return ()
    for item in items:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            k = str(item[0]).strip()
            v = str(item[1]).strip()
            if k:
                if not k.startswith("$"):
                    k = f"${k}"
                pairs.append((k, v))
    return tuple(pairs)


@dataclass(frozen=True)
class VmfBrushStructure:
    """One non-destructive ``func_detail`` structure placed in ``VmfOverlayDocument.brush_group_ops``."""

    structure_id: str
    kind: VmfStructureKind
    origin: tuple[float, float, float]
    yaw_degrees: float = 0.0
    length_hu: float = 0.0
    width_hu: float = 0.0
    height_hu: float = 0.0
    z_offset_hu: float = 0.0
    faction: str | None = None
    material_override: str = ""
    include_accent_props: bool = True
    end_z_west_hu: float | None = None
    end_z_east_hu: float | None = None
    label: str = ""

    def __post_init__(self) -> None:
        kind = normalize_vmf_structure_kind(self.kind)
        d_len, d_wid, d_hei, _ = VMF_STRUCTURE_DEFAULTS[kind]
        ox, oy, oz = float(self.origin[0]), float(self.origin[1]), float(self.origin[2])
        fac = str(self.faction).strip().upper() if self.faction else None
        if fac not in ("BE", "NF"):
            fac = None
        object.__setattr__(self, "structure_id", str(self.structure_id).strip() or "vstruct_001")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "origin", (ox, oy, oz))
        object.__setattr__(self, "yaw_degrees", float(self.yaw_degrees) % 360.0)
        object.__setattr__(self, "length_hu", _clamp_dim(self.length_hu, d_len))
        object.__setattr__(self, "width_hu", _clamp_dim(self.width_hu, d_wid))
        object.__setattr__(self, "height_hu", _clamp_dim(self.height_hu, d_hei))
        object.__setattr__(self, "z_offset_hu", float(self.z_offset_hu))
        object.__setattr__(self, "faction", fac)
        object.__setattr__(self, "material_override", str(self.material_override or "").strip().replace("\\", "/").lstrip("/"))
        object.__setattr__(self, "include_accent_props", bool(self.include_accent_props))
        object.__setattr__(self, "end_z_west_hu", float(self.end_z_west_hu) if self.end_z_west_hu is not None else None)
        object.__setattr__(self, "end_z_east_hu", float(self.end_z_east_hu) if self.end_z_east_hu is not None else None)
        object.__setattr__(self, "label", str(self.label or ""))

    def to_op_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "op": _BRUSH_OP_STRUCTURE,
            "id": self.structure_id,
            "kind": self.kind,
            "origin": [round(self.origin[0], 4), round(self.origin[1], 4), round(self.origin[2], 4)],
            "yaw_degrees": round(self.yaw_degrees, 3),
            "length_hu": round(self.length_hu, 2),
            "width_hu": round(self.width_hu, 2),
            "height_hu": round(self.height_hu, 2),
            "include_accent_props": bool(self.include_accent_props),
        }
        if abs(self.z_offset_hu) > 1e-4:
            out["z_offset_hu"] = round(self.z_offset_hu, 3)
        if self.faction is not None:
            out["faction"] = self.faction
        if self.material_override:
            out["material_override"] = self.material_override
        if self.end_z_west_hu is not None:
            out["end_z_west_hu"] = round(self.end_z_west_hu, 3)
        if self.end_z_east_hu is not None:
            out["end_z_east_hu"] = round(self.end_z_east_hu, 3)
        if self.label:
            out["label"] = self.label
        return out

    @classmethod
    def from_op_dict(cls, data: Any) -> "VmfBrushStructure | None":
        if not isinstance(data, dict) or str(data.get("op", "")).strip() != _BRUSH_OP_STRUCTURE:
            return None
        raw_origin = data.get("origin")
        if not isinstance(raw_origin, (list, tuple)) or len(raw_origin) != 3:
            return None
        try:
            origin = (float(raw_origin[0]), float(raw_origin[1]), float(raw_origin[2]))
        except (TypeError, ValueError):
            return None
        sid = str(data.get("id") or data.get("structure_id") or "").strip()
        if not sid:
            return None
        return cls(
            structure_id=sid,
            kind=normalize_vmf_structure_kind(data.get("kind")),
            origin=origin,
            yaw_degrees=float(data.get("yaw_degrees", 0.0)),
            length_hu=float(data.get("length_hu", 0.0)),
            width_hu=float(data.get("width_hu", 0.0)),
            height_hu=float(data.get("height_hu", 0.0)),
            z_offset_hu=float(data.get("z_offset_hu", 0.0)),
            faction=data.get("faction"),
            material_override=str(data.get("material_override") or ""),
            include_accent_props=bool(data.get("include_accent_props", True)),
            end_z_west_hu=float(data["end_z_west_hu"]) if data.get("end_z_west_hu") is not None else None,
            end_z_east_hu=float(data["end_z_east_hu"]) if data.get("end_z_east_hu") is not None else None,
            label=str(data.get("label") or ""),
        )


@dataclass(frozen=True)
class VmfPrefabInstance:
    """One non-destructive ``func_instance`` reference stored in ``VmfOverlayDocument.prefab_instances``."""

    instance_id: str
    file: str
    origin: tuple[float, float, float]
    angles: tuple[float, float, float] = (0.0, 0.0, 0.0)
    fixup_style: int = 0
    targetname: str = ""
    replace_params: tuple[tuple[str, str], ...] = ()
    bounds_half_extents: tuple[float, float, float] = (96.0, 96.0, 96.0)
    label: str = ""

    def __post_init__(self) -> None:
        ox, oy, oz = float(self.origin[0]), float(self.origin[1]), float(self.origin[2])
        ap, ay, ar = float(self.angles[0]), float(self.angles[1]) % 360.0, float(self.angles[2])
        hx = max(16.0, abs(float(self.bounds_half_extents[0])))
        hy = max(16.0, abs(float(self.bounds_half_extents[1])))
        hz = max(16.0, abs(float(self.bounds_half_extents[2])))
        fstyle = int(self.fixup_style)
        if fstyle not in (0, 1, 2):
            fstyle = 0
        object.__setattr__(self, "instance_id", str(self.instance_id).strip() or "inst_001")
        object.__setattr__(self, "file", normalize_instance_vmf_path(self.file))
        object.__setattr__(self, "origin", (ox, oy, oz))
        object.__setattr__(self, "angles", (ap, ay, ar))
        object.__setattr__(self, "fixup_style", fstyle)
        object.__setattr__(self, "targetname", str(self.targetname or "").strip())
        object.__setattr__(self, "replace_params", _normalize_replace_params(self.replace_params))
        object.__setattr__(self, "bounds_half_extents", (hx, hy, hz))
        object.__setattr__(self, "label", str(self.label or ""))

    def replace_keyvalues(self) -> tuple[tuple[str, str], ...]:
        """Return canonical Hammer ``replace01``, ``replace02``, ... keyvalue pairs."""
        return tuple(
            (f"replace{idx:02d}", f"{param} {val}".strip())
            for idx, (param, val) in enumerate(self.replace_params, start=1)
        )

    def to_prefab_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": _PREFAB_KIND_INSTANCE,
            "id": self.instance_id,
            "file": self.file,
            "origin": [round(self.origin[0], 4), round(self.origin[1], 4), round(self.origin[2], 4)],
            "angles": [round(self.angles[0], 3), round(self.angles[1], 3), round(self.angles[2], 3)],
            "fixup_style": int(self.fixup_style),
        }
        if self.targetname:
            out["targetname"] = self.targetname
        if self.replace_params:
            out["replace_params"] = [[k, v] for k, v in self.replace_params]
        if self.bounds_half_extents != (96.0, 96.0, 96.0):
            out["bounds_half_extents"] = [
                round(self.bounds_half_extents[0], 2),
                round(self.bounds_half_extents[1], 2),
                round(self.bounds_half_extents[2], 2),
            ]
        if self.label:
            out["label"] = self.label
        return out

    @classmethod
    def from_prefab_dict(cls, data: Any) -> "VmfPrefabInstance | None":
        if not isinstance(data, dict) or str(data.get("kind", "")).strip() != _PREFAB_KIND_INSTANCE:
            return None
        iid = str(data.get("id") or data.get("instance_id") or "").strip()
        raw_origin = data.get("origin")
        if not iid or not isinstance(raw_origin, (list, tuple)) or len(raw_origin) != 3:
            return None
        try:
            origin = (float(raw_origin[0]), float(raw_origin[1]), float(raw_origin[2]))
        except (TypeError, ValueError):
            return None
        raw_ang = data.get("angles")
        angles = (
            (float(raw_ang[0]), float(raw_ang[1]), float(raw_ang[2]))
            if isinstance(raw_ang, (list, tuple)) and len(raw_ang) == 3
            else (0.0, 0.0, 0.0)
        )
        raw_ext = data.get("bounds_half_extents")
        extents = (
            (float(raw_ext[0]), float(raw_ext[1]), float(raw_ext[2]))
            if isinstance(raw_ext, (list, tuple)) and len(raw_ext) == 3
            else (96.0, 96.0, 96.0)
        )
        return cls(
            instance_id=iid,
            file=str(data.get("file") or ""),
            origin=origin,
            angles=angles,
            fixup_style=int(data.get("fixup_style", 0)),
            targetname=str(data.get("targetname") or ""),
            replace_params=_normalize_replace_params(data.get("replace_params")),
            bounds_half_extents=extents,
            label=str(data.get("label") or ""),
        )


# ------------------------------------------------------------------ Deterministic Preview = Export Geometry


def _flat_local_heightfield(cx: float, cy: float, z: float, span: float) -> HeightField:
    """Create a tiny constant-elevation HeightField covering ``(cx, cy)`` for deterministic geometry."""
    half = max(abs(cx), abs(cy)) + max(1024.0, float(span) * 2.0)
    full = max(2048.0, half * 2.0)
    grid = np.full((3, 3), float(z), dtype=np.float32)
    return HeightField(grid, world_width_hu=full, world_height_hu=full)


def build_vmf_structure_geometry(structure: VmfBrushStructure) -> StructureGeometry:
    """Build exact deterministic 3D convex prisms for ``structure`` (1:1 Preview = Export)."""
    cx, cy, ground_z = structure.origin
    yaw_deg = float(structure.yaw_degrees) % 360.0
    rad = math.radians(yaw_deg)
    cos_y, sin_y = math.cos(rad), math.sin(rad)
    length = float(structure.length_hu)
    width = float(structure.width_hu)
    height = float(structure.height_hu)
    hl = length * 0.5
    hw = width * 0.5
    z_off = float(structure.z_offset_hu)
    fac_enum = Faction.BE if structure.faction == "BE" else (Faction.NF if structure.faction == "NF" else None)

    if structure.kind == "ramp":
        # Heavy-tank-drivable concrete access ramp rising from local -X (ground) to +X (top deck).
        base_z = ground_z + z_off
        lip_z = base_z - 8.0
        top_z = base_z + height
        skirt_bot = base_z - 128.0
        curb_w = max(14.0, min(24.0, width * 0.065))
        curb_h = max(20.0, min(36.0, height * 0.25))
        deck_end_x = max(hl * 0.65, hl - 96.0)

        prisms: list[StructurePrism] = [
            _make_prism(
                "ramp_slope", "road_deck", cx, cy, cos_y, sin_y, yaw_deg,
                -hl, deck_end_x, -hw, hw, skirt_bot, lip_z, top_z,
            ),
            _make_prism(
                "ramp_landing", "road_deck", cx, cy, cos_y, sin_y, yaw_deg,
                deck_end_x, hl, -hw, hw, skirt_bot, top_z, top_z,
            ),
            _make_prism(
                "ramp_curb_south", "concrete_trim", cx, cy, cos_y, sin_y, yaw_deg,
                -hl, deck_end_x, -hw, -hw + curb_w, lip_z, lip_z + curb_h, top_z + curb_h,
            ),
            _make_prism(
                "ramp_curb_north", "concrete_trim", cx, cy, cos_y, sin_y, yaw_deg,
                -hl, deck_end_x, hw - curb_w, hw, lip_z, lip_z + curb_h, top_z + curb_h,
            ),
        ]
        props: list[StructurePropAnchor] = []
        if structure.include_accent_props:
            for sy in (-hw - 36.0, hw + 36.0):
                wx, wy = _local_to_world(cx, cy, cos_y, sin_y, -hl - 20.0, sy)
                props.append(StructurePropAnchor("concrete_barrier", wx, wy, ground_z, yaw_deg, fac_enum))
        all_pts = [pt for prism in prisms for pt in prism.corners]
        footprint = (
            _local_to_world(cx, cy, cos_y, sin_y, -hl, -hw),
            _local_to_world(cx, cy, cos_y, sin_y, hl, -hw),
            _local_to_world(cx, cy, cos_y, sin_y, hl, hw),
            _local_to_world(cx, cy, cos_y, sin_y, -hl, hw),
        )
        prefab_proxy = StructurePrefab(
            structure_id=structure.structure_id,
            kind=StructureKind.BRIDGE,
            x=cx,
            y=cy,
            yaw_degrees=yaw_deg,
            length_hu=length,
            width_hu=width,
            height_hu=height,
            z_offset_hu=z_off,
            faction=fac_enum,
        )
        return StructureGeometry(
            structure=prefab_proxy,
            anchor_z_hu=base_z,
            prisms=tuple(prisms),
            prop_anchors=tuple(props),
            footprint_xy=footprint,
            bounds_min=(min(p[0] for p in all_pts), min(p[1] for p in all_pts), min(p[2] for p in all_pts)),
            bounds_max=(max(p[0] for p in all_pts), max(p[1] for p in all_pts), max(p[2] for p in all_pts)),
        )

    skind = StructureKind(structure.kind)
    prefab = StructurePrefab(
        structure_id=structure.structure_id,
        kind=skind,
        x=cx,
        y=cy,
        yaw_degrees=yaw_deg,
        length_hu=length,
        width_hu=width,
        height_hu=height,
        z_offset_hu=z_off,
        faction=fac_enum,
    )
    hf = _flat_local_heightfield(cx, cy, ground_z, max(length, width))
    geom = build_structure_geometry(prefab, hf)
    if not structure.include_accent_props and geom.prop_anchors:
        geom = replace(geom, prop_anchors=())
    return geom


def vmf_structure_footprint_xy(structure: VmfBrushStructure) -> tuple[tuple[float, float], ...]:
    cx, cy = float(structure.origin[0]), float(structure.origin[1])
    hl, hw = float(structure.length_hu) * 0.5, float(structure.width_hu) * 0.5
    rad = math.radians(float(structure.yaw_degrees))
    cos_y, sin_y = math.cos(rad), math.sin(rad)
    return (
        _local_to_world(cx, cy, cos_y, sin_y, -hl, -hw),
        _local_to_world(cx, cy, cos_y, sin_y, hl, -hw),
        _local_to_world(cx, cy, cos_y, sin_y, hl, hw),
        _local_to_world(cx, cy, cos_y, sin_y, -hl, hw),
    )


def vmf_instance_footprint_xy(inst: VmfPrefabInstance) -> tuple[tuple[float, float], ...]:
    cx, cy = float(inst.origin[0]), float(inst.origin[1])
    hx, hy = float(inst.bounds_half_extents[0]), float(inst.bounds_half_extents[1])
    rad = math.radians(float(inst.angles[1]))
    cos_y, sin_y = math.cos(rad), math.sin(rad)
    return (
        _local_to_world(cx, cy, cos_y, sin_y, -hx, -hy),
        _local_to_world(cx, cy, cos_y, sin_y, hx, -hy),
        _local_to_world(cx, cy, cos_y, sin_y, hx, hy),
        _local_to_world(cx, cy, cos_y, sin_y, -hx, hy),
    )


def sample_grounded_origin(
    surface: "SurfaceQuery | None",
    x: float,
    y: float,
    *,
    fallback_z: float = 0.0,
) -> tuple[float, float, float]:
    if surface is not None:
        hit = surface.sample_ground(float(x), float(y))
        if hit is not None:
            return (float(x), float(y), float(hit.z))
    return (float(x), float(y), float(fallback_z))


def hit_test_vmf_structure_2d(
    structures: Sequence[VmfBrushStructure],
    x: float,
    y: float,
    *,
    margin_hu: float = 16.0,
) -> VmfBrushStructure | None:
    best: tuple[float, VmfBrushStructure] | None = None
    for st in structures:
        dx = float(x) - float(st.origin[0])
        dy = float(y) - float(st.origin[1])
        rad = math.radians(-float(st.yaw_degrees))
        cos_y, sin_y = math.cos(rad), math.sin(rad)
        lx = dx * cos_y - dy * sin_y
        ly = dx * sin_y + dy * cos_y
        if abs(lx) <= st.length_hu * 0.5 + margin_hu and abs(ly) <= st.width_hu * 0.5 + margin_hu:
            dist = math.hypot(dx, dy)
            if best is None or dist < best[0]:
                best = (dist, st)
    return best[1] if best is not None else None


def hit_test_vmf_instance_2d(
    instances: Sequence[VmfPrefabInstance],
    x: float,
    y: float,
    *,
    margin_hu: float = 24.0,
) -> VmfPrefabInstance | None:
    best: tuple[float, VmfPrefabInstance] | None = None
    for inst in instances:
        dx = float(x) - float(inst.origin[0])
        dy = float(y) - float(inst.origin[1])
        rad = math.radians(-float(inst.angles[1]))
        cos_y, sin_y = math.cos(rad), math.sin(rad)
        lx = dx * cos_y - dy * sin_y
        ly = dx * sin_y + dy * cos_y
        if (
            abs(lx) <= inst.bounds_half_extents[0] + margin_hu
            and abs(ly) <= inst.bounds_half_extents[1] + margin_hu
        ):
            dist = math.hypot(dx, dy)
            if best is None or dist < best[0]:
                best = (dist, inst)
    return best[1] if best is not None else None


# ------------------------------------------------------------------ Sidecar Overlay Helpers


def extract_vmf_structures(overlay: "VmfOverlayDocument") -> tuple[VmfBrushStructure, ...]:
    """Read all typed ``VmfBrushStructure`` items from ``overlay.brush_group_ops``."""
    out: list[VmfBrushStructure] = []
    for raw in overlay.brush_group_ops:
        parsed = VmfBrushStructure.from_op_dict(raw)
        if parsed is not None:
            out.append(parsed)
    return tuple(sorted(out, key=lambda s: s.structure_id))


def next_vmf_structure_id(overlay: "VmfOverlayDocument") -> str:
    used = {s.structure_id for s in extract_vmf_structures(overlay)}
    idx = 1
    while f"vstruct_{idx:03d}" in used:
        idx += 1
    return f"vstruct_{idx:03d}"


def upsert_vmf_structure(
    overlay: "VmfOverlayDocument",
    structure: VmfBrushStructure,
) -> "VmfOverlayDocument":
    kept: list[dict[str, Any]] = []
    for raw in overlay.brush_group_ops:
        parsed = VmfBrushStructure.from_op_dict(raw)
        if parsed is not None and parsed.structure_id == structure.structure_id:
            continue
        kept.append(raw)
    kept.append(structure.to_op_dict())
    return replace(overlay, brush_group_ops=tuple(kept))


def remove_vmf_structures(
    overlay: "VmfOverlayDocument",
    structure_ids: Iterable[str],
) -> "VmfOverlayDocument":
    drop = frozenset(str(sid) for sid in structure_ids)
    if not drop:
        return overlay
    kept = tuple(
        raw
        for raw in overlay.brush_group_ops
        if (parsed := VmfBrushStructure.from_op_dict(raw)) is None or parsed.structure_id not in drop
    )
    if len(kept) == len(overlay.brush_group_ops):
        return overlay
    return replace(overlay, brush_group_ops=kept)


def extract_vmf_instances(overlay: "VmfOverlayDocument") -> tuple[VmfPrefabInstance, ...]:
    """Read all typed ``VmfPrefabInstance`` items from ``overlay.prefab_instances``."""
    out: list[VmfPrefabInstance] = []
    for raw in overlay.prefab_instances:
        parsed = VmfPrefabInstance.from_prefab_dict(raw)
        if parsed is not None:
            out.append(parsed)
    return tuple(sorted(out, key=lambda i: i.instance_id))


def next_vmf_instance_id(overlay: "VmfOverlayDocument") -> str:
    used = {i.instance_id for i in extract_vmf_instances(overlay)}
    idx = 1
    while f"inst_{idx:03d}" in used:
        idx += 1
    return f"inst_{idx:03d}"


def upsert_vmf_instance(
    overlay: "VmfOverlayDocument",
    instance: VmfPrefabInstance,
) -> "VmfOverlayDocument":
    kept: list[dict[str, Any]] = []
    for raw in overlay.prefab_instances:
        parsed = VmfPrefabInstance.from_prefab_dict(raw)
        if parsed is not None and parsed.instance_id == instance.instance_id:
            continue
        kept.append(raw)
    kept.append(instance.to_prefab_dict())
    return replace(overlay, prefab_instances=tuple(kept))


def remove_vmf_instances(
    overlay: "VmfOverlayDocument",
    instance_ids: Iterable[str],
) -> "VmfOverlayDocument":
    drop = frozenset(str(iid) for iid in instance_ids)
    if not drop:
        return overlay
    kept = tuple(
        raw
        for raw in overlay.prefab_instances
        if (parsed := VmfPrefabInstance.from_prefab_dict(raw)) is None or parsed.instance_id not in drop
    )
    if len(kept) == len(overlay.prefab_instances):
        return overlay
    return replace(overlay, prefab_instances=kept)


__all__ = [
    "FIXUP_STYLE_LABELS",
    "VMF_STRUCTURE_DEFAULTS",
    "VMF_STRUCTURE_KINDS",
    "VmfBrushStructure",
    "VmfPrefabInstance",
    "VmfStructureKind",
    "build_vmf_structure_geometry",
    "extract_vmf_instances",
    "extract_vmf_structures",
    "hit_test_vmf_instance_2d",
    "hit_test_vmf_structure_2d",
    "next_vmf_instance_id",
    "next_vmf_structure_id",
    "normalize_instance_vmf_path",
    "normalize_vmf_structure_kind",
    "remove_vmf_instances",
    "remove_vmf_structures",
    "sample_grounded_origin",
    "upsert_vmf_instance",
    "upsert_vmf_structure",
    "vmf_instance_footprint_xy",
    "vmf_structure_footprint_xy",
]
