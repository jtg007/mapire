"""Pure-core contract for Blender/mapire-asset-forge ``.mprefab`` bundles (Schema v1).

Defines Qt-/Source-free domain models, strict validation, canonical JSON serialization,
BE <-> NF counterpart resolution, and non-destructive VMF overlay sidecar helpers
(``kind="mprefab"`` coexisting with ``kind="func_instance"`` and foreign dicts inside
``VmfOverlayDocument.prefab_instances``). Geometry & world-projection math lives in
:mod:`core.mprefab_geometry` and is re-exported here for ergonomic single-import access.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Literal, Mapping

from .layout import Point2D, SymmetryMode
from .map_zones import MapZoneKind
from .mprefab_collision import (
    MprefabCollisionHull,
    hull_bounds_from_collision_hulls,
    parse_collision_hulls,
)
from .mprefab_geometry import (
    MprefabAABB,
    WorldMprefabZone,
    collect_mprefab_build_obstacles,
    collect_mprefab_playtest_obbs,
    collect_vmf_mprefab_build_obstacles,
    collect_vmf_mprefab_playtest_obbs,
    inscribed_world_vis_aabb,
    mprefab_symmetric_yaw,
    mprefab_symmetry_bucket_key,
    mprefab_world_obb_tuple,
    resolve_mprefab_counterpart_asset_id,
    resolve_mprefab_world_vis_blockers,
    resolve_rotated_obbs_xy,
    transform_mprefab_zone_to_world,
)
from .mprefab_scaling import (
    MPREFAB_SCALE_DEFAULT,
    MPREFAB_SCALE_MAX,
    MPREFAB_SCALE_MIN,
    MPREFAB_SCALE_STEP,
    is_identity_scale,
    quantize_mprefab_scale,
    scale_bounds_hu,
    validate_mprefab_scale,
)

if TYPE_CHECKING:
    from .scene.overlay import VmfOverlayDocument

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]

MPREFAB_SCHEMA_VERSION: int = 1
MPREFAB_MODEL_NAMESPACE: str = "mapire_custom"
MPREFAB_MODEL_ROOT_POSIX: str = f"models/{MPREFAB_MODEL_NAMESPACE}"
MPREFAB_VIS_BLOCKER_MATERIAL: str = "tools/toolsnodraw"
MPREFAB_PREFAB_KIND: str = "mprefab"

PLAYER_HEIGHT_HU: float = 72.0
TANK_HEIGHT_HU: float = 160.0
TANK_WIDTH_HU: float = 128.0
TANK_LENGTH_HU: float = 224.0

MPREFAB_ASSET_ID_RE = re.compile(r"^[a-z0-9_]+$")
_VALID_ASSET_KINDS = frozenset({"prop", "prefab"})

_ZONE_TYPE_TO_MAP_ZONE_KIND: dict[str, MapZoneKind] = {
    "comm_restrict": MapZoneKind.COMM_RESTRICT,
    "emp_comm_restrict": MapZoneKind.COMM_RESTRICT,
    "no_build": MapZoneKind.COMM_RESTRICT,
    "player_clip": MapZoneKind.PLAYER_CLIP,
    "playerclip": MapZoneKind.PLAYER_CLIP,
    "block_bullets": MapZoneKind.BLOCK_BULLETS,
    "blockbullets": MapZoneKind.BLOCK_BULLETS,
    "clip": MapZoneKind.CLIP_ALL,
    "clip_all": MapZoneKind.CLIP_ALL,
    "npc_clip": MapZoneKind.CLIP_ALL,
    "vehicle_clip": MapZoneKind.CLIP_ALL,
    "trigger_hurt": MapZoneKind.TRIGGER_HURT,
    "eng_restrict": MapZoneKind.ENG_RESTRICT,
    "emp_eng_restrict": MapZoneKind.ENG_RESTRICT,
    "mine_restrict": MapZoneKind.MINE_RESTRICT,
    "emp_mine_restrict": MapZoneKind.MINE_RESTRICT,
    "infantry_restrict": MapZoneKind.INFANTRY_RESTRICT,
    "emp_infantry_restrict": MapZoneKind.INFANTRY_RESTRICT,
    "vehicle_repair": MapZoneKind.VEHICLE_REPAIR,
    "vehicle_spawn": MapZoneKind.VEHICLE_SPAWN,
    "nav_avoid": MapZoneKind.NAV_AVOID,
    "func_nav_avoid": MapZoneKind.NAV_AVOID,
    "nav_prefer": MapZoneKind.NAV_PREFER,
    "func_nav_prefer": MapZoneKind.NAV_PREFER,
    "nav_blocker": MapZoneKind.NAV_BLOCKER,
    "func_nav_blocker": MapZoneKind.NAV_BLOCKER,
}


def validate_mprefab_asset_id(asset_id: str) -> str:
    """Validate and return an ``.mprefab`` ``asset_id`` (strictly ``^[a-z0-9_]+$``)."""

    cleaned = str(asset_id or "").strip()
    if not MPREFAB_ASSET_ID_RE.match(cleaned):
        raise ValueError(f"Invalid mprefab asset_id {asset_id!r}: must match ^[a-z0-9_]+$")
    return cleaned


def normalize_mprefab_posix_path(raw_path: str) -> str:
    """Validate & normalize a Source relative asset path (strictly lowercase POSIX ``/``)."""

    cleaned = str(raw_path or "").strip()
    if not cleaned:
        raise ValueError("Source asset path must not be empty")
    if "\\" in cleaned:
        raise ValueError(f"Source asset path must use POSIX '/' slashes, got {raw_path!r}")
    if cleaned.startswith("/") or ".." in cleaned.split("/"):
        raise ValueError(f"Source asset path must be relative without '..': {raw_path!r}")
    if cleaned != cleaned.lower():
        raise ValueError(f"Source asset path must be lowercase, got {raw_path!r}")
    while "//" in cleaned:
        cleaned = cleaned.replace("//", "/")
    return cleaned


def map_mprefab_zone_type(zone_type: str) -> MapZoneKind | None:
    """Map an ``.mprefab`` manifest ``zone_type`` string onto Mapire's Empires 2.39 :class:`MapZoneKind`."""

    key = str(zone_type or "").strip().lower().replace("-", "_").replace(" ", "_")
    return _ZONE_TYPE_TO_MAP_ZONE_KIND.get(key)


def _as_vec3(raw: Any, field_name: str) -> Vec3:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"Expected 3-element numeric sequence for '{field_name}'")
    vals = (float(raw[0]), float(raw[1]), float(raw[2]))
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"Non-finite coordinates in '{field_name}': {raw!r}")
    return vals


def _parse_hull_bounds(raw: Any) -> tuple[tuple[Vec3, Vec3], ...]:
    if not raw:
        return ()
    out: list[tuple[Vec3, Vec3]] = []
    for item in raw:
        if isinstance(item, Mapping):
            mn, mx = _as_vec3(item["min"], "hull.min"), _as_vec3(item["max"], "hull.max")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            mn, mx = _as_vec3(item[0], "hull[0]"), _as_vec3(item[1], "hull[1]")
        else:
            continue
        out.append(((min(mn[0], mx[0]), min(mn[1], mx[1]), min(mn[2], mx[2])), (max(mn[0], mx[0]), max(mn[1], mx[1]), max(mn[2], mx[2]))))
    return tuple(out)


@dataclass(frozen=True)
class MprefabVisBlocker:
    """Local-space VIS blocker box declared inside an ``.mprefab`` manifest."""

    name: str
    min_hu: Vec3
    max_hu: Vec3
    material: str = MPREFAB_VIS_BLOCKER_MATERIAL

    def __post_init__(self) -> None:
        mn = _as_vec3(self.min_hu, "min_hu")
        mx = _as_vec3(self.max_hu, "max_hu")
        norm_min = (min(mn[0], mx[0]), min(mn[1], mx[1]), min(mn[2], mx[2]))
        norm_max = (max(mn[0], mx[0]), max(mn[1], mx[1]), max(mn[2], mx[2]))
        mat = str(self.material or MPREFAB_VIS_BLOCKER_MATERIAL).strip().replace("\\", "/").lower()
        object.__setattr__(self, "name", str(self.name or "vis_blocker").strip() or "vis_blocker")
        object.__setattr__(self, "min_hu", norm_min)
        object.__setattr__(self, "max_hu", norm_max)
        object.__setattr__(self, "material", mat or MPREFAB_VIS_BLOCKER_MATERIAL)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "material": self.material,
            "min_hu": [round(v, 4) for v in self.min_hu],
            "max_hu": [round(v, 4) for v in self.max_hu],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MprefabVisBlocker":
        if "aabb" in data and isinstance(data["aabb"], Mapping):
            mn = _as_vec3(data["aabb"]["min"], "aabb.min")
            mx = _as_vec3(data["aabb"]["max"], "aabb.max")
        else:
            mn = _as_vec3(data["min_hu"], "min_hu")
            mx = _as_vec3(data["max_hu"], "max_hu")
        return cls(
            name=str(data.get("name") or "vis_blocker"),
            min_hu=mn,
            max_hu=mx,
            material=str(data.get("material") or MPREFAB_VIS_BLOCKER_MATERIAL),
        )


@dataclass(frozen=True)
class MprefabZone:
    """Local-space gameplay/clip/nav zone volume declared inside an ``.mprefab`` manifest."""

    name: str
    zone_type: str
    min_hu: Vec3
    max_hu: Vec3
    vertices_hu: tuple[Vec3, ...] = ()

    def __post_init__(self) -> None:
        mn = _as_vec3(self.min_hu, "min_hu")
        mx = _as_vec3(self.max_hu, "max_hu")
        norm_min = (min(mn[0], mx[0]), min(mn[1], mx[1]), min(mn[2], mx[2]))
        norm_max = (max(mn[0], mx[0]), max(mn[1], mx[1]), max(mn[2], mx[2]))
        verts = tuple(_as_vec3(v, "vertices_hu") for v in self.vertices_hu)
        object.__setattr__(self, "name", str(self.name or "zone").strip() or "zone")
        object.__setattr__(self, "zone_type", str(self.zone_type or "comm_restrict").strip().lower())
        object.__setattr__(self, "min_hu", norm_min)
        object.__setattr__(self, "max_hu", norm_max)
        object.__setattr__(self, "vertices_hu", verts)

    @property
    def mapped_zone_kind(self) -> MapZoneKind | None:
        return map_mprefab_zone_type(self.zone_type)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "zone_type": self.zone_type,
            "min_hu": [round(v, 4) for v in self.min_hu],
            "max_hu": [round(v, 4) for v in self.max_hu],
        }
        if self.vertices_hu:
            out["vertices_hu"] = [[round(c, 4) for c in v] for v in self.vertices_hu]
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MprefabZone":
        if "aabb" in data and isinstance(data["aabb"], Mapping):
            mn = _as_vec3(data["aabb"]["min"], "aabb.min")
            mx = _as_vec3(data["aabb"]["max"], "aabb.max")
        else:
            mn = _as_vec3(data["min_hu"], "min_hu")
            mx = _as_vec3(data["max_hu"], "max_hu")
        raw_verts = data.get("vertices_hu") or ()
        verts = tuple(_as_vec3(v, "vertices_hu") for v in raw_verts)
        return cls(
            name=str(data.get("name") or "zone"),
            zone_type=str(data.get("zone_type") or "comm_restrict"),
            min_hu=mn,
            max_hu=mx,
            vertices_hu=verts,
        )


@dataclass(frozen=True)
class MprefabDefinition:
    """Imported ``.mprefab`` asset metadata persisted in ``ProjectState.mprefab_definitions``."""

    asset_id: str
    bundle_path: str
    model_path: str
    bounds_min_hu: Vec3
    bounds_max_hu: Vec3
    kind: Literal["prop", "prefab"] = "prefab"
    ground_origin_hu: Vec3 = (0.0, 0.0, 0.0)
    surfaceprop: str = "concrete"
    collision_mode: str = "convex"
    collision_solid_count: int = 1
    triangle_count: int = 0
    lod0_vertices: int = 0
    material_count: int = 0
    mdl_checksum: int = 0
    materials: tuple[str, ...] = ()
    pak_files: tuple[str, ...] = ()
    vis_blockers: tuple[MprefabVisBlocker, ...] = ()
    zones: tuple[MprefabZone, ...] = ()
    has_preview: bool = False
    source_blend_path: str = ""
    source_glb_path: str = ""
    source_glb_sha256: str = ""
    source_format: str = ""
    collision_hull_bounds_hu: tuple[tuple[Vec3, Vec3], ...] = ()
    collision_hulls: tuple[MprefabCollisionHull, ...] = ()
    counterpart_asset_id: str = ""
    scale_mode: str = "metric"
    hu_per_blender_unit: float = 39.3700787

    def __post_init__(self) -> None:
        clean_id = validate_mprefab_asset_id(self.asset_id)
        clean_kind = str(self.kind or "prefab").strip().lower()
        if clean_kind not in _VALID_ASSET_KINDS:
            raise ValueError(f"Invalid mprefab kind {self.kind!r}; expected 'prop' or 'prefab'")
        clean_model = normalize_mprefab_posix_path(self.model_path)
        expected_model = f"{MPREFAB_MODEL_ROOT_POSIX}/{clean_id}/{clean_id}.mdl"
        if clean_model != expected_model:
            raise ValueError(f"mprefab model_path {clean_model!r} != expected {expected_model!r}")
        bmin = _as_vec3(self.bounds_min_hu, "bounds_min_hu")
        bmax = _as_vec3(self.bounds_max_hu, "bounds_max_hu")
        norm_min = (min(bmin[0], bmax[0]), min(bmin[1], bmax[1]), min(bmin[2], bmax[2]))
        norm_max = (max(bmin[0], bmax[0]), max(bmin[1], bmax[1]), max(bmin[2], bmax[2]))
        gorig = _as_vec3(self.ground_origin_hu, "ground_origin_hu")
        mats = tuple(sorted({normalize_mprefab_posix_path(m) for m in self.materials}))
        paks = tuple(sorted({normalize_mprefab_posix_path(p) for p in self.pak_files}))
        counterpart = str(self.counterpart_asset_id or "").strip()
        if counterpart:
            counterpart = validate_mprefab_asset_id(counterpart)
        object.__setattr__(self, "asset_id", clean_id)
        object.__setattr__(self, "bundle_path", str(self.bundle_path or "").strip())
        object.__setattr__(self, "model_path", clean_model)
        object.__setattr__(self, "bounds_min_hu", norm_min)
        object.__setattr__(self, "bounds_max_hu", norm_max)
        object.__setattr__(self, "kind", clean_kind)
        object.__setattr__(self, "ground_origin_hu", gorig)
        object.__setattr__(self, "surfaceprop", str(self.surfaceprop or "concrete").strip().lower() or "concrete")
        object.__setattr__(self, "collision_mode", str(self.collision_mode or "convex").strip().lower() or "convex")
        object.__setattr__(self, "collision_solid_count", max(0, int(self.collision_solid_count)))
        object.__setattr__(self, "triangle_count", max(0, int(self.triangle_count)))
        object.__setattr__(self, "lod0_vertices", max(0, int(self.lod0_vertices)))
        object.__setattr__(self, "material_count", max(0, int(self.material_count)))
        object.__setattr__(self, "mdl_checksum", int(self.mdl_checksum))
        object.__setattr__(self, "materials", mats)
        object.__setattr__(self, "pak_files", paks)
        object.__setattr__(self, "vis_blockers", tuple(self.vis_blockers))
        object.__setattr__(self, "zones", tuple(self.zones))
        object.__setattr__(self, "has_preview", bool(self.has_preview))
        object.__setattr__(self, "source_blend_path", str(self.source_blend_path or "").strip())
        object.__setattr__(self, "source_glb_path", str(self.source_glb_path or "").strip())
        object.__setattr__(self, "source_glb_sha256", str(self.source_glb_sha256 or "").strip().lower())
        object.__setattr__(self, "source_format", str(self.source_format or "").strip().lower())
        parsed_hulls = parse_collision_hulls(self.collision_hulls)
        parsed_bounds = _parse_hull_bounds(self.collision_hull_bounds_hu)
        if not parsed_bounds and parsed_hulls:
            parsed_bounds = hull_bounds_from_collision_hulls(parsed_hulls)
        object.__setattr__(self, "collision_hull_bounds_hu", parsed_bounds)
        object.__setattr__(self, "collision_hulls", parsed_hulls)
        object.__setattr__(self, "counterpart_asset_id", counterpart)
        object.__setattr__(self, "scale_mode", str(self.scale_mode or "metric").strip() or "metric")
        scale_val = float(self.hu_per_blender_unit)
        object.__setattr__(
            self,
            "hu_per_blender_unit",
            scale_val if math.isfinite(scale_val) and scale_val > 0.0 else 39.3700787,
        )

    @property
    def size_hu(self) -> Vec3:
        return (
            self.bounds_max_hu[0] - self.bounds_min_hu[0],
            self.bounds_max_hu[1] - self.bounds_min_hu[1],
            self.bounds_max_hu[2] - self.bounds_min_hu[2],
        )

    @property
    def footprint_radius_hu(self) -> float:
        hx = max(abs(self.bounds_min_hu[0]), abs(self.bounds_max_hu[0]))
        hy = max(abs(self.bounds_min_hu[1]), abs(self.bounds_max_hu[1]))
        return max(16.0, math.hypot(hx, hy))

    @property
    def height_in_soldiers(self) -> float:
        return round(self.size_hu[2] / PLAYER_HEIGHT_HU, 2)

    @property
    def height_in_tanks(self) -> float:
        return round(self.size_hu[2] / TANK_HEIGHT_HU, 2)

    @property
    def width_vs_tank(self) -> float:
        return round(self.size_hu[0] / TANK_WIDTH_HU, 2)

    @property
    def depth_vs_tank(self) -> float:
        return round(self.size_hu[1] / TANK_LENGTH_HU, 2)

    @property
    def is_solid(self) -> bool:
        return self.collision_solid_count > 0 and self.collision_mode != "nonsolid"

    @property
    def effective_source_format(self) -> str:
        if self.source_format in ("glb", "blend"):
            return self.source_format
        if self.source_glb_path:
            return "glb"
        if self.source_blend_path:
            return "blend"
        return "blend"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "asset_id": self.asset_id,
            "bundle_path": self.bundle_path,
            "kind": self.kind,
            "model_path": self.model_path,
            "bounds_min_hu": [round(v, 4) for v in self.bounds_min_hu],
            "bounds_max_hu": [round(v, 4) for v in self.bounds_max_hu],
            "surfaceprop": self.surfaceprop,
            "collision_mode": self.collision_mode,
            "collision_solid_count": int(self.collision_solid_count),
            "triangle_count": int(self.triangle_count),
            "lod0_vertices": int(self.lod0_vertices),
            "material_count": int(self.material_count),
            "mdl_checksum": int(self.mdl_checksum),
        }
        if self.ground_origin_hu != (0.0, 0.0, 0.0):
            out["ground_origin_hu"] = [round(v, 4) for v in self.ground_origin_hu]
        if self.materials:
            out["materials"] = list(self.materials)
        if self.pak_files:
            out["pak_files"] = list(self.pak_files)
        if self.vis_blockers:
            out["vis_blockers"] = [vb.to_dict() for vb in self.vis_blockers]
        if self.zones:
            out["zones"] = [z.to_dict() for z in self.zones]
        if self.has_preview:
            out["has_preview"] = True
        if self.source_blend_path:
            out["source_blend_path"] = self.source_blend_path
        if self.source_glb_path:
            out["source_glb_path"] = self.source_glb_path
        if self.source_glb_sha256:
            out["source_glb_sha256"] = self.source_glb_sha256
        if self.source_format:
            out["source_format"] = self.source_format
        if self.collision_hull_bounds_hu:
            out["collision_hull_bounds_hu"] = [
                [[round(v, 4) for v in mn], [round(v, 4) for v in mx]] for mn, mx in self.collision_hull_bounds_hu
            ]
        if self.collision_hulls:
            out["collision_hulls"] = [h.to_dict() for h in self.collision_hulls]
        if self.counterpart_asset_id:
            out["counterpart_asset_id"] = self.counterpart_asset_id
        if self.scale_mode != "metric":
            out["scale_mode"] = self.scale_mode
        if abs(self.hu_per_blender_unit - 39.3700787) > 1e-6:
            out["hu_per_blender_unit"] = round(self.hu_per_blender_unit, 7)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MprefabDefinition":
        if not isinstance(data, Mapping):
            raise ValueError("MprefabDefinition entry must be a mapping")
        return cls(
            asset_id=str(data["asset_id"]),
            bundle_path=str(data.get("bundle_path") or ""),
            kind=str(data.get("kind") or "prefab"),  # type: ignore[arg-type]
            model_path=str(data["model_path"]),
            bounds_min_hu=_as_vec3(data["bounds_min_hu"], "bounds_min_hu"),
            bounds_max_hu=_as_vec3(data["bounds_max_hu"], "bounds_max_hu"),
            ground_origin_hu=(
                _as_vec3(data["ground_origin_hu"], "ground_origin_hu")
                if data.get("ground_origin_hu") is not None
                else (0.0, 0.0, 0.0)
            ),
            surfaceprop=str(data.get("surfaceprop") or "concrete"),
            collision_mode=str(data.get("collision_mode") or "convex"),
            collision_solid_count=int(data.get("collision_solid_count", 1)),
            triangle_count=int(data.get("triangle_count", 0)),
            lod0_vertices=int(data.get("lod0_vertices", 0)),
            material_count=int(data.get("material_count", 0)),
            mdl_checksum=int(data.get("mdl_checksum", 0)),
            materials=tuple(str(m) for m in data.get("materials", ())),
            pak_files=tuple(str(p) for p in data.get("pak_files", ())),
            vis_blockers=tuple(MprefabVisBlocker.from_dict(vb) for vb in data.get("vis_blockers", ())),
            zones=tuple(MprefabZone.from_dict(z) for z in data.get("zones", ())),
            has_preview=bool(data.get("has_preview", False)),
            source_blend_path=str(data.get("source_blend_path") or ""),
            source_glb_path=str(data.get("source_glb_path") or ""),
            source_glb_sha256=str(data.get("source_glb_sha256") or ""),
            source_format=str(data.get("source_format") or ""),
            collision_hull_bounds_hu=_parse_hull_bounds(data.get("collision_hull_bounds_hu")),
            collision_hulls=parse_collision_hulls(data.get("collision_hulls")),
            counterpart_asset_id=str(data.get("counterpart_asset_id") or ""),
            scale_mode=str(data.get("scale_mode") or "metric"),
            hu_per_blender_unit=float(data.get("hu_per_blender_unit", 39.3700787)),
        )

    @classmethod
    def from_manifest_dict(
        cls,
        manifest: Mapping[str, Any],
        *,
        bundle_path: str | Path,
        source_blend_path: str | Path = "",
        counterpart_asset_id: str = "",
    ) -> "MprefabDefinition":
        """Validate a Schema v1 ``manifest.json`` dict and construct an :class:`MprefabDefinition`."""

        if not isinstance(manifest, Mapping):
            raise ValueError("manifest.json root must be a JSON object")
        if int(manifest.get("schema_version", 0)) != MPREFAB_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported .mprefab schema_version: {manifest.get('schema_version')!r} "
                f"(expected {MPREFAB_SCHEMA_VERSION})"
            )
        asset_id = validate_mprefab_asset_id(str(manifest.get("asset_id") or ""))
        kind = str(manifest.get("kind") or "prefab").strip().lower()
        if kind not in _VALID_ASSET_KINDS:
            raise ValueError(f"Invalid manifest kind {kind!r}; expected 'prop' or 'prefab'")
        model_path = normalize_mprefab_posix_path(str(manifest.get("model_path") or ""))
        raw_pak = manifest.get("pak_files")
        if not isinstance(raw_pak, list) or not raw_pak:
            raise ValueError("Manifest 'pak_files' must be a non-empty list of POSIX paths")
        pak_files = tuple(sorted({normalize_mprefab_posix_path(str(p)) for p in raw_pak}))
        if model_path not in pak_files:
            raise ValueError(f"Manifest 'pak_files' missing model_path {model_path!r}")
        materials = tuple(sorted({normalize_mprefab_posix_path(str(m)) for m in manifest.get("materials", ())}))
        for mat in materials:
            if mat not in pak_files:
                raise ValueError(f"Manifest material {mat!r} missing from 'pak_files'")

        bounds = manifest.get("bounds_hu")
        if not isinstance(bounds, Mapping):
            raise ValueError("Manifest missing 'bounds_hu' object")
        bmin = _as_vec3(bounds.get("min"), "bounds_hu.min")
        bmax = _as_vec3(bounds.get("max"), "bounds_hu.max")
        gorig = (
            _as_vec3(manifest["ground_origin_hu"], "ground_origin_hu")
            if manifest.get("ground_origin_hu") is not None
            else (0.0, 0.0, 0.0)
        )
        geom = manifest.get("geometry") if isinstance(manifest.get("geometry"), Mapping) else {}
        coll = manifest.get("collision") if isinstance(manifest.get("collision"), Mapping) else {}
        scale = manifest.get("scale") if isinstance(manifest.get("scale"), Mapping) else {}
        src = manifest.get("source") if isinstance(manifest.get("source"), Mapping) else {}
        src_fmt = str(src.get("format") or "").strip().lower()
        src_glb = str(src.get("path") or "") if src_fmt == "glb" else str(src.get("glb_path") or "")
        src_sha = str(src.get("sha256") or "") if src_fmt == "glb" else ""
        src_blend = str(source_blend_path) if source_blend_path else (str(src.get("path") or "") if src_fmt == "blend" else "")

        return cls(
            asset_id=asset_id,
            bundle_path=str(bundle_path),
            kind=kind,  # type: ignore[arg-type]
            model_path=model_path,
            bounds_min_hu=bmin,
            bounds_max_hu=bmax,
            ground_origin_hu=gorig,
            surfaceprop=str(manifest.get("surfaceprop") or coll.get("surfaceprop") or "concrete"),
            collision_mode=str(coll.get("mode") or "convex"),
            collision_solid_count=int(coll.get("solid_count", 1)),
            triangle_count=int(geom.get("triangle_count", 0)),
            lod0_vertices=int(geom.get("lod0_vertices", 0)),
            material_count=int(geom.get("material_count", len(materials))),
            mdl_checksum=int(geom.get("mdl_checksum", 0)),
            materials=materials,
            pak_files=pak_files,
            vis_blockers=tuple(MprefabVisBlocker.from_dict(vb) for vb in manifest.get("vis_blockers", ())),
            zones=tuple(MprefabZone.from_dict(z) for z in manifest.get("zones", ())),
            has_preview=bool(manifest.get("preview")),
            source_blend_path=src_blend,
            source_glb_path=src_glb,
            source_glb_sha256=src_sha,
            source_format=src_fmt,
            collision_hull_bounds_hu=_parse_hull_bounds(coll.get("hull_bounds_hu")),
            collision_hulls=parse_collision_hulls(coll.get("hulls")),
            counterpart_asset_id=counterpart_asset_id,
            scale_mode=str(scale.get("mode") or "metric"),
            hu_per_blender_unit=float(scale.get("hu_per_blender_unit", 39.3700787)),
        )


@dataclass(frozen=True)
class MprefabInstance:
    """One placed ``.mprefab`` instance inside procedural ``ProjectState.mprefab_instances``."""

    instance_id: str
    asset_id: str
    x: float
    y: float
    yaw_degrees: float = 0.0
    z_offset_hu: float = 0.0
    scale: float = MPREFAB_SCALE_DEFAULT
    skin: int = 0
    solid: bool = True
    emit_vis_blockers: bool = True
    emit_zones: bool = True
    counterpart_asset_id: str = ""
    label: str = ""

    def __post_init__(self) -> None:
        iid = str(self.instance_id or "").strip()
        if not iid:
            raise ValueError("MprefabInstance.instance_id must be non-empty")
        aid = validate_mprefab_asset_id(self.asset_id)
        x, y, yaw, z_off = float(self.x), float(self.y), float(self.yaw_degrees) % 360.0, float(self.z_offset_hu)
        if not all(math.isfinite(v) for v in (x, y, yaw, z_off)):
            raise ValueError("MprefabInstance coordinates/yaw/z_offset must be finite")
        q_scale = validate_mprefab_scale(self.scale, strict_grid=False)
        cp = str(self.counterpart_asset_id or "").strip()
        if cp:
            cp = validate_mprefab_asset_id(cp)
        object.__setattr__(self, "instance_id", iid)
        object.__setattr__(self, "asset_id", aid)
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "yaw_degrees", yaw)
        object.__setattr__(self, "z_offset_hu", z_off)
        object.__setattr__(self, "scale", q_scale)
        object.__setattr__(self, "skin", max(0, int(self.skin)))
        object.__setattr__(self, "solid", bool(self.solid))
        object.__setattr__(self, "emit_vis_blockers", bool(self.emit_vis_blockers))
        object.__setattr__(self, "emit_zones", bool(self.emit_zones))
        object.__setattr__(self, "counterpart_asset_id", cp)
        object.__setattr__(self, "label", str(self.label or "").strip())

    @property
    def id(self) -> str:
        return self.instance_id

    @property
    def point(self) -> Point2D:
        return Point2D(self.x, self.y)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "instance_id": self.instance_id,
            "asset_id": self.asset_id,
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "yaw_degrees": round(self.yaw_degrees, 3),
        }
        if abs(self.z_offset_hu) > 1e-4:
            out["z_offset_hu"] = round(self.z_offset_hu, 4)
        if not is_identity_scale(self.scale):
            out["scale"] = round(float(self.scale), 2)
        if self.skin != 0:
            out["skin"] = int(self.skin)
        if not self.solid:
            out["solid"] = False
        if not self.emit_vis_blockers:
            out["emit_vis_blockers"] = False
        if not self.emit_zones:
            out["emit_zones"] = False
        if self.counterpart_asset_id:
            out["counterpart_asset_id"] = self.counterpart_asset_id
        if self.label:
            out["label"] = self.label
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MprefabInstance":
        if not isinstance(data, Mapping):
            raise ValueError("MprefabInstance entry must be a mapping")
        return cls(
            instance_id=str(data.get("instance_id") or data.get("id") or ""),
            asset_id=str(data["asset_id"]),
            x=float(data["x"]),
            y=float(data["y"]),
            yaw_degrees=float(data.get("yaw_degrees", 0.0)),
            z_offset_hu=float(data.get("z_offset_hu", 0.0)),
            scale=float(data.get("scale", MPREFAB_SCALE_DEFAULT)),
            skin=int(data.get("skin", 0)),
            solid=bool(data.get("solid", True)),
            emit_vis_blockers=bool(data.get("emit_vis_blockers", True)),
            emit_zones=bool(data.get("emit_zones", True)),
            counterpart_asset_id=str(data.get("counterpart_asset_id") or ""),
            label=str(data.get("label") or ""),
        )


@dataclass(frozen=True)
class VmfMprefabInstance:
    """One non-destructive ``.mprefab`` instance inside ``VmfOverlayDocument.prefab_instances``."""

    instance_id: str
    asset_id: str
    bundle_path: str
    model_path: str
    origin: Vec3
    angles: Vec3 = (0.0, 0.0, 0.0)
    scale: float = MPREFAB_SCALE_DEFAULT
    skin: int = 0
    solid: bool = True
    emit_vis_blockers: bool = True
    emit_zones: bool = True
    bounds_min_hu: Vec3 = (-48.0, -48.0, 0.0)
    bounds_max_hu: Vec3 = (48.0, 48.0, 96.0)
    vis_blockers: tuple[MprefabVisBlocker, ...] = ()
    zones: tuple[MprefabZone, ...] = ()
    label: str = ""
    source_format: str = ""
    collision_mode: str = ""
    collision_hull_bounds_hu: tuple[tuple[Vec3, Vec3], ...] = ()
    collision_hulls: tuple[MprefabCollisionHull, ...] = ()

    def __post_init__(self) -> None:
        iid = str(self.instance_id or "").strip() or "mprefab_001"
        aid = validate_mprefab_asset_id(self.asset_id)
        mpath = normalize_mprefab_posix_path(self.model_path)
        orig = _as_vec3(self.origin, "origin")
        ang = _as_vec3(self.angles, "angles")
        ang = (ang[0], ang[1] % 360.0, ang[2])
        q_scale = validate_mprefab_scale(self.scale, strict_grid=False)
        bmin = _as_vec3(self.bounds_min_hu, "bounds_min_hu")
        bmax = _as_vec3(self.bounds_max_hu, "bounds_max_hu")
        norm_min = (min(bmin[0], bmax[0]), min(bmin[1], bmax[1]), min(bmin[2], bmax[2]))
        norm_max = (max(bmin[0], bmax[0]), max(bmin[1], bmax[1]), max(bmin[2], bmax[2]))
        object.__setattr__(self, "instance_id", iid)
        object.__setattr__(self, "asset_id", aid)
        object.__setattr__(self, "bundle_path", str(self.bundle_path or "").strip())
        object.__setattr__(self, "model_path", mpath)
        object.__setattr__(self, "origin", orig)
        object.__setattr__(self, "angles", ang)
        object.__setattr__(self, "scale", q_scale)
        object.__setattr__(self, "skin", max(0, int(self.skin)))
        object.__setattr__(self, "solid", bool(self.solid))
        object.__setattr__(self, "emit_vis_blockers", bool(self.emit_vis_blockers))
        object.__setattr__(self, "emit_zones", bool(self.emit_zones))
        object.__setattr__(self, "bounds_min_hu", norm_min)
        object.__setattr__(self, "bounds_max_hu", norm_max)
        object.__setattr__(self, "vis_blockers", tuple(self.vis_blockers))
        object.__setattr__(self, "zones", tuple(self.zones))
        object.__setattr__(self, "label", str(self.label or "").strip())
        object.__setattr__(self, "source_format", str(self.source_format or "").strip().lower())
        object.__setattr__(self, "collision_mode", str(self.collision_mode or "").strip().lower())
        parsed_hulls = parse_collision_hulls(self.collision_hulls)
        parsed_bounds = _parse_hull_bounds(self.collision_hull_bounds_hu)
        if not parsed_bounds and parsed_hulls:
            parsed_bounds = hull_bounds_from_collision_hulls(parsed_hulls)
        object.__setattr__(self, "collision_hull_bounds_hu", parsed_bounds)
        object.__setattr__(self, "collision_hulls", parsed_hulls)

    @property
    def scaled_bounds_min_hu(self) -> Vec3:
        return scale_bounds_hu(self.bounds_min_hu, self.bounds_max_hu, self.scale)[0]

    @property
    def scaled_bounds_max_hu(self) -> Vec3:
        return scale_bounds_hu(self.bounds_min_hu, self.bounds_max_hu, self.scale)[1]

    @property
    def scaled_size_hu(self) -> Vec3:
        mn, mx = scale_bounds_hu(self.bounds_min_hu, self.bounds_max_hu, self.scale)
        return (mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2])

    def to_prefab_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": MPREFAB_PREFAB_KIND,
            "id": self.instance_id,
            "asset_id": self.asset_id,
            "bundle_path": self.bundle_path,
            "model_path": self.model_path,
            "origin": [round(self.origin[0], 4), round(self.origin[1], 4), round(self.origin[2], 4)],
            "angles": [round(self.angles[0], 3), round(self.angles[1], 3), round(self.angles[2], 3)],
            "bounds_min_hu": [round(v, 4) for v in self.bounds_min_hu],
            "bounds_max_hu": [round(v, 4) for v in self.bounds_max_hu],
        }
        if not is_identity_scale(self.scale):
            out["scale"] = round(float(self.scale), 2)
        if self.skin != 0:
            out["skin"] = int(self.skin)
        if not self.solid:
            out["solid"] = False
        if not self.emit_vis_blockers:
            out["emit_vis_blockers"] = False
        if not self.emit_zones:
            out["emit_zones"] = False
        if self.vis_blockers:
            out["vis_blockers"] = [vb.to_dict() for vb in self.vis_blockers]
        if self.zones:
            out["zones"] = [z.to_dict() for z in self.zones]
        if self.label:
            out["label"] = self.label
        if self.source_format:
            out["source_format"] = self.source_format
        if self.collision_mode:
            out["collision_mode"] = self.collision_mode
        if self.collision_hull_bounds_hu:
            out["collision_hull_bounds_hu"] = [
                [[round(v, 4) for v in mn], [round(v, 4) for v in mx]] for mn, mx in self.collision_hull_bounds_hu
            ]
        if self.collision_hulls:
            out["collision_hulls"] = [h.to_dict() for h in self.collision_hulls]
        return out

    @classmethod
    def from_prefab_dict(cls, data: Any) -> "VmfMprefabInstance | None":
        if not isinstance(data, Mapping) or str(data.get("kind", "")).strip() != MPREFAB_PREFAB_KIND:
            return None
        iid = str(data.get("id") or data.get("instance_id") or "").strip()
        if not iid or "asset_id" not in data or "origin" not in data:
            return None
        try:
            aid = validate_mprefab_asset_id(str(data["asset_id"]))
            mpath = str(data.get("model_path") or f"{MPREFAB_MODEL_ROOT_POSIX}/{aid}/{aid}.mdl")
            origin = _as_vec3(data["origin"], "origin")
            angles = _as_vec3(data["angles"], "angles") if data.get("angles") is not None else (0.0, 0.0, 0.0)
            scale = float(data.get("scale", MPREFAB_SCALE_DEFAULT))
            bmin = (
                _as_vec3(data["bounds_min_hu"], "bounds_min_hu")
                if data.get("bounds_min_hu") is not None
                else (-48.0, -48.0, 0.0)
            )
            bmax = (
                _as_vec3(data["bounds_max_hu"], "bounds_max_hu")
                if data.get("bounds_max_hu") is not None
                else (48.0, 48.0, 96.0)
            )
            vbs = tuple(MprefabVisBlocker.from_dict(vb) for vb in data.get("vis_blockers", ()))
            zones = tuple(MprefabZone.from_dict(z) for z in data.get("zones", ()))
        except (KeyError, TypeError, ValueError):
            return None
        return cls(
            instance_id=iid,
            asset_id=aid,
            bundle_path=str(data.get("bundle_path") or ""),
            model_path=mpath,
            origin=origin,
            angles=angles,
            scale=scale,
            skin=int(data.get("skin", 0)),
            solid=bool(data.get("solid", True)),
            emit_vis_blockers=bool(data.get("emit_vis_blockers", True)),
            emit_zones=bool(data.get("emit_zones", True)),
            bounds_min_hu=bmin,
            bounds_max_hu=bmax,
            vis_blockers=vbs,
            zones=zones,
            label=str(data.get("label") or ""),
            source_format=str(data.get("source_format") or ""),
            collision_mode=str(data.get("collision_mode") or ""),
            collision_hull_bounds_hu=_parse_hull_bounds(data.get("collision_hull_bounds_hu")),
            collision_hulls=parse_collision_hulls(data.get("collision_hulls")),
        )

    @classmethod
    def from_definition(
        cls,
        instance_id: str,
        definition: MprefabDefinition,
        origin: Vec3,
        *,
        yaw_degrees: float = 0.0,
        scale: float = MPREFAB_SCALE_DEFAULT,
        skin: int = 0,
        solid: bool = True,
        emit_vis_blockers: bool = True,
        emit_zones: bool = True,
        label: str = "",
    ) -> "VmfMprefabInstance":
        return cls(
            instance_id=instance_id,
            asset_id=definition.asset_id,
            bundle_path=definition.bundle_path,
            model_path=definition.model_path,
            origin=origin,
            angles=(0.0, float(yaw_degrees) % 360.0, 0.0),
            scale=scale,
            skin=skin,
            solid=bool(solid and definition.is_solid),
            emit_vis_blockers=emit_vis_blockers,
            emit_zones=emit_zones,
            bounds_min_hu=definition.bounds_min_hu,
            bounds_max_hu=definition.bounds_max_hu,
            vis_blockers=definition.vis_blockers,
            zones=definition.zones,
            label=label,
            source_format=definition.source_format,
            collision_mode=definition.collision_mode if definition.source_format == "glb" else "",
            collision_hull_bounds_hu=definition.collision_hull_bounds_hu,
            collision_hulls=definition.collision_hulls,
        )


# ------------------------------------------------------------------ VMF Sidecar Slot Helpers (VMF 6b parity)


def extract_vmf_mprefabs(overlay: "VmfOverlayDocument") -> tuple[VmfMprefabInstance, ...]:
    """Return all typed ``kind='mprefab'`` entries from ``overlay.prefab_instances``."""

    out: list[VmfMprefabInstance] = []
    for item in overlay.prefab_instances:
        parsed = VmfMprefabInstance.from_prefab_dict(item)
        if parsed is not None:
            out.append(parsed)
    return tuple(out)


def next_vmf_mprefab_id(overlay: "VmfOverlayDocument") -> str:
    used = {m.instance_id for m in extract_vmf_mprefabs(overlay)}
    idx = 1
    while f"mprefab_{idx:03d}" in used:
        idx += 1
    return f"mprefab_{idx:03d}"


def upsert_vmf_mprefab(
    overlay: "VmfOverlayDocument",
    instance: VmfMprefabInstance,
) -> "VmfOverlayDocument":
    """Upsert ``instance`` into ``overlay.prefab_instances``, preserving ``func_instance`` & foreign dicts."""

    kept: list[dict[str, Any]] = []
    for item in overlay.prefab_instances:
        parsed = VmfMprefabInstance.from_prefab_dict(item)
        if parsed is not None and parsed.instance_id == instance.instance_id:
            continue
        kept.append(item)
    kept.append(instance.to_prefab_dict())
    return replace(overlay, prefab_instances=tuple(kept))


def remove_vmf_mprefab(
    overlay: "VmfOverlayDocument",
    instance_id: str,
) -> "VmfOverlayDocument":
    """Remove one ``kind='mprefab'`` entry by ID, preserving ``func_instance`` & foreign dicts."""

    kept = tuple(
        item
        for item in overlay.prefab_instances
        if (parsed := VmfMprefabInstance.from_prefab_dict(item)) is None
        or parsed.instance_id != instance_id
    )
    if len(kept) == len(overlay.prefab_instances):
        return overlay
    return replace(overlay, prefab_instances=kept)


__all__ = [
    "MPREFAB_ASSET_ID_RE",
    "MPREFAB_MODEL_NAMESPACE",
    "MPREFAB_MODEL_ROOT_POSIX",
    "MPREFAB_PREFAB_KIND",
    "MPREFAB_SCALE_DEFAULT",
    "MPREFAB_SCALE_MAX",
    "MPREFAB_SCALE_MIN",
    "MPREFAB_SCALE_STEP",
    "MPREFAB_SCHEMA_VERSION",
    "MPREFAB_VIS_BLOCKER_MATERIAL",
    "MprefabAABB",
    "MprefabCollisionHull",
    "MprefabDefinition",
    "MprefabInstance",
    "MprefabVisBlocker",
    "MprefabZone",
    "VmfMprefabInstance",
    "WorldMprefabZone",
    "collect_mprefab_build_obstacles",
    "collect_mprefab_playtest_obbs",
    "collect_vmf_mprefab_build_obstacles",
    "collect_vmf_mprefab_playtest_obbs",
    "extract_vmf_mprefabs",
    "inscribed_world_vis_aabb",
    "is_identity_scale",
    "map_mprefab_zone_type",
    "mprefab_symmetric_yaw",
    "mprefab_symmetry_bucket_key",
    "mprefab_world_obb_tuple",
    "next_vmf_mprefab_id",
    "normalize_mprefab_posix_path",
    "quantize_mprefab_scale",
    "remove_vmf_mprefab",
    "resolve_mprefab_counterpart_asset_id",
    "resolve_mprefab_world_vis_blockers",
    "resolve_rotated_obbs_xy",
    "scale_bounds_hu",
    "transform_mprefab_zone_to_world",
    "upsert_vmf_mprefab",
    "validate_mprefab_asset_id",
    "validate_mprefab_scale",
]
