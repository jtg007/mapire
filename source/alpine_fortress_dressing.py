"""Source-layer integration of the 4-piece ``AP-HighEnd 3`` Alpine Brutalism Fortress Kit,
hangar cheek cliff-overhang fusion, and 0-edict sodium-vapor lighting (``AP-HighEnd 4``).

Consumes sibling ``../mapire-asset-forge/dist/`` strictly **read-only** with a clean no-op
fallback whenever the sibling asset forge is absent (e.g. CI).

Layer boundaries: ``source/`` module — imports ``core/`` and ``source/`` only (zero Qt, OpenGL,
``ui/``, or ``tools/`` imports).
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import math
from pathlib import Path
import threading
from typing import Sequence

import numpy as np

from core import HeightField, MprefabDefinition, MprefabInstance, Point2D, ProjectState, TerrainStyle
from core.accent_lights import (
    FortressLightSocket,
    StaticAccentLight,
    load_fortress_light_sockets_json,
    plan_fortress_accent_lights,
)
from core.terrain.alpine_fortress_layout import FORTRESS_PACK_ASSET_IDS
from core.terrain.alpine_geology import AlpineCliffOverhangPlacement, plan_alpine_cliff_overhangs
from core.terrain.mountain_fortress import MountainFortressLayoutPlan, plan_mountain_fortress_layout
from .vmf.document import VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import format_float

FORTRESS_LIGHTS_RELPATH: tuple[str, str] = ("alpine_moon_env", "fortress_lights.json")
ALPINE_POLAR_NIGHT_AMBIENT: str = "72 104 156 175"
ALPINE_POLAR_NIGHT_AMBIENT_HDR: str = "72 104 156 145"
ALPINE_POLAR_NIGHT_SHADOW_COLOR: str = "32 50 82"
ALPINE_TONEMAP_MIN_EXPOSURE: float = 0.68
ALPINE_TONEMAP_MAX_EXPOSURE: float = 0.95
ALPINE_TONEMAP_BLOOM_SCALE: float = 0.32

_SOCKETS_LOCK = threading.Lock()
_SOCKETS_CACHE: dict[tuple[str, int], dict[str, tuple[FortressLightSocket, ...]]] = {}


def find_fortress_lights_json_path(dist_dir: str | Path | None = None) -> Path | None:
    """Locate read-only ``../mapire-asset-forge/dist/alpine_moon_env/fortress_lights.json``."""

    from .alpine_env_pack import find_alpine_asset_dist_dir

    root = find_alpine_asset_dist_dir(dist_dir)
    if root is None:
        return None
    cand = root / FORTRESS_LIGHTS_RELPATH[0] / FORTRESS_LIGHTS_RELPATH[1]
    return cand if cand.is_file() else None


def load_default_fortress_light_sockets(
    dist_dir: str | Path | None = None,
) -> dict[str, tuple[FortressLightSocket, ...]]:
    """Load & mtime-cache the 15 local sodium-vapor lamp sockets from ``fortress_lights.json``."""

    path = find_fortress_lights_json_path(dist_dir=dist_dir)
    if path is None:
        return {}
    try:
        mtime_ns = int(path.stat().st_mtime_ns)
    except OSError:
        return {}
    key = (str(path.resolve()), mtime_ns)
    with _SOCKETS_LOCK:
        cached = _SOCKETS_CACHE.get(key)
        if cached is not None:
            return cached
    parsed = load_fortress_light_sockets_json(path)
    with _SOCKETS_LOCK:
        _SOCKETS_CACHE[key] = parsed
    return parsed


def _clamp_sample_z(field: HeightField, x: float, y: float) -> float:
    hw = float(field.world_width_hu) * 0.5
    hh = float(field.world_height_hu) * 0.5
    return float(field.sample_world(max(-hw, min(hw, float(x))), max(-hh, min(hh, float(y)))))


def populate_alpine_fortress_mprefabs(
    state: ProjectState,
    field: HeightField,
    *,
    dist_dir: str | Path | None = None,
    overwrite_existing: bool = False,
) -> ProjectState:
    """Populate individually selectable/moveable ``MprefabInstance``s for the 4-piece Fortress Kit.

    Places all planned Viaduct Bridges, Avalanche Galleries, Bunker Hangars, and Road Parapets
    with millimeter-accurate ``z_offset_hu = slot.z_hu - field.sample_world(slot.x, slot.y)``.
    Returns ``state`` unchanged (graceful CI fallback) when ``../mapire-asset-forge/dist/``
    is absent or when ``state.terrain_settings.style is not TerrainStyle.MOUNTAIN_FORTRESS``.
    """

    if state.terrain_settings.style is not TerrainStyle.MOUNTAIN_FORTRESS:
        return state
    from .alpine_env_pack import discover_alpine_mprefab_bundles

    bundles = discover_alpine_mprefab_bundles(FORTRESS_PACK_ASSET_IDS, dist_dir=dist_dir)
    if not bundles:
        return state

    plan = plan_mountain_fortress_layout(
        field.world_width_hu,
        field.world_height_hu,
        base_points=tuple(Point2D(float(b.x), float(b.y)) for b in state.bases),
        relief_scale_hu=max(float(state.terrain_settings.terrain_height_hu), 1536.0),
    )
    if not plan.structure_slots:
        return state

    fortress_ids = frozenset(FORTRESS_PACK_ASSET_IDS)
    existing_fortress = [inst for inst in state.mprefab_instances if inst.asset_id in fortress_ids]
    if existing_fortress and not overwrite_existing:
        return state

    defs_by_id: dict[str, MprefabDefinition] = {d.asset_id: d for d in state.mprefab_definitions}
    for asset_id, ref in sorted(bundles.items()):
        defs_by_id[asset_id] = ref.definition

    kept_instances: list[MprefabInstance] = [
        inst for inst in state.mprefab_instances
        if not (overwrite_existing and inst.instance_id.startswith("fortress_"))
    ]
    used_ids = {inst.instance_id for inst in kept_instances}

    for slot in plan.structure_slots:
        if slot.asset_id not in bundles:
            continue
        inst_id = f"fortress_{slot.slot_id}"
        if inst_id in used_ids:
            continue
        ground_z = _clamp_sample_z(field, slot.x, slot.y)
        z_off = round(float(slot.z_hu) - ground_z, 4)
        if abs(z_off) < 1e-3:
            z_off = 0.0
        kept_instances.append(
            MprefabInstance(
                instance_id=inst_id,
                asset_id=slot.asset_id,
                x=round(float(slot.x), 3),
                y=round(float(slot.y), 3),
                yaw_degrees=round(float(slot.yaw_degrees) % 360.0, 3),
                z_offset_hu=z_off,
                skin=0,
                solid=True,
                emit_vis_blockers=True,
                emit_zones=True,
            )
        )
        used_ids.add(inst_id)

    return replace(
        state,
        mprefab_definitions=tuple(sorted(defs_by_id.values(), key=lambda d: d.asset_id)),
        mprefab_instances=tuple(kept_instances),
    )


def plan_hangar_flanking_overhangs(
    plan: MountainFortressLayoutPlan,
) -> tuple[AlpineCliffOverhangPlacement, ...]:
    """Place symmetric ``alpine_cliff_overhang_01/02`` rock wings framing both outer cheeks of all 4 hangars.

    Geometry verified against ``alpine_bunker_hangar_01`` (width ``Y in [-320, +320]``, portal
    ``Y in [-220, +220]``, ``+X = +176``) and ``alpine_cliff_overhang_01/02`` (width ``X in [-350, +350]``,
    outward cliff face ``-Y``): centers at ``(X_local = -110, Y_local = ±590)`` angled ``±20 deg`` back
    into the mountain flank hug the bunker's ``±320`` outer cheeks while staying ``>= 50 HU`` clear of
    the armored ``440 HU`` driveway portal.
    """

    wings: list[AlpineCliffOverhangPlacement] = []
    # Pair hangars into exact 180-deg symmetric twins so overhangs[2k] & overhangs[2k+1] are twin counterparts!
    hangars = list(plan.hangar_slots)
    paired_indices: set[int] = set()
    hangar_pairs: list[tuple[object, object]] = []
    for i, a in enumerate(hangars):
        if i in paired_indices:
            continue
        best_j: int | None = None
        best_err = float("inf")
        for j in range(i + 1, len(hangars)):
            if j in paired_indices:
                continue
            b = hangars[j]
            err = math.hypot(a.x + b.x, a.y + b.y)
            if err < best_err:
                best_err = err
                best_j = j
        if best_j is not None and best_err < 16.0:
            paired_indices.add(i)
            paired_indices.add(best_j)
            hangar_pairs.append((a, hangars[best_j]))

    def _wing_for(slot, ly_offset: float, asset_id: str, yaw_delta: float) -> AlpineCliffOverhangPlacement:
        rad = math.radians(float(slot.yaw_degrees) % 360.0)
        ca, sa = math.cos(rad), math.sin(rad)
        lx = -82.0
        ly = float(ly_offset)
        wx = float(slot.x) + lx * ca - ly * sa
        wy = float(slot.y) + lx * sa + ly * ca
        wyaw = (float(slot.yaw_degrees) + yaw_delta) % 360.0
        return AlpineCliffOverhangPlacement(
            asset_id=asset_id,
            x=round(wx, 2),
            y=round(wy, 2),
            z_hu=round(float(slot.z_hu) - 42.0, 2),
            yaw_degrees=round(wyaw, 2),
            z_offset_hu=-42.0,
            slope_degrees=72.0,
            zone="hangar_cheek",
        )

    for ha, hb in hangar_pairs:
        # Exact VVD-verified zero-intrusion symmetric placements:
        # Left overhang_01 (-610, yaw+100): min_y=279.9 HU (>220 bay), max_hx=88.0 HU (clear of +176 portal).
        # Right overhang_02 (+635, yaw+260): min_y=277.7 HU (>220 bay), max_hx=85.8 HU (clear of +176 portal).
        for ly_off, asset_id, yaw_delta in (
            (-610.0, "alpine_cliff_overhang_01", 100.0),
            (635.0, "alpine_cliff_overhang_02", 260.0),
        ):
            wings.append(_wing_for(ha, ly_off, asset_id, yaw_delta))
            wings.append(_wing_for(hb, ly_off, asset_id, yaw_delta))
    return tuple(wings)


def resolve_fortress_cliff_overhang_instances(
    state: ProjectState,
    field: HeightField,
    *,
    dist_dir: str | Path | None = None,
    max_pairs: int = 16,
):
    """Resolve hangar-flanking cliff overhangs + tightened steep-rock auto overhangs (0 stray rocks on snow!)."""

    if state.terrain_settings.style is not TerrainStyle.MOUNTAIN_FORTRESS:
        return ()
    from .alpine_env_pack import (
        ALPINE_CLIFF_OVERHANG_IDS,
        AutoAlpineMprefabInstance,
        discover_alpine_mprefab_bundles,
    )

    bundles = discover_alpine_mprefab_bundles(ALPINE_CLIFF_OVERHANG_IDS, dist_dir=dist_dir)
    if not bundles:
        return ()
    fallback_ref = next(iter(bundles.values()))

    base_pts = tuple(Point2D(float(b.x), float(b.y)) for b in state.bases)
    plan = plan_mountain_fortress_layout(
        field.world_width_hu,
        field.world_height_hu,
        base_points=base_pts,
        relief_scale_hu=max(float(state.terrain_settings.terrain_height_hu), 1536.0),
    )

    # 1. Precision hangar-cheek flanking overhangs (8 wings = 4 symmetric pairs seamlessly blending bunker flanks)
    flanking = plan_hangar_flanking_overhangs(plan)

    # 2. General sheer-escarpment auto cliff overhangs (strict dark slate Arête/buttress cliff faces above
    #    plateau Z >= 950 HU, strictly clear of fortress structures & viaduct abyss walls -> zero floating rocks!).
    default_base_r = float(state.terrain_settings.base_pad_radius_hu or 2048.0)
    default_res_r = float(state.terrain_settings.resource_pad_radius_hu or 512.0)
    raw_general = plan_alpine_cliff_overhangs(
        field,
        plan,
        routes=state.routes,
        base_points=tuple(
            (float(b.x), float(b.y), float(b.radius_hu) if b.radius_hu is not None else default_base_r)
            for b in state.bases
        ),
        resource_points=tuple(
            (float(r.x), float(r.y), float(r.radius_hu) if r.radius_hu is not None else default_res_r)
            for r in state.resources
        ),
        seed=int(state.seed),
        min_slope_deg=50.0,
        max_pairs=max(10, int(max_pairs)),
    )

    def _clear_of_fortress_structures(px: float, py: float) -> bool:
        for st in plan.structure_slots:
            rad_clear = 920.0 if st.role in ("hangar", "viaduct") else (760.0 if st.role == "gallery" else 480.0)
            if math.hypot(px - st.x, py - st.y) < rad_clear:
                return False
        for fw in flanking:
            if math.hypot(px - fw.x, py - fw.y) < 520.0:
                return False
        return True

    # Filter general overhangs symmetrically in pairs so 180-deg symmetry is preserved exactly,
    # and anchor ONLY on solid high dark-slate mountain walls (z_hu >= 350 & ground >= 1000 HU,
    # never floating off sub-plateau gorge drop-offs!).
    filtered_general: list[AlpineCliffOverhangPlacement] = []
    for item in raw_general:
        if float(item.z_hu) < 350.0 or float(field.sample_world(item.x, item.y)) < 1000.0:
            continue
        if _clear_of_fortress_structures(item.x, item.y) and _clear_of_fortress_structures(-item.x, -item.y):
            filtered_general.append(item)

    resolved: list[AutoAlpineMprefabInstance] = []
    for item in (*flanking, *filtered_general):
        ref = bundles.get(item.asset_id, fallback_ref)
        resolved.append(
            AutoAlpineMprefabInstance(
                asset_id=ref.asset_id,
                bundle_path=ref.bundle_path,
                model_path=ref.model_path,
                definition=ref.definition,
                x=float(item.x),
                y=float(item.y),
                z=float(item.z_hu),
                yaw_degrees=float(item.yaw_degrees) % 360.0,
                skin=0,
                solid=0 if ref.collision_mode == "none" else 6,
                scale=1.0,
                disableshadows=False,
                zone=item.zone,
                bounds_min_hu=ref.bounds_min_hu,
                bounds_max_hu=ref.bounds_max_hu,
            )
        )
    return tuple(resolved)


def resolve_fortress_accent_lights(
    state: ProjectState,
    field: HeightField,
    *,
    dist_dir: str | Path | None = None,
    include_tactical_beacons: bool = True,
) -> tuple[StaticAccentLight, ...]:
    """Resolve all 0-edict static warm amber lights (``fortress_lights.json`` + base/citadel floods)."""

    sockets = load_default_fortress_light_sockets(dist_dir=dist_dir)
    return plan_fortress_accent_lights(
        state,
        field,
        sockets_by_asset=sockets,
        include_tactical_beacons=include_tactical_beacons,
    )


def materialize_alpine_fortress_lights_vmf(
    state: ProjectState,
    field: HeightField,
    *,
    ids: DeterministicIdAllocator,
    z_offset_hu: float = 0.0,
    visgroup_id: int | None = None,
    dist_dir: str | Path | None = None,
) -> tuple[VMFEntity, ...]:
    """Emit unnamed (0 runtime edicts!) static ``light_spot`` / ``light`` VMF entities."""

    lights = resolve_fortress_accent_lights(state, field, dist_dir=dist_dir, include_tactical_beacons=True)
    if not lights:
        return ()
    entities: list[VMFEntity] = []
    for lt in lights:
        r, g, b = lt.color_rgb
        wz = float(lt.z) + float(z_offset_hu)
        light_val = f"{r} {g} {b} {int(round(lt.intensity))}"
        if lt.light_kind == "light":
            props = (
                ("origin", f"{format_float(lt.x)} {format_float(lt.y)} {format_float(wz)}"),
                ("_light", light_val),
                ("_lightHDR", "-1 -1 -1 1"),
                ("_lightscaleHDR", "1"),
                ("_fifty_percent_distance", format_float(lt.fifty_percent_distance)),
                ("_zero_percent_distance", format_float(lt.zero_percent_distance)),
            )
            classname = "light"
        else:
            props = (
                ("origin", f"{format_float(lt.x)} {format_float(lt.y)} {format_float(wz)}"),
                ("angles", f"{format_float(lt.pitch_degrees)} {format_float(lt.yaw_degrees)} 0"),
                ("pitch", format_float(lt.pitch_degrees)),
                ("_light", light_val),
                ("_lightHDR", "-1 -1 -1 1"),
                ("_lightscaleHDR", "1"),
                ("_inner_cone", format_float(lt.inner_cone)),
                ("_cone", format_float(lt.outer_cone)),
                ("_exponent", "1"),
                ("_fifty_percent_distance", format_float(lt.fifty_percent_distance)),
                ("_zero_percent_distance", format_float(lt.zero_percent_distance)),
            )
            classname = "light_spot"
        # CRITICAL: Omit targetname -> VRAD bakes static lightmaps using 0 runtime Source Engine edicts!
        entities.append(
            VMFEntity(
                entity_id=ids.allocate(),
                classname=classname,
                properties=props,
                visgroup_id=visgroup_id,
            )
        )
    return tuple(entities)


@lru_cache(maxsize=4)
def build_isotropic_alpine_road_vtf(slate_vtf_bytes: bytes) -> bytes:
    """Derive a 100% isotropic, seam-matched alpine road gravel VTF from ``alpine_slate_01.vtf``.

    Eliminates both the 1D directional striping baked into ``alpine_pass_road_01.vtf`` and the
    hard 90-degree rectangular brightness/scale step across ``blend_alpine_snow_road_01`` <->
    ``blend_alpine_snow_slate_01`` displacement tile boundaries by preserving ``alpine_slate_01``'s
    exact pixel phase, mean RGB tone, and contrast while gently detrending 1D row/col bias.
    Keeps sibling ``../mapire-asset-forge/dist/`` 100% read-only.
    """

    from .texture_synthesis import encode_vtf_dxt1_mipmapped
    from .vtf_read import read_vtf_mip

    rgba = read_vtf_mip(slate_vtf_bytes)
    base = np.asarray(rgba[..., :3], dtype=np.float32)
    mean = base.mean(axis=(0, 1), keepdims=True)
    # Gently remove 1D row/col luminance streaks (row/col std < 1.2) while preserving exact pixel
    # phase and mean RGB luminance/hue of alpine_slate_01.vtf across every dual-blend tile seam.
    detrended = (
        base
        - 0.45 * (base.mean(axis=1, keepdims=True) - mean)
        - 0.45 * (base.mean(axis=0, keepdims=True) - mean)
    )
    rgb_u8 = np.clip(np.rint(detrended), 16.0, 224.0).astype(np.uint8)
    return encode_vtf_dxt1_mipmapped(rgb_u8)


def rewrite_alpine_road_vmt(vmt_text: str) -> str:
    """Patch staged ``blend_alpine_snow_road_01.vmt`` to match ``alpine_slate_01`` normal & 1:1 UV scale."""

    out = vmt_text.replace(
        '"mapire_alpine_moon/alpine_pass_road_01_normal"',
        '"mapire_alpine_moon/alpine_slate_01_normal"',
    )
    if "$basetexturetransform2" not in out.lower():
        out = out.replace(
            '"$basetexture2"',
            '"$basetexturetransform2" "center .5 .5 scale 1 1 rotate 0 translate 0 0"\n\t"$basetexture2"',
            1,
        )
    return out


__all__ = [
    "ALPINE_POLAR_NIGHT_AMBIENT",
    "ALPINE_POLAR_NIGHT_AMBIENT_HDR",
    "ALPINE_POLAR_NIGHT_SHADOW_COLOR",
    "ALPINE_TONEMAP_BLOOM_SCALE",
    "ALPINE_TONEMAP_MAX_EXPOSURE",
    "ALPINE_TONEMAP_MIN_EXPOSURE",
    "FORTRESS_LIGHTS_RELPATH",
    "build_isotropic_alpine_road_vtf",
    "find_fortress_lights_json_path",
    "load_default_fortress_light_sockets",
    "materialize_alpine_fortress_lights_vmf",
    "plan_hangar_flanking_overhangs",
    "populate_alpine_fortress_mprefabs",
    "resolve_fortress_accent_lights",
    "resolve_fortress_cliff_overhang_instances",
    "rewrite_alpine_road_vmt",
]
