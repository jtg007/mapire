"""Source-layer VIS-Helper volume exporter (``mapire_vis_helpers``) & Auto-``env_cubemap`` planner (VMF 5c).

Exports:
- Buried ``tools/toolsnodraw`` world brushes (``kind="vis_blocker"``)
- Horizontal ``tools/toolshint`` / ``tools/toolsskip`` separation planes (``kind="hint_plane"``)
- Upper-air ``func_viscluster`` brush entities with ``tools/toolstrigger`` (``kind="func_viscluster"``)
all tagged in the dedicated ``mapire_vis_helpers`` Hammer visgroup without mutating the base VMF.

Also plans deterministic Auto-``env_cubemap`` placements for any loaded VMF scene by bridging
its anchors, overlay routes, water volumes, and primary heightfield into
:func:`source.cubemaps.plan_auto_cubemaps` and refining each cubemap's Z elevation against the
exact 3D ``TriangleBVH`` (respecting multi-level floors, water surfaces, and ceiling clearance).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from srctools import VMF, Vec

from core.block_zones import SOURCE_SAFE_COORD_LIMIT_HU, clamp_source_span
from core.layout import Base, Faction, Junction, Point2D, Resource, Route, RouteType
from core.project_state import ProjectState
from core.scene.vmf_backend import VmfOverlaySceneBackend
from core.terrain.heightfield import HeightField
from core.scene.vmf_vis_helpers import (
    AUTO_CUBEMAP_MARKER_KEY,
    VIS_HELPER_MIN_THICKNESS_HU,
    VmfAutoCubemapPlan,
    VmfCubemapProposal,
    VmfVisHelperVolume,
)

from ..cubemaps import (
    DEFAULT_CUBEMAP_HEIGHT_OFFSET_HU,
    DEFAULT_CUBEMAP_SIZE,
    plan_auto_cubemaps,
)
from ..vis_optimization import (
    VIS_BLOCKER_MATERIAL,
    VIS_CLUSTER_MATERIAL,
    VIS_HINT_MATERIAL,
    VIS_SKIP_MATERIAL,
)
from .srctools_adapter import find_or_create_visgroup

VISGROUP_MAPIRE_VIS_HELPERS = "mapire_vis_helpers"
_VISGROUP_VIS_HELPERS_RGB = (245, 166, 35)


@dataclass(frozen=True)
class VmfVisHelpersExportSummary:
    """Structured result of exporting ``vis_helper_volumes`` into a ``srctools.VMF``."""

    visgroup_id: int | None = None
    visgroup_name: str | None = None
    blocker_solids_added: int = 0
    hint_solids_added: int = 0
    viscluster_entities_added: int = 0
    world_solid_ids: tuple[int, ...] = ()

    @property
    def total_volumes_added(self) -> int:
        return self.blocker_solids_added + self.hint_solids_added + self.viscluster_entities_added


def export_vis_helper_volumes_to_vmf(
    vmf: VMF,
    volumes: Sequence[VmfVisHelperVolume],
) -> VmfVisHelpersExportSummary:
    """Deterministically materialize ``vis_helper_volumes`` into *vmf* under ``mapire_vis_helpers``."""
    ordered = sorted(volumes, key=lambda v: v.volume_id)
    if not ordered:
        return VmfVisHelpersExportSummary()

    vg = find_or_create_visgroup(vmf, VISGROUP_MAPIRE_VIS_HELPERS, _VISGROUP_VIS_HELPERS_RGB)
    blocker_count = 0
    hint_count = 0
    cluster_count = 0
    world_solid_ids: list[int] = []

    for vol in ordered:
        x0, x1 = clamp_source_span(
            vol.bounds_min[0],
            vol.bounds_max[0],
            limit=SOURCE_SAFE_COORD_LIMIT_HU,
            min_span=VIS_HELPER_MIN_THICKNESS_HU,
        )
        y0, y1 = clamp_source_span(
            vol.bounds_min[1],
            vol.bounds_max[1],
            limit=SOURCE_SAFE_COORD_LIMIT_HU,
            min_span=VIS_HELPER_MIN_THICKNESS_HU,
        )
        z0, z1 = clamp_source_span(
            vol.bounds_min[2],
            vol.bounds_max[2],
            limit=SOURCE_SAFE_COORD_LIMIT_HU,
            min_span=VIS_HELPER_MIN_THICKNESS_HU,
        )
        pmin, pmax = Vec(x0, y0, z0), Vec(x1, y1, z1)

        if vol.kind == "vis_blocker":
            prism = vmf.make_prism(pmin, pmax, mat=VIS_BLOCKER_MATERIAL)
            prism.solid.editor_color = Vec(245, 148, 36)
            prism.solid.visgroup_ids.add(vg.id)
            vmf.add_brush(prism.solid)
            world_solid_ids.append(int(prism.solid.id))
            blocker_count += 1
        elif vol.kind == "hint_plane":
            prism = vmf.make_prism(pmin, pmax, mat=VIS_SKIP_MATERIAL)
            prism.bottom.mat = VIS_HINT_MATERIAL
            prism.solid.editor_color = Vec(40, 210, 240)
            prism.solid.visgroup_ids.add(vg.id)
            vmf.add_brush(prism.solid)
            world_solid_ids.append(int(prism.solid.id))
            hint_count += 1
        elif vol.kind == "func_viscluster":
            prism = vmf.make_prism(pmin, pmax, mat=VIS_CLUSTER_MATERIAL)
            prism.solid.editor_color = Vec(138, 120, 248)
            ent = vmf.create_ent(classname="func_viscluster")
            ent.solids.append(prism.solid)
            ent.visgroup_ids.add(vg.id)
            cluster_count += 1

    return VmfVisHelpersExportSummary(
        visgroup_id=int(vg.id),
        visgroup_name=str(vg.name),
        blocker_solids_added=blocker_count,
        hint_solids_added=hint_count,
        viscluster_entities_added=cluster_count,
        world_solid_ids=tuple(sorted(world_solid_ids)),
    )


def _adapter_project_state_for_vmf(
    backend: VmfOverlaySceneBackend,
) -> tuple[ProjectState, dict[str, float]]:
    """Build a lightweight ``ProjectState`` view of VMF anchors & routes + per-label ``ref_z`` hints."""
    hf = backend.surface.primary_heightfield
    # Shift anchors into heightfield-centered local coordinates if the VMF isn't centered at (0, 0).
    cx = float(hf.min_x_hu) + 0.5 * float(hf.world_width_hu)
    cy = float(hf.min_y_hu) + 0.5 * float(hf.world_height_hu)

    map_w = max(2048.0, float(hf.world_width_hu))
    map_h = max(2048.0, float(hf.world_height_hu))
    hw, hh = map_w * 0.5 - 16.0, map_h * 0.5 - 16.0

    def _clamp_local(wx: float, wy: float) -> tuple[float, float]:
        return (
            max(-hw, min(hw, float(wx) - cx)),
            max(-hh, min(hh, float(wy) - cy)),
        )

    anchors = backend.analysis_anchors()
    ref_z_by_label: dict[str, float] = {}
    be_base: Base | None = None
    nf_base: Base | None = None
    for b in anchors.bases:
        lx, ly = _clamp_local(b.x, b.y)
        if b.faction == "BE" and be_base is None:
            be_base = Base(faction=Faction.BE, x=lx, y=ly)
            ref_z_by_label["be_base"] = float(b.z)
        elif b.faction == "NF" and nf_base is None:
            nf_base = Base(faction=Faction.NF, x=lx, y=ly)
            ref_z_by_label["nf_base"] = float(b.z)

    resources: list[Resource] = []
    for idx, res in enumerate(anchors.resources):
        lx, ly = _clamp_local(res.x, res.y)
        rid = f"res_{idx:03d}"
        resources.append(Resource(resource_id=rid, x=lx, y=ly))
        ref_z_by_label[f"resource_{rid}"] = float(res.z)

    junctions: list[Junction] = []
    for idx, cp in enumerate(anchors.cap_points):
        lx, ly = _clamp_local(cp.x, cp.y)
        jid = f"cap_{idx:03d}"
        junctions.append(Junction(junction_id=jid, x=lx, y=ly))
        ref_z_by_label[f"junction_{jid}"] = float(cp.z)

    routes: list[Route] = []
    for rt in backend.overlay.routes:
        if len(rt.points) < 2:
            continue
        pts = tuple(Point2D(*_clamp_local(px, py)) for px, py in rt.points)
        rtype = RouteType.MAIN if rt.route_type.lower() == "main" else RouteType.SIDE
        routes.append(Route(route_id=rt.route_id, route_type=rtype, points=pts, width_hu=float(rt.width_hu)))

    state = ProjectState(
        map_name=backend.scene_name or "vmf_map",
        map_width_hu=map_w,
        map_height_hu=map_h,
        be_base=be_base,
        nf_base=nf_base,
        resources=tuple(resources),
        junctions=tuple(junctions),
        routes=tuple(routes),
        auto_cubemaps_enabled=True,
    )
    return state, ref_z_by_label


def plan_vmf_auto_cubemaps(
    backend: VmfOverlaySceneBackend,
    *,
    height_offset_hu: float = DEFAULT_CUBEMAP_HEIGHT_OFFSET_HU,
    cubemap_size: int = DEFAULT_CUBEMAP_SIZE,
    min_spacing_hu: float | None = None,
    max_cubemaps: int | None = None,
    avoid_existing_cubemaps: bool = True,
) -> VmfAutoCubemapPlan:
    """Plan deterministic ``env_cubemap`` probes via :mod:`source.cubemaps` + 3D VMF BVH refinement."""
    hf = backend.surface.primary_heightfield
    cx = float(hf.min_x_hu) + 0.5 * float(hf.world_width_hu)
    cy = float(hf.min_y_hu) + 0.5 * float(hf.world_height_hu)

    water_vols = [v for v in backend.inspection_volumes() if v.category == "water"]
    water_level_hu: float | None = (
        float(max(v.bounds_max[2] for v in water_vols)) if water_vols else None
    )

    centered_hf = HeightField(
        values=hf.values,
        world_width_hu=hf.world_width_hu,
        world_height_hu=hf.world_height_hu,
        origin_x_hu=0.0,
        origin_y_hu=0.0,
    )
    adapter_state, ref_z_by_label = _adapter_project_state_for_vmf(backend)
    raw_plan = plan_auto_cubemaps(
        adapter_state,
        centered_hf,
        z_offset_hu=0.0,
        water_level_hu=water_level_hu,
        height_offset_hu=height_offset_hu,
        cubemap_size=cubemap_size,
        min_spacing_hu=min_spacing_hu,
        max_cubemaps=max_cubemaps,
        respect_state_flag=False,
    )

    # Gather existing non-auto env_cubemap positions so we never duplicate hand-placed probes
    existing_xy: list[tuple[float, float]] = []
    for obj in backend.objects.active_objects():
        if obj.classname.strip().lower() != "env_cubemap":
            continue
        is_auto = any(k == AUTO_CUBEMAP_MARKER_KEY and v == "1" for k, v in obj.kv)
        if not is_auto:
            existing_xy.append((float(obj.origin[0]), float(obj.origin[1])))

    eff_spacing = float(raw_plan.min_spacing_hu)
    dedup_dist = max(192.0, eff_spacing * 0.5)
    h_off = max(16.0, float(height_offset_hu))

    proposals: list[VmfCubemapProposal] = []
    skipped_near = 0
    for item in raw_plan.placements:
        # Map centered coordinates back into exact VMF world XY
        wx = float(item.x) + cx
        wy = float(item.y) + cy
        ix = int(round(max(-SOURCE_SAFE_COORD_LIMIT_HU + 64.0, min(SOURCE_SAFE_COORD_LIMIT_HU - 64.0, wx))))
        iy = int(round(max(-SOURCE_SAFE_COORD_LIMIT_HU + 64.0, min(SOURCE_SAFE_COORD_LIMIT_HU - 64.0, wy))))

        if avoid_existing_cubemaps and any(
            math.hypot(float(ix) - ex, float(iy) - ey) < dedup_dist for ex, ey in existing_xy
        ):
            skipped_near += 1
            continue

        # Refine surface Z via the VMF 3D BVH using anchor floor ref_z when available (handles bridges/interiors)
        anchor_ref_z = ref_z_by_label.get(item.label)
        hit = backend.surface.sample_ground(float(ix), float(iy), ref_z=anchor_ref_z)
        ground_z = float(hit.z) if hit is not None else float(hf.sample_world(float(ix), float(iy)))
        surface_z = max(ground_z, water_level_hu) if water_level_hu is not None else ground_z

        # Guard against low ceilings/bridges overhead using upward BVH raycast
        target_z = surface_z + h_off
        ceil_hit = backend.surface.raycast((float(ix), float(iy), surface_z + 4.0), (0.0, 0.0, 1.0), h_off + 32.0)
        if ceil_hit is not None and ceil_hit.z > surface_z + 16.0:
            headroom = float(ceil_hit.z) - surface_z
            if headroom <= h_off + 16.0:
                target_z = surface_z + max(16.0, headroom * 0.5)

        iz = int(round(max(-SOURCE_SAFE_COORD_LIMIT_HU + 64.0, min(SOURCE_SAFE_COORD_LIMIT_HU - 64.0, target_z))))
        proposals.append(
            VmfCubemapProposal(
                x=ix,
                y=iy,
                z=iz,
                category=item.category,
                cubemap_size=item.cubemap_size,
                label=item.label,
                surface_z_hu=round(surface_z, 2),
            )
        )

    return VmfAutoCubemapPlan(
        proposals=tuple(proposals),
        existing_cubemap_count=len(existing_xy),
        skipped_near_existing=skipped_near,
        min_spacing_hu=eff_spacing,
        water_level_hu=water_level_hu,
    )


__all__ = [
    "VISGROUP_MAPIRE_VIS_HELPERS",
    "VmfVisHelpersExportSummary",
    "export_vis_helper_volumes_to_vmf",
    "plan_vmf_auto_cubemaps",
]
