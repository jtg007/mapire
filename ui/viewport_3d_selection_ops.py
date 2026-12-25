"""Procedural bottom-bar selection commit & duplicate/mirror helpers for ``TerrainViewport3D``.

Behavior-neutral structural extraction from ``ui/viewport_3d.py`` keeping all
viewport modules cleanly under their line-count ratchets. Zero ``source.*`` imports.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from core import Faction, PropZoneKind, RouteType

from .selection_context_bar import node_ramp_warning
from .tools import SelectionKind

if TYPE_CHECKING:
    from .viewport_3d import TerrainViewport3D


def on_route_type_changed_3d(vp: TerrainViewport3D, value: str) -> None:
    if vp.selection is None or vp.selection.kind is not SelectionKind.ROUTE:
        return
    try:
        route = vp.controller.route(vp.selection.object_id)
        new_type = RouteType(value)
    except (StopIteration, ValueError):
        return
    if route.route_type is new_type:
        return
    if vp._try(lambda: vp.controller.update_route(replace(route, route_type=new_type))):
        vp.layout_edited.emit()
    vp._sync_prop_options()


def on_route_variation_committed_3d(vp: TerrainViewport3D, height_variation: float) -> None:
    if vp.selection is None or vp.selection.kind is not SelectionKind.ROUTE:
        return
    try:
        route = vp.controller.route(vp.selection.object_id)
    except StopIteration:
        return
    if abs(float(route.height_variation) - float(height_variation)) < 1e-6:
        return
    if vp._try(
        lambda: vp.controller.set_route_height_variation(
            route.route_id, float(height_variation), symmetry_mode=vp.symmetry_mode
        )
    ):
        vp.layout_edited.emit()
    vp._sync_prop_options()


def on_route_tuning_committed_3d(vp: TerrainViewport3D, payload: dict) -> None:
    if vp.selection is None or vp.selection.kind is not SelectionKind.ROUTE:
        return
    try:
        route = vp.controller.route(vp.selection.object_id)
    except StopIteration:
        return
    if vp._try(
        lambda: vp.controller.update_route_tuning(
            route.route_id,
            prop_tree_multiplier=payload.get("prop_tree_multiplier"),
            prop_rock_multiplier=payload.get("prop_rock_multiplier"),
            prop_bush_multiplier=payload.get("prop_bush_multiplier"),
            floor_undulation_hu=payload.get("floor_undulation_hu"),
            clear_floor_undulation=bool(payload.get("clear_floor_undulation", False)),
            symmetry_mode=vp.symmetry_mode,
        )
    ):
        vp.layout_edited.emit()
    vp._sync_prop_options()


def on_junction_height_committed_3d(vp: TerrainViewport3D, base_height: float) -> None:
    if vp.selection is None or vp.selection.kind is not SelectionKind.JUNCTION:
        return
    try:
        j = vp.controller.junction(vp.selection.object_id)
    except StopIteration:
        return
    if abs(float(j.base_height) - float(base_height)) < 1e-6:
        return
    if vp._try(
        lambda: vp.controller.update_junction(
            j.junction_id, base_height=float(base_height), symmetry_mode=vp.symmetry_mode
        )
    ):
        warn = node_ramp_warning(vp.controller.draft_state, "JUNCTION", j.junction_id)
        if warn:
            vp._emit_status(warn)
        vp.layout_edited.emit()
    vp._sync_prop_options()


def on_junction_variation_committed_3d(vp: TerrainViewport3D, height_variation: float) -> None:
    if vp.selection is None or vp.selection.kind is not SelectionKind.JUNCTION:
        return
    try:
        j = vp.controller.junction(vp.selection.object_id)
    except StopIteration:
        return
    if abs(float(j.height_variation) - float(height_variation)) < 1e-6:
        return
    if vp._try(
        lambda: vp.controller.update_junction(
            j.junction_id, height_variation=float(height_variation), symmetry_mode=vp.symmetry_mode
        )
    ):
        vp.layout_edited.emit()
    vp._sync_prop_options()


def on_junction_tuning_committed_3d(vp: TerrainViewport3D, payload: dict) -> None:
    if vp.selection is None or vp.selection.kind is not SelectionKind.JUNCTION:
        return
    try:
        j = vp.controller.junction(vp.selection.object_id)
    except StopIteration:
        return
    if vp._try(
        lambda: vp.controller.update_junction(
            j.junction_id,
            prop_tree_multiplier=payload.get("prop_tree_multiplier"),
            prop_rock_multiplier=payload.get("prop_rock_multiplier"),
            prop_bush_multiplier=payload.get("prop_bush_multiplier"),
            floor_undulation_hu=payload.get("floor_undulation_hu"),
            clear_floor_undulation=bool(payload.get("clear_floor_undulation", False)),
            symmetry_mode=vp.symmetry_mode,
        )
    ):
        vp.layout_edited.emit()
    vp._sync_prop_options()


def on_resource_height_committed_3d(vp: TerrainViewport3D, base_height: float) -> None:
    if vp.selection is None or vp.selection.kind is not SelectionKind.RESOURCE:
        return
    try:
        res = vp.controller.resource(vp.selection.object_id)
    except StopIteration:
        return
    if abs(float(res.base_height) - float(base_height)) < 1e-6:
        return
    if vp._try(
        lambda: vp.controller.update_resource(
            res.resource_id,
            base_height=float(base_height),
            keep_barracks_spot=True,
            symmetry_mode=vp.symmetry_mode,
        )
    ):
        warn = node_ramp_warning(vp.controller.draft_state, "RESOURCE", res.resource_id)
        if warn:
            vp._emit_status(warn)
        vp.layout_edited.emit()
    vp._sync_prop_options()


def on_resource_value_committed_3d(vp: TerrainViewport3D, value_multiplier: float) -> None:
    if vp.selection is None or vp.selection.kind is not SelectionKind.RESOURCE:
        return
    try:
        res = vp.controller.resource(vp.selection.object_id)
    except StopIteration:
        return
    if abs(float(res.value_multiplier) - float(value_multiplier)) < 1e-6:
        return
    if vp._try(
        lambda: vp.controller.update_resource(
            res.resource_id,
            value_multiplier=float(value_multiplier),
            keep_barracks_spot=True,
            symmetry_mode=vp.symmetry_mode,
        )
    ):
        vp._emit_status(f"Set {res.resource_id} income multiplier to {value_multiplier:.2f}×. Ctrl+Z undoes.")
        vp.layout_edited.emit()
    vp._sync_prop_options()


def on_base_height_committed_3d(vp: TerrainViewport3D, base_height: float) -> None:
    if vp.selection is None or vp.selection.kind is not SelectionKind.BASE:
        return
    try:
        base = vp.controller.base(vp.selection.object_id)
    except ValueError:
        return
    if base is None or abs(float(base.base_height) - float(base_height)) < 1e-6:
        return
    if vp._try(
        lambda: vp.controller.update_base(
            base.faction, base_height=float(base_height), symmetry_mode=vp.symmetry_mode
        )
    ):
        warn = node_ramp_warning(vp.controller.draft_state, "BASE", base.faction.value)
        if warn:
            vp._emit_status(warn)
        vp.layout_edited.emit()
    vp._sync_prop_options()


def on_build_plot_faction_committed_3d(vp: TerrainViewport3D, faction: Faction | None) -> None:
    if vp.selection is None or vp.selection.kind is not SelectionKind.BUILD_PLOT:
        return
    try:
        plot = vp.controller.build_plot(vp.selection.object_id)
    except StopIteration:
        return
    if plot.faction is faction:
        return
    if vp._try(
        lambda: vp.controller.update_build_plot(
            plot.plot_id,
            faction=faction,
            clear_faction=(faction is None),
            symmetry_mode=vp.symmetry_mode,
        )
    ):
        label = "Auto" if faction is None else faction.value
        vp._emit_status(f"Assigned {plot.plot_id} to {label}. Ctrl+Z undoes.")
        vp.layout_edited.emit()
    vp._sync_prop_options()


def on_prop_zone_kind_committed_3d(vp: TerrainViewport3D, kind: PropZoneKind) -> None:
    if vp.selection is None or vp.selection.kind is not SelectionKind.PROP_ZONE:
        return
    try:
        zone = vp.controller.prop_zone(vp.selection.object_id)
    except StopIteration:
        return
    if zone.kind is kind:
        return
    if vp._try(
        lambda: vp.controller.update_prop_zone(
            zone.zone_id, kind=kind, symmetry_mode=vp.symmetry_mode
        )
    ):
        vp._emit_status(f"Changed {zone.zone_id} to {kind.value.title()} zone. Ctrl+Z undoes.")
    vp._sync_prop_options()


def on_prop_zone_density_committed_3d(vp: TerrainViewport3D, density: float) -> None:
    if vp.selection is None or vp.selection.kind is not SelectionKind.PROP_ZONE:
        return
    try:
        zone = vp.controller.prop_zone(vp.selection.object_id)
    except StopIteration:
        return
    if abs(float(zone.density) - float(density)) < 1e-6:
        return
    if vp._try(
        lambda: vp.controller.update_prop_zone(
            zone.zone_id, density=float(density), symmetry_mode=vp.symmetry_mode
        )
    ):
        vp._emit_status(f"Set {zone.zone_id} density to {density:.1f}×. Ctrl+Z undoes.")
    vp._sync_prop_options()


def on_prop_zone_mix_committed_3d(vp: TerrainViewport3D, mix: tuple) -> None:
    if vp.selection is None or vp.selection.kind is not SelectionKind.PROP_ZONE:
        return
    try:
        zone = vp.controller.prop_zone(vp.selection.object_id)
    except StopIteration:
        return
    if tuple(zone.mix) == tuple(mix):
        return
    if vp._try(
        lambda: vp.controller.update_prop_zone(
            zone.zone_id,
            mix=mix if mix else None,
            clear_mix=(not mix),
            symmetry_mode=vp.symmetry_mode,
        )
    ):
        vp._emit_status(
            f"Updated {zone.zone_id} mix ({len(mix)} entries). Ctrl+Z undoes."
            if mix
            else f"Reset {zone.zone_id} mix to biome default. Ctrl+Z undoes."
        )
    vp._sync_prop_options()


def on_map_zone_updated_3d(vp: TerrainViewport3D, patch: dict) -> None:
    if vp.selection is None or vp.selection.kind is not SelectionKind.MAP_ZONE:
        return
    try:
        zone = vp.controller.map_zone(vp.selection.object_id)
    except StopIteration:
        return
    if vp._try(
        lambda: vp.controller.update_map_zone(
            zone.zone_id,
            team=patch.get("team"),
            damage=patch.get("damage"),
            nav_tags=patch.get("nav_tags"),
            symmetry_mode=vp.symmetry_mode,
        )
    ):
        vp._emit_status(f"Updated {zone.zone_id}. Ctrl+Z undoes.")
    vp._sync_prop_options()


def duplicate_selected_3d(vp: TerrainViewport3D) -> None:
    if vp._is_vmf_backend_3d():
        vp.vmf_duplicate_requested.emit()
        return
    sels = vp._active_selections_3d()
    if not sels:
        return
    created = vp._try_result(
        lambda: vp.controller.duplicate_selections(sels, symmetry_mode=vp.symmetry_mode)
    )
    if not created:
        return
    vp._multi_selection = list(created)
    vp._set_selection_3d(created[0], preserve_multi=True)
    if any(
        s.kind not in (
            SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.MAP_ZONE,
            SelectionKind.STRUCTURE, SelectionKind.STARTER_BUILDING, SelectionKind.MPREFAB,
        )
        for s in created
    ):
        vp.layout_edited.emit()
    vp._emit_status(
        f"Duplicated {len(created)} object{'s' if len(created) != 1 else ''} in 3D. Ctrl+Z undoes."
    )


def mirror_selected_3d(vp: TerrainViewport3D) -> None:
    if vp._is_vmf_backend_3d():
        vp.selection_3d.vmf_mirror_requested.emit()
        return
    sels = vp._active_selections_3d()
    if not sels:
        return
    result = vp._try_result(
        lambda: vp.controller.mirror_selections(sels, symmetry_mode=vp.symmetry_mode)
    )
    if result is None:
        return
    if not result.changed:
        vp._emit_status("Selected object(s) lie on the symmetry axis — nothing to mirror.")
        return
    parts = []
    if result.created:
        parts.append(f"{result.created} created")
    if result.synced:
        parts.append(f"{result.synced} synced")
    if any(
        s.kind not in (
            SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.MAP_ZONE,
            SelectionKind.STRUCTURE, SelectionKind.STARTER_BUILDING, SelectionKind.MPREFAB,
        )
        for s in sels
    ):
        vp.layout_edited.emit()
    vp._emit_status(f"Mirror / Sync ({result.mode.value}): {', '.join(parts)}. Ctrl+Z undoes.")
    vp._sync_prop_options()


__all__ = [
    "duplicate_selected_3d",
    "mirror_selected_3d",
    "on_base_height_committed_3d",
    "on_build_plot_faction_committed_3d",
    "on_junction_height_committed_3d",
    "on_junction_tuning_committed_3d",
    "on_junction_variation_committed_3d",
    "on_map_zone_updated_3d",
    "on_prop_zone_density_committed_3d",
    "on_prop_zone_kind_committed_3d",
    "on_prop_zone_mix_committed_3d",
    "on_resource_height_committed_3d",
    "on_resource_value_committed_3d",
    "on_route_tuning_committed_3d",
    "on_route_type_changed_3d",
    "on_route_variation_committed_3d",
]
