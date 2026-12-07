"""Qt-free scene controller unifying procedural projects and non-destructive VMF scenes (D-160, D-161)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from core.analysis import SceneAnalysisReport, analyze_scene
from core.scene import (
    PROCEDURAL_CAPABILITIES,
    OverlayReconciliation,
    ProceduralSceneBackend,
    ProceduralZone,
    SceneBackend,
    SceneCapabilities,
    SceneObject,
    VmfOverlayRoute,
    VmfOverlaySceneBackend,
    default_sidecar_path,
    load_overlay_sidecar,
    save_overlay_sidecar,
)

from .project_controller import ProjectController

SceneListener = Callable[[SceneBackend | None], None]


class SceneController:
    """Owns the active external ``SceneBackend`` (if any) and coordinates with ``ProjectController``."""

    def __init__(self, project_controller: ProjectController) -> None:
        self._project_controller = project_controller
        self._vmf_backend: VmfOverlaySceneBackend | None = None
        self._analysis_report: SceneAnalysisReport | None = None
        self._enabled_inspection_layers: frozenset[str] = frozenset()
        self._selected_object_id: str | None = None
        self._sidecar_path: Path | None = None
        self._last_export_report = None
        self._listeners: list[SceneListener] = []

    @property
    def project_controller(self) -> ProjectController:
        return self._project_controller

    @property
    def vmf_backend(self) -> VmfOverlaySceneBackend | None:
        return self._vmf_backend

    @property
    def is_external_scene_active(self) -> bool:
        return self._vmf_backend is not None

    @property
    def capabilities(self) -> SceneCapabilities:
        if self._vmf_backend is not None:
            return self._vmf_backend.capabilities
        return PROCEDURAL_CAPABILITIES

    @property
    def analysis_report(self) -> SceneAnalysisReport | None:
        return self._analysis_report

    @property
    def enabled_inspection_layers(self) -> frozenset[str]:
        return self._enabled_inspection_layers

    @property
    def selected_object_id(self) -> str | None:
        return self._selected_object_id

    @property
    def selected_object(self) -> SceneObject | None:
        if self._vmf_backend is None or self._selected_object_id is None:
            return None
        return self._vmf_backend.objects.get(self._selected_object_id)

    @property
    def sidecar_path(self) -> Path | None:
        return self._sidecar_path

    @property
    def last_export_report(self):
        return self._last_export_report

    @property
    def can_undo_overlay(self) -> bool:
        return self._vmf_backend is not None and self._vmf_backend.history.can_undo

    @property
    def can_redo_overlay(self) -> bool:
        return self._vmf_backend is not None and self._vmf_backend.history.can_redo

    @property
    def is_overlay_dirty(self) -> bool:
        return self._vmf_backend is not None and self._vmf_backend.history.is_dirty

    def active_backend(self) -> SceneBackend | None:
        """Return the active ``SceneBackend`` (VMF backend or procedural adapter if terrain exists)."""
        if self._vmf_backend is not None:
            return self._vmf_backend
        terrain = self._project_controller.terrain_result()
        if terrain is None:
            return None
        return ProceduralSceneBackend(
            self._project_controller.state,
            terrain,
            self._project_controller.prop_placements(),
        )

    def subscribe(self, listener: SceneListener) -> None:
        if listener not in self._listeners:
            self._listeners.append(listener)

    def unsubscribe(self, listener: SceneListener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def _notify(self) -> None:
        for listener in tuple(self._listeners):
            listener(self._vmf_backend)

    # ------------------------------------------------------------------ Lifecycle

    def open_vmf_scene(
        self,
        vmf_path: str | Path,
        *,
        game_dir: str | Path | None = None,
        fgd_path: str | Path | None = None,
        bsp_path: str | Path | None = None,
        use_disk_cache: bool = True,
        load_sidecar: bool = True,
    ) -> tuple[VmfOverlaySceneBackend, SceneAnalysisReport]:
        """Load a read-only VMF via ``srctools``, auto-load sibling ``*.mapire.json`` if present, and analyze."""
        try:
            from source.vmf_scene import load_vmf_scene
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "VMF scene mode requires 'srctools'. Run './terrain.sh --repair-v2' or install requirements.txt into .venv."
            ) from exc
        backend = load_vmf_scene(
            vmf_path,
            game_dir=game_dir,
            fgd_path=fgd_path,
            bsp_path=bsp_path,
            use_disk_cache=use_disk_cache,
            load_sidecar=load_sidecar,
        )
        report = analyze_scene(backend)
        self._vmf_backend = backend
        self._analysis_report = report
        self._enabled_inspection_layers = frozenset()
        self._selected_object_id = None
        self._last_export_report = None
        sc = default_sidecar_path(backend.base_data.source_vmf_path)
        self._sidecar_path = sc if sc.is_file() else sc
        self._notify()
        return backend, report

    def close_vmf_scene(self) -> None:
        """Return cleanly to procedural ``.project.json`` mode."""
        if self._vmf_backend is None:
            return
        self._vmf_backend = None
        self._analysis_report = None
        self._enabled_inspection_layers = frozenset()
        self._selected_object_id = None
        self._sidecar_path = None
        self._last_export_report = None
        self._notify()

    def set_enabled_inspection_layers(self, categories: frozenset[str]) -> None:
        self._enabled_inspection_layers = frozenset(categories)
        self._notify()

    # ------------------------------------------------------------------ Wave-2 Overlay Editing

    def select_object(self, object_id: str | None) -> SceneObject | None:
        if self._vmf_backend is None:
            self._selected_object_id = None
            return None
        if object_id is None:
            self._selected_object_id = None
            self._notify()
            return None
        obj = self._vmf_backend.objects.get(object_id)
        self._selected_object_id = obj.object_id if obj is not None else None
        self._notify()
        return obj

    def move_object(
        self,
        object_id: str,
        *,
        origin: tuple[float, float, float] | None = None,
        angles: tuple[float, float, float] | None = None,
        ground_snap: bool = False,
        record_history: bool = True,
    ) -> SceneObject | None:
        if self._vmf_backend is None:
            return None
        updated = self._vmf_backend.move_object(
            object_id,
            origin=origin,
            angles=angles,
            ground_snap=ground_snap,
            record_history=record_history,
        )
        if updated is not None:
            self._notify()
        return updated

    def set_object_kv(self, object_id: str, values: dict[str, str]) -> SceneObject | None:
        if self._vmf_backend is None:
            return None
        updated = self._vmf_backend.set_object_kv(object_id, values, record_history=True)
        if updated is not None:
            self._notify()
        return updated

    def delete_object(self, object_id: str) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.delete_object(object_id, record_history=True)
        if ok:
            if self._selected_object_id == object_id:
                self._selected_object_id = None
            self._notify()
        return ok

    def restore_base_object(self, hammer_id: int) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.restore_base_object(hammer_id)
        if ok:
            self._notify()
        return ok

    def add_entity(
        self,
        classname: str,
        origin: tuple[float, float, float],
        *,
        angles: tuple[float, float, float] = (0.0, 0.0, 0.0),
        model: str = "",
        keyvalues: tuple[tuple[str, str], ...] = (),
        kind: str = "prop",
        ground_snap: bool = True,
        z_offset_hu: float = 0.0,
    ) -> SceneObject | None:
        if self._vmf_backend is None:
            return None
        created = self._vmf_backend.add_entity(
            classname,
            origin,
            angles=angles,
            model=model,
            keyvalues=keyvalues,
            kind=kind,
            ground_snap=ground_snap,
            z_offset_hu=z_offset_hu,
        )
        self._selected_object_id = created.object_id
        self._notify()
        return created

    def upsert_procedural_zone(self, zone: ProceduralZone) -> tuple[SceneObject, ...]:
        if self._vmf_backend is None:
            return ()
        objs = self._vmf_backend.upsert_procedural_zone(zone)
        self._notify()
        return objs

    def delete_procedural_zone(self, zone_id: str) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.delete_procedural_zone(zone_id)
        if ok:
            self._notify()
        return ok

    # ------------------------------------------------------------------ Wave-3 Displacement & Gameplay Tools

    def preview_vmf_displacement_brush(
        self,
        mode: str,
        x: float,
        y: float,
        *,
        radius_hu: float,
        strength: float,
        target_z: float | None = None,
    ) -> bool:
        if self._vmf_backend is None:
            return False
        return self._vmf_backend.preview_displacement_brush(
            mode,
            x,
            y,
            radius_hu=radius_hu,
            strength=strength,
            target_z=target_z,
        )

    def commit_vmf_displacement_preview(self) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.commit_displacement_preview()
        if ok:
            self._notify()
        return ok

    def cancel_vmf_displacement_preview(self) -> None:
        if self._vmf_backend is not None:
            self._vmf_backend.cancel_displacement_preview()

    def apply_vmf_displacement_stroke(
        self,
        mode: str,
        points: tuple[tuple[float, float], ...],
        *,
        radius_hu: float,
        strength: float,
        target_z: float | None = None,
    ) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.apply_displacement_stroke(
            mode,
            points,
            radius_hu=radius_hu,
            strength=strength,
            target_z=target_z,
        )
        if ok:
            self._notify()
        return ok

    def clear_vmf_displacement_deltas(self) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.clear_displacement_deltas()
        if ok:
            self._notify()
        return ok

    def add_vmf_block_volume_box(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        ref_z: float | None = None,
        full_height: bool = False,
        material: str = "tools/toolsclip",
        height_hu: float | None = None,
        label: str | None = None,
    ):
        if self._vmf_backend is None:
            return None
        created = self._vmf_backend.add_block_volume_box(
            x0,
            y0,
            x1,
            y1,
            ref_z=ref_z,
            full_height=full_height,
            material=material,
            height_hu=height_hu,
            label=label,
        )
        self._notify()
        return created

    def add_vmf_block_volumes(
        self,
        specs: tuple[tuple[tuple[float, float, float], tuple[float, float, float], str, str], ...],
    ):
        if self._vmf_backend is None or not specs:
            return ()
        created = self._vmf_backend.add_block_volumes(specs)
        if created:
            self._notify()
        return created

    def remove_vmf_block_volumes_at(
        self,
        x: float,
        y: float,
        *,
        radius_hu: float = 0.0,
        z: float | None = None,
    ) -> int:
        if self._vmf_backend is None:
            return 0
        removed = self._vmf_backend.remove_block_volumes_at(x, y, radius_hu=radius_hu, z=z)
        if removed > 0:
            self._notify()
        return removed

    def clear_vmf_block_volumes(self) -> int:
        if self._vmf_backend is None:
            return 0
        removed = self._vmf_backend.clear_block_volumes()
        if removed > 0:
            self._notify()
        return removed

    def apply_vmf_auto_slope_alpha(
        self,
        *,
        slope_start_deg: float = 22.0,
        slope_full_deg: float = 42.0,
        min_z_hu: float | None = None,
        max_z_hu: float | None = None,
        invert: bool = False,
    ) -> int:
        if self._vmf_backend is None:
            return 0
        count = self._vmf_backend.apply_auto_slope_alpha(
            slope_start_deg=slope_start_deg,
            slope_full_deg=slope_full_deg,
            min_z_hu=min_z_hu,
            max_z_hu=max_z_hu,
            invert=invert,
        )
        if count > 0:
            self._notify()
        return count

    def add_vmf_overlay_route(
        self,
        points: tuple[tuple[float, float], ...],
        *,
        width_hu: float = 512.0,
        add_decal: bool = True,
        paint_blend_alpha: bool = True,
    ) -> VmfOverlayRoute | None:
        if self._vmf_backend is None:
            return None
        route = self._vmf_backend.add_overlay_route(
            points,
            width_hu=width_hu,
            add_decal=add_decal,
            paint_blend_alpha=paint_blend_alpha,
        )
        self._notify()
        return route

    def place_vmf_commander(
        self,
        faction: str,
        x: float,
        y: float,
        *,
        z: float | None = None,
    ) -> SceneObject | None:
        if self._vmf_backend is None:
            return None
        obj = self._vmf_backend.place_faction_commander(faction, x, y, z=z)
        self._selected_object_id = obj.object_id
        self._notify()
        return obj

    def add_vmf_resource_node(
        self,
        x: float,
        y: float,
        *,
        z: float | None = None,
    ) -> tuple[SceneObject, SceneObject] | None:
        if self._vmf_backend is None:
            return None
        pair = self._vmf_backend.add_resource_node(x, y, z=z)
        self._selected_object_id = pair[1].object_id
        self._notify()
        return pair

    def undo_overlay(self) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.undo()
        if ok:
            if self._selected_object_id is not None and self._vmf_backend.objects.get(self._selected_object_id) is None:
                self._selected_object_id = None
            self._notify()
        return ok

    def redo_overlay(self) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.redo()
        if ok:
            if self._selected_object_id is not None and self._vmf_backend.objects.get(self._selected_object_id) is None:
                self._selected_object_id = None
            self._notify()
        return ok

    # ------------------------------------------------------------------ Sidecar & Merge Export

    def save_sidecar(self, path: str | Path | None = None) -> Path:
        if self._vmf_backend is None:
            raise ValueError("No VMF scene is currently open")
        target = Path(path) if path is not None else (
            self._sidecar_path or default_sidecar_path(self._vmf_backend.base_data.source_vmf_path)
        )
        saved = save_overlay_sidecar(self._vmf_backend.overlay, target)
        self._sidecar_path = saved
        self._vmf_backend.history.mark_saved()
        self._notify()
        return saved

    def load_sidecar(self, path: str | Path) -> OverlayReconciliation:
        if self._vmf_backend is None:
            raise ValueError("No VMF scene is currently open")
        doc = load_overlay_sidecar(path)
        recon = self._vmf_backend.replace_overlay(doc, reset_history=True)
        self._sidecar_path = Path(path)
        self._selected_object_id = None
        self._notify()
        return recon

    def export_vmf_scene(self, output_path: str | Path | None = None) -> Path:
        """Deterministically merge overlay + procedural zones and export to a new VMF file."""
        if self._vmf_backend is None:
            raise ValueError("No VMF scene is currently open")
        try:
            from source.vmf_scene import export_vmf_with_overlay
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "VMF scene export requires 'srctools'. Run './terrain.sh --repair-v2' or install requirements.txt into .venv."
            ) from exc
        report = export_vmf_with_overlay(
            self._vmf_backend.base_data.source_vmf_path,
            self._vmf_backend.overlay,
            procedural_objects=self._vmf_backend.evaluated_procedural_objects(),
            output_vmf_path=output_path,
        )
        self._last_export_report = report
        return report.output_path


__all__ = ["SceneController"]
