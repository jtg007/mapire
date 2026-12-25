"""Qt-free EditorSession synchronizer for :class:`core.spatial_probe_cache.SpatialProbeCache` (Etappe 2C).

Subscribes to ``EditorSession`` notifications and keeps a single session-scoped
3D Dirty-Box probe cache losslessly synchronized with every brush, terrain-displacement,
prop/``.mprefab``, entity/door mutation, ``Ctrl+Z`` Undo, ``Ctrl+Y`` Redo, mode switch,
and map reload — with zero overhead when the cache is empty.

Zero Qt, OpenGL, ``tools/``, or widget imports.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from core.scene_snapshot import (
    SceneInventorySnapshot,
    build_procedural_inventory_snapshot,
    build_vmf_inventory_snapshot,
)
from core.spatial_probe_cache import SpatialProbeCache

if TYPE_CHECKING:
    from .editor_session import EditorSession


class SessionSpatialProbeSync:
    """Headless bridge connecting ``EditorSession`` mutations & Undo/Redo to ``SpatialProbeCache``."""

    def __init__(self, session: "EditorSession") -> None:
        self._session = session
        self._cache = SpatialProbeCache()
        self._last_token: tuple[object, ...] | None = None
        self._last_global_sig: tuple[object, ...] | None = None
        session.subscribe(self.on_session_changed)

    @property
    def cache(self) -> SpatialProbeCache:
        return self._cache

    def invalidate_all(self, reason: str = "manual_reset") -> int:
        self._last_token = None
        self._last_global_sig = None
        return self._cache.invalidate_all(reason)

    def _current_token(self) -> tuple[object, ...]:
        s = self._session
        return (s.mode.value, s.scene_revision, s.active_revision_token)

    def _current_global_sig(self) -> tuple[object, ...] | None:
        s = self._session
        if s.is_vmf_overlay_mode:
            be = s.scene_controller.vmf_backend
            if be is None:
                return None
            return ("vmf", id(be.base_data), str(be.base_data.source_vmf_path or be.base_data.scene_name))
        pc = s.project_controller
        st = pc.state
        tr = pc.terrain_result
        if tr is None:
            return None
        base_ts = replace(st.terrain_settings, sculpt_strokes=(), walkability_brush_strokes=())
        return (
            "procedural",
            int(pc.document_revision),
            float(st.map_width_hu),
            float(st.map_height_hu),
            int(st.seed),
            st.be_base,
            st.nf_base,
            st.resources,
            st.routes,
            st.junctions,
            st.starter_building_overrides,
            st.border_style,
            base_ts,
            tr.water_level_hu,
        )

    def _build_snapshot(self) -> SceneInventorySnapshot | None:
        s = self._session
        if s.is_vmf_overlay_mode:
            be = s.scene_controller.vmf_backend
            if be is None:
                return None
            doc_path = str(be.base_data.source_vmf_path or be.base_data.scene_name)
            return build_vmf_inventory_snapshot(be, scene_revision=s.scene_revision, document_path=doc_path)
        pc = s.project_controller
        st = pc.state
        tr = pc.terrain_result
        if tr is None:
            return None
        doc_path = str(pc.project_path) if pc.project_path is not None else None
        return build_procedural_inventory_snapshot(
            st, tr.heightfield, scene_revision=s.scene_revision, document_path=doc_path
        )

    def _sync(self, *, reason: str, force_baseline: bool = False) -> None:
        token = self._current_token()
        if (
            not force_baseline
            and self._last_token == token
            and self._cache.last_snapshot is not None
        ):
            return
        if not force_baseline and self._cache.entry_count == 0:
            # Zero overhead during regular editing before any spatial probe is cached.
            if self._cache.last_snapshot is not None:
                self._cache.invalidate_all("empty_reset")
            self._last_token = None
            self._last_global_sig = None
            return

        cur_sig = self._current_global_sig()
        if cur_sig is None:
            self.invalidate_all("no_active_scene_or_terrain")
            return

        global_changed = self._last_global_sig is not None and cur_sig != self._last_global_sig
        snap = self._build_snapshot()
        if snap is None:
            self.invalidate_all("snapshot_unavailable")
            return

        if global_changed:
            self._cache.sync_snapshot(snap, force_clear=True, reason="global_world_change")
        else:
            self._cache.sync_snapshot(snap, force_clear=False, reason=reason)
        self._last_token = token
        self._last_global_sig = cur_sig

    def on_session_changed(self, _session: "EditorSession") -> None:
        """Immediately propagate every EditorSession mutation, Undo, Redo, or reload to the cache."""
        self._sync(reason="editor_session_mutation", force_baseline=False)

    def prepare(self) -> SpatialProbeCache:
        """Ensure the cache baseline is synced to the active scene revision (O(1) on cache hits)."""
        if self._cache.last_snapshot is not None and self._last_token == self._current_token():
            return self._cache
        self._sync(reason="prepare_sync", force_baseline=True)
        return self._cache


__all__ = ["SessionSpatialProbeSync"]
