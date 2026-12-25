"""Lightweight ``mtime`` hot-reload helper for persistent ``tools/mapire_mcp.py`` sessions.

When ``mapire-mcp`` runs as a long-lived stdio process, Python caches imported
``core.*``, ``source.*``, and ``ui.*`` modules in ``sys.modules``.  Before
``mapire_load_or_generate`` or ``mapire_render_visual_sheet`` runs, this helper
scans loaded workspace modules for on-disk ``(mtime_ns, size)`` changes, reloads
only changed modules and their downstream pipeline consumers (preserving Enum and
dataclass identities of untouched value-type modules), flushes runtime texture/
surface caches, and rebinds direct imports in ``tools/mapire_mcp.py`` and
``ui/viewport_3d.py`` so disk edits render immediately without restarting MCP.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path
import sys
from types import ModuleType
from typing import Any


_WATCHED_ROOTS: tuple[str, ...] = ("core", "source")
_SAFE_UI_HOT_MODULES: frozenset[str] = frozenset({"ui.gl_scene_3d", "ui.cloud_sea_3d", "ui.accent_lights_3d"})

# Downstream pipeline cascades (strictly ordered leaf -> aggregator; value-type modules
# like core.terrain_settings / core.layout / core.project_state are ONLY reloaded if their
# own source file changed on disk, preserving Enum/dataclass identity on live sessions).
_TERRAIN_CASCADE: tuple[str, ...] = (
    "core.terrain.alpine_geology",
    "core.terrain.alpine_fortress_layout",
    "core.terrain.cloud_abyss_ring",
    "core.terrain.skybox_ring",
    "core.terrain.mountain_fortress",
    "core.terrain.prefab_pocket",
    "core.terrain.generator",
    "core.terrain",
    "core.accent_lights",
    "core.props",
    "core",
)
_SOURCE_CASCADE: tuple[str, ...] = (
    "source.displacement.alpha",
    "source.texture_synthesis",
    "source.terrain_materials",
    "source.alpine_env_pack",
    "source.alpine_fortress_dressing",
    "source.mdl_read",
    "source.prop_catalog",
    "source.empires_starter",
    "source.skybox_assets",
    "source.terrain_appearance",
    "source.preview_assets",
)
_DATACLASS_TYPE_MODULES: frozenset[str] = frozenset(
    {
        "core.texture_settings",
        "core.terrain_settings",
        "core.layout",
        "core.project_state",
        "core.props",
        "source.mdl_read",
        "source.prop_catalog",
        "source.skybox_assets",
        "source.terrain_appearance",
        "source.texture_synthesis",
    }
)


@dataclass(frozen=True)
class HotReloadReport:
    """Summary of one hot-reload freshness check."""

    reloaded_modules: tuple[str, ...] = ()
    terrain_changed: bool = False
    visual_changed: bool = False
    gl_shaders_changed: bool = False
    types_changed: bool = False

    @property
    def any_reloaded(self) -> bool:
        return bool(self.reloaded_modules)


class ModuleFreshnessTracker:
    """Tracks on-disk ``(mtime_ns, size)`` for loaded repo modules and reloads stale ones."""

    def __init__(self, repo_root: Path) -> None:
        self._repo_root = Path(repo_root).resolve()
        self._stamps: dict[str, tuple[int, int]] = {}
        self.snapshot_loaded()

    def _module_source_path(self, mod_name: str, mod: ModuleType | None) -> Path | None:
        if mod is None:
            return None
        root = mod_name.split(".", 1)[0]
        if root not in _WATCHED_ROOTS and mod_name not in _SAFE_UI_HOT_MODULES:
            return None
        raw_file = getattr(mod, "__file__", None)
        if not raw_file or not isinstance(raw_file, str):
            return None
        path = Path(raw_file)
        if path.suffix.lower() != ".py":
            return None
        try:
            resolved = path.resolve()
            resolved.relative_to(self._repo_root)
        except (OSError, ValueError):
            return None
        return resolved

    @staticmethod
    def _stat_key(path: Path) -> tuple[int, int] | None:
        try:
            st = path.stat()
            return (int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            return None

    def snapshot_loaded(self) -> None:
        """Record current on-disk stamps for all currently loaded watched modules."""

        for name, mod in list(sys.modules.items()):
            path = self._module_source_path(name, mod)
            if path is None:
                continue
            stamp = self._stat_key(path)
            if stamp is not None:
                self._stamps[name] = stamp

    def sync(self, *, mcp_globals: dict[str, Any] | None = None) -> HotReloadReport:
        """Reload any watched modules modified on disk plus their downstream pipeline consumers."""

        changed: list[str] = []
        for name, mod in list(sys.modules.items()):
            path = self._module_source_path(name, mod)
            if path is None:
                continue
            stamp = self._stat_key(path)
            if stamp is None:
                continue
            prev = self._stamps.get(name)
            if prev is None:
                self._stamps[name] = stamp
            elif prev != stamp:
                changed.append(name)

        if not changed:
            return HotReloadReport()

        changed_set = set(changed)
        terrain_changed = any(
            n.startswith(("core.terrain", "core.props", "core.prop_")) for n in changed_set
        )
        types_changed = any(n in _DATACLASS_TYPE_MODULES for n in changed_set)
        gl_shaders_changed = any(n in _SAFE_UI_HOT_MODULES for n in changed_set)
        core_touched = any(n == "core" or n.startswith("core.") for n in changed_set)
        source_touched = any(n == "source" or n.startswith("source.") for n in changed_set)
        visual_changed = terrain_changed or core_touched or source_touched or gl_shaders_changed

        ordered: list[str] = []
        seen: set[str] = set()

        def _enqueue(mod_name: str) -> None:
            if mod_name in seen or mod_name not in sys.modules:
                return
            if sys.modules.get(mod_name) is None:
                return
            seen.add(mod_name)
            ordered.append(mod_name)

        for mod_name in sorted(changed_set, key=lambda n: (-n.count("."), n)):
            _enqueue(mod_name)
        if terrain_changed:
            for mod_name in _TERRAIN_CASCADE:
                if mod_name in _DATACLASS_TYPE_MODULES and mod_name not in changed_set:
                    continue
                _enqueue(mod_name)
        elif core_touched:
            _enqueue("core")
        if core_touched or source_touched:
            for mod_name in _SOURCE_CASCADE:
                if mod_name in _DATACLASS_TYPE_MODULES and mod_name not in changed_set:
                    continue
                _enqueue(mod_name)
        if gl_shaders_changed:
            for mod_name in sorted(_SAFE_UI_HOT_MODULES):
                _enqueue(mod_name)

        reloaded: list[str] = []
        for mod_name in ordered:
            mod = sys.modules.get(mod_name)
            if mod is None:
                continue
            importlib.reload(mod)
            reloaded.append(mod_name)
            path = self._module_source_path(mod_name, sys.modules.get(mod_name))
            if path is not None:
                stamp = self._stat_key(path)
                if stamp is not None:
                    self._stamps[mod_name] = stamp

        _clear_runtime_caches()
        if mcp_globals is not None:
            _rebind_mcp_globals(mcp_globals)
        _rebind_ui_pipeline_refs()
        self.snapshot_loaded()
        return HotReloadReport(
            reloaded_modules=tuple(reloaded),
            terrain_changed=terrain_changed,
            visual_changed=visual_changed,
            gl_shaders_changed=gl_shaders_changed,
            types_changed=types_changed,
        )


def _clear_runtime_caches() -> None:
    """Flush module-level texture, surface, and GPU-slot caches after a hot reload."""

    for mod_name, attr_name in (
        ("source.empires_starter", "_STARTER_SURFACE_CACHE"),
        ("source.preview_assets", "_BLEND_SLOTS_CACHE"),
        ("source.preview_assets", "_TRACK_OVERLAY_CACHE"),
    ):
        mod = sys.modules.get(mod_name)
        cache = getattr(mod, attr_name, None) if mod is not None else None
        if cache is not None and hasattr(cache, "clear"):
            cache.clear()
    ta = sys.modules.get("source.terrain_appearance")
    if ta is not None:
        if hasattr(ta, "clear_appearance_tile_cache"):
            ta.clear_appearance_tile_cache()
        gts = getattr(ta, "game_texture_source", None)
        if gts is not None and hasattr(gts, "cache_clear"):
            gts.cache_clear()
    ts = sys.modules.get("source.texture_synthesis")
    if ts is not None:
        bm = getattr(ts, "alpine_blend_modulate_vtf_bytes", None)
        if bm is not None and hasattr(bm, "cache_clear"):
            bm.cache_clear()


def _rebind_module_attrs(target_globals: dict[str, Any], specs: tuple[tuple[str, tuple[str, ...]], ...]) -> None:
    for mod_name, symbols in specs:
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        for sym in symbols:
            if sym in target_globals and hasattr(mod, sym):
                target_globals[sym] = getattr(mod, sym)


def _rebind_mcp_globals(mcp_globals: dict[str, Any]) -> None:
    """Refresh top-level function/class aliases cached inside ``tools/mapire_mcp.py`` and sibling helpers."""

    specs = (
        (
            "core",
            (
                "analyze_terrain",
                "ensure_valid",
                "generate_terrain",
                "implicit_biome_preset",
                "landscape_profile",
                "measure_symmetry",
                "plan_mountain_fortress_layout",
                "render_minimap",
            ),
        ),
        ("source.terrain_appearance", ("game_texture_source", "sun_vector")),
        ("source.skybox_assets", ("gui_starter_profile",)),
        ("source.export", ("plan_preview_vis_optimization",)),
    )
    _rebind_module_attrs(mcp_globals, specs)
    for mod_name in ("tools.mcp_visual_renderer", "tools.mcp_warm_session"):
        mod = sys.modules.get(mod_name)
        if mod is not None and mod.__dict__ is not mcp_globals:
            _rebind_module_attrs(mod.__dict__, specs)


def _rebind_ui_pipeline_refs() -> None:
    """Refresh pipeline function & shader-source bindings on already-loaded UI modules."""

    vp = sys.modules.get("ui.viewport_3d")
    if vp is not None:
        _rebind_module_attrs(
            vp.__dict__,
            (
                ("ui.gl_scene_3d", ("TERRAIN_VERT", "TERRAIN_FRAG", "HORIZON_VERT", "HORIZON_FRAG", "upload_2d_texture")),
                ("source.preview_assets", ("build_terrain_gpu_assets", "build_splat_rgba", "resolve_prop_instances", "load_skybox_cubemap")),
                ("source.skybox_assets", ("gui_starter_profile",)),
                ("source.terrain_appearance", ("render_terrain_appearance", "sun_vector")),
            ),
        )
    vpk_w = sys.modules.get("ui.vpk_asset_worker")
    if vpk_w is not None:
        _rebind_module_attrs(
            vpk_w.__dict__,
            (
                ("source.preview_assets", ("build_terrain_gpu_assets", "resolve_prop_instances", "load_skybox_cubemap")),
                ("source.skybox_assets", ("gui_starter_profile",)),
            ),
        )


def resolve_mcp_prop_placements(state: Any, field: Any) -> tuple[Any, ...]:
    """Compute procedural + manual prop placements for warm MCP visual QA renders (Preview = Export)."""

    from core.props import PropSettings, all_prop_placements

    if state is None or field is None:
        return ()
    return tuple(all_prop_placements(state, field, PropSettings()))


def populate_default_fortress_scene(state: Any, terrain: Any) -> Any:
    """Attach the 4-piece AP-HighEnd 3 fortress ``.mprefab`` kit to a freshly generated Mountain Fortress."""

    from dataclasses import replace as _replace
    from core import TerrainStyle as _TerrainStyle

    if state is None or terrain is None or state.terrain_settings.style is not _TerrainStyle.MOUNTAIN_FORTRESS:
        return _replace(state, terrain_result=terrain)
    from source.alpine_fortress_dressing import populate_alpine_fortress_mprefabs

    populated = populate_alpine_fortress_mprefabs(state, terrain.heightfield)
    return _replace(populated, terrain_result=terrain)


__all__ = ["HotReloadReport", "ModuleFreshnessTracker", "resolve_mcp_prop_placements"]
