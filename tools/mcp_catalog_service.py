"""Off-GUI warm RAM catalog service bridging ``source/catalog_index.py`` to MCP (Stage 5A).

Runs strictly in the MCP server/router worker process (``tools/`` layer) so live Qt
Studio windows execute **zero** FGD/VPK/MDL disk I/O on the Qt main thread while both
``live_gui`` and ``headless_warm`` modes share the exact same ``< 1 ms`` catalog index.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from core.agent_resources import (
    parse_resource_uri_params,
    serialize_entities_catalog,
    serialize_materials_catalog,
    serialize_props_catalog,
)
from core.catalog_schemas import UnifiedCatalogIndex
from core.fgd_schema_guardian import scan_fgd_schema_for_entities
from source.catalog_index import get_or_build_catalog_index


def resolve_mcp_catalog_index(
    game_dir: str | Path | None = None,
    *,
    explicit_fgd_paths: Sequence[str | Path] = (),
    use_disk_cache: bool = True,
    cache_dir: str | Path | None = None,
    include_shared_hl2: bool = True,
) -> UnifiedCatalogIndex:
    """Resolve or reuse the warm in-RAM :class:`UnifiedCatalogIndex`."""
    return get_or_build_catalog_index(
        game_dir=game_dir,
        explicit_fgd_paths=explicit_fgd_paths,
        include_shared_hl2=include_shared_hl2,
        use_disk_cache=use_disk_cache,
        cache_dir=cache_dir,
    )


def enrich_live_catalog_resource_off_gui(
    base_uri: str,
    raw_uri: str,
    live_payload: Mapping[str, Any],
    *,
    fallback_game_dir: str | Path | None = None,
    use_disk_cache: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Enrich live Studio catalog replies off-GUI with the warm FGD/VPK/MDL index (< 1 ms)."""
    if base_uri not in ("mapire://catalog/entities", "mapire://catalog/materials", "mapire://catalog/props"):
        return dict(live_payload)
    t0 = time.perf_counter()
    params = parse_resource_uri_params(raw_uri)
    gd = live_payload.get("game_dir") or fallback_game_dir
    index = resolve_mcp_catalog_index(gd, use_disk_cache=use_disk_cache, cache_dir=cache_dir)

    if base_uri == "mapire://catalog/entities":
        raw_placeables = list(live_payload.get("placeable_entries") or ())
        out = serialize_entities_catalog(
            None,
            catalog_index=index,
            query=params.query,
            tags=params.tags,
            detail=params.detail,
            limit=params.limit,
        )
        if raw_placeables:
            out["placeable_entries"] = raw_placeables
        out["query_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return out

    if base_uri == "mapire://catalog/materials":
        raw_vmf_mats = live_payload.get("vmf_materials")
        if isinstance(raw_vmf_mats, (list, tuple)):
            vmf_mats = [str(m) for m in raw_vmf_mats if m]
        else:
            vmf_mats = [
                str(m["material"])
                for m in (live_payload.get("materials") or ())
                if isinstance(m, Mapping) and m.get("source") == "active_vmf" and m.get("material")
            ]
        out = serialize_materials_catalog(
            catalog_index=index,
            vmf_materials=vmf_mats,
            query=params.query,
            tags=params.tags,
            detail=params.detail,
            limit=params.limit,
        )
        out["query_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return out

    # mapire://catalog/props
    out = serialize_props_catalog(
        catalog_index=index,
        query=params.query,
        tags=params.tags,
        detail=params.detail,
        limit=params.limit,
    )
    if live_payload.get("verified_placeable_props"):
        out["verified_placeable_props"] = list(live_payload["verified_placeable_props"])
    out["query_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return out


def read_headless_indexed_catalog(
    base_uri: str,
    raw_uri: str,
    *,
    game_dir: str | Path | None = None,
    entity_catalog: Any = None,
    placeable_entries: Sequence[Any] = (),
    vmf_materials: Sequence[str] = (),
    use_disk_cache: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Serve ``mapire://catalog/entities|materials|props`` in headless warm mode via warm index."""
    t0 = time.perf_counter()
    params = parse_resource_uri_params(raw_uri)
    index = resolve_mcp_catalog_index(game_dir, use_disk_cache=use_disk_cache, cache_dir=cache_dir)
    if base_uri == "mapire://catalog/entities":
        out = serialize_entities_catalog(
            entity_catalog,
            catalog_index=index,
            placeable_entries=placeable_entries,
            query=params.query,
            tags=params.tags,
            detail=params.detail,
            limit=params.limit,
        )
    elif base_uri == "mapire://catalog/materials":
        out = serialize_materials_catalog(
            catalog_index=index,
            vmf_materials=vmf_materials,
            query=params.query,
            tags=params.tags,
            detail=params.detail,
            limit=params.limit,
        )
    elif base_uri == "mapire://catalog/props":
        out = serialize_props_catalog(
            catalog_index=index,
            placeable_entries=placeable_entries,
            query=params.query,
            tags=params.tags,
            detail=params.detail,
            limit=params.limit,
        )
    else:
        raise ValueError(f"Unsupported indexed catalog URI: {base_uri!r}")
    out["query_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return out


def attach_fgd_schema_to_live_guardians(
    guardian_payload: dict[str, Any],
    *,
    game_dir: str | Path | None = None,
    use_disk_cache: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run FGD schema check off-GUI for live Studio guardians when entity summary is attached."""
    raw_ents = guardian_payload.pop("_fgd_schema_inputs", None)
    if not isinstance(raw_ents, Mapping) or not guardian_payload.get("ok", True):
        return guardian_payload
    index = resolve_mcp_catalog_index(
        raw_ents.get("game_dir") or game_dir,
        use_disk_cache=use_disk_cache,
        cache_dir=cache_dir,
    )
    rep = scan_fgd_schema_for_entities(
        index,
        point_entities=raw_ents.get("point_entities") or (),
        brush_entities=raw_ents.get("brush_entities") or (),
    )
    out = dict(guardian_payload)
    out["fgd_schema"] = rep.to_dict()
    summ = dict(out.get("summary") or {})
    prev_fgd = int(summ.get("fgd_schema_issue_count", 0))
    summ["fgd_schema_issue_count"] = rep.issue_count
    summ["total_issues"] = int(summ.get("total_issues", 0)) - prev_fgd + rep.issue_count
    out["summary"] = summ
    return out


def inject_batch_snap_bounds_off_gui(
    operations: Sequence[Mapping[str, Any]],
    *,
    game_dir: str | Path | None = None,
    use_disk_cache: bool = True,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Pre-resolve MDL/FGD bounds off-GUI onto batch ops using ``drop_to_ground``/``verify_hull_free``."""
    needs_snap = any(
        isinstance(op, Mapping) and (op.get("drop_to_ground") or op.get("verify_hull_free"))
        for op in operations
    )
    if not needs_snap:
        return [dict(op) if isinstance(op, Mapping) else op for op in operations]  # type: ignore[misc]
    index = resolve_mcp_catalog_index(game_dir, use_disk_cache=use_disk_cache, cache_dir=cache_dir)
    out: list[dict[str, Any]] = []
    for raw in operations:
        if not isinstance(raw, Mapping):
            out.append(raw)  # type: ignore[arg-type]
            continue
        item = dict(raw)
        if (item.get("drop_to_ground") or item.get("verify_hull_free")) and item.get("bbox_min_hu") is None and item.get("hull_size_hu") is None:
            cn = str(item.get("classname") or ("prop_static" if "prop" in str(item.get("op") or "").lower() else ""))
            mdl = str(item.get("model") or (item.get("keyvalues") or {}).get("model") or "") if isinstance(item.get("keyvalues"), Mapping) else str(item.get("model") or "")
            bb = index.resolve_bounds(cn, mdl or None)
            if bb is not None:
                item["bbox_min_hu"] = [round(v, 3) for v in bb[0]]
                item["bbox_max_hu"] = [round(v, 3) for v in bb[1]]
        out.append(item)
    return out


__all__ = [
    "attach_fgd_schema_to_live_guardians",
    "enrich_live_catalog_resource_off_gui",
    "inject_batch_snap_bounds_off_gui",
    "read_headless_indexed_catalog",
    "resolve_mcp_catalog_index",
]
