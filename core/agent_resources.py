"""Pure-core read-only MCP catalog & check-report resource serializers (Etappe 1.3 + Stage 5A).

Supports exact URI routing, comma-separated multi-queries (``?q=a,b,c``), tag filters
(``&tag=concrete,imperial``), and automatic ``detail=compact|full`` inline budgeting
(``<= 8`` hits -> full details; broad prefix queries -> compact ``< 6 KB`` rows) across:
- ``mapire://catalog/entities``
- ``mapire://catalog/props``
- ``mapire://catalog/mprefabs``
- ``mapire://catalog/materials``
- ``mapire://catalog/zones``
- ``mapire://scene/check_report``

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Mapping, Sequence
from urllib.parse import parse_qs, urlsplit

from .agent_batch_catalog import serialize_batch_ops_catalog
from .agent_scene_query import query_scene_objects
from .agent_topology import build_scene_topology
from .catalog_schemas import FgdEntitySchema, MaterialIndexEntry, PropModelIndexEntry, UnifiedCatalogIndex
from .map_zones import MAP_ZONE_SPECS
from .mprefab import MprefabDefinition
from .playtest_vehicles import EMPIRES_VEHICLES
from .props import PROP_KINDS
from .scene.entity_catalog import EntityMetadataCatalog, default_entity_metadata_catalog
from .scene.procedural_zones import ZONE_RULE_PRESETS
from .scene.vmf_audit import BANNED_PROP_MODEL_SUBSTRINGS
from .texture_settings import BUILTIN_TEXTURE_PRESETS

RESOURCE_URIS: tuple[str, ...] = (
    "mapire://catalog/batch_ops",
    "mapire://catalog/entities",
    "mapire://catalog/props",
    "mapire://catalog/mprefabs",
    "mapire://catalog/materials",
    "mapire://catalog/zones",
    "mapire://scene/check_report",
    "mapire://scene/topology",
    "mapire://scene/objects",
)

COMPACT_CATALOG_BUDGET_BYTES: int = 5800
AUTO_FULL_DETAIL_MAX_HITS: int = 8
_COMPACT_MAX_ROWS_SCAN: int = 160
_ENTITY_ROLE_PRIORITY: dict[str, int] = {
    "spawn": 0, "commander": 0, "resource": 0, "resource_prop": 1, "cap_point": 0,
    "overview": 0, "crate": 0, "building": 1, "restrict": 1, "trigger": 1,
    "brush_entity": 1, "technical_brush": 1, "prop": 1, "light": 1, "sky": 1, "entity": 2,
}


@dataclass(frozen=True)
class ResourceUriParams:
    """Parsed query parameters for a ``mapire://...`` resource URI."""

    base_uri: str
    query: str
    queries: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    detail: str = "auto"  # "auto" | "compact" | "full"
    limit: int | None = None
    include: tuple[str, ...] = ()
    ids: tuple[str, ...] = ()
    classnames: tuple[str, ...] = ()
    kinds: tuple[str, ...] = ()


def parse_resource_uri_params(uri: str) -> ResourceUriParams:
    """Parse ``mapire://...`` URI into base URI, comma multi-queries, filter tags, detail, and limit."""
    raw = str(uri or "").strip()
    parts = urlsplit(raw)
    base = f"{parts.scheme}://{parts.netloc}{parts.path}".rstrip("/")
    qs = parse_qs(parts.query)
    q_vals = qs.get("q") or qs.get("query") or qs.get("filter") or ()
    query = str(q_vals[0]).strip().lower() if q_vals else ""
    queries = tuple(dict.fromkeys(tok.strip().lower() for tok in query.split(",") if tok.strip()))

    raw_tags: list[str] = []
    for key in ("tag", "tags"):
        for val in qs.get(key) or ():
            raw_tags.extend(t.strip().lower() for t in str(val).split(",") if t.strip())
    tags = tuple(dict.fromkeys(raw_tags))

    raw_detail = str((qs.get("detail") or ["auto"])[0]).strip().lower()
    detail = raw_detail if raw_detail in ("auto", "compact", "full") else "auto"

    limit: int | None = None
    if qs.get("limit"):
        try:
            limit = max(1, int(qs["limit"][0]))
        except (TypeError, ValueError):
            limit = None
    raw_include: list[str] = []
    for key in ("include", "sections"):
        for val in qs.get(key) or ():
            raw_include.extend(t.strip().lower() for t in str(val).split(",") if t.strip())
    include = tuple(dict.fromkeys(raw_include))

    raw_ids: list[str] = []
    for key in ("id", "ids"):
        for val in qs.get(key) or ():
            raw_ids.extend(t.strip() for t in str(val).split(",") if t.strip())
    ids = tuple(dict.fromkeys(raw_ids))

    raw_classnames: list[str] = []
    for key in ("classname", "classnames"):
        for val in qs.get(key) or ():
            raw_classnames.extend(t.strip().lower() for t in str(val).split(",") if t.strip())
    classnames = tuple(dict.fromkeys(raw_classnames))

    raw_kinds: list[str] = []
    for key in ("kind", "kinds"):
        for val in qs.get(key) or ():
            raw_kinds.extend(t.strip().lower() for t in str(val).split(",") if t.strip())
    kinds = tuple(dict.fromkeys(raw_kinds))

    return ResourceUriParams(
        base_uri=base,
        query=query,
        queries=queries,
        tags=tags,
        detail=detail,
        limit=limit,
        include=include,
        ids=ids,
        classnames=classnames,
        kinds=kinds,
    )


def parse_resource_uri(uri: str) -> tuple[str, str]:
    """Split a ``mapire://...`` resource URI into ``(base_uri, search_query_lower)``."""
    p = parse_resource_uri_params(uri)
    return p.base_uri, p.query


def _split_queries(query: str) -> tuple[str, ...]:
    q = str(query or "").strip().lower()
    if not q:
        return ()
    return tuple(dict.fromkeys(tok.strip() for tok in q.split(",") if tok.strip()))


def _matches_single(term: str, blob_lower: str) -> bool:
    return all(tok in blob_lower for tok in term.split())


def _matches_query(query: str, *fields: Any) -> bool:
    terms = _split_queries(query)
    if not terms:
        return True
    blob = " ".join(str(f or "") for f in fields).lower()
    return any(_matches_single(term, blob) for term in terms)


def _trim_list_to_byte_budget(
    envelope: dict[str, Any],
    list_key: str,
    rows: list[dict[str, Any]],
    *,
    budget_bytes: int = COMPACT_CATALOG_BUDGET_BYTES,
) -> tuple[list[dict[str, Any]], bool]:
    """Fit serialized rows under *budget_bytes* (measured on compact UTF-8 JSON)."""
    base_bytes = len(json.dumps({**envelope, list_key: []}, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    remaining = max(256, budget_bytes - base_bytes)
    kept: list[dict[str, Any]] = []
    used = 0
    truncated = False
    for row in rows:
        row_bytes = len(json.dumps(row, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) + 1
        if kept and used + row_bytes > remaining:
            truncated = True
            break
        kept.append(row)
        used += row_bytes
    return kept, truncated


def _entity_match_rank(
    key_l: str,
    search_blob: str,
    role: str,
    terms: tuple[str, ...],
) -> tuple[int, int, int, str] | None:
    rpri = _ENTITY_ROLE_PRIORITY.get(role, 2)
    if not terms:
        return (2, 0, rpri, key_l)
    for t_idx, term in enumerate(terms):
        if key_l == term:
            return (0, t_idx, 0, key_l)
    for t_idx, term in enumerate(terms):
        if key_l.startswith(term):
            return (1, t_idx, rpri, key_l)
    for t_idx, term in enumerate(terms):
        if _matches_single(term, search_blob):
            return (2, t_idx, rpri, key_l)
    return None


def serialize_entities_catalog(
    entity_catalog: EntityMetadataCatalog | None = None,
    *,
    catalog_index: UnifiedCatalogIndex | None = None,
    placeable_entries: Sequence[Any] = (),
    query: str = "",
    tags: Sequence[str] = (),
    detail: str = "auto",
    limit: int | None = None,
) -> dict[str, Any]:
    """Serialize flattened FGD entity classes, spawnflags, I/O, model validity & placeables."""
    q = str(query or "").strip().lower()
    terms = _split_queries(q)
    tag_set = frozenset(str(t).strip().lower() for t in tags if str(t).strip())

    if catalog_index is not None and catalog_index.entities:
        ranked: list[tuple[tuple[int, int, int, str], FgdEntitySchema]] = []
        for key_l, blob, schema in catalog_index.entity_search:
            if tag_set:
                ent_tags = {schema.class_kind, schema.role.lower(), (schema.faction or "").lower()}
                if schema.is_solid:
                    ent_tags.add("solid")
                if not tag_set.issubset(ent_tags):
                    continue
            rank = _entity_match_rank(key_l, blob, schema.role, terms)
            if rank is not None:
                ranked.append((rank, schema))
        ranked.sort(key=lambda pair: pair[0])
        matched_schemas = [s for _, s in ranked]
        total_matches = len(matched_schemas)
        if limit is not None:
            matched_schemas = matched_schemas[:limit]
        eff_detail = (
            detail
            if detail in ("compact", "full")
            else ("full" if len(matched_schemas) <= AUTO_FULL_DETAIL_MAX_HITS else "compact")
        )
        slice_schemas = matched_schemas[:_COMPACT_MAX_ROWS_SCAN] if eff_detail == "compact" else matched_schemas
        raw_items = [s.to_full_dict() if eff_detail == "full" else s.to_compact_dict() for s in slice_schemas]
        placeables = [] if (eff_detail == "compact" and total_matches > 16) else _filter_placeables(placeable_entries, q, max_items=8 if eff_detail == "compact" else 64)
        out: dict[str, Any] = {
            "uri": "mapire://catalog/entities",
            "query": q,
            "detail": eff_detail,
            "total_matches": total_matches,
            "count": len(raw_items),
            "truncated": False,
            "fgd_loaded": bool(catalog_index.fgd_paths),
            "entities": raw_items,
            "placeable_entries": placeables,
        }
        if eff_detail == "compact":
            kept, trunc = _trim_list_to_byte_budget(out, "entities", raw_items)
            out["entities"] = kept
            out["count"] = len(kept)
            out["truncated"] = trunc or (len(kept) < total_matches)
        return out

    # Fallback path when no UnifiedCatalogIndex is supplied (uses EntityMetadataCatalog._specs!).
    cat = entity_catalog if entity_catalog is not None else default_entity_metadata_catalog()
    raw_classes = getattr(cat, "_specs", None) or getattr(cat, "_by_class", None) or getattr(cat, "classes", None) or {}
    metas = sorted(raw_classes.values() if isinstance(raw_classes, Mapping) else raw_classes, key=lambda m: str(getattr(m, "classname", "")))
    matched_metas = []
    for meta in metas:
        cn = str(getattr(meta, "classname", ""))
        role = str(getattr(meta, "role", "entity"))
        desc = str(getattr(meta, "description", ""))
        mdl = getattr(meta, "default_model", None) or ""
        if _matches_query(q, cn, role, desc, mdl, getattr(meta, "faction", "")):
            matched_metas.append(meta)
    total_matches = len(matched_metas)
    if limit is not None:
        matched_metas = matched_metas[:limit]
    eff_detail = detail if detail in ("compact", "full") else ("full" if len(matched_metas) <= AUTO_FULL_DETAIL_MAX_HITS else "compact")
    items: list[dict[str, Any]] = []
    for meta in matched_metas:
        cn = str(getattr(meta, "classname", ""))
        is_solid = bool(getattr(meta, "is_solid", False))
        mdl = getattr(meta, "default_model", None) or None
        if eff_detail == "compact":
            items.append({"classname": cn, "class_kind": "solid" if is_solid else "point", "is_solid": is_solid, "role": str(getattr(meta, "role", "entity")), **({"default_model": mdl} if mdl else {})})
        else:
            items.append(
                {
                    "classname": cn,
                    "class_kind": "solid" if is_solid else "point",
                    "role": str(getattr(meta, "role", "entity")),
                    "is_solid": is_solid,
                    "faction": getattr(meta, "faction", None),
                    "default_model": mdl,
                    "description": str(getattr(meta, "description", "")),
                    "keyvalues": [
                        {"name": kv.name, "type": kv.value_type, "default": kv.default, "description": kv.description}
                        for kv in getattr(meta, "keyvalues", ())
                    ],
                    "spawnflags": [
                        {"bit": int(sf.bit), "label": sf.label, "default_on": bool(sf.default_on)}
                        for sf in getattr(meta, "spawnflags", ())
                    ],
                }
            )
    placeables = _filter_placeables(placeable_entries, q, max_items=16 if eff_detail == "compact" else 64)
    out = {
        "uri": "mapire://catalog/entities",
        "query": q,
        "detail": eff_detail,
        "total_matches": total_matches,
        "count": len(items),
        "truncated": False,
        "entities": items,
        "placeable_entries": placeables,
    }
    if eff_detail == "compact":
        kept, trunc = _trim_list_to_byte_budget(out, "entities", items)
        out["entities"] = kept
        out["count"] = len(kept)
        out["truncated"] = trunc or (len(kept) < total_matches)
    return out


def _filter_placeables(placeable_entries: Sequence[Any], q: str, *, max_items: int = 32) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for entry in placeable_entries:
        cn = str(getattr(entry, "classname", ""))
        lbl = str(getattr(entry, "label", ""))
        eid = str(getattr(entry, "entry_id", ""))
        cat_name = str(getattr(entry, "category", ""))
        mdl = str(getattr(entry, "model", ""))
        if not _matches_query(q, eid, lbl, cn, cat_name, mdl):
            continue
        out.append({"entry_id": eid, "label": lbl, "category": cat_name, "classname": cn, "model": mdl or None})
        if len(out) >= max_items:
            break
    return out


def serialize_props_catalog(
    *,
    catalog_index: UnifiedCatalogIndex | None = None,
    placeable_entries: Sequence[Any] = (),
    query: str = "",
    tags: Sequence[str] = (),
    detail: str = "auto",
    limit: int | None = None,
) -> dict[str, Any]:
    """Serialize procedural prop kinds, verified placeables, VPK ``.mdl`` props & banned models."""
    q = str(query or "").strip().lower()
    terms = _split_queries(q)
    tag_set = frozenset(str(t).strip().lower() for t in tags if str(t).strip())

    kinds = [
        {
            "kind_id": k.kind_id,
            "footprint_radius_hu": float(k.footprint_radius_hu),
            "collides": bool(k.collides),
            "max_slope_degrees": float(k.max_slope_degrees),
        }
        for k in PROP_KINDS
        if _matches_query(q, k.kind_id)
    ]
    models: list[dict[str, Any]] = []
    for entry in placeable_entries:
        mdl = str(getattr(entry, "model", "") or "")
        cn = str(getattr(entry, "classname", "") or "")
        lbl = str(getattr(entry, "label", "") or "")
        cat_name = str(getattr(entry, "category", "") or "")
        if not mdl and not cn.lower().startswith("prop_"):
            continue
        if not _matches_query(q, getattr(entry, "entry_id", ""), lbl, cn, cat_name, mdl):
            continue
        models.append({"entry_id": str(getattr(entry, "entry_id", "")), "label": lbl, "category": cat_name, "classname": cn, "model": mdl})

    mdl_matches: list[PropModelIndexEntry] = []
    if catalog_index is not None and catalog_index.props:
        for blob, entry_tags, entry in catalog_index.prop_search:
            if tag_set and not tag_set.issubset(entry_tags):
                continue
            if terms and not any(_matches_single(t, blob) for t in terms):
                continue
            mdl_matches.append(entry)
    total_mdl = len(mdl_matches)
    if limit is not None:
        mdl_matches = mdl_matches[:limit]
    eff_detail = detail if detail in ("compact", "full") else ("full" if len(mdl_matches) <= AUTO_FULL_DETAIL_MAX_HITS else "compact")
    slice_mdl = mdl_matches[:_COMPACT_MAX_ROWS_SCAN] if eff_detail == "compact" else mdl_matches
    mdl_rows = [e.to_full_dict() if eff_detail == "full" else e.to_compact_dict() for e in slice_mdl]

    out: dict[str, Any] = {
        "uri": "mapire://catalog/props",
        "query": q,
        "detail": eff_detail,
        "total_matches": total_mdl,
        "count": len(mdl_rows),
        "truncated": False,
        "props": mdl_rows,
        "procedural_prop_kinds": kinds,
        "verified_placeable_props": models[:24],
        "banned_model_substrings": list(BANNED_PROP_MODEL_SUBSTRINGS),
        "hard_rules": {
            "foliage_vrad_flags": {"disableselfshadowing": "1", "ignorenormals": "1"},
            "rockcliff_cluster_forbidden_skin": 0,
        },
    }
    if eff_detail == "compact" and mdl_rows:
        kept, trunc = _trim_list_to_byte_budget(out, "props", mdl_rows)
        out["props"] = kept
        out["count"] = len(kept)
        out["truncated"] = trunc or (len(kept) < total_mdl)
    return out


def serialize_mprefabs_catalog(
    definitions: Sequence[MprefabDefinition] = (),
    *,
    discovered_bundles: Sequence[Mapping[str, Any]] = (),
    query: str = "",
) -> dict[str, Any]:
    """Serialize loaded and discovered ``.mprefab`` bundles."""
    q = str(query or "").strip().lower()
    seen: set[str] = set()
    items: list[dict[str, Any]] = []
    for d in definitions:
        src_fmt = d.effective_source_format
        if not _matches_query(q, d.asset_id, d.kind, d.model_path, d.bundle_path, src_fmt, d.collision_mode):
            continue
        seen.add(d.asset_id)
        items.append(
            {
                "asset_id": d.asset_id, "label": d.asset_id, "kind": d.kind,
                "source_format": src_fmt, "collision_mode": d.collision_mode,
                "collision_solid_count": int(d.collision_solid_count),
                "source_glb_path": d.source_glb_path or None,
                "model_path": d.model_path, "bundle_path": d.bundle_path,
                "size_hu": [round(float(v), 2) for v in d.size_hu],
                "vis_blocker_count": len(d.vis_blockers),
                "counterpart_asset_id": d.counterpart_asset_id or None,
                "loaded_in_scene": True,
            }
        )
    for b in discovered_bundles:
        aid = str(b.get("asset_id") or "")
        if aid in seen:
            continue
        if not _matches_query(q, aid, b.get("label"), b.get("model_path"), b.get("bundle_path"), b.get("source_format"), b.get("collision_mode")):
            continue
        entry = dict(b)
        entry.setdefault("source_format", "blend")
        entry.setdefault("collision_mode", "convex")
        entry["loaded_in_scene"] = False
        items.append(entry)
    return {"uri": "mapire://catalog/mprefabs", "query": q, "count": len(items), "mprefabs": items}


def serialize_materials_catalog(
    *,
    catalog_index: UnifiedCatalogIndex | None = None,
    vmf_materials: Sequence[str] = (),
    procedural_materials: Sequence[str] = (),
    extra_materials: Sequence[str] = (),
    query: str = "",
    tags: Sequence[str] = (),
    detail: str = "auto",
    limit: int | None = None,
) -> dict[str, Any]:
    """Serialize VPK-indexed materials (shader, ``$surfaceprop``, tags) + active VMF & preset materials."""
    q = str(query or "").strip().lower()
    terms = _split_queries(q)
    tag_set = frozenset(str(t).strip().lower() for t in tags if str(t).strip())
    seen: set[str] = set()
    matched_objs: list[tuple[MaterialIndexEntry | None, str, str]] = []

    def _add_plain(name: str, source: str) -> None:
        cleaned = str(name or "").strip().replace("\\", "/")
        if not cleaned:
            return
        low = cleaned.lower()
        if low in seen:
            return
        idx_entry: MaterialIndexEntry | None = catalog_index.get_material(low) if catalog_index is not None else None
        if idx_entry is not None:
            if tag_set and not tag_set.issubset(frozenset(t.lower() for t in idx_entry.tags)):
                return
            if terms and not any(_matches_single(t, f"{low} {idx_entry.shader} {idx_entry.surfaceprop or ''} {' '.join(idx_entry.tags)} {source}".lower()) for t in terms):
                return
            seen.add(low)
            matched_objs.append((idx_entry, cleaned, source))
            return
        if tag_set or not _matches_query(q, cleaned, source):
            return
        seen.add(low)
        matched_objs.append((None, cleaned, source))

    for m in vmf_materials:
        _add_plain(m, "active_vmf")
    for m in procedural_materials:
        _add_plain(m, "active_procedural")
    for preset in BUILTIN_TEXTURE_PRESETS:
        slots = preset.slots
        for attr in ("main_material", "path_material", "border_material", "skybox_3d_material", "track_overlay_material"):
            if val := getattr(slots, attr, None):
                _add_plain(str(val), f"preset:{preset.key}")
    for m in extra_materials:
        _add_plain(m, "game_catalog")

    if catalog_index is not None and catalog_index.materials:
        for blob, entry_tags, entry in catalog_index.material_search:
            if entry.material in seen:
                continue
            if tag_set and not tag_set.issubset(entry_tags):
                continue
            if terms and not any(_matches_single(t, blob) for t in terms):
                continue
            seen.add(entry.material)
            matched_objs.append((entry, entry.material, entry.source))

    total_matches = len(matched_objs)
    if limit is not None:
        matched_objs = matched_objs[:limit]
    eff_detail = detail if detail in ("compact", "full") else ("full" if len(matched_objs) <= AUTO_FULL_DETAIL_MAX_HITS else "compact")
    slice_objs = matched_objs[:_COMPACT_MAX_ROWS_SCAN] if eff_detail == "compact" else matched_objs
    chosen: list[dict[str, Any]] = []
    for entry, name_s, src_s in slice_objs:
        if entry is None:
            chosen.append({"material": name_s, "source": src_s})
        elif eff_detail == "full":
            d = entry.to_full_dict()
            d["source"] = src_s
            chosen.append(d)
        else:
            chosen.append(entry.to_compact_dict())
    out: dict[str, Any] = {
        "uri": "mapire://catalog/materials",
        "query": q,
        "detail": eff_detail,
        "total_matches": total_matches,
        "count": len(chosen),
        "truncated": False,
        "materials": chosen,
    }
    if eff_detail == "compact":
        kept, trunc = _trim_list_to_byte_budget(out, "materials", chosen)
        out["materials"] = kept
        out["count"] = len(kept)
        out["truncated"] = trunc or (len(kept) < total_matches)
    return out


def serialize_zones_catalog(*, query: str = "") -> dict[str, Any]:
    """Serialize all 13 Empires/Bot map zones, procedural foliage presets, and 14 Empires vehicles."""
    q = str(query or "").strip().lower()
    zones = [
        {
            "kind": spec.kind.value, "label": spec.label, "category": spec.category,
            "classname": spec.classname, "brush_material": spec.brush_material,
            "supports_team": bool(spec.supports_team), "blocks_buildings": bool(spec.blocks_buildings),
            "blocks_infantry": bool(spec.blocks_infantry), "blocks_vehicles": bool(spec.blocks_vehicles),
            "description": spec.description,
        }
        for spec in MAP_ZONE_SPECS.values()
        if _matches_query(q, spec.kind.value, spec.label, spec.category, spec.classname, spec.brush_material, spec.description)
    ]
    foliage_presets = [
        {"preset": name, "description": getattr(spec, "label", name)}
        for name, spec in sorted(ZONE_RULE_PRESETS.items())
        if _matches_query(q, name, getattr(spec, "label", ""))
    ]
    vehicles = [
        {
            "vehicle_id": v.vehicle_id, "faction": v.faction, "label": v.label,
            "tracked": bool(v.tracked), "max_speed_mph": float(v.max_speed_mph),
            "stall_slope_deg": float(v.stall_slope_deg), "ground_clearance_hu": float(v.ground_clearance_hu),
        }
        for v in EMPIRES_VEHICLES
        if _matches_query(q, v.vehicle_id, v.faction, v.label)
    ]
    return {
        "uri": "mapire://catalog/zones", "query": q, "count": len(zones),
        "map_zones": zones, "foliage_zone_presets": foliage_presets, "empires_vehicles": vehicles,
    }


def serialize_live_catalog_metadata(
    base_uri: str,
    *,
    query: str = "",
    game_dir: str | None = None,
    placeable_entries: Sequence[Any] = (),
    vmf_materials: Sequence[str] = (),
) -> dict[str, Any]:
    """Return minimal live Studio metadata for off-GUI catalog enrichment (zero full catalog serialization)."""
    q = str(query or "").strip().lower()
    if base_uri == "mapire://catalog/entities":
        return {"ok": True, "uri": base_uri, "game_dir": game_dir, "placeable_entries": _filter_placeables(placeable_entries, q, max_items=64)}
    if base_uri == "mapire://catalog/props":
        models: list[dict[str, Any]] = []
        for entry in placeable_entries:
            mdl = str(getattr(entry, "model", "") or "")
            cn = str(getattr(entry, "classname", "") or "")
            lbl = str(getattr(entry, "label", "") or "")
            cat_name = str(getattr(entry, "category", "") or "")
            if (mdl or cn.lower().startswith("prop_")) and _matches_query(q, getattr(entry, "entry_id", ""), lbl, cn, cat_name, mdl):
                models.append({"entry_id": str(getattr(entry, "entry_id", "")), "label": lbl, "category": cat_name, "classname": cn, "model": mdl})
                if len(models) >= 24:
                    break
        return {"ok": True, "uri": base_uri, "game_dir": game_dir, "verified_placeable_props": models}
    if base_uri == "mapire://catalog/materials":
        return {"ok": True, "uri": base_uri, "game_dir": game_dir, "vmf_materials": list(vmf_materials)}
    raise ValueError(f"Unsupported live metadata catalog URI: {base_uri!r}")


def filter_check_report(report: Mapping[str, Any], *, query: str = "") -> dict[str, Any]:
    """Attach URI metadata and optionally filter ``issues`` inside a scene check report by *query*."""
    q = str(query or "").strip().lower()
    out = dict(report)
    out["uri"] = "mapire://scene/check_report"
    out["query"] = q
    if q and isinstance(out.get("issues"), list):
        filtered = [
            iss for iss in out["issues"]
            if _matches_query(q, iss.get("code"), iss.get("severity"), iss.get("category"), iss.get("title"), iss.get("message"), iss.get("source"))
        ]
        out["issues"] = filtered
        out["issue_count"] = len(filtered)
    return out


__all__ = [
    "AUTO_FULL_DETAIL_MAX_HITS",
    "COMPACT_CATALOG_BUDGET_BYTES",
    "RESOURCE_URIS",
    "ResourceUriParams",
    "build_scene_topology",
    "filter_check_report",
    "parse_resource_uri",
    "parse_resource_uri_params",
    "query_scene_objects",
    "serialize_batch_ops_catalog",
    "serialize_entities_catalog",
    "serialize_live_catalog_metadata",
    "serialize_materials_catalog",
    "serialize_mprefabs_catalog",
    "serialize_props_catalog",
    "serialize_zones_catalog",
]
