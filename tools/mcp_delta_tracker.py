"""Lossless MCP transport token-diet engine: revision deltas, compact receipts & screenshot hash gate.

Pure MCP transport module (``tools/`` layer, < 400 lines). Holds ALL session-scoped
revision-delta snapshots and screenshot SHA-256 hashes strictly outside ``EditorSession``
and ``MainWindow`` (zero transport state on core/UI classes).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from core.scene_snapshot import (
    AABB6,
    SceneInventorySnapshot,
    SceneItemRecord,
    aabb6_intersects,
    deserialize_snapshot_items,
    diff_inventory_snapshots,
    normalize_aabb6,
)

MAX_RETAINED_REVISIONS: int = 32
COMPACT_INLINE_MAX_BYTES: int = 6000
COMPACT_CAPTURE_MAX_BYTES: int = 1980

_BULKY_STEP_KEYS: frozenset[str] = frozenset(
    {
        "brush", "brushes", "faces", "sealer_brushes", "vertices", "geometry",
        "segments", "preview", "bounds_history", "modified_displacements",
        "source_polygons", "outline_points", "face_summaries",
    }
)


def parse_focus_bounds_hu(
    focus_bounds_hu: Sequence[float] | None = None,
    focus_radius_hu: float | None = None,
    *,
    center_xyz: Sequence[float] | None = None,
) -> AABB6 | None:
    """Resolve explicit 6-float ``focus_bounds_hu`` or spherical ``focus_radius_hu`` around *center_xyz*."""
    if focus_bounds_hu is not None:
        if not isinstance(focus_bounds_hu, (list, tuple)) or len(focus_bounds_hu) != 6:
            raise ValueError("focus_bounds_hu must be a 6-element [min_x, min_y, min_z, max_x, max_y, max_z] list.")
        return normalize_aabb6(focus_bounds_hu)
    if focus_radius_hu is not None:
        r = float(focus_radius_hu)
        if r <= 0.0:
            raise ValueError(f"focus_radius_hu must be positive, got {focus_radius_hu!r}")
        cx = float(center_xyz[0]) if (center_xyz is not None and len(center_xyz) >= 1) else 0.0
        cy = float(center_xyz[1]) if (center_xyz is not None and len(center_xyz) >= 2) else 0.0
        cz = float(center_xyz[2]) if (center_xyz is not None and len(center_xyz) >= 3) else 0.0
        return (cx - r, cy - r, cz - r, cx + r, cy + r, cz + r)
    return None


def _round_aabb6(box: AABB6 | None) -> list[float] | None:
    return [round(float(v), 2) for v in box] if box is not None else None


def _extract_focus_center(payload: Mapping[str, Any]) -> tuple[float, float, float] | None:
    hit = payload.get("crosshair_hit")
    if isinstance(hit, Mapping) and hit.get("hit") and isinstance(hit.get("hit_hu"), (list, tuple)) and len(hit["hit_hu"]) >= 3:
        pt = hit["hit_hu"]
        return (float(pt[0]), float(pt[1]), float(pt[2]))
    cam = payload.get("camera")
    if isinstance(cam, Mapping):
        tgt = cam.get("target_hu") or cam.get("eye_hu")
        if isinstance(tgt, (list, tuple)) and len(tgt) >= 3:
            return (float(tgt[0]), float(tgt[1]), float(tgt[2]))
    return None


def snapshot_from_payload_inventory(
    payload: Mapping[str, Any],
    *,
    scene_key: str,
    scene_revision: int,
) -> SceneInventorySnapshot:
    """Reconstruct a :class:`SceneInventorySnapshot` from a live-GUI bridge payload."""
    raw_bxy = payload.get("world_bounds_xy")
    bounds_xy = (
        (float(raw_bxy[0]), float(raw_bxy[1]), float(raw_bxy[2]), float(raw_bxy[3]))
        if isinstance(raw_bxy, (list, tuple)) and len(raw_bxy) == 4
        else (-12288.0, 12288.0, -12288.0, 12288.0)
    )
    raw_inv = payload.get("_inventory_items")
    if isinstance(raw_inv, list):
        return deserialize_snapshot_items(raw_inv, scene_key=scene_key, scene_revision=scene_revision, bounds_xy=bounds_xy)

    items: dict[str, SceneItemRecord] = {}
    scene_obj = payload.get("scene") if isinstance(payload.get("scene"), Mapping) else {}
    for mp in scene_obj.get("placed_mprefabs") or ():
        if isinstance(mp, Mapping) and mp.get("instance_id"):
            iid = str(mp["instance_id"])
            orig = mp.get("origin_hu") if isinstance(mp.get("origin_hu"), Mapping) else {}
            ox, oy, oz = float(orig.get("x", 0.0)), float(orig.get("y", 0.0)), float(orig.get("z", 0.0))
            dig = hashlib.sha1(json.dumps(mp, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
            items[f"mprefab:{iid}"] = SceneItemRecord(
                key=f"mprefab:{iid}", kind="mprefab", item_id=iid, data=dict(mp),
                bounds_hu=(ox - 64.0, oy - 64.0, oz, ox + 64.0, oy + 64.0, oz + 128.0), sector=None, digest=dig,
            )
    for br in payload.get("convex_brushes") or ():
        if isinstance(br, Mapping) and br.get("id"):
            iid = str(br["id"])
            bmin, bmax = br.get("bounds_min") or [0.0, 0.0, 0.0], br.get("bounds_max") or [0.0, 0.0, 0.0]
            dig = hashlib.sha1(json.dumps(br, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
            items[f"convex_brush:{iid}"] = SceneItemRecord(
                key=f"convex_brush:{iid}", kind="convex_brush", item_id=iid, data=dict(br),
                bounds_hu=normalize_aabb6((*bmin, *bmax)), sector=None, digest=dig,
            )
    return SceneInventorySnapshot(
        scene_key=scene_key, scene_revision=int(scene_revision), items=items, sector_counts={}, bounds_xy=bounds_xy
    )


def _json_byte_len(obj: Mapping[str, Any]) -> int:
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _build_class_summary(snapshot: SceneInventorySnapshot, *, max_classes: int = 20) -> dict[str, int]:
    counts: dict[str, int] = {}
    for rec in snapshot.items.values():
        key = str(rec.data.get("classname") or rec.kind or "object")
        counts[key] = counts.get(key, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(ranked) <= max_classes:
        return dict(ranked)
    top = dict(ranked[:max_classes])
    top["_other_classes"] = sum(v for _, v in ranked[max_classes:])
    return top


def _compact_chalk_payload(raw_chalk: Any) -> dict[str, Any]:
    if not isinstance(raw_chalk, Mapping):
        return {"annotations_revision": 0, "total_count": 0, "active_ids": []}
    total = int(raw_chalk.get("total_count", 0))
    if total <= 0:
        return {
            "annotations_revision": int(raw_chalk.get("annotations_revision", 0)),
            "total_count": 0,
            "active_ids": [],
        }
    out: dict[str, Any] = {
        "annotations_revision": int(raw_chalk.get("annotations_revision", 0)),
        "total_count": total,
        "active_ids": list(raw_chalk.get("active_ids") or ())[:24],
    }
    for color in ("red", "blue", "yellow"):
        bucket = raw_chalk.get(color)
        if isinstance(bucket, Mapping):
            non_empty = {k: list(v)[:8] for k, v in bucket.items() if isinstance(v, (list, tuple)) and v}
            if non_empty:
                out[color] = non_empty
    return out


def _compact_selection_refs(raw_refs: Any, *, max_items: int = 8) -> list[dict[str, Any]]:
    if not isinstance(raw_refs, (list, tuple)):
        return []
    out: list[dict[str, Any]] = []
    for item in raw_refs[:max_items]:
        if not isinstance(item, Mapping):
            continue
        slim = {k: v for k, v in item.items() if k != "faces"}
        if isinstance(item.get("faces"), list):
            slim["face_count"] = len(item["faces"])
        out.append(slim)
    return out


def _enforce_inline_budget(payload: dict[str, Any], *, max_bytes: int = COMPACT_INLINE_MAX_BYTES) -> dict[str, Any]:
    """Progressively trim secondary fields so compact inline JSON stays strictly < 6 KB."""
    if _json_byte_len(payload) <= max_bytes:
        return payload
    if isinstance(payload.get("selected_refs"), list) and len(payload["selected_refs"]) > 4:
        payload["selected_refs"] = payload["selected_refs"][:4]
        payload["selection"] = payload["selected_refs"]
    if _json_byte_len(payload) <= max_bytes:
        return payload
    if isinstance(payload.get("replaced_world_solid_ids"), list) and len(payload["replaced_world_solid_ids"]) > 12:
        payload["replaced_world_solid_ids"] = payload["replaced_world_solid_ids"][:12]
    if isinstance(payload.get("class_summary"), dict) and len(payload["class_summary"]) > 10:
        items = list(payload["class_summary"].items())
        trimmed = dict(items[:10])
        trimmed["_other_classes"] = sum(int(v) for _, v in items[10:])
        payload["class_summary"] = trimmed
    if _json_byte_len(payload) <= max_bytes:
        return payload
    if isinstance(payload.get("chalk_annotations"), Mapping):
        ca = payload["chalk_annotations"]
        payload["chalk_annotations"] = {
            "annotations_revision": int(ca.get("annotations_revision", 0)),
            "total_count": int(ca.get("total_count", 0)),
            "active_ids": list(ca.get("active_ids") or ())[:8],
        }
    if _json_byte_len(payload) <= max_bytes:
        return payload
    for drop_key in ("cordon", "quick_hide", "symmetry", "z_cutaway", "world_bounds_xy"):
        if _json_byte_len(payload) <= max_bytes:
            break
        payload.pop(drop_key, None)
    if _json_byte_len(payload) > max_bytes and isinstance(payload.get("selected_refs"), list):
        payload["selected_refs"] = payload["selected_refs"][:1]
        payload["selection"] = payload["selected_refs"]
    return payload


def _build_compact_inline_context(
    raw_payload: Mapping[str, Any],
    snapshot: SceneInventorySnapshot | None,
    *,
    inventory_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build guaranteed ``< 6 KB`` structured inline overview for ``mapire_get_live_context``."""
    sel_refs = _compact_selection_refs(raw_payload.get("selected_refs"), max_items=8)
    if snapshot is not None:
        sector_counts = snapshot.sector_counts
        class_summary = _build_class_summary(snapshot)
        total_items = snapshot.item_count
        scene_rev = int(snapshot.scene_revision)
    else:
        summ = inventory_summary if isinstance(inventory_summary, Mapping) else {}
        sector_counts = dict(summ.get("sector_counts") or {})
        class_summary = dict(summ.get("class_summary") or {})
        total_items = int(summ.get("total_item_count", 0))
        scene_rev = int(raw_payload.get("scene_revision") or 0)
    out: dict[str, Any] = {
        "ok": bool(raw_payload.get("ok", True)),
        "execution_mode": raw_payload.get("execution_mode"),
        "delta_mode": "compact_inline",
        "compact_inline": True,
        "mode": raw_payload.get("mode"),
        "document_path": raw_payload.get("document_path"),
        "map_name": raw_payload.get("map_name"),
        "is_dirty": bool(raw_payload.get("is_dirty", False)),
        "has_unsaved_changes": bool(raw_payload.get("has_unsaved_changes", raw_payload.get("is_dirty", False))),
        "last_saved_revision": raw_payload.get("last_saved_revision"),
        "overlay_path": raw_payload.get("overlay_path"),
        "scene_revision": scene_rev,
        "revision_id": raw_payload.get("revision_id"),
        "bridge": dict(raw_payload["bridge"]) if isinstance(raw_payload.get("bridge"), Mapping) else None,
        "sector_counts": sector_counts,
        "class_summary": class_summary,
        "total_item_count": total_items,
        "camera": raw_payload.get("camera"),
        "crosshair_hit": raw_payload.get("crosshair_hit"),
        "selection": sel_refs,
        "selected_refs": sel_refs,
        "selection_count": int(raw_payload.get("selection_count", len(sel_refs))),
        "chalk_annotations": _compact_chalk_payload(raw_payload.get("chalk_annotations")),
        "cordon_bounds_hu": raw_payload.get("cordon_bounds_hu"),
        "cordon": raw_payload.get("cordon"),
        "symmetry": raw_payload.get("symmetry"),
        "quick_hide": raw_payload.get("quick_hide"),
        "z_cutaway": raw_payload.get("z_cutaway"),
        "collision_ghost_active": bool(raw_payload.get("collision_ghost_active", False)),
        "studio_locked_by_user": bool(raw_payload.get("studio_locked_by_user", False)),
        "world_bounds_xy": raw_payload.get("world_bounds_xy"),
        "convex_brush_count": int(raw_payload.get("convex_brush_count", 0)),
        "brush_entity_count": int(raw_payload.get("brush_entity_count", 0)),
        "replaced_world_solid_ids": list(raw_payload.get("replaced_world_solid_ids") or ())[:32],
        "last_guardian_summary": raw_payload.get("last_guardian_summary"),
    }
    return _enforce_inline_budget(out, max_bytes=COMPACT_INLINE_MAX_BYTES)


def build_compact_focus_receipt(raw_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Format a guaranteed ``< 6 KB`` receipt for ``mapire_focus_or_select`` without dumping brush lists."""
    if not raw_payload.get("ok", True):
        return dict(raw_payload)
    sel_refs = _compact_selection_refs(raw_payload.get("selected_refs"), max_items=8)
    out: dict[str, Any] = {
        "ok": True,
        "execution_mode": raw_payload.get("execution_mode"),
        "compact_inline": True,
        "mode": raw_payload.get("mode"),
        "document_path": raw_payload.get("document_path"),
        "map_name": raw_payload.get("map_name"),
        "is_dirty": bool(raw_payload.get("is_dirty", False)),
        "has_unsaved_changes": bool(raw_payload.get("has_unsaved_changes", raw_payload.get("is_dirty", False))),
        "last_saved_revision": raw_payload.get("last_saved_revision"),
        "overlay_path": raw_payload.get("overlay_path"),
        "scene_revision": raw_payload.get("scene_revision"),
        "revision_id": raw_payload.get("revision_id"),
        "bridge": dict(raw_payload["bridge"]) if isinstance(raw_payload.get("bridge"), Mapping) else None,
        "camera": raw_payload.get("camera"),
        "crosshair_hit": raw_payload.get("crosshair_hit"),
        "focused_xyz": raw_payload.get("focused_xyz"),
        "selection": sel_refs,
        "selected_refs": sel_refs,
        "selection_count": int(raw_payload.get("selection_count", len(sel_refs))),
        "chalk_annotations": _compact_chalk_payload(raw_payload.get("chalk_annotations")),
        "cordon_bounds_hu": raw_payload.get("cordon_bounds_hu"),
        "symmetry": raw_payload.get("symmetry"),
        "quick_hide": raw_payload.get("quick_hide"),
        "z_cutaway": raw_payload.get("z_cutaway"),
        "collision_ghost_active": bool(raw_payload.get("collision_ghost_active", False)),
        "studio_locked_by_user": bool(raw_payload.get("studio_locked_by_user", False)),
        "convex_brush_count": int(raw_payload.get("convex_brush_count", 0)),
        "brush_entity_count": int(raw_payload.get("brush_entity_count", 0)),
    }
    return _enforce_inline_budget(out, max_bytes=COMPACT_INLINE_MAX_BYTES)


def _slim_step_result(step: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in step.items() if k not in _BULKY_STEP_KEYS}


def _collect_ids_from_steps(step_results: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[str], list[str]]:
    created: list[str] = []
    modified: list[str] = []
    deleted: list[str] = []
    for step in step_results:
        op = str(step.get("op") or "").lower()
        for cid in step.get("created_ids") or ():
            if (s := str(cid)) and s not in created:
                created.append(s)
        for sid in step.get("scaled_ids") or ():
            if (s := str(sid)) and s not in modified and s not in created:
                modified.append(s)
        for did in step.get("deleted_ids") or ():
            if (s := str(did)) and s not in deleted:
                deleted.append(s)
        ref = step.get("ref")
        ref_id = str(ref.get("item_id") or "") if isinstance(ref, Mapping) else ""
        single_id = str(step.get("brush_id") or step.get("object_id") or step.get("item_id") or ref_id or "")
        if not single_id:
            continue
        if any(tok in op for tok in ("delete", "remove", "clear")):
            if single_id not in deleted:
                deleted.append(single_id)
        elif any(tok in op for tok in ("create", "add", "place", "thaw", "generate", "expand_recipe")):
            if single_id not in created:
                created.append(single_id)
        elif single_id not in created and single_id not in modified:
            modified.append(single_id)
    return created, modified, deleted


def _camera_slot_signature(view: Mapping[str, Any], idx: int) -> tuple[str, str]:
    view_id = str(view.get("view_id") or view.get("label") or f"view_{idx}")
    cam = view.get("camera") if isinstance(view.get("camera"), Mapping) else {}
    size_px = view.get("size_px") or [0, 0]
    eye_raw = cam.get("eye_hu") or cam.get("eye")
    tgt_raw = cam.get("target_hu") or cam.get("target")
    pose = {
        "view_id": view_id,
        "eye": [round(float(v), 1) for v in eye_raw] if isinstance(eye_raw, (list, tuple)) else None,
        "target": [round(float(v), 1) for v in tgt_raw] if isinstance(tgt_raw, (list, tuple)) else None,
        "yaw": round(float(cam.get("yaw", cam.get("yaw_deg", 0.0))), 2) if (cam.get("yaw") is not None or cam.get("yaw_deg") is not None) else None,
        "pitch": round(float(cam.get("pitch", cam.get("pitch_deg", 0.0))), 2) if (cam.get("pitch") is not None or cam.get("pitch_deg") is not None) else None,
        "fov": round(float(cam.get("fov", cam.get("fov_deg", 55.0))), 1),
        "size_px": [int(size_px[0]), int(size_px[1])] if len(size_px) >= 2 else [0, 0],
    }
    sig = hashlib.sha1(json.dumps(pose, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
    return view_id, sig


class McpDeltaTracker:
    """Session-scoped revision-delta store, compact receipt formatter, and screenshot SHA-256 gate."""

    def __init__(self, *, max_revisions: int = MAX_RETAINED_REVISIONS) -> None:
        self._max_revisions = max(4, int(max_revisions))
        self._active_scene_key: str | None = None
        self._snapshots: dict[str, dict[int, SceneInventorySnapshot]] = {}
        self._rev_order: dict[str, list[int]] = {}
        self._last_served_rev: dict[tuple[str, str], int] = {}
        self._screenshot_slots: dict[tuple[str, str, str], tuple[str, int]] = {}

    def reset(self) -> None:
        self._active_scene_key = None
        self._snapshots.clear()
        self._rev_order.clear()
        self._last_served_rev.clear()
        self._screenshot_slots.clear()

    @property
    def active_scene_key(self) -> str | None:
        return self._active_scene_key

    def cached_revisions_for(self, scene_key: str | None) -> list[int]:
        if not scene_key:
            return []
        return list(self._rev_order.get(scene_key, ()))

    def get_cached_snapshot(self, scene_key: str, scene_revision: int) -> SceneInventorySnapshot | None:
        return self._snapshots.get(scene_key, {}).get(int(scene_revision))

    def build_compact_inline_from_summary(
        self,
        raw_payload: Mapping[str, Any],
        inventory_summary: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Build ``< 6 KB`` inline context directly from lightweight counts without full snapshot hashing."""
        return _build_compact_inline_context(raw_payload, None, inventory_summary=inventory_summary)

    def _record_snapshot(self, snapshot: SceneInventorySnapshot) -> bool:
        switched = self._active_scene_key is not None and self._active_scene_key != snapshot.scene_key
        if switched:
            self._last_served_rev = {k: v for k, v in self._last_served_rev.items() if k[1] == snapshot.scene_key}
        self._active_scene_key = snapshot.scene_key
        bucket = self._snapshots.setdefault(snapshot.scene_key, {})
        order = self._rev_order.setdefault(snapshot.scene_key, [])
        rev = int(snapshot.scene_revision)
        bucket[rev] = snapshot
        if rev in order:
            order.remove(rev)
        order.append(rev)
        while len(order) > self._max_revisions:
            bucket.pop(order.pop(0), None)
        return switched

    def apply_delta_or_focus(
        self,
        tool_name: str,
        raw_payload: Mapping[str, Any],
        snapshot: SceneInventorySnapshot,
        *,
        since_revision: int | Literal["auto"] | None = None,
        full_snapshot: bool = False,
        compact_inline: bool = False,
        focus_bounds_hu: Sequence[float] | None = None,
        focus_radius_hu: float | None = None,
    ) -> dict[str, Any]:
        """Apply lossless ``scene_revision`` delta, ``compact_inline`` budget, or 3D sector focus."""
        switched = self._record_snapshot(snapshot)
        focus_box = parse_focus_bounds_hu(focus_bounds_hu, focus_radius_hu, center_xyz=_extract_focus_center(raw_payload))

        base_snap: SceneInventorySnapshot | None = None
        if not full_snapshot and not switched and since_revision is not None:
            bucket = self._snapshots.get(snapshot.scene_key, {})
            if isinstance(since_revision, str) and since_revision.strip().lower() == "auto":
                prev_rev = self._last_served_rev.get((tool_name, snapshot.scene_key))
                base_snap = bucket.get(int(prev_rev)) if prev_rev is not None else None
            else:
                try:
                    base_snap = bucket.get(int(since_revision))
                except (TypeError, ValueError):
                    base_snap = None

        self._last_served_rev[(tool_name, snapshot.scene_key)] = int(snapshot.scene_revision)

        if base_snap is not None:
            added, modified, removed_ids, touched = diff_inventory_snapshots(
                base_snap, snapshot, focus_bounds_hu=focus_box
            )
            delta_out: dict[str, Any] = {
                "ok": bool(raw_payload.get("ok", True)),
                "execution_mode": raw_payload.get("execution_mode"),
                "delta_mode": "revision_delta",
                "base_revision": int(base_snap.scene_revision),
                "current_revision": int(snapshot.scene_revision),
                "scene_revision": int(snapshot.scene_revision),
                "unchanged": not (added or modified or removed_ids),
                "added": added,
                "modified": modified,
                "removed_ids": removed_ids,
                "touched_bounds_hu": _round_aabb6(touched),
                "sector_counts": snapshot.sector_counts,
                "class_summary": _build_class_summary(snapshot),
                "total_item_count": snapshot.item_count,
            }
            for keep in (
                "mode", "workflow", "map_name", "document_path", "revision_id",
                "is_dirty", "has_unsaved_changes", "last_saved_revision", "overlay_path",
                "bridge", "camera", "crosshair_hit", "selected_refs", "selection_count",
                "symmetry", "cordon", "cordon_bounds_hu", "quick_hide", "z_cutaway",
                "collision_ghost_active", "chalk_annotations", "studio_locked_by_user",
                "last_guardian_summary",
            ):
                if keep in raw_payload:
                    delta_out[keep] = raw_payload[keep]
            if focus_box is not None:
                delta_out["focus_bounds_hu"] = _round_aabb6(focus_box)
            return delta_out

        if compact_inline and not full_snapshot and focus_box is None and tool_name == "mapire_get_live_context":
            return _build_compact_inline_context(raw_payload, snapshot)

        out = {k: v for k, v in raw_payload.items() if k != "_inventory_items"}
        out["delta_mode"] = "full_snapshot"
        out["scene_revision"] = int(snapshot.scene_revision)
        out["sector_counts"] = snapshot.sector_counts
        out["class_summary"] = _build_class_summary(snapshot)
        out["total_item_count"] = snapshot.item_count

        if focus_box is not None:
            out["focus_bounds_hu"] = _round_aabb6(focus_box)
            focused_items = [r.data for r in snapshot.items.values() if aabb6_intersects(r.bounds_hu, focus_box)]
            out["focused_items"] = focused_items
            out["focused_item_count"] = len(focused_items)
            if isinstance(out.get("convex_brushes"), list):
                valid_b = {r.item_id for r in snapshot.items.values() if r.kind == "convex_brush" and aabb6_intersects(r.bounds_hu, focus_box)}
                out["convex_brushes"] = [b for b in out["convex_brushes"] if str(b.get("id") or "") in valid_b]
                out["convex_brush_count"] = len(out["convex_brushes"])
            if isinstance(out.get("pockets"), list):
                valid_p = {r.item_id for r in snapshot.items.values() if r.kind == "pocket" and aabb6_intersects(r.bounds_hu, focus_box)}
                out["pockets"] = [p for p in out["pockets"] if str(p.get("slot_id") or "") in valid_p]
            if isinstance(out.get("scene"), dict) and isinstance(out["scene"].get("placed_mprefabs"), list):
                valid_m = {r.item_id for r in snapshot.items.values() if r.kind == "mprefab" and aabb6_intersects(r.bounds_hu, focus_box)}
                sc_copy = dict(out["scene"])
                sc_copy["placed_mprefabs"] = [m for m in sc_copy["placed_mprefabs"] if str(m.get("instance_id") or "") in valid_m]
                sc_copy["mprefab_count"] = len(sc_copy["placed_mprefabs"])
                out["scene"] = sc_copy
        elif full_snapshot and tool_name in ("mapire_get_scene_and_pockets", "mapire_get_live_context"):
            out["entities"] = [r.data for r in snapshot.items.values() if r.kind in ("entity", "prop", "structure")]
        return out

    def build_batch_receipt(
        self,
        raw_response: Mapping[str, Any],
        *,
        before_snapshot: SceneInventorySnapshot | None,
        after_snapshot: SceneInventorySnapshot | None,
        compact_receipt: bool = True,
        symmetry_ok: bool | None = None,
        vis_splitter_delta: int | None = None,
        record_after_snapshot: bool = True,
    ) -> dict[str, Any]:
        """Format a compact success receipt while preserving full diagnostics on ACID failure."""
        if not raw_response.get("ok"):
            out_err = dict(raw_response)
            out_err.pop("_before_snapshot", None)
            out_err.pop("_after_snapshot", None)
            return out_err

        step_results = list(raw_response.get("results") or ())
        if before_snapshot is not None and after_snapshot is not None:
            if record_after_snapshot:
                self._record_snapshot(after_snapshot)
            added, modified, removed_ids, touched = diff_inventory_snapshots(before_snapshot, after_snapshot)
            created_ids = [str(it.get("id") or "") for it in added if it.get("id")]
            modified_ids = [str(it.get("id") or "") for it in modified if it.get("id")]
            deleted_ids = [rid.split(":", 1)[1] if ":" in rid else rid for rid in removed_ids]
            scene_rev = int(before_snapshot.scene_revision if not record_after_snapshot else after_snapshot.scene_revision)
        else:
            c_step, m_step, d_step = _collect_ids_from_steps(step_results)
            created_ids = list(raw_response.get("created_ids") if raw_response.get("created_ids") is not None else c_step)
            modified_ids = list(raw_response.get("modified_ids") if raw_response.get("modified_ids") is not None else m_step)
            deleted_ids = list(raw_response.get("deleted_ids") if raw_response.get("deleted_ids") is not None else d_step)
            raw_tb = raw_response.get("touched_bounds_hu")
            touched = normalize_aabb6(raw_tb) if isinstance(raw_tb, (list, tuple)) and len(raw_tb) == 6 else None
            scene_rev = raw_response.get("scene_revision")

        eff_sym = bool(raw_response.get("symmetry_ok", True)) if symmetry_ok is None else bool(symmetry_ok)
        eff_vis = int(raw_response.get("vis_splitter_delta", 0)) if vis_splitter_delta is None else int(vis_splitter_delta)
        receipt: dict[str, Any] = {
            "ok": True,
            "execution_mode": raw_response.get("execution_mode"),
            "workflow": raw_response.get("workflow"),
            "summary": raw_response.get("summary"),
            "scene_revision": scene_rev,
            "revision_id": raw_response.get("revision_id"),
            "undo_steps_added": int(raw_response.get("undo_steps_added", 1)),
            "operation_count": int(raw_response.get("operation_count", len(step_results))),
            "applied_op_count": int(raw_response.get("operation_count", len(step_results))),
            "created_ids": created_ids, "modified_ids": modified_ids, "deleted_ids": deleted_ids,
            "touched_bounds_hu": _round_aabb6(touched),
            "symmetry_ok": eff_sym, "vis_splitter_delta": eff_vis,
            "compact_receipt": bool(compact_receipt),
            "results": [_slim_step_result(s) for s in step_results] if compact_receipt else step_results,
        }
        if raw_response.get("consumed_chalk_ids") is not None:
            receipt["consumed_chalk_ids"] = list(raw_response["consumed_chalk_ids"])
        if raw_response.get("annotations_revision") is not None:
            receipt["annotations_revision"] = int(raw_response["annotations_revision"])
        for extra_k in (
            "dry_run",
            "dry_run_rolled_back",
            "would_rollback",
            "rollback_reasons",
            "validation_errors",
            "elevation_deltas",
            "guardian_deltas",
            "clearance_probes",
            "guardians",
            "io_simulation",
            "checkpoint",
            "has_unsaved_changes",
            "last_saved_revision",
            "rolled_back",
            "auto_promoted",
            "promoted_vmf_path",
            "terrain_refreshed",
            "compiled_off_gui",
        ):
            if extra_k in raw_response and raw_response[extra_k] is not None:
                receipt[extra_k] = raw_response[extra_k]
        return receipt

    def apply_screenshot_hash_gate(
        self,
        raw_capture: Mapping[str, Any],
        *,
        scene_key: str,
        scene_revision: int,
        skip_unchanged: bool = True,
    ) -> dict[str, Any]:
        """Deduplicate unchanged camera-slot screenshots by SHA-256 within the active MCP session."""
        if not raw_capture.get("ok"):
            return dict(raw_capture)

        gated_views: list[dict[str, Any]] = []
        unchanged_count = 0
        transferred_count = 0
        for idx, raw_view in enumerate(raw_capture.get("views") or ()):
            if not isinstance(raw_view, Mapping):
                continue
            view_id, pose_sig = _camera_slot_signature(raw_view, idx)
            sha = str(raw_view.get("sha256") or "")
            if not sha and raw_view.get("png_path") and Path(str(raw_view["png_path"])).is_file():
                sha = hashlib.sha256(Path(str(raw_view["png_path"])).read_bytes()).hexdigest()
            slot_key = (scene_key, view_id, pose_sig)
            prev = self._screenshot_slots.get(slot_key)
            if skip_unchanged and sha and prev is not None and prev[0] == sha:
                unchanged_count += 1
                gated_views.append(
                    {"view_id": view_id, "label": str(raw_view.get("label") or view_id), "unchanged": True, "sha256": sha, "since_revision": int(prev[1])}
                )
            else:
                if sha:
                    self._screenshot_slots[slot_key] = (sha, int(scene_revision))
                transferred_count += 1
                entry = {k: v for k, v in raw_view.items() if k != "camera"}
                entry.update({"view_id": view_id, "unchanged": False, "sha256": sha, "since_revision": int(scene_revision)})
                gated_views.append(entry)

        out = {k: v for k, v in raw_capture.items() if k not in ("scene_key", "gl_renderer")}
        out.update({"views": gated_views, "unchanged_count": unchanged_count, "transferred_count": transferred_count, "skip_unchanged": bool(skip_unchanged)})
        if _json_byte_len(out) > COMPACT_CAPTURE_MAX_BYTES:
            for v in out["views"]:
                v.pop("mean_rgb", None)
                if _json_byte_len(out) <= COMPACT_CAPTURE_MAX_BYTES:
                    break
        return out


__all__ = [
    "MAX_RETAINED_REVISIONS",
    "McpDeltaTracker",
    "build_compact_focus_receipt",
    "parse_focus_bounds_hu",
    "snapshot_from_payload_inventory",
]
