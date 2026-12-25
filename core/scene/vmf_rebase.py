"""Pure-core Hammer++ Smart Rebase & Orphaned Hammer-ID Re-Matching (VMF 6d).

When a base VMF is modified in Hammer++ (or re-decompiled with BSPSource) and reloaded alongside
an existing ``*.mapire.json`` sidecar, ``VMF_SHA256_MISMATCH`` and shifted/orphaned Hammer IDs
can occur. This module:
- Stores compact ``EntityFingerprint`` snapshots (``hammer_id``, ``classname``, original ``origin``,
  ``model``, ``targetname``) on ``VmfOverlayDocument`` for touched base entities, while staying
  100% compatible with older sidecars that lack fingerprints.
- Proposes deterministic 1-to-1 re-matches against the newly loaded base entities via
  ``classname`` + nearest Euclidean ``origin`` (configurable search radius, default ``<= 32 HU``)
  + normalized ``model`` + ``targetname`` scoring.
- Applies user-confirmed re-matches, discards, and SHA-256 hash updates atomically in 1 Undo step.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

from .vmf_audit import normalize_asset_path

if TYPE_CHECKING:
    from .interfaces import SceneObject
    from .overlay import EntityOverride, VmfOverlayDocument
    from .vmf_io_graph import EntityIoOverride

RebaseAction = Literal["rematch", "discard", "keep"]


@dataclass(frozen=True)
class EntityFingerprint:
    """Compact identifying metadata for a base-VMF Hammer ID to enable Hammer++ Smart Rebase."""

    hammer_id: int
    classname: str = ""
    origin: tuple[float, float, float] | None = None
    model: str = ""
    targetname: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "hammer_id", int(self.hammer_id))
        object.__setattr__(self, "classname", str(self.classname or "").strip())
        if self.origin is not None:
            object.__setattr__(
                self,
                "origin",
                (float(self.origin[0]), float(self.origin[1]), float(self.origin[2])),
            )
        object.__setattr__(self, "model", normalize_asset_path(self.model))
        object.__setattr__(self, "targetname", str(self.targetname or "").strip())

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"hammer_id": int(self.hammer_id)}
        if self.classname:
            out["classname"] = self.classname
        if self.origin is not None:
            out["origin"] = [round(self.origin[0], 4), round(self.origin[1], 4), round(self.origin[2], 4)]
        if self.model:
            out["model"] = self.model
        if self.targetname:
            out["targetname"] = self.targetname
        return out

    @classmethod
    def from_dict(cls, data: Any) -> "EntityFingerprint | None":
        if not isinstance(data, dict) or "hammer_id" not in data:
            return None
        try:
            hid = int(data["hammer_id"])
        except (TypeError, ValueError):
            return None
        raw_orig = data.get("origin")
        orig: tuple[float, float, float] | None = None
        if isinstance(raw_orig, (list, tuple)) and len(raw_orig) == 3:
            try:
                orig = (float(raw_orig[0]), float(raw_orig[1]), float(raw_orig[2]))
            except (TypeError, ValueError):
                orig = None
        return cls(
            hammer_id=hid,
            classname=str(data.get("classname") or ""),
            origin=orig,
            model=str(data.get("model") or ""),
            targetname=str(data.get("targetname") or ""),
        )

    @classmethod
    def from_scene_object(cls, obj: "SceneObject") -> "EntityFingerprint | None":
        if obj.hammer_id is None:
            return None
        tname = ""
        for k, v in obj.kv:
            if str(k).lower() == "targetname":
                tname = str(v).strip()
                break
        return cls(
            hammer_id=int(obj.hammer_id),
            classname=obj.classname,
            origin=obj.origin,
            model=obj.model or "",
            targetname=tname,
        )


@dataclass(frozen=True)
class RebaseCandidate:
    """One ranked candidate base-VMF entity proposed to adopt an orphaned Hammer ID."""

    new_hammer_id: int
    object_id: str
    classname: str
    origin: tuple[float, float, float]
    model: str
    targetname: str
    distance_hu: float
    classname_match: bool
    model_match: bool
    targetname_match: bool
    confidence: float


@dataclass(frozen=True)
class RebaseOrphanProposal:
    """Smart rebase proposal for one orphaned Hammer ID in ``entity_overrides`` / ``entity_io_overrides``."""

    old_hammer_id: int
    ops: tuple[str, ...]
    fingerprint: EntityFingerprint
    candidates: tuple[RebaseCandidate, ...] = ()
    suggested_hammer_id: int | None = None
    default_action: RebaseAction = "discard"


@dataclass(frozen=True)
class VmfRebasePlan:
    """Complete Hammer++ Smart Rebase analysis for an open VMF scene & overlay."""

    sha256_matches: bool
    expected_sha256: str
    actual_sha256: str
    search_radius_hu: float
    require_classname_match: bool
    require_model_match: bool
    proposals: tuple[RebaseOrphanProposal, ...] = ()

    @property
    def orphan_count(self) -> int:
        return len(self.proposals)

    @property
    def matched_count(self) -> int:
        return sum(1 for p in self.proposals if p.suggested_hammer_id is not None)

    @property
    def unmatched_count(self) -> int:
        return sum(1 for p in self.proposals if p.suggested_hammer_id is None)

    @property
    def needs_rebase(self) -> bool:
        return (not self.sha256_matches) or bool(self.proposals)

    def format_summary(self) -> str:
        sha_state = "SHA-256 OK" if self.sha256_matches else "SHA-256 MISMATCH"
        return (
            f"Hammer++ Rebase ({sha_state}): {self.orphan_count} orphan(s) · "
            f"{self.matched_count} auto-matched (≤ {self.search_radius_hu:.0f} HU) · "
            f"{self.unmatched_count} unmatched"
        )


@dataclass(frozen=True)
class VmfRebaseApplyResult:
    """Summary of applying user-reviewed rebase decisions to an overlay document."""

    rematched_count: int
    discarded_count: int
    kept_count: int
    sha256_updated: bool
    remapped_hammer_ids: tuple[tuple[int, int], ...] = ()
    discarded_hammer_ids: tuple[int, ...] = ()

    def format_summary(self) -> str:
        parts = [f"{self.rematched_count} rematched", f"{self.discarded_count} discarded"]
        if self.kept_count:
            parts.append(f"{self.kept_count} kept")
        if self.sha256_updated:
            parts.append("SHA-256 updated")
        return "Rebase applied: " + ", ".join(parts)


def _obj_targetname(obj: "SceneObject") -> str:
    for k, v in obj.kv:
        if str(k).lower() == "targetname":
            return str(v).strip()
    return ""


def _synthesize_fingerprint(
    hid: int,
    stored: EntityFingerprint | None,
    ovs: Sequence["EntityOverride"],
) -> EntityFingerprint:
    cls_name = stored.classname if stored else ""
    origin = stored.origin if stored else None
    model = stored.model if stored else ""
    tname = stored.targetname if stored else ""

    for ov in ovs:
        if origin is None and ov.op == "move" and ov.origin is not None:
            origin = ov.origin
        if ov.op == "set_kv":
            for k, v in ov.values:
                kl = str(k).lower()
                if not model and kl == "model":
                    model = normalize_asset_path(v)
                elif not tname and kl == "targetname":
                    tname = str(v).strip()
                elif not cls_name and kl == "classname":
                    cls_name = str(v).strip()
    return EntityFingerprint(
        hammer_id=hid,
        classname=cls_name,
        origin=origin,
        model=model,
        targetname=tname,
    )


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _score_candidate(
    fp: EntityFingerprint,
    obj: "SceneObject",
    *,
    search_radius_hu: float,
    require_classname_match: bool,
    require_model_match: bool,
) -> RebaseCandidate | None:
    if obj.hammer_id is None:
        return None
    obj_cls = obj.classname.strip().lower()
    fp_cls = fp.classname.strip().lower()
    cls_match = bool(fp_cls and obj_cls == fp_cls)
    if require_classname_match and fp_cls and not cls_match:
        return None

    obj_mdl = normalize_asset_path(obj.model)
    fp_mdl = normalize_asset_path(fp.model)
    mdl_match = bool(fp_mdl and obj_mdl and obj_mdl == fp_mdl)
    if require_model_match and fp_mdl and not mdl_match:
        return None

    obj_tn = _obj_targetname(obj)
    fp_tn = fp.targetname.strip()
    tn_match = bool(fp_tn and obj_tn and obj_tn.lower() == fp_tn.lower())

    if fp.origin is not None:
        dist = _dist3(fp.origin, obj.origin)
        if dist > search_radius_hu + 1e-6:
            return None
        prox_score = max(0.0, 1.0 - (dist / max(1.0, search_radius_hu)))
    else:
        # Without origin, require an explicit targetname or exact classname+model match
        if not (tn_match or (cls_match and mdl_match)):
            return None
        dist = 0.0
        prox_score = 0.5

    # Composite deterministic confidence score in [0, 1]
    score = 0.45 * prox_score
    if cls_match:
        score += 0.30
    elif not fp_cls:
        score += 0.12
    if mdl_match:
        score += 0.20
    elif not fp_mdl:
        score += 0.08
    if tn_match:
        score += 0.15
    confidence = max(0.0, min(1.0, round(score, 4)))

    return RebaseCandidate(
        new_hammer_id=int(obj.hammer_id),
        object_id=obj.object_id,
        classname=obj.classname,
        origin=obj.origin,
        model=obj_mdl,
        targetname=obj_tn,
        distance_hu=round(dist, 3),
        classname_match=cls_match,
        model_match=mdl_match,
        targetname_match=tn_match,
        confidence=confidence,
    )


def plan_vmf_rebase(
    overlay: "VmfOverlayDocument",
    base_objects: Sequence["SceneObject"],
    *,
    base_sha256: str,
    search_radius_hu: float = 32.0,
    require_classname_match: bool = True,
    require_model_match: bool = False,
) -> VmfRebasePlan:
    """Compute ranked 1-to-1 Hammer++ smart re-match proposals for all orphaned Hammer IDs."""
    radius = max(1.0, float(search_radius_hu))
    sha_matches = (not overlay.source_vmf_sha256) or (overlay.source_vmf_sha256 == base_sha256)

    base_by_hid: dict[int, SceneObject] = {
        int(o.hammer_id): o for o in base_objects if o.hammer_id is not None
    }
    existing_hids = frozenset(base_by_hid.keys())

    # Collect orphaned Hammer IDs across entity_overrides and entity_io_overrides
    ovs_by_hid: dict[int, list[EntityOverride]] = {}
    ops_by_hid: dict[int, set[str]] = {}
    for ov in overlay.entity_overrides:
        hid = int(ov.hammer_id)
        if hid not in existing_hids:
            ovs_by_hid.setdefault(hid, []).append(ov)
            ops_by_hid.setdefault(hid, set()).add(str(ov.op))
    for iov in overlay.entity_io_overrides:
        hid = int(iov.hammer_id)
        if hid not in existing_hids:
            ops_by_hid.setdefault(hid, set()).add("io")

    # Hammer IDs already owned by surviving overrides are lower priority for adoption
    already_patched_hids = {
        int(ov.hammer_id) for ov in overlay.entity_overrides if int(ov.hammer_id) in existing_hids
    }
    fp_by_hid = {fp.hammer_id: fp for fp in overlay.entity_fingerprints}

    orphan_hids = sorted(ops_by_hid.keys())
    if not orphan_hids:
        return VmfRebasePlan(
            sha256_matches=sha_matches,
            expected_sha256=overlay.source_vmf_sha256,
            actual_sha256=base_sha256,
            search_radius_hu=radius,
            require_classname_match=bool(require_classname_match),
            require_model_match=bool(require_model_match),
            proposals=(),
        )

    # Evaluate candidates per orphan
    fp_resolved: dict[int, EntityFingerprint] = {}
    cands_by_orphan: dict[int, list[RebaseCandidate]] = {}
    all_edges: list[tuple[float, float, int, int]] = []  # (-confidence, dist, old_hid, new_hid)

    for old_hid in orphan_hids:
        fp = _synthesize_fingerprint(old_hid, fp_by_hid.get(old_hid), ovs_by_hid.get(old_hid, ()))
        fp_resolved[old_hid] = fp
        cands: list[RebaseCandidate] = []
        for new_hid in sorted(base_by_hid.keys()):
            cand = _score_candidate(
                fp,
                base_by_hid[new_hid],
                search_radius_hu=radius,
                require_classname_match=require_classname_match,
                require_model_match=require_model_match,
            )
            if cand is None:
                continue
            # Slight penalty if the candidate already carries surviving overrides
            eff_conf = cand.confidence - (0.15 if new_hid in already_patched_hids else 0.0)
            if eff_conf != cand.confidence:
                cand = replace(cand, confidence=max(0.0, round(eff_conf, 4)))
            cands.append(cand)
        cands.sort(key=lambda c: (-c.confidence, c.distance_hu, c.new_hammer_id))
        cands_by_orphan[old_hid] = cands[:8]
        for c in cands[:8]:
            all_edges.append((-c.confidence, c.distance_hu, old_hid, c.new_hammer_id))

    # Deterministic greedy 1-to-1 optimal assignment
    all_edges.sort()
    assigned_old: dict[int, int] = {}
    used_new: set[int] = set()
    for neg_conf, _dist, old_hid, new_hid in all_edges:
        if old_hid in assigned_old or new_hid in used_new:
            continue
        if -neg_conf < 0.35:
            continue
        assigned_old[old_hid] = new_hid
        used_new.add(new_hid)

    proposals: list[RebaseOrphanProposal] = []
    for old_hid in orphan_hids:
        suggested = assigned_old.get(old_hid)
        proposals.append(
            RebaseOrphanProposal(
                old_hammer_id=old_hid,
                ops=tuple(sorted(ops_by_hid[old_hid])),
                fingerprint=fp_resolved[old_hid],
                candidates=tuple(cands_by_orphan[old_hid]),
                suggested_hammer_id=suggested,
                default_action="rematch" if suggested is not None else "discard",
            )
        )

    return VmfRebasePlan(
        sha256_matches=sha_matches,
        expected_sha256=overlay.source_vmf_sha256,
        actual_sha256=base_sha256,
        search_radius_hu=radius,
        require_classname_match=bool(require_classname_match),
        require_model_match=bool(require_model_match),
        proposals=tuple(proposals),
    )


def apply_vmf_rebase(
    overlay: "VmfOverlayDocument",
    decisions: Mapping[int, int | Literal["discard", "keep"]],
    *,
    base_objects: Sequence["SceneObject"] = (),
    new_sha256: str | None = None,
    update_sha256: bool = True,
) -> tuple["VmfOverlayDocument", VmfRebaseApplyResult]:
    """Apply confirmed Hammer++ rebase re-matches, discards, and SHA-256 update atomically."""
    base_by_hid: dict[int, SceneObject] = {
        int(o.hammer_id): o for o in base_objects if o.hammer_id is not None
    }
    rematch_map: dict[int, int] = {}
    discard_ids: set[int] = set()
    kept_ids: set[int] = set()

    for raw_old, dec in decisions.items():
        old_hid = int(raw_old)
        if isinstance(dec, int) and not isinstance(dec, bool):
            rematch_map[old_hid] = int(dec)
        elif dec == "discard":
            discard_ids.add(old_hid)
        else:
            kept_ids.add(old_hid)

    # Rebind entity_overrides while deduplicating cleanly by (hammer_id, op)
    new_ovs: list[EntityOverride] = []
    for ov in overlay.entity_overrides:
        hid = int(ov.hammer_id)
        if hid in discard_ids:
            continue
        if hid in rematch_map:
            new_hid = rematch_map[hid]
            new_ovs.append(replace(ov, hammer_id=new_hid))
        else:
            new_ovs.append(ov)

    # Deduplicate any merged (hammer_id, op) cleanly (delete wins, latest move/set_kv merges)
    deduped_ovs: list[EntityOverride] = []
    by_hid_ops: dict[int, list[EntityOverride]] = {}
    for ov in new_ovs:
        by_hid_ops.setdefault(int(ov.hammer_id), []).append(ov)
    for hid in sorted(by_hid_ops.keys()):
        ops = by_hid_ops[hid]
        if any(o.op == "delete" for o in ops):
            del_ov = next(o for o in ops if o.op == "delete")
            deduped_ovs.append(del_ov)
            continue
        moves = [o for o in ops if o.op == "move"]
        if moves:
            orig = next((m.origin for m in reversed(moves) if m.origin is not None), None)
            ang = next((m.angles for m in reversed(moves) if m.angles is not None), None)
            deduped_ovs.append(replace(moves[-1], origin=orig, angles=ang))
        kvs = [o for o in ops if o.op == "set_kv"]
        if kvs:
            merged_kv: dict[str, str] = {}
            for k_ov in kvs:
                merged_kv.update(k_ov.values)
            deduped_ovs.append(replace(kvs[-1], values=tuple(sorted(merged_kv.items()))))
        scales = [o for o in ops if o.op == "scale" and o.scale is not None]
        if scales:
            deduped_ovs.append(scales[-1])

    # Rebind entity_io_overrides
    new_io: list[EntityIoOverride] = []
    for iov in overlay.entity_io_overrides:
        hid = int(iov.hammer_id)
        if hid in discard_ids:
            continue
        if hid in rematch_map:
            new_io.append(replace(iov, hammer_id=rematch_map[hid]))
        else:
            new_io.append(iov)

    # Update entity_fingerprints for rematched / discarded IDs
    fp_map: dict[int, EntityFingerprint] = {fp.hammer_id: fp for fp in overlay.entity_fingerprints}
    for hid in discard_ids:
        fp_map.pop(hid, None)
    for old_hid, new_hid in rematch_map.items():
        fp_map.pop(old_hid, None)
        target_obj = base_by_hid.get(new_hid)
        if target_obj is not None:
            fp = EntityFingerprint.from_scene_object(target_obj)
            if fp is not None:
                fp_map[new_hid] = fp

    sha_target = overlay.source_vmf_sha256
    sha_updated = False
    if update_sha256 and new_sha256 and new_sha256 != overlay.source_vmf_sha256:
        sha_target = str(new_sha256)
        sha_updated = True

    updated_doc = replace(
        overlay,
        source_vmf_sha256=sha_target,
        entity_overrides=tuple(deduped_ovs),
        entity_io_overrides=tuple(new_io),
        entity_fingerprints=tuple(sorted(fp_map.values(), key=lambda f: f.hammer_id)),
    )
    return updated_doc, VmfRebaseApplyResult(
        rematched_count=len(rematch_map),
        discarded_count=len(discard_ids),
        kept_count=len(kept_ids),
        sha256_updated=sha_updated,
        remapped_hammer_ids=tuple(sorted(rematch_map.items())),
        discarded_hammer_ids=tuple(sorted(discard_ids)),
    )


def sync_entity_fingerprints_for_overlay(
    overlay: "VmfOverlayDocument",
    base_by_hammer_id: Mapping[int, "SceneObject"],
) -> "VmfOverlayDocument":
    """Record/refresh ``EntityFingerprint`` entries for all active base Hammer IDs touched by ``overlay``."""
    referenced_hids = {int(ov.hammer_id) for ov in overlay.entity_overrides} | {
        int(iov.hammer_id) for iov in overlay.entity_io_overrides
    }
    if not referenced_hids:
        if not overlay.entity_fingerprints:
            return overlay
        return replace(overlay, entity_fingerprints=())

    fp_map: dict[int, EntityFingerprint] = {
        fp.hammer_id: fp for fp in overlay.entity_fingerprints if fp.hammer_id in referenced_hids
    }
    for hid in sorted(referenced_hids):
        if hid in fp_map:
            continue
        base_obj = base_by_hammer_id.get(hid)
        if base_obj is not None:
            fp = EntityFingerprint.from_scene_object(base_obj)
            if fp is not None:
                fp_map[hid] = fp

    new_fps = tuple(sorted(fp_map.values(), key=lambda f: f.hammer_id))
    if new_fps == overlay.entity_fingerprints:
        return overlay
    return replace(overlay, entity_fingerprints=new_fps)


__all__ = [
    "EntityFingerprint",
    "RebaseAction",
    "RebaseCandidate",
    "RebaseOrphanProposal",
    "VmfRebaseApplyResult",
    "VmfRebasePlan",
    "apply_vmf_rebase",
    "plan_vmf_rebase",
    "sync_entity_fingerprints_for_overlay",
]
