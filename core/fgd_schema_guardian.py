"""Pure-core lightweight FGD schema guardian for ``studio_guardians`` (Stage 5A).

Checks active scene entities, brush entities, manual props, and entity I/O connections
against the flattened :class:`core.catalog_schemas.UnifiedCatalogIndex`:
- ``SOLID_CLASS_WITHOUT_SOLIDS``: ``@SolidClass`` placed without brush solids.
- ``POINT_CLASS_WITH_SOLIDS``: ``@PointClass``/``@NPCClass``/``@FilterClass`` tied to brush solids.
- ``INVALID_VPK_MODEL``: missing, corrupt, or permanently banned ``.mdl`` path.
- ``UNKNOWN_FGD_TARGET_INPUT``: I/O target input not declared on target class or universal
  Source Engine input whitelist (``Kill``, ``KillHierarchy``, ``AddOutput``, ``FireUser1..4``, ``Use``, ...).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Mapping, Sequence

from .catalog_schemas import FgdEntitySchema, UnifiedCatalogIndex
from .project_state import ProjectState
from .scene.vmf_audit import is_banned_prop_model_path
from .scene.vmf_io_types import parse_connection_spec

# Universal CBaseEntity / Source 2013 engine inputs valid across virtually all entities.
UNIVERSAL_ENGINE_INPUTS_LOWER: frozenset[str] = frozenset(
    {
        "kill",
        "killhierarchy",
        "addoutput",
        "fireuser1",
        "fireuser2",
        "fireuser3",
        "fireuser4",
        "use",
        "setparent",
        "clearparent",
        "setparentattachment",
        "setparentattachmentmaintainoffset",
        "alpha",
        "color",
        "disableshadow",
        "enableshadow",
        "dispatchresponse",
        "runscriptfile",
        "runscriptcode",
        "callscriptfunction",
    }
)

# Special Source Engine I/O pseudo-targets that do not resolve to a named scene entity.
_SPECIAL_IO_TARGETS_LOWER: frozenset[str] = frozenset(
    {"!activator", "!caller", "!self", "!player", "!pvsplayer", "!picker", "worldspawn"}
)


@dataclass(frozen=True)
class FgdSchemaFinding:
    """One lightweight schema warning produced by the FGD schema guardian."""

    code: str
    severity: str  # "warning" | "error"
    entity_id: str
    classname: str
    message: str
    origin_hu: tuple[float, float, float] | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "code": self.code,
            "severity": self.severity,
            "entity_id": self.entity_id,
            "classname": self.classname,
            "message": self.message,
        }
        if self.origin_hu is not None:
            out["origin_hu"] = [round(float(v), 2) for v in self.origin_hu]
        if self.detail:
            out["detail"] = self.detail
        return out


@dataclass(frozen=True)
class FgdSchemaGuardianReport:
    """Structured report returned by :func:`scan_fgd_schema_for_vmf` / ``_procedural``."""

    available: bool
    checked_entities: int
    findings: tuple[FgdSchemaFinding, ...] = ()
    elapsed_ms: float = 0.0

    @property
    def issue_count(self) -> int:
        return len(self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "checked_entities": int(self.checked_entities),
            "issue_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
            "elapsed_ms": round(float(self.elapsed_ms), 3),
        }


def _kv_lookup(kvs: Sequence[tuple[str, str]], key_lower: str) -> str:
    for k, v in kvs:
        if str(k).strip().lower() == key_lower:
            return str(v).strip()
    return ""


def _check_model_path(
    catalog: UnifiedCatalogIndex,
    *,
    entity_id: str,
    classname: str,
    model_path: str,
    origin_hu: tuple[float, float, float] | None,
    findings: list[FgdSchemaFinding],
) -> None:
    mp = str(model_path or "").strip()
    if not mp or mp.startswith("*") or not mp.lower().endswith(".mdl"):
        return
    mp_norm = mp.replace("\\", "/").lstrip("/").lower()
    if mp_norm.startswith("models/mapire/") and not is_banned_prop_model_path(mp_norm):
        return
    valid, reason = catalog.is_model_valid(mp)
    if not valid:
        findings.append(
            FgdSchemaFinding(
                code="INVALID_VPK_MODEL",
                severity="warning",
                entity_id=entity_id,
                classname=classname,
                message=f"Entity {entity_id} ({classname}) references invalid/broken model '{mp}' ({reason or 'invalid'}).",
                origin_hu=origin_hu,
                detail=reason or "invalid_model",
            )
        )
    elif is_banned_prop_model_path(mp):
        findings.append(
            FgdSchemaFinding(
                code="INVALID_VPK_MODEL",
                severity="warning",
                entity_id=entity_id,
                classname=classname,
                message=f"Entity {entity_id} ({classname}) references banned model '{mp}'.",
                origin_hu=origin_hu,
                detail="banned_broken_model",
            )
        )


def _check_io_connections(
    catalog: UnifiedCatalogIndex,
    *,
    source_id: str,
    source_cls: str,
    source_origin: tuple[float, float, float] | None,
    connections: Sequence[tuple[str, str]],
    targetname_to_classes: Mapping[str, set[str]],
    findings: list[FgdSchemaFinding],
) -> None:
    for out_name, raw_val in connections:
        spec = parse_connection_spec(str(out_name), str(raw_val))
        if spec is None:
            continue
        tgt = spec.target.strip().lower()
        inp = spec.input_name.strip()
        inp_l = inp.lower()
        if not tgt or not inp_l or tgt in _SPECIAL_IO_TARGETS_LOWER or "*" in tgt:
            continue
        if inp_l in UNIVERSAL_ENGINE_INPUTS_LOWER:
            continue
        target_classes = targetname_to_classes.get(tgt)
        if not target_classes:
            continue
        # Only warn when ALL matching target entities have parsed FGD input schemas
        # lacking this input (builtin metadata fallbacks carry empty inputs=()).
        schemas: list[FgdEntitySchema] = []
        all_known = True
        for tc in sorted(target_classes):
            sc = catalog.get_entity(tc)
            if sc is None or not sc.inputs:
                all_known = False
                break
            schemas.append(sc)
        if not all_known or not schemas:
            continue
        if any(inp_l in sc.input_names_lower() for sc in schemas):
            continue
        sample_cls = schemas[0].classname
        avail = sorted({p.name for sc in schemas for p in sc.inputs})[:8]
        findings.append(
            FgdSchemaFinding(
                code="UNKNOWN_FGD_TARGET_INPUT",
                severity="warning",
                entity_id=source_id,
                classname=source_cls,
                message=(
                    f"{source_id} ({source_cls}) fires unknown input '{inp}' on target '{spec.target}' "
                    f"({sample_cls})."
                ),
                origin_hu=source_origin,
                detail=f"known_inputs={','.join(avail)}" if avail else "no_fgd_inputs",
            )
        )


def scan_fgd_schema_for_entities(
    catalog: UnifiedCatalogIndex | None,
    *,
    point_entities: Sequence[Mapping[str, Any]] = (),
    brush_entities: Sequence[Mapping[str, Any]] = (),
) -> FgdSchemaGuardianReport:
    """Validate normalized point/brush entity descriptors against *catalog*."""
    t0 = time.perf_counter()
    if catalog is None or not catalog.entities:
        return FgdSchemaGuardianReport(available=False, checked_entities=0, findings=(), elapsed_ms=0.0)

    findings: list[FgdSchemaFinding] = []
    targetname_to_classes: dict[str, set[str]] = {}
    for ent in (*point_entities, *brush_entities):
        tn = str(ent.get("targetname") or "").strip().lower()
        cn = str(ent.get("classname") or "").strip().lower()
        if tn and cn:
            targetname_to_classes.setdefault(tn, set()).add(cn)

    for ent in point_entities:
        eid = str(ent.get("entity_id") or "")
        cn = str(ent.get("classname") or "").strip()
        origin = ent.get("origin_hu")
        has_solids = bool(ent.get("has_solids", False))
        schema = catalog.get_entity(cn)
        if schema is not None and schema.is_solid and not has_solids:
            findings.append(
                FgdSchemaFinding(
                    code="SOLID_CLASS_WITHOUT_SOLIDS",
                    severity="warning",
                    entity_id=eid,
                    classname=cn,
                    message=f"Entity {eid} uses @SolidClass '{schema.classname}' without brush solids.",
                    origin_hu=origin,
                    detail="expected_brush_solids",
                )
            )
        _check_model_path(
            catalog,
            entity_id=eid,
            classname=cn,
            model_path=str(ent.get("model") or ""),
            origin_hu=origin,
            findings=findings,
        )
        _check_io_connections(
            catalog,
            source_id=eid,
            source_cls=cn,
            source_origin=origin,
            connections=ent.get("connections") or (),
            targetname_to_classes=targetname_to_classes,
            findings=findings,
        )

    for bent in brush_entities:
        bid = str(bent.get("entity_id") or "")
        cn = str(bent.get("classname") or "").strip()
        origin = bent.get("origin_hu")
        solid_cnt = int(bent.get("solid_count", 0))
        schema = catalog.get_entity(cn)
        if schema is not None:
            if not schema.is_solid and solid_cnt > 0:
                findings.append(
                    FgdSchemaFinding(
                        code="POINT_CLASS_WITH_SOLIDS",
                        severity="warning",
                        entity_id=bid,
                        classname=cn,
                        message=f"Brush entity {bid} ties {solid_cnt} solid(s) to non-solid @{schema.class_kind}Class '{schema.classname}'.",
                        origin_hu=origin,
                        detail=f"class_kind={schema.class_kind}",
                    )
                )
            elif schema.is_solid and solid_cnt <= 0:
                findings.append(
                    FgdSchemaFinding(
                        code="SOLID_CLASS_WITHOUT_SOLIDS",
                        severity="warning",
                        entity_id=bid,
                        classname=cn,
                        message=f"Brush entity {bid} ({schema.classname}) has 0 member solids.",
                        origin_hu=origin,
                        detail="empty_brush_entity",
                    )
                )
        _check_io_connections(
            catalog,
            source_id=bid,
            source_cls=cn,
            source_origin=origin,
            connections=bent.get("connections") or (),
            targetname_to_classes=targetname_to_classes,
            findings=findings,
        )

    return FgdSchemaGuardianReport(
        available=True,
        checked_entities=len(point_entities) + len(brush_entities),
        findings=tuple(findings),
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def scan_fgd_schema_for_vmf(
    backend: Any,
    catalog: UnifiedCatalogIndex | None,
) -> FgdSchemaGuardianReport:
    """Run FGD schema guardian against an active :class:`VmfOverlaySceneBackend`."""
    if catalog is None or not catalog.entities:
        return FgdSchemaGuardianReport(available=False, checked_entities=0)
    point_ents: list[dict[str, Any]] = []
    for obj in backend.objects.active_objects():
        kvs = tuple(getattr(obj, "kv", ()) or ())
        mdl = str(getattr(obj, "model", "") or "") or _kv_lookup(kvs, "model")
        # Base VMF cap_point / brush entities loaded into ObjectStore carry solid bounds or *model.
        has_solids = bool(
            (getattr(obj, "origin_layer", "") == "base" and getattr(obj, "kind", "") == "cap_point")
            or mdl.startswith("*")
        )
        point_ents.append(
            {
                "entity_id": str(obj.object_id),
                "classname": str(obj.classname),
                "targetname": _kv_lookup(kvs, "targetname"),
                "model": mdl,
                "origin_hu": tuple(float(v) for v in obj.origin),
                "has_solids": has_solids,
                "connections": tuple(getattr(obj, "connections", ()) or ()),
            }
        )
    ov = backend.overlay
    brushes_by_ent: dict[str, int] = {}
    for br in getattr(ov, "convex_brushes", ()):
        if br.brush_entity_id:
            brushes_by_ent[br.brush_entity_id] = brushes_by_ent.get(br.brush_entity_id, 0) + 1
    brush_ents = [
        {
            "entity_id": str(be.brush_entity_id),
            "classname": str(be.classname),
            "targetname": str(be.targetname or ""),
            "origin_hu": tuple(float(v) for v in be.origin_hu) if be.origin_hu is not None else None,
            "solid_count": brushes_by_ent.get(be.brush_entity_id, 0),
            "connections": tuple(getattr(be, "connections", ()) or ()),
        }
        for be in getattr(ov, "brush_entities", ())
    ]
    return scan_fgd_schema_for_entities(catalog, point_entities=point_ents, brush_entities=brush_ents)


def scan_fgd_schema_for_procedural(
    state: ProjectState,
    catalog: UnifiedCatalogIndex | None,
) -> FgdSchemaGuardianReport:
    """Run FGD schema guardian against a procedural :class:`ProjectState`."""
    if catalog is None or not catalog.entities:
        return FgdSchemaGuardianReport(available=False, checked_entities=0)
    point_ents: list[dict[str, Any]] = []
    for p in state.manual_props:
        point_ents.append(
            {
                "entity_id": str(p.prop_id),
                "classname": "prop_static",
                "targetname": "",
                "model": str(p.model_path or ""),
                "origin_hu": (float(p.x), float(p.y), float(p.z_offset_hu)),
                "has_solids": False,
                "connections": (),
            }
        )
    for ent in getattr(state, "added_entities", ()):
        kvs = tuple(getattr(ent, "keyvalues", ()) or ())
        mdl = str(getattr(ent, "model", "") or "") or _kv_lookup(kvs, "model")
        point_ents.append(
            {
                "entity_id": str(ent.entity_id),
                "classname": str(ent.classname),
                "targetname": _kv_lookup(kvs, "targetname"),
                "model": mdl,
                "origin_hu": tuple(float(v) for v in ent.origin),
                "has_solids": False,
                "connections": tuple(getattr(ent, "connections", ()) or ()),
            }
        )
    brushes_by_ent: dict[str, int] = {}
    for br in state.convex_brushes:
        if br.brush_entity_id:
            brushes_by_ent[br.brush_entity_id] = brushes_by_ent.get(br.brush_entity_id, 0) + 1
    brush_ents = [
        {
            "entity_id": str(be.brush_entity_id),
            "classname": str(be.classname),
            "targetname": str(be.targetname or ""),
            "origin_hu": tuple(float(v) for v in be.origin_hu) if be.origin_hu is not None else None,
            "solid_count": brushes_by_ent.get(be.brush_entity_id, 0),
            "connections": tuple(getattr(be, "connections", ()) or ()),
        }
        for be in getattr(state, "brush_entities", ())
    ]
    return scan_fgd_schema_for_entities(catalog, point_entities=point_ents, brush_entities=brush_ents)


__all__ = [
    "FgdSchemaFinding",
    "FgdSchemaGuardianReport",
    "UNIVERSAL_ENGINE_INPUTS_LOWER",
    "scan_fgd_schema_for_entities",
    "scan_fgd_schema_for_procedural",
    "scan_fgd_schema_for_vmf",
]
