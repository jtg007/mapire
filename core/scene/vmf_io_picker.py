"""Pure-core visual 2D/3D Entity I/O Pipette target resolver, auto-targetname & FGD input suggester.

Resolves clicked VMF entities into ready-to-use Entity I/O targets:
- Reads existing ``targetname`` or deterministically generates a unique, readable slug
  (e.g., ``door_01``, ``cap_point_01``, ``light_spot_01``) as a non-destructive overlay KV edit.
- Suggests authentic Empires 2.39 / Source 2013 FGD Inputs & Outputs per entity classname.

Pure Core + stdlib only — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import TYPE_CHECKING, Any

from .overlay import merge_kv_case_insensitive

if TYPE_CHECKING:
    from .interfaces import SceneObject
    from .overlay import VmfOverlayDocument
    from .vmf_backend import VmfOverlaySceneBackend

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9_]+")

# Verified Empires 2.39 & Source 2013 FGD Inputs per classname or prefix
_FGD_INPUTS_EXACT: dict[str, tuple[str, ...]] = {
    "emp_cap_point": (
        "InputNFOwnership",
        "InputIMPOwnership",
        "InputNeutral",
        "InputEnable",
        "InputDisable",
        "Kill",
    ),
    "emp_info_params": (
        "SetNFTickets",
        "SetBETickets",
        "SetNFResources",
        "SetBEResources",
        "ModifyNFTickets",
        "ModifyBETickets",
        "InputNFWin",
        "InputBEWin",
    ),
    "emp_resource_point": ("Enable", "Disable", "Toggle", "Kill"),
    "emp_resource_point_prop": ("Enable", "Disable", "Toggle", "Kill"),
    "emp_logic_playercount_listener": ("Enable", "Disable", "Toggle", "Kill"),
    "emp_logic_resource_listener": ("Enable", "Disable", "Toggle", "Kill"),
    "emp_logic_ticket_listener": ("Enable", "Disable", "Toggle", "Kill"),
    "emp_logic_research_listener": ("Enable", "Disable", "Toggle", "Kill"),
    "logic_compare": ("SetValue", "SetValueCompare", "SetCompareValue", "Compare", "Kill"),
    "game_zone_player": ("CountPlayersInZone", "Kill"),
    "light": ("TurnOn", "TurnOff", "Toggle", "SetPattern", "FadeToPattern", "Kill"),
    "light_spot": ("TurnOn", "TurnOff", "Toggle", "SetPattern", "FadeToPattern", "Kill"),
    "light_dynamic": ("TurnOn", "TurnOff", "Toggle", "Color", "Brightness", "Distance", "Kill"),
    "func_door": ("Open", "Close", "Toggle", "Lock", "Unlock", "SetSpeed", "Kill"),
    "func_door_rotating": ("Open", "Close", "Toggle", "Lock", "Unlock", "SetSpeed", "Kill"),
    "func_movelinear": ("Open", "Close", "SetPosition", "SetSpeed", "Kill"),
    "func_rotating": ("Start", "Stop", "Reverse", "SetSpeed", "Toggle", "Kill"),
    "func_breakable": ("Break", "SetHealth", "AddHealth", "RemoveHealth", "Kill"),
    "func_physbox": ("EnableMotion", "DisableMotion", "Wake", "Sleep", "Break", "Kill"),
    "func_areaportal": ("Open", "Close", "Toggle"),
    "func_precipitation": ("Alpha", "Kill"),
    "prop_door_rotating": ("Open", "Close", "Toggle", "Lock", "Unlock", "Kill"),
    "func_brush": ("Enable", "Disable", "Toggle", "Kill"),
    "func_wall_toggle": ("Toggle", "Kill"),
    "func_button": ("Press", "Lock", "Unlock", "Kill"),
    "logic_relay": ("Trigger", "Enable", "Disable", "CancelPending", "Kill"),
    "logic_timer": ("Enable", "Disable", "Toggle", "FireTimer", "ResetTimer", "RefireTime", "Kill"),
    "logic_branch": ("SetValue", "SetValueTest", "Toggle", "ToggleTest", "Test", "Kill"),
    "math_counter": ("Add", "Subtract", "SetValue", "SetHitMax", "SetHitMin", "GetValue", "Kill"),
    "ambient_generic": ("PlaySound", "StopSound", "ToggleSound", "Volume", "Pitch", "Kill"),
    "env_explosion": ("Explode", "Kill"),
    "env_spark": ("SparkOnce", "StartSpark", "StopSpark", "ToggleSpark", "Kill"),
    "env_shake": ("StartShake", "StopShake", "Amplitude", "Kill"),
    "env_fade": ("Fade", "Kill"),
    "env_sprite": ("ShowSprite", "HideSprite", "ToggleSprite", "Color", "Alpha", "SetScale", "Kill"),
    "env_sprite_oriented": ("ShowSprite", "HideSprite", "ToggleSprite", "Color", "Alpha", "SetScale", "Kill"),
    "point_template": ("ForceSpawn", "Kill"),
    "game_text": ("Display", "SetText", "Kill"),
}

_FGD_INPUTS_PREFIX: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("emp_info_player_", ("Enable", "Disable", "Toggle", "Kill")),
    ("info_player_", ("Enable", "Disable", "Toggle", "Kill")),
    ("trigger_", ("Enable", "Disable", "Toggle", "TouchTest", "Kill")),
    ("prop_dynamic", ("Enable", "Disable", "SetAnimation", "Skin", "EnableCollision", "DisableCollision", "Kill")),
    ("prop_physics", ("EnableMotion", "DisableMotion", "Wake", "Sleep", "Break", "Kill")),
    ("emp_building_", ("Enable", "Disable", "Kill")),
)

_FGD_OUTPUTS_EXACT: dict[str, tuple[str, ...]] = {
    "emp_cap_point": ("OnNFCap", "OnImpCap", "OnNeutral", "OnNFTeamCap", "OnImpTeamCap"),
    "emp_info_params": ("OnGameEnd", "OnNFWin", "OnBEWin"),
    "emp_resource_point": ("OnBuilt", "OnDestroyed"),
    "emp_logic_playercount_listener": ("OutValue",),
    "emp_logic_resource_listener": ("OutValue",),
    "emp_logic_ticket_listener": ("OutValue",),
    "emp_logic_research_listener": ("OnResearchCompleted", "OnResearchCancelled", "OnResearchBegun", "OnResearchPaused"),
    "logic_compare": ("OnLessThan", "OnEqualTo", "OnNotEqualTo", "OnGreaterThan"),
    "game_zone_player": ("PlayersInCount", "PlayersOutCount", "OnPlayerInZone", "OnPlayerOutZone"),
    "func_door": ("OnOpen", "OnClose", "OnFullyOpen", "OnFullyClosed", "OnBlockedOpening"),
    "func_door_rotating": ("OnOpen", "OnClose", "OnFullyOpen", "OnFullyClosed"),
    "func_movelinear": ("OnFullyOpen", "OnFullyClosed"),
    "func_breakable": ("OnBreak", "OnHealthChanged", "OnTakeDamage"),
    "func_physbox": ("OnBreak", "OnDamaged", "OnPlayerUse"),
    "func_button": ("OnPressed", "OnIn", "OnOut", "OnDamaged"),
    "logic_relay": ("OnTrigger", "OnSpawn"),
    "logic_timer": ("OnTimer", "OnTimerHigh", "OnTimerLow"),
    "logic_auto": ("OnMapSpawn", "OnNewGame", "OnMultiNewMap", "OnMultiNewRound"),
    "logic_branch": ("OnTrue", "OnFalse"),
    "math_counter": ("OutValue", "OnHitMin", "OnHitMax", "OnGetValue"),
}

_FGD_OUTPUTS_PREFIX: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("trigger_", ("OnTrigger", "OnStartTouch", "OnEndTouch", "OnStartTouchAll", "OnEndTouchAll")),
    ("prop_", ("OnBreak", "OnHealthChanged", "OnTakeDamage")),
    ("emp_building_", ("OnBuilt", "OnDestroyed", "OnKill")),
)

_DEFAULT_INPUTS: tuple[str, ...] = ("Enable", "Disable", "Toggle", "Trigger", "Kill")
_DEFAULT_OUTPUTS: tuple[str, ...] = ("OnTrigger", "OnStartTouch", "OnEndTouch", "OnEnable", "OnDisable", "OnKill")


@dataclass(frozen=True)
class IoPickedTargetResult:
    """Resolved visual 2D/3D I/O Pipette pick result ready for the Entity I/O editor."""

    object_id: str
    classname: str
    targetname: str
    auto_named: bool
    suggested_inputs: tuple[str, ...]
    suggested_outputs: tuple[str, ...]


def suggest_fgd_inputs_for_classname(classname: str) -> tuple[str, ...]:
    """Return prioritized FGD input names for *classname* (Empires + Source 2013)."""
    low = str(classname or "").strip().lower()
    if low in _FGD_INPUTS_EXACT:
        return _FGD_INPUTS_EXACT[low]
    for prefix, inputs in _FGD_INPUTS_PREFIX:
        if low.startswith(prefix):
            return inputs
    return _DEFAULT_INPUTS


def suggest_fgd_outputs_for_classname(classname: str) -> tuple[str, ...]:
    """Return prioritized FGD output names for *classname* (Empires + Source 2013)."""
    low = str(classname or "").strip().lower()
    if low in _FGD_OUTPUTS_EXACT:
        return _FGD_OUTPUTS_EXACT[low]
    for prefix, outputs in _FGD_OUTPUTS_PREFIX:
        if low.startswith(prefix):
            return outputs
    return _DEFAULT_OUTPUTS


def _classname_base_slug(classname: str) -> str:
    low = str(classname or "entity").strip().lower()
    for strip_prefix in ("emp_info_", "emp_", "func_", "logic_", "info_", "env_", "prop_"):
        if low.startswith(strip_prefix) and len(low) > len(strip_prefix):
            low = low[len(strip_prefix) :]
            break
    slug = _SLUG_CLEAN_RE.sub("_", low).strip("_")
    return slug or "target"


def generate_unique_targetname(backend: "VmfOverlaySceneBackend", obj: "SceneObject") -> str:
    """Deterministically generate a collision-free ``targetname`` slug for *obj* in *backend*."""
    existing: set[str] = set()
    for ent in backend.objects.active_objects():
        for k, v in ent.kv:
            if k.lower() == "targetname" and v.strip():
                existing.add(v.strip().lower())
    for bent in getattr(backend.overlay, "brush_entities", ()):
        if bent.targetname:
            existing.add(bent.targetname.lower())
    base = _classname_base_slug(obj.classname)
    idx = 1
    while f"{base}_{idx:02d}".lower() in existing:
        idx += 1
    return f"{base}_{idx:02d}"


def resolve_io_picked_target(
    backend: "VmfOverlaySceneBackend",
    object_id: str,
    *,
    auto_assign_targetname: bool = True,
) -> tuple[IoPickedTargetResult | None, "VmfOverlayDocument | None"]:
    """Resolve clicked entity or brush-entity *object_id* into a targetname + FGD inputs (optionally auto-naming).

    Accepts regular ``SceneObject`` IDs, ``BrushEntityRecord.brush_entity_id``, or a member
    ``ConvexBrush.brush_id`` belonging to a brush entity.
    Returns ``(result, updated_overlay_or_None)``. When ``updated_overlay`` is non-None, the caller
    should apply it with ``record_history=True`` so auto-naming is cleanly 1 Undo step.
    """
    if backend is None or not object_id:
        return None, None
    doc = backend.overlay
    raw_id = str(object_id)

    # Check if raw_id addresses a BrushEntityRecord directly OR via one of its member ConvexBrushes.
    bent = doc.brush_entity_by_id(raw_id) if hasattr(doc, "brush_entity_by_id") else None
    if bent is None and getattr(doc, "convex_brushes", ()):
        br = next((b for b in doc.convex_brushes if b.brush_id == raw_id), None)
        if br is not None and br.brush_entity_id and hasattr(doc, "brush_entity_by_id"):
            bent = doc.brush_entity_by_id(br.brush_entity_id)
    if bent is not None:
        from ..brush_entities import brush_entity_to_virtual_scene_object, member_brushes_for_entity

        members = member_brushes_for_entity(doc.convex_brushes, bent.brush_entity_id)
        vobj = brush_entity_to_virtual_scene_object(bent, members)
        existing_tn = bent.targetname
        auto_named = False
        updated_doc: Any = None
        if existing_tn:
            targetname = existing_tn
        elif auto_assign_targetname:
            targetname = generate_unique_targetname(backend, vobj)
            auto_named = True
            updated_doc = doc.with_brush_entity(bent.with_properties({"targetname": targetname}))
        else:
            targetname = ""
        return (
            IoPickedTargetResult(
                object_id=bent.brush_entity_id,
                classname=bent.classname,
                targetname=targetname,
                auto_named=auto_named,
                suggested_inputs=suggest_fgd_inputs_for_classname(bent.classname),
                suggested_outputs=suggest_fgd_outputs_for_classname(bent.classname),
            ),
            updated_doc,
        )

    obj = backend.objects.get(raw_id)
    if obj is None:
        return None, None

    kvs = {str(k).lower(): str(v) for k, v in obj.kv}
    existing_tn = kvs.get("targetname", "").strip()
    auto_named = False
    updated_doc: Any = None

    if existing_tn:
        targetname = existing_tn
    elif auto_assign_targetname:
        targetname = generate_unique_targetname(backend, obj)
        auto_named = True
        doc = backend.overlay
        if obj.hammer_id is not None:
            updated_doc = doc.with_entity_set_kv(int(obj.hammer_id), {"targetname": targetname})
        else:
            # Added overlay entity
            new_added = []
            changed = False
            for ent in doc.added_entities:
                if ent.entity_id == obj.object_id:
                    kv_dict = merge_kv_case_insensitive(ent.keyvalues, {"targetname": targetname})
                    new_added.append(replace(ent, keyvalues=tuple(sorted(kv_dict.items()))))
                    changed = True
                else:
                    new_added.append(ent)
            if changed:
                updated_doc = replace(doc, added_entities=tuple(new_added))
    else:
        targetname = ""

    result = IoPickedTargetResult(
        object_id=obj.object_id,
        classname=str(obj.classname or ""),
        targetname=targetname,
        auto_named=auto_named,
        suggested_inputs=suggest_fgd_inputs_for_classname(obj.classname),
        suggested_outputs=suggest_fgd_outputs_for_classname(obj.classname),
    )
    return result, updated_doc


__all__ = [
    "IoPickedTargetResult",
    "generate_unique_targetname",
    "resolve_io_picked_target",
    "suggest_fgd_inputs_for_classname",
    "suggest_fgd_outputs_for_classname",
]
