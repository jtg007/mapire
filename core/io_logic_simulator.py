"""Pure-core deterministic Source 2013 Entity I/O dry-run simulator (Mapire 3.1 Etappe 4.2).

Simulates Source Engine entity I/O chains using a deterministic ``delay_sec`` priority
queue with infinite-loop protection (``max_events = 2000``), dynamic output-parameter
pass-through (e.g. ``game_zone_player.PlayersInCount`` -> ``logic_compare.SetValueCompare``),
Source 2013 entity semantics (``logic_auto``, ``logic_relay`` incl. ``spawnflags & 1``
Only-trigger-once, ``logic_compare``, ``math_counter``, ``logic_timer``, ``game_zone_player``,
``emp_logic_playercount_listener`` incl. ``TeamNum``/``AliveOnly``/``OutValue``,
``func_door`` incl. ``spawnflags & 2048`` Starts Locked & ``wait=-1`` Stay Open,
``func_brush``, ``light``/``light_spot``, ``ambient_generic``, ``game_text``), scenario
stimuli, and invariant verification.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatchcase
import heapq
import math
from typing import Any, Mapping, Sequence

from .brush_entities import BrushEntityRecord
from .scene.vmf_io_types import (
    EntityOutputEntry,
    SPECIAL_SOURCE_TARGETS,
    apply_entity_io_overrides,
    parse_connection_spec,
)

DEFAULT_MAX_EVENTS: int = 2000
_EPS: float = 1e-6


@dataclass(frozen=True)
class SimEntitySpec:
    """Normalized immutable input entity fed into :func:`simulate_io_logic`."""

    entity_id: str
    classname: str
    targetname: str = ""
    keyvalues: tuple[tuple[str, str], ...] = ()
    connections: tuple[EntityOutputEntry, ...] = ()


@dataclass
class _EntState:
    spec: SimEntitySpec
    entity_id: str
    classname_l: str
    targetname_l: str
    outputs: list[tuple[EntityOutputEntry, int]]
    state: dict[str, Any] = field(default_factory=dict)


def _f(raw: Any, default: float = 0.0) -> float:
    try:
        v = float(str(raw).strip())
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _i(raw: Any, default: int = 0) -> int:
    try:
        return int(round(float(str(raw).strip())))
    except (TypeError, ValueError):
        return default


def _b(raw: Any, default: bool = False) -> bool:
    s = str(raw).strip().lower() if raw is not None else ""
    if not s:
        return default
    return True if s in ("1", "true", "yes", "on") else (False if s in ("0", "false", "no", "off") else bool(_i(s, int(default))))


def _parse_conns(raw_conns: Sequence[Any]) -> tuple[EntityOutputEntry, ...]:
    out: list[EntityOutputEntry] = []
    for item in raw_conns or ():
        if isinstance(item, EntityOutputEntry):
            out.append(item)
        elif isinstance(item, Mapping):
            spec_s = f"{item.get('target', '')},{item.get('input_name') or item.get('input', '')},{item.get('params', '')},{_f(item.get('delay'), 0.0)},{_i(item.get('times'), -1)}"
            if (p := parse_connection_spec(str(item.get("output") or ""), spec_s)) is not None:
                out.append(p)
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            if (p := parse_connection_spec(str(item[0]), str(item[1]))) is not None:
                out.append(p)
    return tuple(out)


def _norm_kvs(raw: Any) -> tuple[tuple[str, str], ...]:
    if isinstance(raw, Mapping):
        return tuple((str(k), str(v)) for k, v in raw.items())
    if isinstance(raw, (list, tuple)):
        return tuple((str(p[0]), str(p[1])) for p in raw if isinstance(p, (list, tuple)) and len(p) == 2)
    return ()


def _tn_from_kvs(kvs: Sequence[tuple[str, str]]) -> str:
    return next((v.strip() for k, v in kvs if k.lower() == "targetname"), "")


def coerce_sim_entities(raw_entities: Sequence[SimEntitySpec | Mapping[str, Any]]) -> tuple[SimEntitySpec, ...]:
    """Normalize raw dicts or :class:`SimEntitySpec` items into deterministic simulation specs."""
    specs: list[SimEntitySpec] = []
    for idx, item in enumerate(raw_entities):
        if isinstance(item, SimEntitySpec):
            specs.append(item)
            continue
        cls = str(item.get("classname") or "").strip()
        if not cls:
            continue
        kvs = _norm_kvs(item.get("keyvalues") or item.get("properties") or ())
        tn = str(item.get("targetname") or _tn_from_kvs(kvs)).strip()
        eid = str(item.get("entity_id") or item.get("object_id") or item.get("brush_entity_id") or f"sim_{idx:04d}")
        specs.append(SimEntitySpec(eid, cls, tn, kvs, _parse_conns(item.get("connections") or ())))
    return tuple(specs)


def extract_sim_entities_from_overlay_dict(overlay_data: Mapping[str, Any]) -> tuple[SimEntitySpec, ...]:
    """Extract point & brush entities from a parsed ``*.mapire.json`` dictionary (read-only)."""
    specs: list[SimEntitySpec] = []
    for idx, ae in enumerate(overlay_data.get("added_entities") or ()):
        if isinstance(ae, Mapping) and (cls := str(ae.get("classname") or "").strip()):
            kvs = _norm_kvs(ae.get("keyvalues") or ())
            specs.append(SimEntitySpec(str(ae.get("id") or ae.get("entity_id") or f"added_{idx:04d}"), cls, _tn_from_kvs(kvs), kvs, _parse_conns(ae.get("connections") or ())))
    for idx, be in enumerate(overlay_data.get("brush_entities") or ()):
        if isinstance(be, Mapping) and (cls := str(be.get("classname") or "").strip()) and cls.lower() != "func_detail":
            kvs = _norm_kvs(be.get("properties") or be.get("keyvalues") or ())
            specs.append(SimEntitySpec(str(be.get("id") or be.get("brush_entity_id") or f"brush_{idx:04d}"), cls, _tn_from_kvs(kvs), kvs, _parse_conns(be.get("connections") or ())))
    return tuple(specs)


def extract_sim_entities_from_vmf_backend(backend: Any) -> tuple[SimEntitySpec, ...]:
    """Extract all active base + overlay point entities and brush entities from a ``VmfOverlaySceneBackend``."""
    ov = backend.overlay
    io_map: dict[int, list[Any]] = {}
    for item in ov.entity_io_overrides:
        io_map.setdefault(int(item.hammer_id), []).append(item)
    specs: list[SimEntitySpec] = []
    for obj in backend.objects.active_objects():
        kvs = tuple((str(k), str(v)) for k, v in (obj.kv or ()))
        conns = apply_entity_io_overrides(obj.connections, io_map[int(obj.hammer_id)]) if (obj.hammer_id is not None and int(obj.hammer_id) in io_map) else obj.connections
        specs.append(SimEntitySpec(obj.object_id, obj.classname, _tn_from_kvs(kvs), kvs, _parse_conns(conns)))
    for rec in getattr(ov, "brush_entities", ()):
        if isinstance(rec, BrushEntityRecord) and rec.classname.strip().lower() != "func_detail":
            kvs = tuple((str(k), str(v)) for k, v in rec.properties)
            specs.append(SimEntitySpec(rec.brush_entity_id, rec.classname, _tn_from_kvs(kvs), kvs, _parse_conns(rec.connections)))
    return tuple(specs)


def extract_sim_entities_from_procedural_state(state: Any) -> tuple[SimEntitySpec, ...]:
    """Extract point ``added_entities`` and ``brush_entities`` from a procedural ``ProjectState``."""
    specs: list[SimEntitySpec] = []
    for ae in getattr(state, "added_entities", ()):
        kvs = tuple((str(k), str(v)) for k, v in getattr(ae, "keyvalues", ()))
        specs.append(SimEntitySpec(str(ae.entity_id), str(ae.classname), _tn_from_kvs(kvs), kvs, _parse_conns(getattr(ae, "connections", ()))))
    for rec in getattr(state, "brush_entities", ()):
        if rec.classname.strip().lower() != "func_detail":
            kvs = tuple((str(k), str(v)) for k, v in rec.properties)
            specs.append(SimEntitySpec(rec.brush_entity_id, rec.classname, _tn_from_kvs(kvs), kvs, _parse_conns(rec.connections)))
    return tuple(specs)


def _init_entity(spec: SimEntitySpec) -> _EntState:
    kvl = {k.lower(): v for k, v in spec.keyvalues}
    sf, cl = _i(kvl.get("spawnflags"), 0), spec.classname.strip().lower()
    st: dict[str, Any] = {"killed": False, "received_inputs": 0}
    if cl == "logic_auto": st.update(remove_on_fire=bool(sf & 1), fired=False)
    elif cl == "logic_relay": st.update(disabled=_b(kvl.get("startdisabled"), False), only_once=bool(sf & 1), fired_once=False, trigger_count=0)
    elif cl == "logic_compare": st.update(value=_f(kvl.get("initialvalue"), 0.0), compare_value=_f(kvl.get("comparevalue"), 0.0), last_result=None)
    elif cl == "math_counter": st.update(disabled=_b(kvl.get("startdisabled"), False), value=_f(kvl.get("startvalue"), 0.0), min=_f(kvl.get("min"), 0.0), max=_f(kvl.get("max"), 0.0), hit_min=False, hit_max=False)
    elif cl == "logic_timer": st.update(disabled=_b(kvl.get("startdisabled"), False), refire_time=max(0.05, _f(kvl.get("refiretime"), 1.0)), tick_count=0)
    elif cl == "game_zone_player": st.update(last_player_count=None, count_calls=0)
    elif cl == "emp_logic_playercount_listener":
        st.update(disabled=_b(kvl.get("startdisabled"), False), team_num=_i(kvl.get("teamnum"), 0), alive_only=_b(kvl.get("aliveonly"), False), last_player_count=None, emit_count=0)
    elif cl in ("func_door", "func_door_rotating"):
        s_open = bool(sf & 1)
        st.update(state="open" if s_open else "closed", locked=bool(sf & 2048), wait=_f(kvl.get("wait"), 4.0), ever_opened=s_open, closed_after_open=False, open_count=int(s_open), locked_open_attempts=0)
    elif cl == "func_brush":
        dis, sol = _b(kvl.get("startdisabled"), False), _i(kvl.get("solidity"), 0)
        st.update(disabled=dis, solidity=sol, is_solid=(False if sol == 1 else (True if sol == 2 else not dis)), ever_disabled=dis, reenabled_after_disable=False)
    elif cl in ("light", "light_spot", "light_dynamic"): st.update(on=not bool(sf & 1), pattern=str(kvl.get("pattern") or ""))
    elif cl in ("env_sprite", "env_sprite_oriented"): st.update(on=bool(sf & 1))
    elif cl == "ambient_generic": st.update(playing=not bool(sf & 16), play_count=0, message=str(kvl.get("message") or ""))
    elif cl == "game_text": st.update(display_count=0, last_displayed_at=None, message=str(kvl.get("message") or ""))
    else: st.update(disabled=_b(kvl.get("startdisabled"), False))
    return _EntState(spec, spec.entity_id, cl, spec.targetname.strip().lower(), [(c, int(c.times)) for c in spec.connections], st)


def _resolve_targets(
    target_raw: str, *, by_tname: Mapping[str, list[_EntState]], by_cname: Mapping[str, list[_EntState]],
    by_id: Mapping[str, _EntState], caller_id: str | None, activator_id: str | None,
) -> tuple[list[_EntState], bool]:
    tl = str(target_raw or "").strip().lower()
    if not tl: return [], False
    if tl in ("!self", "!caller"): return ([by_id[caller_id]] if caller_id in by_id else []), True
    if tl == "!activator": return ([by_id[activator_id]] if activator_id in by_id else []), True
    if tl in SPECIAL_SOURCE_TARGETS or tl.startswith("!"): return [], True
    if "*" in tl or "?" in tl:
        hits, seen = [], set()
        for k, ents in by_tname.items():
            if fnmatchcase(k, tl):
                for e in ents:
                    if e.entity_id not in seen: seen.add(e.entity_id); hits.append(e)
        return hits, False
    return (list(by_tname[tl]), False) if tl in by_tname else ((list(by_cname[tl]), False) if tl in by_cname else ([], False))


def _apply_math_counter(st: dict[str, Any], inp: str, param: str, fire_fn: Any) -> None:
    if inp in ("enable", "disable"):
        st["disabled"] = (inp == "disable")
    elif inp in ("sethitmin", "sethitmax"):
        k = "min" if inp == "sethitmin" else "max"
        st[k] = _f(param, st[k])
    elif inp == "getvalue":
        fire_fn("OnGetValue", f"{st['value']:g}")
    elif not st["disabled"] and inp in ("add", "subtract", "multiply", "divide", "setvalue", "setvaluenofire"):
        v, dv = float(st["value"]), _f(param, 0.0)
        ops = {"add": v + dv, "subtract": v - dv, "multiply": v * dv, "divide": (v / dv if abs(dv) > _EPS else v), "setvalue": dv, "setvaluenofire": dv}
        v = ops[inp]
        lo, hi = float(st["min"]), float(st["max"])
        clamped = (lo != 0.0 or hi != 0.0) and lo < hi
        v = max(lo, min(hi, v)) if clamped else v
        st["value"] = v
        if inp != "setvaluenofire":
            fire_fn("OutValue", f"{v:g}")
        if clamped:
            if v <= lo + _EPS and not st["hit_min"]:
                st["hit_min"] = True
                fire_fn("OnHitMin", f"{v:g}")
            elif v > lo + _EPS:
                st["hit_min"] = False
            if v >= hi - _EPS and not st["hit_max"]:
                st["hit_max"] = True
                fire_fn("OnHitMax", f"{v:g}")
            elif v < hi - _EPS:
                st["hit_max"] = False


def simulate_io_logic(
    entities: Sequence[SimEntitySpec | Mapping[str, Any]],
    stimuli: Sequence[Mapping[str, Any]] | None = None,
    *,
    max_events: int = DEFAULT_MAX_EVENTS,
    auto_advance_timers: bool = True,
    horizon_sec: float | None = None,
    assertions: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Deterministically dry-run Source 2013 Entity I/O chains and return full state, trace & invariants."""
    max_ev = max(1, min(20000, int(max_events)))
    states = [_init_entity(sp) for sp in coerce_sim_entities(entities)]
    by_id = {e.entity_id: e for e in states}
    by_tname: dict[str, list[_EntState]] = {}
    by_cname: dict[str, list[_EntState]] = {}
    for e in states:
        by_cname.setdefault(e.classname_l, []).append(e)
        if e.targetname_l:
            by_tname.setdefault(e.targetname_l, []).append(e)

    static_broken = [
        {"source": e.spec.targetname or e.entity_id, "classname": e.spec.classname, "output": o.output, "target": o.target, "input": o.input_name}
        for e in states for o, _ in e.outputs
        if not any(_resolve_targets(o.target, by_tname=by_tname, by_cname=by_cname, by_id=by_id, caller_id=e.entity_id, activator_id=None))
    ]

    pq: list[tuple[float, int, int, str, dict[str, Any]]] = []
    seq = 0

    def _push(at_s: float, prio: int, kind: str, payload: dict[str, Any]) -> None:
        nonlocal seq
        seq += 1
        heapq.heappush(pq, (round(max(0.0, float(at_s)), 6), prio, seq, kind, payload))

    stim_list = list(stimuli) if stimuli is not None else [{"at_sec": 0.0, "event": "map_spawn"}]
    max_stim_t = max((_f(s.get("at_sec"), 0.0) for s in stim_list), default=0.0)
    enabled_timers = [e for e in by_cname.get("logic_timer", ()) if not e.state["disabled"]]
    timer_drives_zone = any(
        ent.classname_l == "game_zone_player" and out.input_name.lower() == "countplayersinzone"
        for tm in enabled_timers for out, _ in tm.outputs
        for ent in _resolve_targets(out.target, by_tname=by_tname, by_cname=by_cname, by_id=by_id, caller_id=tm.entity_id, activator_id=None)[0]
    )
    max_refire = max((float(tm.state["refire_time"]) for tm in enabled_timers), default=0.0)
    eff_horizon = float(horizon_sec) if horizon_sec is not None else (max_stim_t + (max_refire + 2.0 if (auto_advance_timers and enabled_timers) else 5.0))

    for st_item in stim_list:
        _push(_f(st_item.get("at_sec"), 0.0), 0, "stimulus", dict(st_item))
    if auto_advance_timers:
        for tm in enabled_timers:
            if (ft := float(tm.state["refire_time"])) <= eff_horizon + _EPS:
                _push(ft, 2, "timer_tick", {"entity_id": tm.entity_id})

    trace, warnings, runtime_broken = [], [], []
    cancelled_gen: dict[str, int] = {}
    current_players, zone_players = 0, {}
    processed_events, loop_guard = 0, False

    def _fire(src: _EntState, out_name: str, now: float, *, default_param: str = "", act: str | None = None) -> None:
        ol, gen = out_name.lower(), cancelled_gen.get(src.entity_id, 0)
        for i, (entry, rem) in enumerate(src.outputs):
            if entry.output.lower() != ol or rem == 0:
                continue
            if rem > 0:
                src.outputs[i] = (entry, rem - 1)
            _push(now + float(entry.delay), 1, "io", {
                "source_id": src.entity_id, "source_name": src.spec.targetname or src.entity_id, "output": entry.output,
                "target": entry.target, "input": entry.input_name, "params": entry.params if entry.params != "" else default_param,
                "activator_id": act or src.entity_id, "cancel_gen": gen,
            })

    def _deliver(tgt: _EntState, inp_raw: str, param: str, now: float, *, act: str | None) -> None:
        st, inp, cl = tgt.state, inp_raw.strip().lower(), tgt.classname_l
        if st.get("killed"):
            return
        st["received_inputs"] += 1
        if inp == "kill":
            st["killed"] = True
            if cl == "func_brush": st["disabled"], st["is_solid"] = True, False
            return
        if inp in ("fireuser1", "fireuser2", "fireuser3", "fireuser4"):
            _fire(tgt, f"OnUser{inp[-1]}", now, default_param=param, act=act)
            return
        if cl == "logic_relay":
            if inp in ("enable", "disable", "toggle"):
                st["disabled"] = (inp == "disable") if inp != "toggle" else not st["disabled"]
            elif inp == "cancelpending":
                cancelled_gen[tgt.entity_id] = cancelled_gen.get(tgt.entity_id, 0) + 1
            elif inp == "trigger" and not st["disabled"] and not (st["only_once"] and st["fired_once"]):
                st["fired_once"], st["trigger_count"] = True, st["trigger_count"] + 1
                _fire(tgt, "OnTrigger", now, default_param=param, act=act)
                if st["only_once"]:
                    st["killed"] = True
        elif cl == "logic_compare":
            if inp in ("setvalue", "setvaluecompare"): st["value"] = _f(param, st["value"])
            elif inp == "setcomparevalue": st["compare_value"] = _f(param, st["compare_value"])
            if inp in ("compare", "setvaluecompare"):
                v, cv = float(st["value"]), float(st["compare_value"])
                vs = f"{v:g}"
                if abs(v - cv) <= _EPS:
                    st["last_result"] = "equal"
                    _fire(tgt, "OnEqualTo", now, default_param=vs, act=act)
                else:
                    st["last_result"] = "less" if v < cv else "greater"
                    _fire(tgt, "OnLessThan" if v < cv else "OnGreaterThan", now, default_param=vs, act=act)
                    _fire(tgt, "OnNotEqualTo", now, default_param=vs, act=act)
        elif cl == "math_counter":
            _apply_math_counter(st, inp, param, lambda o, p="": _fire(tgt, o, now, default_param=p, act=act))
        elif cl == "logic_timer":
            if inp == "enable":
                was_dis, st["disabled"] = bool(st["disabled"]), False
                if was_dis and auto_advance_timers and now + float(st["refire_time"]) <= eff_horizon + _EPS:
                    _push(now + float(st["refire_time"]), 2, "timer_tick", {"entity_id": tgt.entity_id})
            elif inp in ("disable", "toggle"): st["disabled"] = True if inp == "disable" else not st["disabled"]
            elif inp == "refiretime": st["refire_time"] = max(0.05, _f(param, st["refire_time"]))
            elif inp == "firetimer" and not st["disabled"]:
                st["tick_count"] += 1
                _fire(tgt, "OnTimer", now, act=act)
        elif cl == "game_zone_player" and inp == "countplayersinzone":
            cnt = zone_players.get(tgt.targetname_l, current_players)
            st["last_player_count"], st["count_calls"] = cnt, st["count_calls"] + 1
            _fire(tgt, "PlayersInCount", now, default_param=str(cnt), act=act)
            _fire(tgt, "OnPlayerInZone" if cnt > 0 else "OnPlayerOutZone", now, default_param=str(cnt), act=act)
        elif cl == "emp_logic_playercount_listener":
            if inp in ("enable", "disable", "toggle"):
                st["disabled"] = (inp == "disable") if inp != "toggle" else not st["disabled"]
        elif cl in ("func_door", "func_door_rotating"):
            if inp in ("lock", "unlock"): st["locked"] = (inp == "lock")
            elif inp == "open" or (inp == "toggle" and st["state"] != "open"):
                if st["locked"]:
                    st["locked_open_attempts"] += 1
                    warnings.append({"code": "LOCKED_DOOR_OPEN_IGNORED", "at_sec": now, "entity": tgt.spec.targetname or tgt.entity_id, "message": f"{tgt.spec.classname} '{tgt.spec.targetname or tgt.entity_id}' ignored 'Open' while locked (spawnflags & 2048); send 'Unlock' first or clear bit 2048."})
                    _fire(tgt, "OnLockedUse", now, act=act)
                elif st["state"] != "open":
                    st["state"], st["ever_opened"], st["open_count"] = "open", True, st["open_count"] + 1
                    _fire(tgt, "OnOpen", now, act=act)
                    _fire(tgt, "OnFullyOpen", now, act=act)
                    if float(st["wait"]) >= 0.0:
                        _push(now + float(st["wait"]), 1, "io", {"source_id": tgt.entity_id, "source_name": tgt.spec.targetname or tgt.entity_id, "output": "_AutoClose", "target": "!self", "input": "Close", "params": "", "activator_id": tgt.entity_id, "cancel_gen": 0})
            elif (inp == "close" or (inp == "toggle" and st["state"] == "open")) and st["state"] != "closed":
                st["closed_after_open"] = st["closed_after_open"] or bool(st["ever_opened"])
                st["state"] = "closed"
                _fire(tgt, "OnClose", now, act=act)
                _fire(tgt, "OnFullyClosed", now, act=act)
        elif cl == "func_brush":
            if inp == "disable" or (inp == "toggle" and not st["disabled"]): st["disabled"], st["ever_disabled"] = True, True
            elif inp == "enable" or (inp == "toggle" and st["disabled"]):
                st["reenabled_after_disable"] = st["reenabled_after_disable"] or bool(st["ever_disabled"])
                st["disabled"] = False
            sol = int(st["solidity"])
            st["is_solid"] = False if sol == 1 else (True if sol == 2 else not bool(st["disabled"]))
        elif cl in ("light", "light_spot", "light_dynamic"):
            if inp in ("turnon", "turnoff", "toggle"): st["on"] = (inp == "turnon") if inp != "toggle" else not st["on"]
            elif inp == "setpattern": st["pattern"] = param
        elif cl in ("env_sprite", "env_sprite_oriented"):
            if inp in ("showsprite", "hidesprite", "togglesprite"): st["on"] = (inp == "showsprite") if inp != "togglesprite" else not st["on"]
        elif cl == "ambient_generic" and inp in ("playsound", "stopsound", "togglesound"):
            st["playing"] = (inp == "playsound") if inp != "togglesound" else not st["playing"]
            if st["playing"]: st["play_count"] += 1
        elif cl == "game_text":
            if inp == "display": st["display_count"], st["last_displayed_at"] = st["display_count"] + 1, now
            elif inp == "settext": st["message"] = param
        elif inp in ("enable", "disable"):
            st["disabled"] = (inp == "disable")

    while pq:
        now, _prio, _seq, kind, payload = heapq.heappop(pq)
        if processed_events >= max_ev:
            loop_guard = True
            break
        if kind == "stimulus":
            ev = str(payload.get("event") or "").strip().lower()
            if payload.get("player_count") is not None:
                current_players = max(0, _i(payload["player_count"], 0))
                z_key = str(payload.get("zone") or "").strip().lower()
                if z_key: zone_players[z_key] = current_players
                trace.append({"at_sec": now, "kind": "stimulus", "event": "player_count", "player_count": current_players})
                if not timer_drives_zone and ev not in ("noop", "set_only"):
                    for gz in by_cname.get("game_zone_player", ()):
                        if not z_key or gz.targetname_l == z_key:
                            _deliver(gz, "CountPlayersInZone", "", now, act=None)
                if ev not in ("noop", "set_only"):
                    nf_cnt = payload.get("nf_players")
                    be_cnt = payload.get("be_players")
                    for pl in by_cname.get("emp_logic_playercount_listener", ()):
                        if pl.state["disabled"] or pl.state["killed"]:
                            continue
                        tnum = int(pl.state["team_num"])
                        eff = _i(nf_cnt, current_players) if (tnum == 2 and nf_cnt is not None) else (_i(be_cnt, current_players) if (tnum == 3 and be_cnt is not None) else current_players)
                        pl.state["last_player_count"] = eff
                        pl.state["emit_count"] += 1
                        _fire(pl, "OutValue", now, default_param=str(eff), act=pl.entity_id)
            if ev == "map_spawn":
                trace.append({"at_sec": now, "kind": "stimulus", "event": "map_spawn"})
                for la in by_cname.get("logic_auto", ()):
                    if not la.state["killed"]:
                        la.state["fired"] = True
                        _fire(la, "OnMapSpawn", now, act=la.entity_id)
                        if la.state["remove_on_fire"]: la.state["killed"] = True
            elif ev in ("fire_input", "trigger", "input"):
                _push(now, 1, "io", {"source_id": "_stimulus", "source_name": "_stimulus", "output": "Stimulus", "target": str(payload.get("target") or "").strip(), "input": str(payload.get("input") or payload.get("input_name") or "Trigger").strip(), "params": str(payload.get("params") or ""), "activator_id": None, "cancel_gen": 0})
            elif ev == "timer_tick":
                tn_f = str(payload.get("target") or "").strip().lower()
                for tm in by_cname.get("logic_timer", ()):
                    if not tm.state["disabled"] and not tm.state["killed"] and (not tn_f or tm.targetname_l == tn_f):
                        tm.state["tick_count"] += 1
                        trace.append({"at_sec": now, "kind": "timer_tick", "entity": tm.spec.targetname or tm.entity_id})
                        _fire(tm, "OnTimer", now, act=tm.entity_id)
            elif ev == "count_players":
                tn_f = str(payload.get("target") or "").strip().lower()
                for gz in by_cname.get("game_zone_player", ()):
                    if not tn_f or gz.targetname_l == tn_f:
                        _deliver(gz, "CountPlayersInZone", "", now, act=None)
        elif kind == "timer_tick":
            tm = by_id.get(str(payload.get("entity_id") or ""))
            if tm is not None and not tm.state["disabled"] and not tm.state["killed"]:
                processed_events += 1
                tm.state["tick_count"] += 1
                trace.append({"at_sec": now, "kind": "timer_tick", "entity": tm.spec.targetname or tm.entity_id, "player_count": current_players})
                _fire(tm, "OnTimer", now, act=tm.entity_id)
                if (nxt_t := round(now + float(tm.state["refire_time"]), 6)) <= eff_horizon + _EPS:
                    _push(nxt_t, 2, "timer_tick", {"entity_id": tm.entity_id})
        elif kind == "io":
            src_id = str(payload["source_id"])
            if cancelled_gen.get(src_id, 0) != int(payload.get("cancel_gen", 0)):
                continue
            processed_events += 1
            hits, is_spec = _resolve_targets(payload["target"], by_tname=by_tname, by_cname=by_cname, by_id=by_id, caller_id=src_id, activator_id=payload.get("activator_id"))
            trace.append({"at_sec": now, "kind": "io", "source": payload["source_name"], "output": payload["output"], "target": payload["target"], "input": payload["input"], "params": payload["params"], "matched": len(hits)})
            if not is_spec and not hits:
                runtime_broken.append({"at_sec": now, "source": payload["source_name"], "output": payload["output"], "target": payload["target"], "input": payload["input"]})
            for tgt in hits:
                _deliver(tgt, payload["input"], payload["params"], now, act=payload.get("activator_id"))

    final_by_name: dict[str, list[dict[str, Any]]] = {}
    for e in states:
        final_by_name.setdefault(e.spec.targetname or e.entity_id, []).append({"entity_id": e.entity_id, "classname": e.spec.classname, **e.state})
    final_state = {k: (v[0] if len(v) == 1 else {"count": len(v), "instances": v}) for k, v in sorted(final_by_name.items())}
    reclosed = sorted({e.spec.targetname or e.entity_id for e in states if e.classname_l in ("func_door", "func_door_rotating") and float(e.state["wait"]) < 0.0 and e.state["closed_after_open"]})
    reenabled = sorted({e.spec.targetname or e.entity_id for e in states if e.classname_l == "func_brush" and e.state["reenabled_after_disable"]})
    locked_fails = sorted({w["entity"] for w in warnings if w["code"] == "LOCKED_DOOR_OPEN_IGNORED"})
    invariants = {
        "no_broken_targets": {"ok": not static_broken and not runtime_broken, "static_broken_count": len(static_broken), "runtime_broken_count": len(runtime_broken)},
        "no_infinite_loop": {"ok": not loop_guard, "processed_events": processed_events, "max_events": max_ev},
        "one_way_doors_never_reclosed": {"ok": not reclosed, "violating_doors": reclosed},
        "buildlocks_never_reenabled": {"ok": not reenabled, "violating_brushes": reenabled},
        "no_locked_door_open_failures": {"ok": not locked_fails, "blocked_doors": locked_fails},
    }
    asrt_out = []
    for a in assertions or ():
        tn, fn, exp = str(a.get("target") or "").strip(), str(a.get("field") or "").strip(), a.get("equals")
        matched = by_tname.get(tn.lower()) or ([by_id[tn]] if tn in by_id else [])
        vals = [e.state.get(fn) for e in matched]
        asrt_out.append({"target": tn, "field": fn, "expected": exp, "actual": (vals[0] if len(vals) == 1 else vals), "ok": bool(matched) and all(v == exp for v in vals)})
    return {
        "ok": True, "all_invariants_ok": all(v["ok"] for v in invariants.values()), "all_assertions_ok": all(a["ok"] for a in asrt_out),
        "entity_count": len(states), "processed_events": processed_events, "loop_guard_triggered": loop_guard,
        "horizon_sec": round(eff_horizon, 3), "final_player_count": current_players,
        "invariants": invariants, "assertions": asrt_out, "broken_targets": static_broken,
        "runtime_broken_targets": runtime_broken, "warnings": warnings, "final_state": final_state, "trace": trace,
    }


__all__ = [
    "DEFAULT_MAX_EVENTS", "SimEntitySpec", "coerce_sim_entities",
    "extract_sim_entities_from_overlay_dict", "extract_sim_entities_from_procedural_state",
    "extract_sim_entities_from_vmf_backend", "simulate_io_logic",
]
