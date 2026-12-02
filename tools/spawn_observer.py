"""Strict observation parsing and the bounded two-command bot policy.

No engine calls, SDK dependency, identity lookup, or generated-map path lives here.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

CALLBACK_INTERFACE = "ISERVERPLUGINCALLBACKS003"
PLAYER_INTERFACE = "PlayerInfoManager002"
BOT_COMMANDS = ("bot_add_nf", "bot_add_imp")
MAP_NAME = re.compile(r"^[a-z0-9_]{1,63}$")
PHASE = re.compile(r"Setting game phase: (GAME_PHASE_(?:VOTE|TACTICS|GAME|INFANTRY_SUDDEN_DEATH|CV_SUDDEN_DEATH|END))\b")
EVENTS = {"plugin_loaded", "plugin_unloaded", "level_init", "server_activate", "level_shutdown",
          "connect", "disconnect", "sample", "capacity_exceeded", "entity_snapshot"}


def parse_observations(text: str) -> tuple[dict, ...]:
    """Accept complete JSONL only; strip unknown fields at the privacy boundary."""
    result = []
    previous = -1.0
    for line in text.splitlines(keepends=True):
        if not line.endswith("\n"):
            break  # A concurrently written final line may be incomplete.
        record = json.loads(line)
        if not isinstance(record, dict) or record.get("event") not in EVENTS:
            raise ValueError("invalid observer event")
        timestamp = record.get("t")
        if type(timestamp) not in (float, int) or not math.isfinite(timestamp) or timestamp < previous:
            raise ValueError("invalid/non-monotonic observer timestamp")
        previous = timestamp
        safe = {"event": record["event"], "t": timestamp}
        if record["event"] == "plugin_loaded":
            for key, expected in (("callback_interface", CALLBACK_INTERFACE), ("player_interface", PLAYER_INTERFACE)):
                if record.get(key) != expected:
                    raise ValueError("unsupported observer interface")
                safe[key] = expected
        elif record["event"] in {"connect", "disconnect", "sample"}:
            if type(record.get("client")) is not int or record["client"] <= 0:
                raise ValueError("invalid anonymous client identifier")
            safe["client"] = record["client"]
        if record["event"] == "sample":
            for key in ("connected", "fake", "hltv", "dead", "observer"):
                if type(record.get(key)) is not bool:
                    raise ValueError(f"invalid observer {key}")
                safe[key] = record[key]
            for key in ("team", "health"):
                if type(record.get(key)) is not int:
                    raise ValueError(f"invalid observer {key}")
                safe[key] = record[key]
            origin = record.get("origin")
            safe["origin"] = origin if (isinstance(origin, list) and len(origin) == 3 and
                all(type(v) in (int, float) and math.isfinite(v) for v in origin)) else None
        elif record["event"] == "entity_snapshot":
            stage = record.get("stage")
            entities = record.get("entities")
            if type(stage) is not str or not re.fullmatch(r"[a-z_]+", stage):
                raise ValueError("invalid entity snapshot stage")
            if not isinstance(entities, list) or len(entities) > 4096:
                raise ValueError("invalid entity snapshot entity list")
            safe_entities = []
            for entity in entities:
                if not isinstance(entity, dict) or type(entity.get("index")) is not int:
                    raise ValueError("invalid entity snapshot entity")
                classname = entity.get("classname")
                if type(classname) is not str or not re.fullmatch(r"[A-Za-z0-9_]+", classname):
                    raise ValueError("invalid entity snapshot classname")
                safe_entity = {"index": entity["index"], "classname": classname}
                for key in ("origin", "obb_mins", "obb_maxs", "collision_angles"):
                    value = entity.get(key)
                    if value is not None and (not isinstance(value, list) or len(value) != 3
                                              or not all(type(item) in (int, float) and math.isfinite(item) for item in value)):
                        raise ValueError("invalid entity snapshot vector")
                    safe_entity[key] = value
                for key in ("solid", "solid_flags"):
                    value = entity.get(key)
                    if value is not None and type(value) is not int:
                        raise ValueError("invalid entity snapshot collision field")
                    safe_entity[key] = value
                safe_entities.append(safe_entity)
            safe["stage"] = stage
            safe["entities"] = safe_entities
        result.append(safe)
    return tuple(result)


def plugin_loaded(records: tuple[dict, ...]) -> bool:
    events = [r["event"] for r in records]
    loaded = [r for r in records if r["event"] == "plugin_loaded"]
    return (len(loaded) == 1 and loaded[0].get("callback_interface") == CALLBACK_INTERFACE
            and loaded[0].get("player_interface") == PLAYER_INTERFACE
            and events.count("plugin_loaded") == events.count("level_init") == events.count("server_activate") == 1
            and events.index("plugin_loaded") < events.index("level_init") < events.index("server_activate")
            and "capacity_exceeded" not in events)


def client_evidence(records: tuple[dict, ...], *, survival_seconds: float = 10.0) -> dict:
    if not math.isfinite(survival_seconds) or survival_seconds < 10:
        raise ValueError("at least ten seconds of survival is required")
    connected = [r["client"] for r in records if r["event"] == "connect"]
    samples = [r for r in records if r["event"] == "sample"]
    clients = []
    for identity in dict.fromkeys(connected):
        timeline = [r for r in samples if r["client"] == identity]
        errors = []
        teams = sorted({r["team"] for r in timeline if r["team"] in (2, 3)})
        if len(teams) != 1:
            errors.append("expected exactly one faction membership")
        team = teams[0] if len(teams) == 1 else None
        transitions = []
        deaths = 0
        first = None
        valid = lambda r: (r["connected"] and r["fake"] and not r["hltv"] and not r["dead"]
                            and not r["observer"] and r["health"] > 0 and r["origin"] is not None and r["team"] == team)
        for index, current in enumerate(timeline):
            if index and (timeline[index - 1]["dead"] or timeline[index - 1]["observer"]) and valid(current):
                transitions.append(current["t"])
                if first is None:
                    first = index
            if first is not None and index > first and not valid(current):
                deaths += int(current["dead"] and not timeline[index - 1]["dead"])
                errors.append("state lost after first spawn")
        stable = timeline[first:] if first is not None else []
        duration = stable[-1]["t"] - stable[0]["t"] if stable else 0.0
        if not stable:
            errors.append("no observed dead/observer-to-alive transition")
        if any(b["t"] - a["t"] > 0.75 for a, b in zip(stable, stable[1:])):
            errors.append("survival sampling gap exceeds 0.75 seconds")
        if duration < survival_seconds:
            errors.append("survival window incomplete")
        if any(not r["fake"] or r["hltv"] for r in timeline):
            errors.append("not a non-HLTV fake client")
        if any(r["event"] == "disconnect" and r["client"] == identity for r in records):
            errors.append("client disconnected during observation")
        if deaths > 1 or len(transitions) > 1:
            errors.append("repeated death/spawn loop")
        clients.append({"client": identity, "team": team, "verified": not errors,
                        "spawn_transitions": transitions, "first_alive": stable[0] if stable else None,
                        "survival_seconds": duration, "deaths_after_spawn": deaths,
                        "errors": sorted(set(errors)), "timeline": timeline})
    factions = {}
    for label, team in (("NF", 2), ("BE", 3)):
        members = [c for c in clients if c["team"] == team]
        factions[label] = {"verified": len(members) == 1 and members[0]["verified"],
                           "clients": [c["client"] for c in members]}
    passed = len(clients) == 2 and all(f["verified"] for f in factions.values())
    return {"verified": passed, "clients": clients, "factions": factions}


def round_evidence(text: str, records: tuple[dict, ...]) -> dict:
    phases = PHASE.findall(text)
    restarted = sum(r["event"] == "level_init" for r in records) > 1
    ended = "GAME_PHASE_END" in phases
    # Some official builds expose no named Empires phase line.  In that case,
    # the independently strict two-faction direct-spawn proof is the
    # authoritative active-round evidence available to this read-only probe.
    direct_spawn = client_evidence(records)["verified"] if records else False
    active_round = "GAME_PHASE_GAME" in phases or direct_spawn
    return {"result": "ROUND INITIALIZATION VERIFIED" if active_round and not restarted and not ended
            else "ROUND INITIALIZATION NOT VERIFIED", "phase_markers": phases,
            "direct_spawn_evidence": direct_spawn, "map_restarted": restarted, "round_ended": ended}


class SpawnProbe:
    """One run only. The supervisor calls on_verified only for fresh safety proof."""
    def __init__(self, path: Path, *, bots: bool, map_name: str = "emp_canyon", official_only: bool = True,
                 capture_timing: bool = False, synchronization_gate: bool = False):
        if not MAP_NAME.fullmatch(map_name) or ".." in map_name:
            raise ValueError("observer map name is unsafe")
        if official_only and map_name != "emp_canyon":
            raise ValueError("official observer prototype is emp_canyon only")
        self.path = path
        self.bots = bots
        self.map_name = map_name
        self.state = "initial"
        self.records: tuple[dict, ...] = ()
        self.cheat_timeline: list[dict] = []
        self.commands_used: list[str] = []
        self.capture_timing = capture_timing
        self.synchronization_gate = synchronization_gate
        self.bot_command_issued_elapsed: float | None = None
        self.readiness_first_observer_t: float | None = None
        self.readiness_at_bot_command: dict[str, object] | None = None
        self.round = round_evidence("", ())

    def readiness(self, *, map_status_confirmed: bool) -> dict[str, object]:
        """Return the evidence-backed generated-map bot readiness state."""
        snapshots = [record for record in self.records if record.get("event") == "entity_snapshot"]
        classes = {str(entity.get("classname"))
                   for snapshot in snapshots
                   for entity in snapshot.get("entities", ()) if isinstance(entity, dict)}
        runtime_spawn = {
            "NF": "emp_info_player_NF" in classes,
            "BE": "emp_info_player_Imp" in classes,
        }
        barracks = {
            "NF": "emp_building_nf_barracks" in classes,
            "BE": "emp_building_imp_barracks" in classes,
        }
        server_activation = ([record.get("event") for record in self.records].count("level_init") == 1
                             and [record.get("event") for record in self.records].count("server_activate") == 1)
        activation_times = [float(record["t"]) for record in self.records
                            if record.get("event") == "server_activate"
                            and isinstance(record.get("t"), (int, float))]
        activation_t = max(activation_times) if activation_times else None
        no_transition = (server_activation
                         and not any(record.get("event") == "level_shutdown"
                                     and isinstance(record.get("t"), (int, float))
                                     and activation_t is not None and float(record["t"]) >= activation_t
                                     for record in self.records)
                         and not self.round["map_restarted"] and not self.round["round_ended"])
        observer_ready = plugin_loaded(self.records)
        ready = bool(map_status_confirmed and server_activation and observer_ready
                     and all(runtime_spawn.values()) and all(barracks.values()) and no_transition)
        return {
            "map_status_confirmed": bool(map_status_confirmed),
            "server_activation_completed": server_activation,
            "observer_ready": observer_ready,
            "runtime_faction_spawns": runtime_spawn,
            "barracks_visible": barracks,
            "no_restart_or_map_transition": no_transition,
            "ready": ready,
        }

    def observe_readiness(self, now: float, *, map_status_confirmed: bool) -> dict[str, object]:
        state = self.readiness(map_status_confirmed=map_status_confirmed)
        if state["ready"] and self.readiness_first_observer_t is None:
            self.readiness_first_observer_t = now
        return state

    @property
    def expected_cheats(self) -> str:
        return "1" if self.state == "enabling" else "0"

    def refresh(self, text: str) -> None:
        if self.path.exists():
            self.records = parse_observations(self.path.read_text(encoding="utf-8"))
        self.round = round_evidence(text, self.records)
        if self.round["map_restarted"] or self.round["round_ended"] or any(r["event"] == "capacity_exceeded" for r in self.records):
            raise ValueError("observer detected restart, round end, or capacity failure")
        if any(r["event"] == "sample" and (not r["fake"] or r["hltv"]) for r in self.records):
            raise ValueError("unexpected real client or HLTV client")

    def on_verified(self, now: float, *, commands: tuple[str, ...], map_status_confirmed: bool = False) -> tuple[str, ...]:
        self.cheat_timeline.append({"t": now, "sv_cheats": self.expected_cheats, "effective": True})
        if not plugin_loaded(self.records):
            return ()
        if not self.bots:
            return ()
        if self.state == "initial":
            if any(r["event"] == "connect" for r in self.records):
                raise ValueError("clients existed before authorized bot creation")
            if not all(c in commands for c in BOT_COMMANDS):
                raise ValueError("faction bot commands not advertised by this server")
            readiness = self.observe_readiness(now, map_status_confirmed=map_status_confirmed)
            if self.synchronization_gate and not readiness["ready"]:
                return ()
            self.state = "enabling"
            return ("sv_cheats 1",)
        if self.state == "enabling":
            self.state = "observing"
            self.bot_command_issued_elapsed = now
            self.readiness_at_bot_command = self.observe_readiness(
                now, map_status_confirmed=map_status_confirmed)
            self.commands_used.extend(BOT_COMMANDS)
            return (*BOT_COMMANDS, "sv_cheats 0")
        return ()

    def timing(self) -> dict:
        """Return anonymous per-faction timestamps for repeatability analysis."""
        evidence = client_evidence(self.records)
        result: dict[str, dict] = {}
        for label, team in (("NF", 2), ("BE", 3)):
            clients = [item for item in evidence["clients"] if item.get("team") == team]
            client = clients[0] if len(clients) == 1 else None
            client_id = client.get("client") if client else None
            timeline = client.get("timeline", ()) if client else ()
            connect = next((item["t"] for item in self.records
                            if item["event"] == "connect" and item.get("client") == client_id), None)
            assigned = next((item["t"] for item in timeline if item.get("team") == team), None)
            first_alive = client.get("first_alive") if client else None
            first_alive_t = first_alive.get("t") if isinstance(first_alive, dict) else None
            first_origin = next((item["t"] for item in timeline if item.get("origin") is not None), None)
            survival = client.get("survival_seconds") if client else 0.0
            completed = (first_alive_t + survival if isinstance(first_alive_t, (int, float))
                         and isinstance(survival, (int, float)) and survival >= 10.0 else None)
            errors = list(client.get("errors", ())) if client else ["bot client was not observed"]
            result[label] = {
                "bot_command_issued_elapsed": self.bot_command_issued_elapsed,
                "client_created_observer_t": connect,
                "team_assigned_observer_t": assigned,
                "first_alive_observer_t": first_alive_t,
                "first_valid_origin_observer_t": first_origin,
                "stability_window_completed_observer_t": completed,
                "failed_or_censored_observations": errors,
            }
        return {
            "clock_basis": {
                "bot_command_issued_elapsed": "supervisor_elapsed_seconds",
                "observer_timestamps": "server_observer_seconds",
            },
            "observed_client_count": len(evidence["clients"]),
            "observed_teams": sorted({item.get("team") for item in evidence["clients"] if item.get("team") in (2, 3)}),
            "factions": result,
        }

    @property
    def ready(self) -> bool:
        return plugin_loaded(self.records) and (not self.bots or self.state == "observing" and client_evidence(self.records)["verified"])

    def portable(self) -> dict:
        result = {"plugin_loaded": plugin_loaded(self.records), "observer_interface": CALLBACK_INTERFACE,
                  "player_interface": PLAYER_INTERFACE, "bot_commands": self.commands_used,
                  "cheat_timeline": self.cheat_timeline, "spawn": client_evidence(self.records),
                  "round": self.round, "observations_before_shutdown": self.records}
        if self.capture_timing:
            result["timing"] = self.timing()
        if self.capture_timing or self.synchronization_gate:
            result["synchronization"] = {
                "gate_enabled": self.synchronization_gate,
                "first_ready_observer_t": self.readiness_first_observer_t,
                "readiness_at_bot_command": self.readiness_at_bot_command,
            }
        return result
