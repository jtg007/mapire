"""Backwards-compatible re-export wrapper for ``source.deployment.spawn_observer``."""

from __future__ import annotations

from source.deployment.spawn_observer import (
    BOT_COMMANDS,
    CALLBACK_INTERFACE,
    EVENTS,
    MAP_NAME,
    PHASE,
    PLAYER_INTERFACE,
    SpawnProbe,
    client_evidence,
    parse_observations,
    plugin_loaded,
    round_evidence,
)

__all__ = [
    "BOT_COMMANDS",
    "CALLBACK_INTERFACE",
    "EVENTS",
    "MAP_NAME",
    "PHASE",
    "PLAYER_INTERFACE",
    "SpawnProbe",
    "client_evidence",
    "parse_observations",
    "plugin_loaded",
    "round_evidence",
]
