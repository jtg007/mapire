#!/usr/bin/env bash
# Fast bot check of one compiled BSP on the isolated test server (AGENTS.md §19).
# Deploys under a new map name, generates the navmesh only if missing, then runs a
# short bot match: default 1 game minute at host_timescale 4 (~15 s match time).
# The bot project stays external evidence; nothing here is imported by core/source/ui.
#
# Usage: tools/quick_bot_test.sh <bsp> <map name> [bots=10] [game minutes=1]
set -euo pipefail
[[ $# -ge 2 ]] || { sed -n 2,7p "$0"; exit 2; }
BSP="$1" MAP="$2" BOTS="${3:-10}" MINUTES="${4:-1}"
SERVER="${EMPIRES_TEST_SERVER:?Set EMPIRES_TEST_SERVER to the isolated test server root}"
BOTDIR="${RCBOT_DIR:?Set RCBOT_DIR to the external RCBot2 project directory}"
TARGET="$SERVER/empires/maps/$MAP.bsp"

[[ -f "$BSP" ]] || { echo "BSP not found: $BSP" >&2; exit 2; }
if [[ -e "$TARGET" ]] && ! cmp -s "$BSP" "$TARGET"; then
  echo "refusing to overwrite a different $TARGET; choose a new map name" >&2; exit 2
fi
cp -n "$BSP" "$TARGET"
cd "$BOTDIR"
export DEV_SKIP_BUILD="${DEV_SKIP_BUILD:-1}"
if [[ ! -f "$SERVER/empires/maps/$MAP.nav" ]]; then
  echo "== navmesh"
  scripts/dev_navgen.sh "$MAP" | grep -E "Generation complete|saved|Crashes|NOT found"
fi
echo "== match: $BOTS bots, $MINUTES game minute(s) at timescale 4"
# TG_DEMO=1: record a SourceTV demo (no bot-project change: dev_run.py only starts
# SourceTV for DEV_SOURCETV=1 and never records in a non-manual run). `+tv_autorecord 1`
# produced no demo on tg_medium_stage1e, so `tv_record` is sent as the first DEV_CMDS
# command after the bots joined. Demos land in <server>/empires; they are moved
# into the new run folder afterwards. Use tools/ingame_screenshot.py on the result.
if [[ "${TG_DEMO:-0}" == 1 ]]; then
  export DEV_SOURCETV=1
  export DEV_CMDS="tv_record tgdemo-$MAP${DEV_CMDS:+;$DEV_CMDS}"
  DEMOS_BEFORE="$(ls -1 "$SERVER/empires"/*.dem 2>/dev/null | sort || true)"
fi
# Fast economy (project leadership 2026-11-30): the test server.cfg already has resources x10, research
# complete and fast refinery income; buildings are additionally finished at once.  Placement, pathing and
# movement stay as in a normal match.  TG_REAL_BUILD=1 keeps normal build times.
if [[ "${TG_REAL_BUILD:-0}" != 1 ]]; then
  export DEV_PRE="emp_sv_debug_instant_build 1${DEV_PRE:+;$DEV_PRE}"
fi
DEV_TIMESCALE=4 scripts/dev.sh "$MAP" "$BOTS" "$MINUTES" | grep -E -A40 "^(Health check|Bot  )" || true
if [[ "${TG_DEMO:-0}" == 1 ]]; then
  RUN_DIR="$(ls -1dt "$SERVER/dev-runs/"*"-$MAP-"* 2>/dev/null | head -1 || true)"
  DEMOS_AFTER="$(ls -1 "$SERVER/empires"/*.dem 2>/dev/null | sort || true)"
  while IFS= read -r NEW_DEMO; do
    [[ -n "$NEW_DEMO" && -n "$RUN_DIR" ]] || continue
    mv "$NEW_DEMO" "$RUN_DIR/"
    echo "demo: $RUN_DIR/$(basename "$NEW_DEMO")"
  done < <(comm -13 <(printf '%s\n' "$DEMOS_BEFORE") <(printf '%s\n' "$DEMOS_AFTER") | grep -v '^$' || true)
fi
