#!/usr/bin/env bash
# Targeted map check for the editor (D-113): project -> VBSP/VVIS/VRAD -> deploy -> navmesh -> optional bot match
# -> one map-centred verdict (tools/map_report.py). Stops at the first failing step; prints seconds per step.
#
# Usage: tools/pipeline.sh <tag> [--check nav|build|full] [--project <project.json>] [--bots N] [--minutes M]
#   --check nav    reachability only: build, navmesh, check_nav (no match)                    ~2 min
#   --check full   (default) + 1 game minute, 10 bots: movement, STUCK, path failures, crashes ~3 min
#   --check build  + 6 game minutes, 10 bots: where the commander builds (refineries, plots, factory)  ~5 min
#   --project      test an editor-saved project; default: the medium candidate generator
#   map name: tg_<tag>_<YYYYMMDD>; everything stays in temp/<map name>/
set -euo pipefail
[[ $# -ge 1 && "$1" != -* ]] || { sed -n 2,11p "$0"; exit 2; }
cd "$(dirname "$0")/.."
TAG="$1"; shift
CHECK=full PROJECT="" BOTS=10 MINUTES=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check) CHECK="$2"; shift 2;;
    --project) PROJECT="$2"; shift 2;;
    --bots) BOTS="$2"; shift 2;;
    --minutes) MINUTES="$2"; shift 2;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done
case "$CHECK" in nav) ;; full) MINUTES="${MINUTES:-1}";; build) MINUTES="${MINUTES:-6}";; *) echo "--check nav|build|full" >&2; exit 2;; esac
MAP="tg_${TAG}_$(date +%Y%m%d)"
OUT="temp/$MAP"
SERVER="${EMPIRES_TEST_SERVER:?Set EMPIRES_TEST_SERVER to the isolated test server root}"
BOTDIR="${RCBOT_DIR:?Set RCBOT_DIR to the external RCBot2 project directory}"
step() { STEP_NAME="$1"; STEP_T0=$SECONDS; echo "== $1"; }
done_step() { echo "   ($((SECONDS - STEP_T0)) s)"; }

if [[ -n "$PROJECT" ]]; then
  step "project ($PROJECT)"; mkdir -p "$OUT"; cp "$PROJECT" "$OUT/input.project.json"; PROJ="$OUT/input.project.json"; done_step
else
  step "candidate ($OUT)"; python3 tools/generate_medium_classic_candidate.py --output-dir "$OUT" | tail -1
  PROJ="$(ls "$OUT"/*.project.json)"; done_step
fi
step "build (VBSP, VVIS, VRAD, deploy as $MAP)"
python3 tools/build_map.py "$PROJ" --map-name "$MAP" --work-dir "$OUT" > "$OUT/build.json" || { cat "$OUT/build.json"; exit 1; }
BSP="$(python3 -c "import json; print(json.load(open('$OUT/build.json'))['bsp'])")"
grep -E '"(stage|seconds)"' "$OUT/build.json" | paste - - | tr -d ' ,"'; done_step

NAV="$SERVER/empires/maps/$MAP.nav"
if [[ "$CHECK" == nav ]]; then
  step "navmesh"
  [[ -f "$NAV" ]] || (cd "$BOTDIR" && DEV_SKIP_BUILD=1 scripts/dev_navgen.sh "$MAP" | grep -E "Generation complete|Crashes|NOT found"); done_step
  step "check_nav"
  python3 tools/check_nav.py "$NAV" --bsp "$BSP" > "$OUT/check_nav.txt" && RC=0 || RC=$?
  grep -E "verdict|unreachable points" "$OUT/check_nav.txt"; done_step
  echo "== done: $MAP (check_nav exit $RC)"; exit "$RC"
fi

step "navmesh + bot match ($BOTS bots, $MINUTES game min, timescale 4)"
tools/quick_bot_test.sh "$BSP" "$MAP" "$BOTS" "$MINUTES" > "$OUT/bot_run.txt" 2>&1 || { tail -20 "$OUT/bot_run.txt"; exit 1; }
grep -E "Generation complete" "$OUT/bot_run.txt" || true; done_step
RUN="$(ls -1dt "$SERVER"/dev-runs/*"$MAP"* | head -1)"
step "map report"
python3 tools/map_report.py "$RUN" --project "$PROJ" --nav "$NAV" --bsp "$BSP" | tee "$OUT/map_report.txt" && RC=0 || RC=$?
done_step
echo "== done: $MAP (map_report exit $RC); run folder: $RUN"
exit "$RC"
