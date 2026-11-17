#!/bin/bash
# Orchestration only (not part of the P1 manifest; it calls the frozen tools/p1_run.sh and changes nothing).
# Waits for AC power, runs the timing calibration, checks the projection against the registered ceiling
# (collab/preregs/P1.md section 10) and, if it fits, starts the confirmation.
#   nohup tools/p1_launch.sh > /dev/null 2>&1 &        stop it with:  pkill -f p1_launch.sh; pkill -f run_p1.py
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=collab/logs/p1_launch.log; mkdir -p collab/logs
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
WAIT_MAX=$((24 * 3600)); waited=0
until pmset -g batt | grep -q "AC Power"; do
  [ "$waited" -ge "$WAIT_MAX" ] && { say "no AC power after 24 h; nothing was run"; exit 2; }
  [ $((waited % 1800)) -eq 0 ] && say "waiting for AC power (P1 does not run on battery)"
  sleep 60; waited=$((waited + 60))
done
say "AC power: starting calibration"
if [ ! -f results/p1/p1_calib_llama3.1-8b.jsonl ] || ! grep -q '"status": "complete"' results/p1/p1_calib_llama3.1-8b.jsonl; then
  caffeinate -dims tools/p1_run.sh calib >> "$LOG" 2>&1 || { say "calibration failed (see $LOG)"; exit 1; }
fi
# projection: 8 calibration lineages; 576 confirmatory lineages plus the same-library views (about 14 lineage-equivalents)
read -r USED PROJ OK <<< "$(.venv/bin/python - <<'PY'
import json
b = json.load(open("results/p1/budget.json")); used = b["seconds"]; per = used / 8; proj = per * 590
print(f"{used:.0f} {proj:.0f} {int(used + proj <= b['ceiling'])}")
PY
)"
say "calibration used ${USED}s; projected confirmation ${PROJ}s; ceiling 50400s"
[ "$OK" = "1" ] || { say "projection exceeds the ceiling: confirmation not started (an amendment is required)"; exit 4; }
say "starting confirmation"
caffeinate -dims tools/p1_run.sh >> "$LOG" 2>&1; rc=$?
say "confirmation ended with exit code $rc"
exit $rc
