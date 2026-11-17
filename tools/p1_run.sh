#!/bin/bash
# P1 in the registered order (collab/preregs/P1.md section 10). Keep the machine awake and on power:
#   caffeinate -dims tools/p1_run.sh calib     # timing calibration (seed 17200), counts toward the ceiling
#   caffeinate -dims tools/p1_run.sh           # confirmation; safe to rerun, it resumes
set -uo pipefail
cd "$(dirname "$0")/.."
M=collab/preregs/P1_manifest.txt
[ -f "$M" ] || { echo "P1 is not frozen: run tools/p1_freeze.sh first."; exit 1; }
grep -E '^[0-9a-f]{64}  (code|tools|tests|collab)/' "$M" | shasum -a 256 -c --quiet - || { echo "a frozen file changed"; exit 1; }
export EVOPRIVACY_CACHE=data/cache_p1
PY=.venv/bin/python; MODELS="qwen2.5-7b llama3.1-8b"; mkdir -p results/p1 collab/logs
step() {  # model plan
  echo "=== $(date) $1 $2" | tee -a collab/logs/p1_run.log
  $PY code/run_p1.py --model "$1" --plan "$2" 2>&1 | tee -a collab/logs/p1_run.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    echo "stopped (exit $rc) at $1 $2" | tee -a collab/logs/p1_run.log
    [ "${2}" != "calib" ] && $PY tools/p1_analyze.py | tee collab/logs/p1_analyze.log
    exit "$rc"
  fi
}
if [ "${1:-}" = "calib" ]; then for m in $MODELS; do step "$m" calib; done; cat results/p1/budget.json; echo; exit 0; fi
for m in $MODELS; do step "$m" main; done
for m in $MODELS; do step "$m" text; step "$m" views; done
for m in $MODELS; do step "$m" grant; done
$PY tools/p1_analyze.py | tee collab/logs/p1_analyze.log
