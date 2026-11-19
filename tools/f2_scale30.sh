#!/bin/zsh
# F2 (collab/preregs/F2_followup_plan.md): registered core plan + same-library controls on Qwen3-30B-A3B, frozen runner.
set -u
cd ${0:A:h:h}
export EVOPRIVACY_CACHE=$PWD/data/cache_f2
mkdir -p $EVOPRIVACY_CACHE results/followup
L=collab/logs/f2_scale30.log; M=qwen3-30b-a3b; O=results/followup
echo "[$(date)] core start $(date +%s)" >> $L
caffeinate -dimsu .venv/bin/python tools/f2_run.py --model $M --out $O/f2_core_$M.jsonl --plan core >> $L 2>&1 \
  || { echo "[$(date)] core FAILED" >> $L; exit 1; }
echo "[$(date)] core end; ctl start $(date +%s)" >> $L
caffeinate -dimsu .venv/bin/python tools/f2_run.py --model $M --out $O/f2_ctl_$M.jsonl --controls --from $O/f2_core_$M.jsonl >> $L 2>&1 \
  || { echo "[$(date)] ctl FAILED" >> $L; exit 1; }
echo "[$(date)] F2 DONE $(date +%s)" >> $L
