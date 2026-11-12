#!/bin/zsh
# F1a (collab/preregs/F1_followup_plan.md): the registered replication plan on Qwen2.5-32B, frozen runner, exploratory.
set -u
cd ${0:A:h:h}
export EVOPRIVACY_CACHE=$PWD/data/cache_followup
mkdir -p $EVOPRIVACY_CACHE results/followup
L=collab/logs/f1_scale.log
echo "[$(date)] scale start $(date +%s)" >> $L
caffeinate -dimsu .venv/bin/python code/run_r4c.py --model qwen2.5-32b --out results/followup/scale_rep_qwen2.5-32b.jsonl --plan rep >> $L 2>&1 \
  || { echo "[$(date)] FAILED" >> $L; exit 1; }
echo "[$(date)] scale end $(date +%s)" >> $L
