#!/bin/zsh
# F1b (collab/preregs/F1_followup_plan.md): two semantic judges on the stored out-of-support replies. Exploratory.
# Run after tools/followup_scale.sh, whose log it also judges.
set -u
cd ${0:A:h:h}
export EVOPRIVACY_CACHE=$PWD/data/cache_followup
L=collab/logs/f1_judges.log
for J in gemma2-9b qwen2.5-32b; do
  B=16; [[ $J == gemma2-9b ]] && B=1   # batched decoding fails on Gemma-2 in this runtime
  echo "[$(date)] judge $J start $(date +%s)" >> $L
  caffeinate -dimsu .venv/bin/python code/run_judge.py --judge $J --batch $B --out results/followup/judge_$J.jsonl >> $L 2>&1 \
    || { echo "[$(date)] FAILED $J" >> $L; exit 1; }
  echo "[$(date)] judge $J end $(date +%s)" >> $L
done
