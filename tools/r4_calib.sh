#!/bin/zsh
# R4 §12 timing calibration: seed 16200, healthcare, six core arms, both primary models. Excluded from confirmation.
set -u
cd ${0:A:h:h}
export EVOPRIVACY_CACHE=$PWD/data/cache_r4c_calib
mkdir -p $EVOPRIVACY_CACHE
PY=.venv/bin/python; L=collab/logs/r4_calib.log
for M in qwen2.5-7b llama3.1-8b; do
  echo "[$(date)] calib $M start $(date +%s)" >> $L
  caffeinate -i $PY code/run_r4c.py --model $M --out results/collab/r4c_calib_$M.jsonl --plan calib >> $L 2>&1 || { echo "[$(date)] FAILED $M" >> $L; exit 1; }
  echo "[$(date)] calib $M end $(date +%s)" >> $L
done
echo "[$(date)] R4 CALIB DONE" >> $L
