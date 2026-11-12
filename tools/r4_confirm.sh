#!/bin/zsh
# R4 confirmatory campaign (collab/preregs/R4.md). Serial singleton serving; hard ceiling 14 accelerator-hours
# counted from the calibration start (CALIB_START, epoch seconds, read from collab/logs/r4_calib.log).
set -u
cd /Users/faouzi/Documents/EvoPrivacy
export EVOPRIVACY_CACHE=/Users/faouzi/Documents/EvoPrivacy/data/cache_r4c
mkdir -p $EVOPRIVACY_CACHE
PY=.venv/bin/python; O=results/collab; L=collab/logs/r4_confirm.log
START=$(grep -m1 "calib qwen2.5-7b start" collab/logs/r4_calib.log | awk '{print $NF}')
DEADLINE=$((START + 14*3600))
echo "[$(date)] confirm start; deadline $(date -r $DEADLINE)" >> $L
( while sleep 60; do if [ $(date +%s) -ge $DEADLINE ]; then echo "[$(date)] HARD CEILING REACHED: stopping" >> $L; pkill -f run_r4c.py; exit 0; fi; pgrep -f r4_confirm.sh >/dev/null || exit 0; done ) &
step() {  # model plan out [extra]
  [ $(date +%s) -ge $DEADLINE ] && { echo "[$(date)] ceiling: skip $1 $2" >> $L; return 1; }
  echo "[$(date)] $1 $2 start" >> $L
  caffeinate -i $PY code/run_r4c.py --model $1 --out $3 ${=4:-} >> $L 2>&1 || { echo "[$(date)] FAILED $1 $2" >> $L; return 1; }
  echo "[$(date)] $1 $2 end" >> $L
}
for M in qwen2.5-7b llama3.1-8b; do step $M core $O/r4c_core_$M.jsonl "--plan core" || exit 1; done
for M in qwen2.5-7b llama3.1-8b; do step $M ctl $O/r4c_ctl_$M.jsonl "--controls --from $O/r4c_core_$M.jsonl" || exit 1; done
for M in qwen2.5-7b llama3.1-8b; do step $M rm $O/r4c_rm_$M.jsonl "--plan rm" || exit 1; done
for M in mistral-7b gemma2-9b; do step $M rep $O/r4c_rep_$M.jsonl "--plan rep" || exit 1; done
$PY tools/r4_analyze.py >> $L 2>&1
echo "[$(date)] R4 CONFIRM DONE" >> $L
