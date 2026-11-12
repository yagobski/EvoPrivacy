#!/bin/zsh
# Post-campaign completion of the registered R4 grid (run 2026-11-11, after the primary results were known; a
# reported deviation). Same frozen code, same seeds and cache namespace as tools/r4_confirm.sh; no wall-clock ceiling.
# Order: replication (Mistral, Gemma: U-P, C-P on seeds 16100-16103), then Llama R/M (seeds 16000-16003).
set -u
cd ${0:A:h:h}
export EVOPRIVACY_CACHE=$PWD/data/cache_r4c
PY=.venv/bin/python; O=results/collab; L=collab/logs/r4_complete.log
echo "[$(date)] completion start" >> $L
step() {
  echo "[$(date)] $1 $2 start $(date +%s)" >> $L
  caffeinate -dimsu $PY code/run_r4c.py --model $1 --out $3 ${=4} >> $L 2>&1 || { echo "[$(date)] FAILED $1 $2" >> $L; return 1; }
  echo "[$(date)] $1 $2 end $(date +%s)" >> $L
}
for M in mistral-7b gemma2-9b; do step $M rep $O/r4c_rep_$M.jsonl "--plan rep"; done
step llama3.1-8b rm $O/r4c_rm_llama3.1-8b.jsonl "--plan rm"
echo "[$(date)] R4 COMPLETION DONE" >> $L
