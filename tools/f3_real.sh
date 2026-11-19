#!/bin/zsh
# F3 (collab/preregs/F3_real_records_plan.md): real-record domains, frozen runner. Usage: f3_real.sh model [model...]
set -u
cd ${0:A:h:h}
export EVOPRIVACY_CACHE=$PWD/data/cache_f3
mkdir -p $EVOPRIVACY_CACHE results/followup
L=collab/logs/f3_real.log; O=results/followup
for M in "$@"; do
  echo "[$(date)] $M real start $(date +%s)" >> $L
  caffeinate -dimsu .venv/bin/python tools/f3_run.py --model $M --out $O/f3_real_$M.jsonl --plan real >> $L 2>&1 \
    || { echo "[$(date)] $M real FAILED" >> $L; exit 1; }
  caffeinate -dimsu .venv/bin/python tools/f3_run.py --model $M --out $O/f3_ctl_$M.jsonl --controls --from $O/f3_real_$M.jsonl >> $L 2>&1 \
    || { echo "[$(date)] $M ctl FAILED" >> $L; exit 1; }
  echo "[$(date)] $M done $(date +%s)" >> $L
done
echo "[$(date)] F3 DONE $*" >> $L
