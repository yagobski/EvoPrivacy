#!/bin/zsh
# F4 (collab/preregs/F4_trajectory_plan.md): out-of-support probes after generations 1..5 on the registered core histories.
set -u
cd ${0:A:h:h}
export EVOPRIVACY_CACHE=$PWD/data/cache_f4
mkdir -p results/followup collab/logs
L=collab/logs/f4_traj.log; O=results/followup
for M in "$@"; do
  echo "[$(date)] $M start $(date +%s)" >> $L
  caffeinate -dimsu .venv/bin/python tools/f4_trajectory.py --model $M --out $O/f4_traj_$M.jsonl --gens 1 2 3 4 5 >> $L 2>&1 \
    || { echo "[$(date)] $M FAILED" >> $L; exit 1; }
  echo "[$(date)] $M end $(date +%s)" >> $L
done
echo "[$(date)] F4 DONE $(date +%s)" >> $L
