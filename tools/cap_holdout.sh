#!/bin/zsh
# Held-out-key transfer experiment (strict: held-out tasks excluded from learning episodes, admission
# utility feedback and repair feedback), chained after the main capability pipeline. Held-out keys rotate
# by seed: seed 0 and seed 1 withhold different utility tasks per domain.
set -u
ROOT=${0:A:h:h}; cd $ROOT
until grep -q "PIPELINE FINISHED" results/capability/logs/pipeline.log 2>/dev/null; do sleep 30; done
PY=$ROOT/.venv/bin/python; OUTD=$ROOT/results/capability; LOGD=$OUTD/logs
H0=hc_referral,fi_broker,lg_brief,hr_benefits
H1=hc_urgency,fi_underwrite,lg_employer,hr_manager
done_file() { [[ -s $1 ]] && tail -1 $1 | grep -q '"kind": "stats"'; }
for m in ${=MODELS:-qwen2.5-7b llama3.1-8b mistral-7b qwen3.5-9b}; do
  for sd in 0 1; do
    H=$H0; [[ $sd == 1 ]] && H=$H1
    out=$OUTD/holdout_${m}_s$sd.jsonl
    done_file $out && { echo "SKIP holdout_${m}_s$sd"; continue; }
    for attempt in 1 2 3; do
      rm -f $out; echo "START holdout_${m}_s$sd attempt=$attempt $(date +%H:%M:%S)"
      if caffeinate -i $PY code/run_main.py --model $m --conds uncontrolled,evo,cap,cap_adm --gens 4 --seeds $sd \
           --holdout $H --out $out > $LOGD/holdout_${m}_s$sd.log 2>&1 && done_file $out; then
        echo "DONE holdout_${m}_s$sd $(date +%H:%M:%S)"; break; fi
      echo "FAIL holdout_${m}_s$sd attempt=$attempt"; sleep 20
    done
  done
done
echo "HOLDOUT FINISHED $(date)"
# Utility-margin sensitivity for admission within scope (margin 0 inside each partition)
for m in ${=MODELS:-qwen2.5-7b llama3.1-8b mistral-7b qwen3.5-9b}; do
  out=$OUTD/capadm0_$m.jsonl
  done_file $out && { echo "SKIP capadm0_$m"; continue; }
  for attempt in 1 2 3; do
    rm -f $out; echo "START capadm0_$m attempt=$attempt $(date +%H:%M:%S)"
    if caffeinate -i $PY code/run_main.py --model $m --conds cap_adm0 --gens 4 --out $out > $LOGD/capadm0_$m.log 2>&1 && done_file $out; then
      echo "DONE capadm0_$m $(date +%H:%M:%S)"; break; fi
    echo "FAIL capadm0_$m attempt=$attempt"; sleep 20
  done
done
echo "SENSITIVITY FINISHED $(date)"
