#!/bin/zsh
# Self-relaunching experiment pipeline for the capability revision.
# Each step is skipped when its output already ends with a stats record; failed steps are retried
# (the prompt cache keeps completed generations, so a retry resumes cheaply).
set -u
ROOT=${0:A:h:h}; cd $ROOT
PY=$ROOT/.venv/bin/python; OUTD=$ROOT/results/capability; LOGD=$OUTD/logs
MODELS=${MODELS:-"qwen2.5-7b llama3.1-8b mistral-7b qwen3.5-9b"}
CAPCONDS=${CAPCONDS:-"cap,cap_adm,cap_union,cap_inter"}
STAGES=${STAGES:-"lineages oop"}
done_file() { [[ -s $1 ]] && tail -1 $1 | grep -q '"kind": "stats"\|"kind":"stats"'; }
run_step() { # name out cmd...
  local name=$1 out=$2; shift 2
  if done_file $out; then echo "SKIP $name"; return 0; fi
  for attempt in 1 2 3; do
    rm -f $out
    echo "START $name attempt=$attempt $(date +%H:%M:%S)"
    if caffeinate -i "$@" > $LOGD/$name.log 2>&1 && done_file $out; then echo "DONE $name $(date +%H:%M:%S)"; return 0; fi
    echo "FAIL $name attempt=$attempt: $(tail -2 $LOGD/$name.log | tr '\n' ' ')"; sleep 20
  done
  echo "GAVEUP $name"; return 1
}
for m in ${=MODELS}; do
  if [[ $STAGES == *lineages* ]]; then
    run_step cap_$m $OUTD/cap_$m.jsonl $PY code/run_main.py --model $m --conds $CAPCONDS --gens 4 --out $OUTD/cap_$m.jsonl
  fi
done
for m in ${=MODELS}; do
  if [[ $STAGES == *oop* ]]; then
    base=uncontrolled,static,static_repair,evo,scope
    [[ $m == qwen3.5-9b ]] || true
    run_step oop_$m $OUTD/oop_$m.jsonl $PY code/run_oop.py --model $m \
      --sources $ROOT/results/current/main_$m.jsonl,$OUTD/cap_$m.jsonl --conds $base,$CAPCONDS --out $OUTD/oop_$m.jsonl
  fi
done
echo "PIPELINE FINISHED $(date)"
