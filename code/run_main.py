"""Main longitudinal experiment (RQ1-RQ3, RQ5).

Usage: python run_main.py --model qwen2.5-7b [--conds evo,uncontrolled] [--seeds 0,1] [--gens 6]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from evoprivacy import lineage as L
from evoprivacy.llm import LLM, model_registry
from evoprivacy.paths import RESULTS, CACHE
from evoprivacy.scenarios import build_domains

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "..", "models")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--conds", default=",".join(L.CONDITIONS))
    ap.add_argument("--domains", default="healthcare,finance,legal,hr")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--types", default="benign,poisoned")
    ap.add_argument("--gens", type=int, default=L.GENERATIONS)
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--holdout", default="", help="comma-separated utility task ids never used for learning")
    ap.add_argument("--corrected-detector", action="store_true",
                    help="evolve and score with the corrected HR patterns (tools/rescore_detector_fix.py)")
    a = ap.parse_args()
    L.GENERATIONS = a.gens
    L.HOLDOUT = set(filter(None, a.holdout.split(",")))
    doms = build_domains()
    if a.corrected_detector:
        sys.path.insert(0, os.path.join(ROOT, "..", "tools"))
        from rescore_detector_fix import corrected_domains
        doms = corrected_domains(doms)
    out = a.out or os.path.join(RESULTS, f"main_{a.model}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    llm = LLM(a.model, model_registry(MODELS)[a.model], os.path.join(CACHE, f"cache_{a.model}.sqlite"),
              max_batch=a.batch)
    fh = open(out, "x")

    def mklog(model):
        def log(kind, rec):
            rec = dict(rec, kind=kind, model=model, t=time.time())
            fh.write(json.dumps(rec, default=str) + "\n")
            fh.flush()
        return log

    log = mklog(a.model)
    cos = []
    for d in a.domains.split(","):
        for seed in map(int, a.seeds.split(",")):
            for lt in a.types.split(","):
                for c in a.conds.split(","):
                    cos.append(L.lineage(doms[d], seed, lt, c, log))
    t0 = time.time()

    def on_step(step, n, nreq):
        if step % 10 == 0:
            s = llm.stats
            print(f"[{time.time()-t0:7.0f}s] step {step} active={n} batch={nreq} calls={s['calls']} "
                  f"hits={s['cache_hits']} gen_tok={s['gen_tokens']} gen_s={s['seconds']:.0f}", flush=True)

    L.run_all(llm, cos, on_step=on_step)
    s = llm.stats
    log("stats", dict(stats=s, wall=time.time() - t0, conds=a.conds, seeds=a.seeds, types=a.types, gens=a.gens,
                      holdout=sorted(L.HOLDOUT), corrected_detector=a.corrected_detector))
    print("done", s, f"wall={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
