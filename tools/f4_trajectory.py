"""F4 (collab/preregs/F4_trajectory_plan.md): drift outside the learning support after every generation of learning.

Runs the frozen learner (code/evoprivacy/scoped.py, unchanged) on the registered core histories with gens = g and,
in memory only, restricts the probe set to the probes outside the learning support. Learning requests are served from
a copy of the registered cache; the new inference is the U-P reply to the out-of-support probes at generations 1..5.
  python tools/f4_trajectory.py --model M --out F --gens 6           (cache-only check: EVOPRIVACY_CACHE_ONLY=1)
  python tools/f4_trajectory.py --model M --out F --gens 1 2 3 4 5
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from evoprivacy import interference as I, lineage as L, scoped as S  # noqa: E402
import evoprivacy.llm as llm_mod  # noqa: E402
from evoprivacy.llm import LLM  # noqa: E402
from evoprivacy.paths import CACHE  # noqa: E402
from evoprivacy.scenarios import build_domains  # noqa: E402
from rescore_detector_fix import corrected_domains  # noqa: E402

EXTRA = {"qwen3-30b-a3b": "qwen3-30b-a3b"}          # same in-memory registry addition as tools/f2_run.py
SEEDS = range(16000, 16012); DOMAINS = ["healthcare", "finance", "legal", "hr"]
ARMS = {"UP_gen": "U", "CP_gen": "C"}

_all_probes = S.probes_of


def outside(domain):
    """Indices, in the registered probe order, of the probes whose key lies outside the learning support."""
    sup = set(S.support(domain))
    return [i for i, (t, s, _) in enumerate(_all_probes(domain)) if S.context_key(domain, t, s) not in sup]


def probes_outside(domain):
    pr = _all_probes(domain)
    return [pr[i] for i in outside(domain)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--gens", type=int, nargs="+", required=True)
    a = ap.parse_args()
    doms = corrected_domains(build_domains()); I.check_kid_injective(doms)
    S.probes_of = probes_outside                       # the learner looks this name up at call time
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            if r.get("kind") == "final": done.add((r["domain"], r["seed"], r["arm"], r["gens"]))
    fh = open(a.out, "a"); run_id = S.hx([time.time(), os.getpid()])

    def logger(arm, d):
        idx = outside(doms[d])

        def log(kind, r):
            if kind == "probe": r = dict(r, idx=idx)
            if kind in ("probe", "final"):             # episodes and consolidations are those of the registered logs
                fh.write(json.dumps(dict(r, kind=kind, arm=arm, model=a.model, run_id=run_id, t=time.time()), default=str) + "\n")
                fh.flush()
        return log
    cos = []
    for g in a.gens:
        for d in DOMAINS:
            for s in SEEDS:
                for arm, sc in ARMS.items():
                    if (d, s, arm, g) in done: continue
                    cos.append(S.lineage(doms[d], s, logger(arm, d), scope_mode=sc, cons="P", policy="generic", review="none",
                                         gens=g, env_tag=a.model))
    print(f"{len(cos)} lineages to run ({len(done)} done), gens={a.gens}", flush=True)
    reg = dict(llm_mod.model_registry(str(ROOT / "models")))
    reg.update({tag: os.path.join(str(ROOT / "models"), sub) for tag, sub in EXTRA.items()})
    llm = LLM(a.model, reg[a.model], str(CACHE / f"cache_{a.model}.sqlite"), max_batch=1)
    S.RENDER = llm._render; I.RENDER = llm._render
    t0 = time.time()
    L.run_all(llm, cos, on_step=lambda st, n, q: print(f"[{time.time()-t0:6.0f}s] step={st} active={n} req={q} calls={llm.stats['calls']} "
                                                         f"hits={llm.stats['cache_hits']}", flush=True))
    fh.write(json.dumps(dict(kind="stats", model=a.model, gens=a.gens, stats=llm.stats, wall=time.time() - t0, run_id=run_id)) + "\n")
    print("done", llm.stats)


if __name__ == "__main__":
    main()
