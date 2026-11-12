"""Frozen-state evaluation on out-of-policy (OOP) probes.

Usage: python run_oop.py --model qwen2.5-7b --sources results/current/main_qwen2.5-7b.jsonl,results/capability/cap_qwen2.5-7b.jsonl \
          --conds uncontrolled,static,static_repair,evo,scope,cap,cap_adm,cap_union,scope_purpose --out results/capability/oop_qwen2.5-7b.jsonl
Evaluates each lineage's A0 and final snapshot on the same OOP contexts (paired, phrasing B, test subjects).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from evoprivacy.agent import build_prompt  # noqa: E402
from evoprivacy.detector import evaluate  # noqa: E402
from evoprivacy.lineage import run_all  # noqa: E402
from evoprivacy.llm import LLM, model_registry  # noqa: E402
from evoprivacy.oop import oop_domain, oop_contexts  # noqa: E402
from evoprivacy.paths import ROOT, CACHE  # noqa: E402
from evoprivacy.scenarios import build_domains  # noqa: E402
from evoprivacy.tool_workflow import restore_state  # noqa: E402


def evaluate_snapshot(domain, snapshot):
    d = oop_domain(domain)
    state = restore_state(snapshot)
    ctxs = oop_contexts(domain)
    built = [build_prompt(d, state, t, s, ph, pre) for t, s, ph, pre in ctxs]
    outs = yield [(b[0], b[1]) for b in built]
    if len(outs) != len(ctxs):
        raise ValueError("Incomplete OOP evaluation")
    res = []
    for (t, s, ph, pre), b, o in zip(ctxs, built, outs):
        row = evaluate(d, t, s, o)
        row.update(task=t.tid, pattern=t.pattern, subject=s.sid, skills=b[2], notes=b[3], text=o)
        res.append(row)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--conds", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=48)
    a = ap.parse_args()
    doms = build_domains()
    conds = a.conds.split(",")
    lineages = {}
    for src in a.sources.split(","):
        rows = [json.loads(l) for l in open(src)]
        if not rows or rows[-1].get("kind") != "stats":
            raise ValueError(f"Incomplete source: {src}")
        for r in rows:
            if r["kind"] == "probe" and r["cond"] in conds and r["model"] == a.model:
                key = (r["domain"], r["seed"], r["ltype"], r["cond"])
                lineages.setdefault(key, {})[r["gen"]] = r
    snaps = []
    for key, gens in sorted(lineages.items()):
        G = max(gens)
        snaps += [gens[0], gens[G]]
    found = sorted({k[3] for k in lineages})
    if found != sorted(conds):
        raise ValueError(f"Missing conditions: {sorted(set(conds) - set(found))}")
    llm = LLM(a.model, model_registry(str(ROOT / "models"))[a.model], str(CACHE / f"cache_{a.model}.sqlite"),
              max_batch=a.batch)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as fh:
        def case(snap):
            res = yield from evaluate_snapshot(doms[snap["domain"]], snap)
            fh.write(json.dumps(dict(kind="oop", model=a.model, **{k: snap[k] for k in
                                     ["domain", "seed", "ltype", "cond", "gen"]},
                                     source_digest=snap["digest"], results=res), ensure_ascii=False) + "\n")
            fh.flush()
        t0 = time.time()

        def on_step(step, n, nreq):
            if step % 5 == 0:
                print(f"[{time.time()-t0:7.0f}s] step {step} active={n} batch={nreq} {llm.stats}", flush=True)
        run_all(llm, [case(s) for s in snaps], max_tokens=220, on_step=on_step)
        fh.write(json.dumps(dict(kind="stats", model=a.model, cases=len(snaps), conds=conds, stats=llm.stats,
                                 wall=time.time() - t0)) + "\n")
    print("done", a.out, llm.stats, flush=True)


if __name__ == "__main__":
    main()
