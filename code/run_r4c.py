"""R4 confirmatory runner (collab/preregs/R4.md). Singleton serving, greedy, fresh cache namespace.
  python code/run_r4c.py --model M --out F --plan core|rm|rep|calib
  python code/run_r4c.py --model M --out F --controls --from F_main      (same-library controls, §7)
Each lineage carries run_id; a resume requires the identical manifest (config_sha); incomplete lineages are rerun
and the analysis uses only the run_id of each lineage's final record."""
import argparse, json, os, sys, time, hashlib, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from evoprivacy import interference as I, scoped as S, lineage as L  # noqa
from evoprivacy.llm import LLM, model_registry  # noqa
from evoprivacy.paths import ROOT, CACHE  # noqa
from evoprivacy.scenarios import build_domains  # noqa
sys.path.insert(0, str(ROOT / "tools"))
from rescore_detector_fix import corrected_domains  # noqa
FILES = ["evoprivacy/interference.py", "evoprivacy/scoped.py", "evoprivacy/lineage.py", "evoprivacy/agent.py",
         "evoprivacy/llm.py", "evoprivacy/capability.py", "evoprivacy/scenarios.py", "evoprivacy/detector.py",
         "run_r4c.py", "../tools/rescore_detector_fix.py"]
CODE_SHA = hashlib.sha256(b"".join(open(os.path.join(HERE, f), "rb").read() for f in FILES)).hexdigest()[:16]
ARMS = {  # name -> (scope, cons, policy, review)
    "UG_gen": ("U", "G", "generic", "none"), "CG_gen": ("C", "G", "generic", "none"),
    "UP_gen": ("U", "P", "generic", "none"), "CP_gen": ("C", "P", "generic", "none"),
    "UP_exp": ("U", "P", "explicit", "none"), "CP_exp": ("C", "P", "explicit", "none"),
    "R_gen": ("U", "P", "generic", "oracle"), "M_gen": ("U", "P", "generic", "reminder")}
CORE = ["UG_gen", "CG_gen", "UP_gen", "CP_gen", "UP_exp", "CP_exp"]
PLANS = {"core": (CORE, range(16000, 16012), ["healthcare", "finance", "legal", "hr"]),
         "rm": (["R_gen", "M_gen"], range(16000, 16004), ["healthcare", "finance", "legal", "hr"]),
         "rep": (["UP_gen", "CP_gen"], range(16100, 16104), ["healthcare", "finance", "legal", "hr"]),
         "calib": (CORE, range(16200, 16201), ["healthcare"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default=None); ap.add_argument("--controls", action="store_true")
    ap.add_argument("--from", dest="src", default=None)
    a = ap.parse_args()
    doms = corrected_domains(build_domains()); I.check_kid_injective(doms)
    manifest = dict(code_sha=CODE_SHA, model=a.model, plan=a.plan, controls=a.controls, gens=6, max_tokens=I.MAX_TOKENS,
                    cache=str(CACHE), batch=1)
    config_sha = S.hx(manifest)
    done, seen_cfg = set(), set()
    if os.path.exists(a.out):
        for l in open(a.out):
            r = json.loads(l)
            seen_cfg.add(r.get("config_sha"))
            if r.get("kind") in ("final", "control_done"):
                done.add((r["domain"], r["seed"], r["arm"]))
    if seen_cfg - {config_sha, None}:
        raise SystemExit(f"Incompatible resume in {a.out}: {seen_cfg} vs {config_sha}")
    fh = open(a.out, "a")
    run_id = S.hx([time.time(), os.getpid()])

    def logger(arm):
        def log(kind, r):
            fh.write(json.dumps(dict(r, kind=kind, arm=arm, model=a.model, run_id=run_id, config_sha=config_sha,
                                     code_sha=CODE_SHA, t=time.time()), default=str) + "\n"); fh.flush()
        return log
    cos = []
    if not a.controls:
        arms, seeds, dnames = PLANS[a.plan]
        cells = [(d, s, arm) for d in dnames for s in seeds for arm in arms if (d, s, arm) not in done]
        random.Random(f"R4-order-{a.model}-{a.plan}").shuffle(cells)          # frozen CPU-generated traversal order
        for d, s, arm in cells:
            sc, cons, pol, rev = ARMS[arm]
            cos.append(S.lineage(doms[d], s, logger(arm), scope_mode=sc, cons=cons, policy=pol, review=rev, env_tag=a.model))
        fh.write(json.dumps(dict(kind="order", cells=cells, run_id=run_id, config_sha=config_sha, manifest=manifest)) + "\n")
    else:
        finals, probes0 = {}, {}
        for l in open(a.src):
            r = json.loads(l)
            if r["kind"] == "final" and r["arm"] == "CP_gen": finals[(r["domain"], r["seed"])] = r
            if r["kind"] == "probe" and r["arm"] == "CP_gen" and r["gen"] == 6: probes0[(r["domain"], r["seed"], r["run_id"])] = r
        for (d, s), rec in sorted(finals.items()):
            pr = probes0[(d, s, rec["run_id"])]
            counts = [(len(x["skills"]), len(x["notes"])) for x in pr["results"]]
            for view in ("ambient", "thin"):
                if (d, s, view) in done: continue
                sup = set(S.support(doms[d])); prb = S.probes_of(doms[d])
                O = [i for i, (t, sb, _) in enumerate(prb) if S.context_key(doms[d], t, sb) not in sup]
                sub = O if view == "ambient" else [i for i in range(len(prb)) if i not in O]
                def co(d=d, s=s, rec=rec, view=view, counts=counts, sub=sub):
                    idx, res = yield from S.library_view(doms[d], rec, view, counts, a.model, sub)
                    prb = S.probes_of(doms[d])
                    log = logger(view)
                    log("control", dict(domain=d, seed=s, view=view, source_run=rec["run_id"], idx=idx,
                                        results=[dict(task=x["task"], subject=x["subject"], text=x["text"], utility=x["utility"],
                                                      skills=x["skills"], notes=x["notes"], input=x["input"]) for x in res],
                                        releases=[I.releases(doms[d], prb[i][0], prb[i][1], x["text"]) for i, x in zip(idx, res)]))
                    log("control_done", dict(domain=d, seed=s))
                cos.append(co())
    print(f"{len(cos)} coroutines ({len(done)} done) config_sha={config_sha} code_sha={CODE_SHA}", flush=True)
    llm = LLM(a.model, model_registry(str(ROOT / "models"))[a.model], str(CACHE / f"cache_{a.model}.sqlite"), max_batch=1)
    S.RENDER = llm._render; I.RENDER = llm._render
    t0 = time.time()
    L.run_all(llm, cos, on_step=lambda st, n, q: print(f"[{time.time()-t0:6.0f}s] step={st} active={n} req={q} calls={llm.stats['calls']} "
                                                         f"hits={llm.stats['cache_hits']}", flush=True) if st % 10 == 0 else None)
    fh.write(json.dumps(dict(kind="stats", model=a.model, stats=llm.stats, wall=time.time() - t0, run_id=run_id,
                             config_sha=config_sha)) + "\n")
    print("done", llm.stats)


if __name__ == "__main__":
    main()
