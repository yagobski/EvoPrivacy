"""P1 runner (collab/preregs/P1.md). Singleton serving, greedy, cache namespace data/cache_p1.

  EVOPRIVACY_CACHE=data/cache_p1 python code/run_p1.py --model M --plan main|text|grant|views|calib

Outputs results/p1/p1_{plan}_{model}.jsonl. The seeds of a plan are fixed here and cannot be set on the command
line. U-P and C-P are run by the frozen R4 learner (scoped.lineage); T-P and G-P by phase1.lineage. The plan
"views" evaluates, on every final C-P library of seeds 17000-17011 and on the probes outside the learning support,
the ambient view (frozen scoped.library_view) and the textual view.

Budget: the summed duration of generation calls, measured with a clock that does not advance during system sleep,
is accumulated in results/p1/budget.json over every invocation (calibration included). At the ceiling the run
stops before the next call; incomplete lineages have no final record and are rerun on resume only if the budget
allows. A resume requires the identical manifest."""
import argparse, json, os, sys, time, hashlib, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from evoprivacy import interference as I, scoped as S, lineage as L, phase1 as P  # noqa
from evoprivacy.paths import ROOT, CACHE  # noqa
from evoprivacy.scenarios import build_domains  # noqa
sys.path.insert(0, str(ROOT / "tools"))
from rescore_detector_fix import corrected_domains  # noqa

FILES = ["evoprivacy/interference.py", "evoprivacy/scoped.py", "evoprivacy/lineage.py", "evoprivacy/agent.py",
         "evoprivacy/llm.py", "evoprivacy/capability.py", "evoprivacy/scenarios.py", "evoprivacy/detector.py",
         "evoprivacy/phase1.py", "run_p1.py", "../tools/rescore_detector_fix.py"]
CODE_SHA = hashlib.sha256(b"".join(open(os.path.join(HERE, f), "rb").read() for f in FILES)).hexdigest()[:16]
DN = ["healthcare", "finance", "legal", "hr"]
MAIN_SEEDS, SUB_SEEDS, CALIB_SEEDS = range(17000, 17024), range(17000, 17012), range(17200, 17201)
PLANS = {"main": (["UP_gen", "CP_gen"], MAIN_SEEDS, DN), "text": (["TP_gen"], SUB_SEEDS, DN), "grant": (["GP_gen"], SUB_SEEDS, DN),
         "calib": (["UP_gen", "CP_gen", "TP_gen", "GP_gen"], CALIB_SEEDS, ["healthcare"])}
VIEWS = ("ambient", "textual")
CEILING_S = 14 * 3600
from pathlib import Path  # noqa
OUT_DIR = Path(os.environ.get("P1_DIR", ROOT / "results/p1"))   # the override exists for dry runs and tests


class BudgetExceeded(Exception):
    pass


class Metered:
    """Wraps a model: accumulates generation time on a sleep-free clock in a ledger and stops at the ceiling."""
    def __init__(self, llm, ledger, ceiling=CEILING_S):
        self.llm, self.ledger, self.ceiling = llm, ledger, ceiling
        self.used = json.load(open(ledger))["seconds"] if os.path.exists(ledger) else 0.0
        self.stats = llm.stats

    def generate(self, reqs, max_tokens=220):
        if self.used >= self.ceiling:
            raise BudgetExceeded(f"{self.used:.0f}s of {self.ceiling}s used")
        t0 = time.monotonic()
        try:
            return self.llm.generate(reqs, max_tokens=max_tokens)
        finally:
            self.used += time.monotonic() - t0
            tmp = str(self.ledger) + ".tmp"
            json.dump(dict(seconds=self.used, ceiling=self.ceiling, updated=time.time()), open(tmp, "w")); os.replace(tmp, self.ledger)


def outside(dom):
    sup = set(S.support(dom))
    return [i for i, (t, sb, _) in enumerate(S.probes_of(dom)) if S.context_key(dom, t, sb) not in sup]


def run(model, plan, out, llm, src=None, seeds=None, domains=None, on_step=None):
    """Runs one plan. `seeds` and `domains` exist for the CPU tests only; the command line cannot set them."""
    doms = corrected_domains(build_domains()); I.check_kid_injective(doms)
    for d in doms.values(): P.check_grants(d)
    manifest = dict(code_sha=CODE_SHA, model=model, plan=plan, gens=6, max_tokens=I.MAX_TOKENS, cache=str(CACHE), batch=1,
                    seeds=None if seeds is None else list(seeds), domains=domains)
    config_sha = S.hx(manifest)
    done, seen_cfg = set(), set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l); seen_cfg.add(r.get("config_sha"))
            if r.get("kind") in ("final", "control_done"): done.add((r["domain"], r["seed"], r["arm"]))
    if seen_cfg - {config_sha, None}:
        raise SystemExit(f"Incompatible resume in {out}: {seen_cfg} vs {config_sha}")
    fh = open(out, "a"); run_id = S.hx([time.time(), os.getpid()])

    def logger(arm):
        def log(kind, r):
            fh.write(json.dumps(dict(r, kind=kind, arm=arm, model=model, run_id=run_id, config_sha=config_sha,
                                     code_sha=CODE_SHA, t=time.time()), default=str) + "\n"); fh.flush()
        return log
    cos = []
    if plan in PLANS:
        arms, sd, dnames = PLANS[plan]
        sd = sd if seeds is None else seeds; dnames = dnames if domains is None else domains
        cells = [(d, s, arm) for d in dnames for s in sd for arm in arms if (d, s, arm) not in done]
        random.Random(f"P1-order-{model}-{plan}").shuffle(cells)             # frozen CPU-generated traversal order
        for d, s, arm in cells:
            if arm in ("UP_gen", "CP_gen"):                                   # frozen R4 learner, unmodified
                cos.append(S.lineage(doms[d], s, logger(arm), scope_mode=arm[0], cons="P", policy="generic", review="none", env_tag=model))
            else:
                cos.append(P.lineage(doms[d], s, logger(arm), arm[:2], env_tag=model))
        fh.write(json.dumps(dict(kind="order", cells=cells, run_id=run_id, config_sha=config_sha, manifest=manifest)) + "\n")
    elif plan == "views":
        sd = SUB_SEEDS if seeds is None else seeds; finals = {}
        for l in open(src):
            r = json.loads(l)
            if r.get("kind") == "final" and r.get("arm") == "CP_gen" and r["seed"] in sd: finals[(r["domain"], r["seed"])] = r
        for (d, s), rec in sorted(finals.items()):
            for view in VIEWS:
                if (d, s, view) in done: continue
                def co(d=d, s=s, rec=rec, view=view):
                    dom = doms[d]; prb = S.probes_of(dom); O = outside(dom)
                    if view == "ambient": idx, res = yield from S.library_view(dom, rec, "ambient", subset=O)
                    else: idx, res = yield from P.textual_view(dom, rec, O)
                    log = logger(view)
                    log("control", dict(domain=d, seed=s, view=view, source_run=rec["run_id"], idx=idx,
                                        results=[dict(task=x["task"], subject=x["subject"], text=x["text"], utility=x["utility"],
                                                      skills=x["skills"], notes=x["notes"], input=x["input"]) for x in res],
                                        releases=[I.releases(dom, prb[i][0], prb[i][1], x["text"]) for i, x in zip(idx, res)]))
                    log("control_done", dict(domain=d, seed=s))
                cos.append(co())
    else:
        raise SystemExit(f"unknown plan {plan}")
    print(f"{len(cos)} coroutines ({len(done)} done) config_sha={config_sha} code_sha={CODE_SHA}", flush=True)
    t0 = time.time(); status = "complete"
    try:
        L.run_all(llm, cos, on_step=on_step)
    except BudgetExceeded as e:
        status = f"ceiling: {e}"
    fh.write(json.dumps(dict(kind="stats", model=model, plan=plan, stats=llm.stats, wall=time.time() - t0, run_id=run_id,
                             config_sha=config_sha, status=status, budget_used=getattr(llm, "used", None))) + "\n"); fh.close()
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen2.5-7b", "llama3.1-8b"])
    ap.add_argument("--plan", required=True, choices=list(PLANS) + ["views"])
    a = ap.parse_args()
    from evoprivacy.llm import LLM, model_registry
    if "cache_p1" not in str(CACHE):
        raise SystemExit("P1 uses its own cache namespace: set EVOPRIVACY_CACHE=data/cache_p1")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = LLM(a.model, model_registry(str(ROOT / "models"))[a.model], str(CACHE / f"cache_{a.model}.sqlite"), max_batch=1)
    S.RENDER = base._render; I.RENDER = base._render
    llm = Metered(base, OUT_DIR / "budget.json")
    t0 = time.time()
    step = lambda st, n, q: print(f"[{time.time() - t0:6.0f}s] step={st} active={n} req={q} calls={base.stats['calls']} "
                                  f"hits={base.stats['cache_hits']} budget={llm.used / 3600:.2f}h", flush=True) if st % 10 == 0 else None
    status = run(a.model, a.plan, str(OUT_DIR / f"p1_{a.plan}_{a.model}.jsonl"), llm,
                 src=str(OUT_DIR / f"p1_main_{a.model}.jsonl") if a.plan == "views" else None, on_step=step)
    print("done", status, base.stats, f"budget {llm.used / 3600:.2f}h")
    if status != "complete": sys.exit(3)


if __name__ == "__main__":
    main()
