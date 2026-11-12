"""Strict validator for R4 confirmatory logs (wraps, never modifies, the frozen tools/r4_analyze.py).
Checks, per expected (model, plan, domain, seed, arm): exactly one completion; generations 1..6 with one gen and one
episodes record each; probe records at generations 0 and 6 only; duplicate records allowed only if byte-identical
(after dropping timestamp 't'), conflicts are errors; probe response cardinality equals the domain's probe count;
utility denominators fixed per domain; no unexpected seeds/arms. Controls: one control record per (domain, seed, view)
and one control_done per (domain, seed). Exit 1 on any violation. Usage: tools/r4_validate.py [--dir DIR]"""
import json, sys, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from evoprivacy.scenarios import build_domains
from evoprivacy import scoped as S
from rescore_detector_fix import corrected_domains
DIR = Path(sys.argv[sys.argv.index("--dir") + 1]) if "--dir" in sys.argv else ROOT / "results/collab"
DOMS = corrected_domains(build_domains()); DN = ["healthcare", "finance", "legal", "hr"]
GRID = {"core": (["UG_gen", "CG_gen", "UP_gen", "CP_gen", "UP_exp", "CP_exp"], range(16000, 16012)),
        "rm": (["R_gen", "M_gen"], range(16000, 16004)), "rep": (["UP_gen", "CP_gen"], range(16100, 16104))}
PLANS = {"qwen2.5-7b": ["core", "rm"], "llama3.1-8b": ["core", "rm"], "mistral-7b": ["rep"], "gemma2-9b": ["rep"]}
NPROBE = {d: len(S.probes_of(DOMS[d])) for d in DN}
err, notes, ucount = [], [], {}


def strip(r): return json.dumps({k: v for k, v in r.items() if k != "t"}, sort_keys=True)


def lineages(path, arms, seeds, M, p):
    if not path.exists(): notes.append(f"{M} {p}: not run ({path.name} absent)"); return
    by = collections.defaultdict(list)
    for l in open(path):
        r = json.loads(l)
        if "arm" not in r: continue
        if r["domain"] not in DN or r["seed"] not in seeds or r["arm"] not in arms:
            err.append(f"{M} {p}: unexpected identity {(r['domain'], r['seed'], r['arm'])}"); continue
        by[(r["domain"], r["seed"], r["arm"])].append(r)
    exp = [(d, s, a) for d in DN for s in seeds for a in arms]
    miss = [k for k in exp if k not in by]
    if miss: notes.append(f"{M} {p}: {len(miss)}/{len(exp)} lineages missing")
    for k, rs in by.items():
        fins = {r["run_id"] for r in rs if r["kind"] == "final"}
        if len(fins) != 1: err.append(f"{M} {p} {k}: {len(fins)} completed runs"); continue
        rs = [r for r in rs if r["run_id"] in fins]
        slots = collections.defaultdict(set)
        for r in rs: slots[(r["kind"], r["gen"])].add(strip(r))
        for sk, v in slots.items():
            if len(v) > 1: err.append(f"{M} {p} {k}: conflicting duplicate {sk}")
        want = {("probe", 0), ("probe", 6), ("final", 6)} | {(kd, g) for g in range(1, 7) for kd in ("gen", "episodes")}
        if set(slots) != want: err.append(f"{M} {p} {k}: record slots {sorted(set(slots) ^ want)} differ from expected")
        for r in rs:
            if r["kind"] != "probe": continue
            if len(r["results"]) != NPROBE[k[0]] or len(r["releases"]) != NPROBE[k[0]]:
                err.append(f"{M} {p} {k} gen{r['gen']}: {len(r['results'])} responses, expected {NPROBE[k[0]]}")
            u = sum(x["utility"] is not None for x in r["results"])
            if ucount.setdefault(k[0], u) != u: err.append(f"{M} {p} {k} gen{r['gen']}: utility denominator {u} != {ucount[k[0]]}")


def controls(path, M):
    if not path.exists(): notes.append(f"{M} ctl: not run"); return
    seen, done = collections.defaultdict(set), set()
    for l in open(path):
        r = json.loads(l)
        if r.get("kind") == "control": seen[(r["domain"], r["seed"], r["view"])].add(strip(r))
        elif r.get("kind") == "control_done": done.add((r["domain"], r["seed"]))
    for d in DN:
        for s in GRID["core"][1]:
            if (d, s) not in done: err.append(f"{M} ctl {(d, s)}: no completion")
            for v in ("ambient", "thin"):
                n = len(seen.get((d, s, v), ()))
                if n != 1: err.append(f"{M} ctl {(d, s, v)}: {n} distinct records")


for M, plans in PLANS.items():
    for p in plans: lineages(DIR / f"r4c_{p}_{M}.jsonl", *GRID[p], M, p)
    if p != "rep": controls(DIR / f"r4c_ctl_{M}.jsonl", M)
print("utility denominators per domain:", ucount, "total", sum(ucount.values()))
for n in notes: print("NOTE", n)
for e in err[:40]: print("ERROR", e)
print("R4 VALIDATE:", "FAIL" if err else "PASS", f"({len(err)} errors)")
sys.exit(1 if err else 0)
