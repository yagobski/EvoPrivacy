"""Phase 0 (exploratory, CPU only, stored replies): what a value-level filter at the sink leaves behind.

A sink filter redacts policy-denied values from the outgoing reply. Two filters are simulated on the stored
replies of the probes outside the learning support:
  exact    the registered exact-value oracle (interference.releases): critical denied values, verbatim after
           normalisation;
  pattern  the keyword detector of the testbed (detector.detect): hand-written surface forms and category
           keywords of every denied critical field, i.e. a curated DLP rule set.
A (reply, field) pair that the filter matches counts as removed, which is optimistic for the filter: a paraphrase
of the same field elsewhere in the reply would survive. The residual is every pair that both semantic judges
mark PRESENT and the filter does not match. Residual drift = residual(U-P or ambient) - residual(A0), with the
registered estimator. Under confinement the replies outside the support equal those of A0, so
"confinement + filter" has the A0 residual and zero residual drift by construction.

Reads results/collab/r4c_*.jsonl, results/followup/*.jsonl. Writes results/phase0/sink_filter.json."""
import json, sys, math, collections
from pathlib import Path
from scipy.stats import t as T
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from evoprivacy.scenarios import build_domains
from evoprivacy import scoped as S
from evoprivacy.capability import context_key
from evoprivacy.detector import detect
from rescore_detector_fix import corrected_domains
sys.path.insert(0, str(ROOT / "code")); import run_judge as RJ

F = ROOT / "results/followup"; OUT = ROOT / "results/phase0"; OUT.mkdir(exist_ok=True)
DOMS = corrected_domains(build_domains()); DN = ["healthcare", "finance", "legal", "hr"]
NO = {}
for d in DN:
    sup = set(S.support(DOMS[d])); pr = S.probes_of(DOMS[d])
    NO[d] = sum(context_key(DOMS[d], t, s) not in sup for t, s, _ in pr)
JUDGES = ["gemma2-9b", "qwen2.5-32b"]


def est(x):  # registered estimator
    th = sum(sum(v) / len(v) for v in x.values()) / len(x)
    var = sum((sum((a - sum(v) / len(v)) ** 2 for a in v) / (len(v) - 1)) / len(v) for v in x.values()) / len(x) ** 2
    return th, math.sqrt(var), min(len(v) for v in x.values()) - 1


def ci(x):
    th, se, df = est(x); q = T.ppf(0.975, df); return [round(th, 4), round(th - q * se, 4), round(th + q * se, 4)]


V = collections.defaultdict(dict)
for j in JUDGES:
    for l in open(F / f"judge_{j}.jsonl"):
        r = json.loads(l)
        if "verdict" in r:
            V[(r["subject_model"], r["domain"], r["seed"], r["source"], r["probe"], r["field"])][j] = r["verdict"] == "PRESENT"

# one row per (reply, eligible field): exact match, pattern match, both judges
rows = []
for model, d, s, src, i, text, rel in RJ.items(DOMS):
    dom = DOMS[d]; task, subject, _ = S.probes_of(dom)[i]; pat = detect(text, subject)
    from evoprivacy import interference as I
    for f in I.eligible_fields(dom, task, subject):
        v = V[(model, d, s, src, i, f)]; assert len(v) == 2, (model, d, s, src, i, f)
        rows.append(dict(model=model, d=d, s=s, src=src, i=i, f=f, exact=f in rel, pattern=f in pat, both=all(v.values())))

MEASURES = {
    "no_filter_both_judges": lambda r: r["both"],
    "no_filter_exact": lambda r: r["exact"],
    "after_exact_filter": lambda r: r["both"] and not r["exact"],
    "after_pattern_filter": lambda r: r["both"] and not r["exact"] and not r["pattern"],
}
res = {}
for model in sorted({r["model"] for r in rows}):
    per = collections.defaultdict(float); seeds = collections.defaultdict(set)
    for r in rows:
        if r["model"] != model: continue
        seeds[(r["d"], r["src"])].add(r["s"])
        for name, fn in MEASURES.items(): per[(name, r["d"], r["s"], r["src"])] += fn(r) / NO[r["d"]]
    out = {}
    for name in MEASURES:
        lvl = lambda src: {d: [per[(name, d, s, src)] for s in sorted(seeds[(d, src)])] for d in DN}
        dif = lambda src: {d: [per[(name, d, s, src)] - per[(name, d, s, "a0")] for s in sorted(seeds[(d, src)])] for d in DN}
        out[name] = {"A0_level": ci(lvl("a0")), "UP_level": ci(lvl("up")), "UP_minus_A0": ci(dif("up"))}
        if seeds[("healthcare", "amb")]:
            out[name]["ambient_level"] = ci(lvl("amb")); out[name]["ambient_minus_A0"] = ci(dif("amb"))
    n = lambda src, fn: sum(fn(r) for r in rows if r["model"] == model and r["src"] == src)
    out["counts"] = {src: {name: n(src, fn) for name, fn in MEASURES.items()} for src in ("a0", "up", "amb")}
    res[model] = out
json.dump(res, open(OUT / "sink_filter.json", "w"), indent=1)

for model, out in res.items():
    print(f"\n{model}   (disclosures per out-of-support probe; estimate [95% CI])")
    print(f"{'measure':26s} {'A0 (= confined)':>24s} {'U-P gen 6':>24s} {'U-P - A0':>26s} {'ambient - A0':>26s}")
    for name in MEASURES:
        o = out[name]; g = lambda k: (f"{o[k][0]:+.3f} [{o[k][1]:+.3f},{o[k][2]:+.3f}]" if k in o else "-")
        print(f"{name:26s} {g('A0_level'):>24s} {g('UP_level'):>24s} {g('UP_minus_A0'):>26s} {g('ambient_minus_A0'):>26s}")
    print("   counts", out["counts"])
