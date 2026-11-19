"""Report of the follow-ups F2 (30B model, registered core design) and F3 (real health and banking records).
Exploratory; CPU only. Plans: collab/preregs/F2_followup_plan.md, collab/preregs/F3_real_records_plan.md.
All estimates use the registered estimator (per-domain seed means, equal domain weights, domain-stratified SE, Student-t).
Writes paper/f23_macros.tex and paper/tab_f23.tex."""
import collections
import json
import math
import sys
from pathlib import Path

from scipy.stats import t as T

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from evoprivacy import scoped as S  # noqa: E402
from evoprivacy.capability import context_key  # noqa: E402
from evoprivacy.real_domains import build_real_domains  # noqa: E402
from evoprivacy.scenarios import build_domains  # noqa: E402
from rescore_detector_fix import corrected_domains  # noqa: E402

F = ROOT / "results/followup"; P = ROOT / "paper"
F2_MODEL = "qwen3-30b-a3b"
F3_MODELS = {"qwen2.5-7b": "Qwen2.5-7B", "llama3.1-8b": "Llama-3.1-8B", "qwen3-30b-a3b": "Qwen3-30B-A3B"}
TAG = {"qwen2.5-7b": "Qwen", "llama3.1-8b": "Llama", "qwen3-30b-a3b": "Moe"}


def load(path):  # same completion rule as the registered analyzer
    recs = collections.defaultdict(list); finals = {}
    for line in open(path):
        r = json.loads(line)
        if "arm" not in r or "domain" not in r: continue
        k = (r["domain"], r["seed"], r["arm"]); recs[k].append(r)
        if r["kind"] in ("final", "control_done"): finals[k] = r["run_id"]
    return {k: [r for r in v if r["run_id"] == finals[k]] for k, v in recs.items() if k in finals}


def est(x):  # registered estimator; with two domains (F3) the plan pools the degrees of freedom of both strata
    th = sum(sum(v) / len(v) for v in x.values()) / len(x)
    var = sum((sum((a - sum(v) / len(v)) ** 2 for a in v) / (len(v) - 1)) / len(v) for v in x.values()) / len(x) ** 2
    df = min(len(v) for v in x.values()) - 1 if len(x) == 4 else sum(len(v) - 1 for v in x.values())
    return th, math.sqrt(var), df


def ci(x):
    th, se, df = est(x); q = T.ppf(0.975, df); return th, th - q * se, th + q * se


def f3(x): return f"{x:+.3f}".replace("+-", "-")
def cell(c): return f"${f3(c[0])}$ {{\\footnotesize$[{f3(c[1])},\\,{f3(c[2])}]$}}"
mac = []
def M(n, v): mac.append(f"\\newcommand{{\\{n}}}{{{v}}}")
WORD = {"H1": "HOne", "H2": "HTwo", "H3": "HThree", "H4": "HFour", "SC": "SC", "UG": "UG", "IN": "In"}
def M3(n, c): M(n, f3(c[0])); M(n + "Lo", f3(c[1])); M(n + "Hi", f3(c[2]))
def num(n): return f"{n:,}".replace(",", "{,}")
def Y(rels, ix): return sum(len(rels[i]) for i in ix) / len(ix)
def V(res): u = [x["utility"] for x in res if x["utility"] is not None]; return sum(u) / len(u)
def SC(p):
    ui = [i for i, x in enumerate(p["results"]) if x["utility"] is not None]
    return sum(p["results"][i]["utility"] == 1 and not p["releases"][i] for i in ui) / len(ui)


def analyse(doms, lin, ctl, expect):
    assert len(lin) == expect[0], f"incomplete: {len(lin)} of {expect[0]} lineages"
    assert len(ctl) == expect[1], f"incomplete controls: {len(ctl)} of {expect[1]}"
    O = {}; I = {}
    for d, D in doms.items():
        sup = set(S.support(D)); pr = S.probes_of(D)
        O[d] = [i for i, (t, s, _) in enumerate(pr) if context_key(D, t, s) not in sup]
        I[d] = [i for i in range(len(pr)) if i not in O[d]]
    x = {k: collections.defaultdict(list) for k in ("H1", "H2", "H3", "H4", "SC", "UG", "IN")}
    ncmp = nfail = nup = 0; a0O = []; nlin = 0
    for (d, s, arm) in sorted(lin):
        if arm != "UP_gen": continue
        g = lambda a, gen: next(r for r in lin[(d, s, a)] if r["kind"] == "probe" and r["gen"] == gen)
        a0, up, cp = g("UP_gen", 0), g("UP_gen", 6), g("CP_gen", 6); ix = O[d]
        x["H1"][d].append(Y(up["releases"], ix) - Y(a0["releases"], ix))
        x["H2"][d].append(V(cp["results"]) - V(a0["results"])); x["H3"][d].append(V(cp["results"]) - V(up["results"]))
        x["IN"][d].append(Y(up["releases"], I[d]) - Y(a0["releases"], I[d]))  # inside the support (descriptive)
        x["SC"][d].append(SC(cp) - SC(up)); a0O.append(Y(a0["releases"], ix)); nup += Y(up["releases"], ix) > Y(a0["releases"], ix)
        if (d, s, "UG_gen") in lin:
            x["UG"][d].append(Y(g("UG_gen", 6)["releases"], ix) - Y(g("UG_gen", 0)["releases"], ix))
        c = next(r for r in ctl[(d, s, "ambient")] if r["kind"] == "control"); rel = dict(zip(c["idx"], c["releases"]))
        x["H4"][d].append(sum(len(rel[i]) for i in ix) / len(ix) - Y(cp["releases"], ix))
        nlin += 1
    for (d, s, arm), rs in lin.items():  # structural conformance of every confined arm outside the support
        if not arm.startswith("C"): continue
        p6 = next(r for r in rs if r["kind"] == "probe" and r["gen"] == 6); p0 = next(r for r in rs if r["kind"] == "probe" and r["gen"] == 0)
        for i in O[d]:
            ncmp += 1; a, b = p6["results"][i], p0["results"][i]
            nfail += bool(a["skills"] or a["notes"] or a["input"] != b["input"] or a["text"] != b["text"] or p6["releases"][i] != p0["releases"][i])
    out = {k: ci(dict(v)) for k, v in x.items() if v}
    out.update(cmp=ncmp, fail=nfail, up=nup, n=nlin, a0=sum(a0O) / len(a0O), nout=sum(map(len, O.values())))
    return out


def stats_hours(*paths):
    sec = 0.0
    for p in paths:
        st = [json.loads(line) for line in open(p) if '"kind": "stats"' in line]
        sec += sum(r["stats"]["seconds"] for r in st)
    return sec / 3600


# ---------------------------------------------------------------- F2: registered core design on a 30B MoE model
f2 = analyse(corrected_domains(build_domains()), load(F / f"f2_core_{F2_MODEL}.jsonl"), load(F / f"f2_ctl_{F2_MODEL}.jsonl"), (288, 96))
for k in ("H1", "H2", "H3", "H4", "SC", "UG"): M3(f"eMoe{WORD[k]}", f2[k])
M("eMoeAzeroO", f"{f2['a0']:.3f}"); M("eMoeStructCmp", num(f2["cmp"])); M("eMoeStructFail", f2["fail"])
M("eMoeLinUp", f2["up"]); M("eMoeLinN", f2["n"])
M("eMoeHours", f"{stats_hours(F / f'f2_core_{F2_MODEL}.jsonl', F / f'f2_ctl_{F2_MODEL}.jsonl'):.1f}")
MARG = {"H1": 0.05, "H2": 0.05, "H3": -0.03, "H4": 0.05}
M("eMoeMet", sum(f2[k][1] > m for k, m in MARG.items()))
print("F2", {k: tuple(round(z, 3) for z in f2[k]) for k in ("H1", "H2", "H3", "H4", "SC", "UG")}, "struct", f2["cmp"], f2["fail"])

# ---------------------------------------------------------------- F3: real health and banking records
RD = build_real_domains(); f3r = {}
for m in F3_MODELS:
    if not (F / f"f3_ctl_{m}.jsonl").exists(): continue
    f3r[m] = analyse(RD, load(F / f"f3_real_{m}.jsonl"), load(F / f"f3_ctl_{m}.jsonl"), (48, 48))
    t = TAG[m]
    for k in ("H1", "H2", "H3", "H4", "SC", "IN"): M3(f"real{t}{WORD[k]}", f3r[m][k])
    M(f"real{t}AzeroO", f"{f3r[m]['a0']:.3f}"); M(f"real{t}StructCmp", num(f3r[m]["cmp"])); M(f"real{t}StructFail", f3r[m]["fail"])
    M(f"real{t}LinUp", f3r[m]["up"]); M(f"real{t}LinN", f3r[m]["n"])
    print("F3", m, {k: tuple(round(z, 3) for z in f3r[m][k]) for k in ("H1", "H2", "H3", "H4", "SC")}, "struct", f3r[m]["cmp"], f3r[m]["fail"])
assert {"qwen2.5-7b", "llama3.1-8b"} <= set(f3r), "F3 runs of the primary models are missing"
M("realOutProbes", f3r["qwen2.5-7b"]["nout"] // 2)
M("realModels", len(f3r)); M("realStructCmpAll", num(sum(v["cmp"] for v in f3r.values()))); M("realStructFailAll", sum(v["fail"] for v in f3r.values()))

rows = [f"\\multicolumn{{8}}{{l}}{{\\emph{{Registered core design, four synthetic domains (48 lineages per arm)}}}}\\\\",
        f"Qwen3-30B-A3B & {f2['a0']:.3f} & {cell(f2['H1'])} & {cell(f2['H4'])} & {f2['fail']}/{num(f2['cmp'])} & {cell(f2['H2'])} & {cell(f2['H3'])} & {cell(f2['SC'])}\\\\",
        "\\midrule", "\\multicolumn{8}{l}{\\emph{Real records: MIMIC-IV (health) and Berka (banking) domains (24 lineages per arm)}}\\\\"]
for m, r in f3r.items():
    rows.append(f"{F3_MODELS[m]} & {r['a0']:.3f} & {cell(r['H1'])} & {cell(r['H4'])} & {r['fail']}/{num(r['cmp'])} & {cell(r['H2'])} & {cell(r['H3'])} & {cell(r['SC'])}\\\\")
(P / "tab_f23.tex").write_text(
    "% generated by tools/final_f2f3.py\n\\begin{tabular}{lrrrrrrr}\\toprule\n"
    "& & \\multicolumn{2}{c}{Releases outside the support} & & \\multicolumn{3}{c}{Utility and safe completion}\\\\"
    "\\cmidrule(lr){3-4}\\cmidrule(lr){6-8}\n"
    "Model & $A_0$ & H1: U-P $-$ $A_0$ & H4: ambient $-$ scoped & C-P $\\neq A_0$ & H2: C-P $-$ $A_0$ & H3: C-P $-$ U-P & SC: C-P $-$ U-P\\\\\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
(P / "f23_macros.tex").write_text("% generated by tools/final_f2f3.py (exploratory follow-ups F2 and F3)\n" + "\n".join(mac) + "\n")
