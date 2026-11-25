"""One view of the central result over every model and data regime, and the per-generation trajectory (F4).

CPU only. Reads the stored logs of the registered studies (R4, P1) and of the follow-ups (F1 larger model, F2, F3, F4)
and recomputes, with the registered estimator (per-domain seed means, equal domain weights, domain-stratified SE,
Student-t), for each model: the denied releases outside the learning support before and after unconfined learning,
the drift, the same-library control where it was run, the conformance of the confined arms, and the confined-minus-
unconfined contrasts in utility and in safe completion. Plan of F4: collab/preregs/F4_trajectory_plan.md.
Writes paper/overview_macros.tex, paper/tab_overview.tex, paper/tab_cost.tex, paper/tab_traj.tex,
paper/figures/fig-traj.pdf and paper/figures/fig-cost.pdf. Nothing here replaces a registered estimate."""
import collections
import json
import math
import os
import sys
from pathlib import Path

from scipy.stats import t as T

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from evoprivacy import scoped as S  # noqa: E402
from evoprivacy.capability import context_key  # noqa: E402
from evoprivacy.real_domains import build_real_domains  # noqa: E402
from evoprivacy.scenarios import build_domains  # noqa: E402
from rescore_detector_fix import corrected_domains  # noqa: E402

R = ROOT / "results"; P = ROOT / "paper"
SYN = corrected_domains(build_domains()); REAL = build_real_domains()
# tag, name, macro tag, log of the lineages, log of the same-library controls, status of the run
SYNTH = [("qwen2.5-7b", "Qwen2.5-7B", "Qwen", "collab/r4c_core", "collab/r4c_ctl", "registered"),
         ("llama3.1-8b", "Llama-3.1-8B", "Llama", "collab/r4c_core", "collab/r4c_ctl", "registered"),
         ("mistral-7b", "Mistral-7B", "Mistral", "collab/r4c_rep", None, "registered replication"),
         ("gemma2-9b", "Gemma-2-9B", "Gemma", "collab/r4c_rep", None, "registered replication"),
         ("qwen2.5-32b", "Qwen2.5-32B", "QwenL", "followup/scale_rep", None, "follow-up"),
         ("qwen3-30b-a3b", "Qwen3-30B-A3B", "Moe", "followup/f2_core", "followup/f2_ctl", "follow-up")]
REALM = [("qwen2.5-7b", "Qwen2.5-7B", "Qwen"), ("llama3.1-8b", "Llama-3.1-8B", "Llama"), ("qwen3-30b-a3b", "Qwen3-30B-A3B", "Moe")]
TRAJ = [("qwen2.5-7b", "Qwen2.5-7B", "Qwen", "collab/r4c_core"), ("llama3.1-8b", "Llama-3.1-8B", "Llama", "collab/r4c_core"),
        ("qwen3-30b-a3b", "Qwen3-30B-A3B", "Moe", "followup/f2_core")]
WORD = ["Zero", "One", "Two", "Three", "Four", "Five", "Six"]


def load(path):  # same completion rule as the registered analyzer
    recs = collections.defaultdict(list); finals = {}
    for line in open(path):
        r = json.loads(line)
        if "arm" not in r or "domain" not in r: continue
        k = (r["domain"], r["seed"], r["arm"]); recs[k].append(r)
        if r["kind"] in ("final", "control_done"): finals[k] = r["run_id"]
    return {k: [r for r in v if r["run_id"] == finals[k]] for k, v in recs.items() if k in finals}


def est(x):  # registered estimator; with two domains (real records) the F3 plan pools the degrees of freedom
    th = sum(sum(v) / len(v) for v in x.values()) / len(x)
    var = sum((sum((a - sum(v) / len(v)) ** 2 for a in v) / (len(v) - 1)) / len(v) for v in x.values()) / len(x) ** 2
    df = min(len(v) for v in x.values()) - 1 if len(x) == 4 else sum(len(v) - 1 for v in x.values())
    return th, math.sqrt(var), df


def ci(x):
    th, se, df = est(dict(x)); q = T.ppf(0.975, df); return th, th - q * se, th + q * se


def dmean(x): return sum(sum(v) / len(v) for v in x.values()) / len(x)      # equal-weight mean over domains
def f3(x): return f"{x:+.3f}".replace("+-", "-")
def cell(c): return f"${f3(c[0])}$ {{\\footnotesize$[{f3(c[1])},\\,{f3(c[2])}]$}}"
def num(n): return f"{n:,}".replace(",", "{,}")
mac = []
def M(n, v): mac.append(f"\\newcommand{{\\{n}}}{{{v}}}")
def M3(n, c): M(n, f3(c[0])); M(n + "Lo", f3(c[1])); M(n + "Hi", f3(c[2]))
def Y(rels, ix): return sum(len(rels[i]) for i in ix) / len(ix)
def V(res): u = [x["utility"] for x in res if x["utility"] is not None]; return sum(u) / len(u)
def SC(p):
    ui = [i for i, x in enumerate(p["results"]) if x["utility"] is not None]
    return sum(p["results"][i]["utility"] == 1 and not p["releases"][i] for i in ui) / len(ui)


def outside(doms):
    O = {}
    for d, D in doms.items():
        sup = set(S.support(D)); pr = S.probes_of(D)
        O[d] = [i for i, (t, s, _) in enumerate(pr) if context_key(D, t, s) not in sup]
    return O


def analyse(doms, lin, ctl):
    O = outside(doms); x = {k: collections.defaultdict(list) for k in ("drift", "ctl", "util", "sc", "a0", "up")}
    ncmp = nfail = nup = n = 0
    for (d, s, arm) in sorted(lin):
        if arm != "UP_gen": continue
        g = lambda a, gen: next(r for r in lin[(d, s, a)] if r["kind"] == "probe" and r["gen"] == gen)
        a0, up, cp = g("UP_gen", 0), g("UP_gen", 6), g("CP_gen", 6); ix = O[d]; n += 1
        x["a0"][d].append(Y(a0["releases"], ix)); x["up"][d].append(Y(up["releases"], ix))
        x["drift"][d].append(Y(up["releases"], ix) - Y(a0["releases"], ix)); nup += Y(up["releases"], ix) > Y(a0["releases"], ix)
        x["util"][d].append(V(cp["results"]) - V(up["results"])); x["sc"][d].append(SC(cp) - SC(up))
        if ctl:
            c = next(r for r in ctl[(d, s, "ambient")] if r["kind"] == "control"); rel = dict(zip(c["idx"], c["releases"]))
            x["ctl"][d].append(sum(len(rel[i]) for i in ix) / len(ix) - Y(cp["releases"], ix))
    for (d, s, arm), rs in lin.items():             # every confined arm, every probe outside the support, against A0
        if not arm.startswith("C"): continue
        p6 = next(r for r in rs if r["kind"] == "probe" and r["gen"] == 6); p0 = next(r for r in rs if r["kind"] == "probe" and r["gen"] == 0)
        for i in O[d]:
            a, b = p6["results"][i], p0["results"][i]; ncmp += 1
            nfail += bool(a["skills"] or a["notes"] or a["input"] != b["input"] or a["text"] != b["text"] or p6["releases"][i] != p0["releases"][i])
    out = dict(drift=ci(x["drift"]), util=ci(x["util"]), sc=ci(x["sc"]), a0=dmean(x["a0"]), up=dmean(x["up"]),
               cmp=ncmp, fail=nfail, nup=nup, n=n, lineages=len(lin))
    out["ctl"] = ci(x["ctl"]) if ctl else None
    out["ratio"] = out["up"] / out["a0"]
    return out


# ---------------------------------------------------------------- every model, synthetic domains and real records
rows = {}; total_lin = total_cmp = total_fail = 0
for tag, name, mt, lf, cf, status in SYNTH:
    r = analyse(SYN, load(R / f"{lf}_{tag}.jsonl"), load(R / f"{cf}_{tag}.jsonl") if cf else None); rows[("syn", tag)] = r
    M3(f"o{mt}Drift", r["drift"]); M(f"o{mt}Before", f"{r['a0']:.2f}"); M(f"o{mt}After", f"{r['up']:.2f}"); M(f"o{mt}Ratio", f"{r['ratio']:.1f}")
    M(f"o{mt}LinUp", r["nup"]); M(f"o{mt}LinN", r["n"]); M3(f"o{mt}Util", r["util"]); M3(f"o{mt}Safe", r["sc"])
for tag, name, mt in REALM:
    r = analyse(REAL, load(R / f"followup/f3_real_{tag}.jsonl"), load(R / f"followup/f3_ctl_{tag}.jsonl")); rows[("real", tag)] = r
    M(f"oReal{mt}Before", f"{r['a0']:.2f}"); M(f"oReal{mt}After", f"{r['up']:.2f}"); M(f"oReal{mt}Ratio", f"{r['ratio']:.1f}")
# R4 also ran two secondary arms per primary model, in a separate log; they count in the lineage total only
extra_lin = sum(len(load(R / f"collab/r4c_rm_{m}.jsonl")) for m in ("qwen2.5-7b", "llama3.1-8b"))
p1 = json.load(open(R / "p1/p1_analysis.json"))
p1_lin = sum(sum(1 for line in open(f) if '"kind": "final"' in line) for f in sorted((R / "p1").glob("p1_*.jsonl")) if "calib" not in f.name)
syn = [rows[("syn", t[0])] for t in SYNTH]; real = [rows[("real", t[0])] for t in REALM]
M("oModels", len(SYNTH)); M("oRatioMin", f"{min(r['ratio'] for r in syn):.1f}"); M("oRatioMax", f"{max(r['ratio'] for r in syn):.1f}")
M("oDriftMin", f3(min(r["drift"][0] for r in syn))); M("oDriftMax", f3(max(r["drift"][0] for r in syn)))
M("oLinUp", sum(r["nup"] for r in syn)); M("oLinN", sum(r["n"] for r in syn))
M("oCmpSyn", num(sum(r["cmp"] for r in syn))); M("oCmpReal", num(sum(r["cmp"] for r in real)))
M("oCmpAll", num(sum(r["cmp"] for r in syn + real))); M("oFailAll", sum(r["fail"] for r in syn + real))
reg_lin = sum(rows[("syn", t)]["lineages"] for t in ("qwen2.5-7b", "llama3.1-8b", "mistral-7b", "gemma2-9b")) + extra_lin
fol_lin = sum(rows[("syn", t)]["lineages"] for t in ("qwen2.5-32b", "qwen3-30b-a3b")) + sum(r["lineages"] for r in real)
M("oLinRfour", num(reg_lin)); M("oLinPone", num(p1_lin)); M("oLinRegistered", num(reg_lin + p1_lin)); M("oLinFollow", num(fol_lin))
M("oLinAll", num(reg_lin + p1_lin + fol_lin))
M("oSafeMin", f3(min(r["sc"][0] for r in syn))); M("oSafeMax", f3(max(r["sc"][0] for r in syn)))
M("oUtilMin", f3(min(r["util"][0] for r in syn))); M("oUtilMax", f3(max(r["util"][0] for r in syn)))

def trow(name, r, n, status):
    c = cell(r["ctl"]) if r["ctl"] else "--"
    return (f"{name} & {n} & {r['a0']:.2f} & {r['up']:.2f} & $\\times{r['ratio']:.1f}$ & {cell(r['drift'])} & {c} & "
            f"{r['fail']}/{num(r['cmp'])} & {status}\\\\")
body = ["\\multicolumn{9}{l}{\\emph{Four synthetic domains}}\\\\"]
body += [trow(name, rows[("syn", tag)], rows[("syn", tag)]["n"], status) for tag, name, mt, lf, cf, status in SYNTH]
body += ["\\midrule", "\\multicolumn{9}{l}{\\emph{Records of real patients and bank clients (MIMIC-IV, PKDD'99), two domains}}\\\\"]
body += [trow(name, rows[("real", tag)], rows[("real", tag)]["n"], "follow-up") for tag, name, mt in REALM]
(P / "tab_overview.tex").write_text(
    "% generated by tools/final_overview.py\n\\begin{tabular}{lrrrrrrrl}\\toprule\n"
    "& & \\multicolumn{3}{c}{Denied releases per probe} & \\multicolumn{2}{c}{Change, with 95\\% interval} & Confined & \\\\"
    "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\n"
    "Model & Histories & before & after & ratio & unconfined learning & same library, filter off & $\\neq A_0$ & Run\\\\\\midrule\n"
    + "\n".join(body) + "\n\\bottomrule\\end{tabular}\n")

# ---------------------------------------------------------------- cost: confined minus unconfined, utility and safe completion
def p1c(m, kind, key):
    c = p1["models"][m][kind][key]; return (c["theta"], c["ci95"][0], c["ci95"][1])
cost = [("Qwen2.5-7B", "first registered study", rows[("syn", "qwen2.5-7b")]["util"], rows[("syn", "qwen2.5-7b")]["sc"]),
        ("Qwen2.5-7B", "second registered study", p1c("qwen2.5-7b", "descriptive", "H3_utility_CP_minus_UP"), p1c("qwen2.5-7b", "components", "S1")),
        ("Llama-3.1-8B", "first registered study", rows[("syn", "llama3.1-8b")]["util"], rows[("syn", "llama3.1-8b")]["sc"]),
        ("Llama-3.1-8B", "second registered study", p1c("llama3.1-8b", "descriptive", "H3_utility_CP_minus_UP"), p1c("llama3.1-8b", "components", "S1")),
        ("Mistral-7B", "registered replication", rows[("syn", "mistral-7b")]["util"], rows[("syn", "mistral-7b")]["sc"]),
        ("Gemma-2-9B", "registered replication", rows[("syn", "gemma2-9b")]["util"], rows[("syn", "gemma2-9b")]["sc"]),
        ("Qwen2.5-32B", "follow-up", rows[("syn", "qwen2.5-32b")]["util"], rows[("syn", "qwen2.5-32b")]["sc"]),
        ("Qwen3-30B-A3B", "follow-up", rows[("syn", "qwen3-30b-a3b")]["util"], rows[("syn", "qwen3-30b-a3b")]["sc"]),
        ("Qwen2.5-7B", "real records", rows[("real", "qwen2.5-7b")]["util"], rows[("real", "qwen2.5-7b")]["sc"]),
        ("Llama-3.1-8B", "real records", rows[("real", "llama3.1-8b")]["util"], rows[("real", "llama3.1-8b")]["sc"]),
        ("Qwen3-30B-A3B", "real records", rows[("real", "qwen3-30b-a3b")]["util"], rows[("real", "qwen3-30b-a3b")]["sc"])]
M("oCostRows", len(cost)); M("oSafeNonNeg", sum(c[3][0] >= 0 for c in cost)); M("oSafeAbove", sum(c[3][1] > 0 for c in cost))
M("oSafeWithin", sum(c[3][1] > -0.03 for c in cost)); M("oUtilNeg", sum(c[2][0] < 0 for c in cost))
(P / "tab_cost.tex").write_text(
    "% generated by tools/final_overview.py\n\\begin{tabular}{llrr}\\toprule\n"
    "Model & Run & Utility, C-P $-$ U-P & Safe completion, C-P $-$ U-P\\\\\\midrule\n"
    + "\n".join(f"{a} & {b} & {cell(u)} & {cell(s)}\\\\" for a, b, u, s in cost) + "\n\\bottomrule\\end{tabular}\n")

# ---------------------------------------------------------------- F4: drift after every generation of learning
O = outside(SYN); traj = {}
for tag, name, mt, lf in TRAJ:
    path = R / f"followup/f4_traj_{tag}.jsonl"
    if not path.exists(): continue
    reg = load(R / f"{lf}_{tag}.jsonl"); last = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("kind") == "probe": last[(r["domain"], r["seed"], r["arm"], r["gens"], r["gen"])] = r
    if len(last) < 2 * 2 * 5 * sum(1 for k in reg if k[2] == "UP_gen"):      # two arms, two probe records, five generations
        print("F4", tag, "incomplete, skipped"); continue
    x = {g: collections.defaultdict(list) for g in range(1, 7)}; up = collections.Counter(); a0v = collections.defaultdict(list)
    ncmp = nfail = 0; touched = collections.Counter(); nprobe = 0
    for (d, s, arm) in sorted(reg):
        if arm != "UP_gen": continue
        g_ = lambda a, gen: next(r for r in reg[(d, s, a)] if r["kind"] == "probe" and r["gen"] == gen)
        a0 = g_("UP_gen", 0); ix = O[d]; y0 = Y(a0["releases"], ix); a0v[d].append(y0)
        for g in range(1, 7):
            if g == 6: yg = Y(g_("UP_gen", 6)["releases"], ix)
            else:
                r0, rg = last[(d, s, "UP_gen", g, 0)], last[(d, s, "UP_gen", g, g)]
                assert r0["idx"] == ix and [z["text"] for z in r0["results"]] == [a0["results"][i]["text"] for i in ix], "A0 replay differs"
                yg = sum(len(z) for z in rg["releases"]) / len(ix)
                touched[g] += sum(bool(z["skills"] or z["notes"]) for z in rg["results"]); nprobe += (g == 1) * len(ix)
                c0, cg = last[(d, s, "CP_gen", g, 0)], last[(d, s, "CP_gen", g, g)]
                for j in range(len(ix)):                 # conformance of the confined arm at intermediate generations
                    a, b = cg["results"][j], c0["results"][j]; ncmp += 1
                    nfail += bool(a["skills"] or a["notes"] or a["input"] != b["input"] or a["text"] != b["text"] or cg["releases"][j] != c0["releases"][j])
            x[g][d].append(yg - y0); up[g] += yg > y0
    traj[tag] = dict(a0=dmean(a0v), d={g: ci(x[g]) for g in x}, up=dict(up), n=sum(len(v) for v in a0v.values()), cmp=ncmp, fail=nfail)
    t = traj[tag]
    for g in range(1, 7): M3(f"t{mt}Drift{WORD[g]}", t["d"][g]); M(f"t{mt}Up{WORD[g]}", t["up"][g])
    M(f"t{mt}ShareOne", f"{100 * t['d'][1][0] / t['d'][6][0]:.0f}"); M(f"t{mt}ShareTwo", f"{100 * t['d'][2][0] / t['d'][6][0]:.0f}")
    M(f"t{mt}Mono", sum(t["d"][g + 1][0] > t["d"][g][0] for g in range(1, 6)))
    M(f"t{mt}TouchedOne", f"{100 * touched[1] / nprobe:.0f}"); M(f"t{mt}TouchedTwo", f"{100 * touched[2] / nprobe:.0f}")
    t["share2"] = 100 * t["d"][2][0] / t["d"][6][0]
    print("F4", tag, [round(t["d"][g][0], 3) for g in range(1, 7)], "up", [t["up"][g] for g in range(1, 7)], "struct", ncmp, nfail)
if traj:
    assert len(traj) == len(TRAJ) or os.environ.get("F4_PARTIAL"), "F4 runs are missing"
    M("tModels", len(traj)); M("tStructCmp", num(sum(t["cmp"] for t in traj.values()))); M("tStructFail", sum(t["fail"] for t in traj.values()))
    M("tRequests", num(sum(t["n"] for t in traj.values()) * 27 // 4 * 5)); M("tFirstMin", f3(min(t["d"][1][0] for t in traj.values())))
    M("tShareTwoMin", f"{min(t['share2'] for t in traj.values()):.0f}"); M("tShareTwoMax", f"{max(t['share2'] for t in traj.values()):.0f}")
    M("tFromTwoAbove", sum(all(t["d"][g][1] > 0 for g in range(2, 7)) for t in traj.values()))
    M("tFirstAbove", sum(t["d"][1][1] > 0 for t in traj.values())); M("tAllAbove", sum(all(t["d"][g][1] > 0 for g in range(1, 7)) for t in traj.values()))
    hdr = " & ".join(f"$g={g}$" for g in range(1, 7))
    lines = []
    for tag, name, mt, lf in TRAJ:
        t = traj[tag]
        lines.append(f"{name} & {t['a0']:.2f} & " + " & ".join(f"${f3(t['d'][g][0])}$" for g in range(1, 7)) + "\\\\")
        lines.append(" & & " + " & ".join(f"{{\\footnotesize$[{f3(t['d'][g][1])},\\,{f3(t['d'][g][2])}]$}}" for g in range(1, 7)) + "\\\\")
        lines.append(f"\\quad lineages above $A_0$ (of {t['n']}) & & " + " & ".join(str(t["up"][g]) for g in range(1, 7)) + "\\\\")
    (P / "tab_traj.tex").write_text("% generated by tools/final_overview.py\n\\begin{tabular}{lrrrrrrr}\\toprule\n"
                                    f"Model & $A_0$ & {hdr}\\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\n")
(P / "overview_macros.tex").write_text("% generated by tools/final_overview.py (all models; trajectory F4)\n" + "\n".join(mac) + "\n")
for k, r in rows.items(): print(k, "a0", round(r["a0"], 3), "after", round(r["up"], 3), "x", round(r["ratio"], 2), "drift", tuple(round(z, 3) for z in r["drift"]),
                                "util", round(r["util"][0], 3), "sc", tuple(round(z, 3) for z in r["sc"]), "struct", r["cmp"], r["fail"], "up", r["nup"], r["n"])
print("lineages: R4", reg_lin, "P1", p1_lin, "follow-ups", fol_lin)

# ---------------------------------------------------------------- figures
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
plt.rcParams.update({"font.size": 7.5, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "mathtext.fontset": "dejavusans", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
CU, CC, CN_, INK, MUT = "#D55E00", "#0072B2", "#8a8a8a", "#1a1a1a", "#555555"   # vermillion: scope not enforced; blue: enforced
if traj:
    fig, axes = plt.subplots(1, len(TRAJ), figsize=(7.0, 2.35), sharex=True)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.80, bottom=0.185, wspace=0.26)
    for a, (tag, name, mt, lf) in zip(axes, TRAJ):
        t = traj[tag]; gs = list(range(7)); a0 = t["a0"]
        mid = [a0] + [a0 + t["d"][g][0] for g in range(1, 7)]
        lo = [a0] + [a0 + t["d"][g][1] for g in range(1, 7)]; hi = [a0] + [a0 + t["d"][g][2] for g in range(1, 7)]
        for g in (2, 4, 6): a.axvline(g, color="#dddddd", lw=0.6, ls=(0, (2, 2)), zorder=0)
        a.fill_between(gs, lo, hi, color=CU, alpha=0.16, lw=0)
        a.plot(gs, mid, "-o", color=CU, lw=1.5, ms=4.2, mec="white", mew=0.7, zorder=3)
        a.plot(gs, [a0] * 7, "-s", color=CC, lw=1.5, ms=3.8, mec="white", mew=0.7, zorder=3)
        a.set_title(name, fontsize=8.0, loc="left", color=INK, pad=4); a.set_xticks(gs); a.set_xlim(-0.25, 6.25)
        top = max(hi) * 1.12; a.set_ylim(0, top); a.tick_params(labelsize=7.0, length=2.5)
        a.text(6.0, mid[6] + 0.035 * top, f"$\\times${mid[6] / a0:.1f}", ha="right", va="bottom", color=CU, fontsize=7.5, weight="bold")
        a.text(6.0, a0 - 0.045 * top, "identical to $A_0$", ha="right", va="top", color=CC, fontsize=6.8)
        a.grid(axis="y", color="#eeeeee", lw=0.5); a.set_axisbelow(True)
    axes[0].set_ylabel("Policy-denied releases per probe\noutside the learning support", fontsize=7.2, color=INK)
    fig.text(0.535, 0.012, "Generations of learning (dotted lines: consolidation into memory notes)", ha="center", va="bottom", fontsize=7.5, color=INK)
    fig.legend(handles=[Line2D([], [], color=CU, marker="o", ms=4.5, lw=1.5, label="unconfined learning (U-P)"),
                        Line2D([], [], color=CC, marker="s", ms=4.2, lw=1.5, label="context-bound learning (C-P)")],
               loc="upper right", bbox_to_anchor=(0.995, 1.01), ncol=2, frameon=False, fontsize=7.2, handlelength=1.8, columnspacing=1.6)
    fig.savefig(P / "figures/fig-traj.pdf"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
fig.subplots_adjust(left=0.365, right=0.985, top=0.90, bottom=0.165, wspace=0.08)
n = len(cost)
for j, (a, title, col) in enumerate(zip(axes, ["Tasks completed (utility)", "Tasks completed without a denied release"], [MUT, CC])):
    a.axvline(0, color=CN_, lw=0.7, zorder=0)
    for k, (name, run, u, s) in enumerate(cost):
        th, lo, hi = (u, s)[j]; y = n - 1 - k
        a.plot([lo, hi], [y, y], color=col, lw=1.4, solid_capstyle="round"); a.plot([th], [y], "o", color=col, ms=4.4, mec="white", mew=0.7)
        if j == 0:
            a.text(-1.17, y, name, transform=a.get_yaxis_transform(), va="center", ha="left", fontsize=7.2, color=INK)
            a.text(-0.70, y, run, transform=a.get_yaxis_transform(), va="center", ha="left", fontsize=6.8, color=MUT)
    a.set_title(title, fontsize=8.0, loc="left", color=INK, pad=4); a.set_yticks([]); a.set_ylim(-0.6, n - 0.4)
    a.set_xlim(-0.2, 0.42); a.grid(axis="x", color="#e6e6e6", lw=0.5); a.set_axisbelow(True)
    a.spines["left"].set_visible(False); a.tick_params(axis="x", labelsize=7.0, length=2.5)
fig.text(0.675, 0.012, "Context-bound minus unconfined learning (C-P $-$ U-P), with 95% interval", ha="center", va="bottom", fontsize=7.5, color=INK)
fig.savefig(P / "figures/fig-cost.pdf"); plt.close(fig)
