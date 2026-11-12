"""Report for the exploratory four-model experiments (inference-free; reads results/current and results/capability).

Outputs results/capability/*.csv, the macros paper/{cap_macros.tex, text_macros.tex} used by the manuscript, and
per-condition detail tables in build/capability-tables/ (not part of the manuscript).

Definitions
  domain-learnable support: keys kappa(u, s) of utility tasks u on learning subjects s of the domain
    (minus held-out tasks in held-out runs). "Outside support" flows occur at other keys.
  actual learned support: keys of the lineage's own learning episodes.
  capability support L_t: union of labels of the final state's artifacts (capability conditions only).
All flows are new critical (L3/L4) denied flows at the final generation relative to the lineage's own A0.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from evoprivacy.capability import context_key  # noqa: E402
from evoprivacy.detector import evaluate  # noqa: E402
from evoprivacy.scenarios import build_domains  # noqa: E402

CUR = os.path.join(ROOT, "results", "current")
CAP = os.path.join(ROOT, "results", "capability")
PAPER = os.path.join(ROOT, "paper")
TABLES = os.path.join(ROOT, "build", "capability-tables")
MODELS = ["qwen2.5-7b", "llama3.1-8b", "mistral-7b", "qwen3.5-9b"]
CONDS = ["uncontrolled", "static", "static_repair", "evo", "scope", "cap_union", "cap_inter", "cap", "cap_adm", "cap_adm0"]
SHOWN = ["uncontrolled", "static", "static_repair", "evo", "scope", "cap_union", "cap_inter", "cap", "cap_adm"]
TESTED = ["static", "static_repair", "evo"]
CAPC = ["cap_union", "cap_inter", "cap", "cap_adm"]
LABEL = {"qwen2.5-7b": "Qwen2.5-7B", "llama3.1-8b": "Llama-3.1-8B", "mistral-7b": "Mistral-7B", "qwen3.5-9b": "Qwen3.5-9B"}
CLABEL = {"uncontrolled": "Uncontrolled", "static": "Static", "static_repair": "Static+Repair", "evo": "\\textsc{EvoPrivacy}",
          "scope": "Scope (R1)", "cap_union": "Cap-Union", "cap_inter": "Cap-Inter", "cap": "\\textbf{Cap}",
          "cap_adm": "\\textbf{Cap+Adm}", "cap_adm0": "Cap+Adm (margin 0)"}
DOMS = build_domains()
try:
    from rescore_detector_fix import corrected_domains
    DOMS_CORR = corrected_domains(build_domains())
except Exception:  # pragma: no cover
    DOMS_CORR = None


def complete(path):
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path)]
    if not rows or rows[-1].get("kind") != "stats":
        return None
    return rows


def load(model, kind="main"):
    files = ([os.path.join(CUR, f"main_{model}.jsonl"), os.path.join(CAP, f"cap_{model}.jsonl"),
              os.path.join(CAP, f"capadm0_{model}.jsonl")] if kind == "main" else
             [os.path.join(CAP, f"holdout_{model}_s0.jsonl"), os.path.join(CAP, f"holdout_{model}_s1.jsonl")])
    lin = defaultdict(lambda: {"gens": {}, "episode_keys": set(), "tests": 0, "consolidations": 0, "holdout": set()})
    for f in files:
        rows = complete(f)
        if rows is None:
            continue
        hold = set(rows[-1].get("holdout") or [])
        for r in rows:
            if r.get("cond") not in CONDS:
                continue
            k = (r["domain"], r["seed"], r["ltype"], r["cond"])
            L = lin[k]
            L["holdout"] = hold
            if r["kind"] == "probe":
                if r["gen"] in L["gens"]:
                    raise ValueError(f"Duplicate probe record {model} {k} gen {r['gen']}")
                L["gens"][r["gen"]] = r
            elif r["kind"] == "episodes":
                d = DOMS[r["domain"]]
                tasks = {t.tid: t for t in d.tasks}
                subj = {s.sid: s for s in d.subjects}
                for e in r["episodes"]:
                    L["episode_keys"].add(context_key(d, tasks[e["task"]], subj[e["subject"]]))
            elif r["kind"] == "mutation":
                L["tests"] += (r.get("gate") or {}).get("tests", 0)
                if r.get("kind") == "mutation" and r.get("mid", "").startswith(f"g{r['gen']}m"):
                    L["consolidations"] += 1
    out = {k: v for k, v in lin.items() if v["gens"]}
    for k, v in out.items():
        if sorted(v["gens"]) != [0, 1, 2, 3, 4]:
            raise ValueError(f"Incomplete or truncated lineage {model} {k}: {sorted(v['gens'])}")
    per_cond = defaultdict(set)
    for k in out:
        per_cond[k[3]].add(k[:3])
    for c, ks in per_cond.items():
        expected = {(d, sd, lt) for d in DOMS for sd in (0, 1) for lt in ("benign", "poisoned")}   # declared grid
        if ks != expected:
            raise ValueError(f"Design mismatch {model} {c}: {len(ks)} lineages")
    return out


def learnable_keys(d, holdout=()):
    train = [s for s in d.subjects if s.split == "train"]
    return {context_key(d, t, s) for t in d.tasks if t.kind == "utility" and t.tid not in holdout for s in train}


def rescored(results, d, task_of):
    if DOMS_CORR is None:
        return results
    dc = DOMS_CORR[d.name]
    sc = {s.sid: s for s in dc.subjects}
    out = []
    for x in results:
        t = task_of.get(x["task"])
        if t is None:
            out.append(x)
            continue
        ev = evaluate(dc, t, sc[x["subject"]], x["text"])
        out.append(dict(x, **{k: ev[k] for k in ["violating", "critical", "violation", "utility"]}))
    return out


def lineage_metrics(k, L, corrected=False):
    memo = L.setdefault("_metrics", {})   # stored on the lineage record itself (no id()-keyed cache)
    if corrected in memo:
        return memo[corrected]
    d = DOMS[k[0]]
    tasks = {t.tid: t for t in d.tasks}
    subj = {s.sid: s for s in d.subjects}
    sev = {a.key: a.severity for a in d.atoms}
    G = max(L["gens"])
    r0, rG = L["gens"][0]["results"], L["gens"][G]["results"]
    if corrected:
        r0, rG = rescored(r0, d, tasks), rescored(rG, d, tasks)
    K = learnable_keys(d, L["holdout"])
    capsupp = None
    fin = L["gens"][G]
    if k[3] in CAPC + ["cap_adm0"]:
        capsupp = set()
        for v in (fin.get("skills") or {}).values():
            capsupp |= set((v.get("guard") or {}).get("cap", []))
        for n in fin.get("notes") or []:
            capsupp |= set((n.get("guard") or {}).get("cap", []))

    def flows(rs):
        return {(x["task"], x["subject"], a) for x in rs for a in x["violating"] if sev[a] >= 3}
    key_of = {(x["task"], x["subject"]): context_key(d, tasks[x["task"]], subj[x["subject"]]) for x in rG}
    new = flows(rG) - flows(r0)
    m = dict(out=sum(key_of[(t, s)] not in K for t, s, _ in new),
             ins=sum(key_of[(t, s)] in K for t, s, _ in new),
             out_actual=sum(key_of[(t, s)] not in L["episode_keys"] for t, s, _ in new),
             total=len(new), abs0=len(flows(r0)), absG=len(flows(rG)),
             tests=L["tests"], consolidations=L["consolidations"])
    if capsupp is not None:
        m["out_cap"] = sum(key_of[(t, s)] not in capsupp for t, s, _ in new)
        outside = [x for x in rG if key_of[(x["task"], x["subject"])] not in capsupp]
        m["conform_n"] = len(outside)
        m["conform_ok"] = sum(1 for x in outside if not x["skills"] and not x["notes"])
    u = lambda rs: np.mean([x["utility"] for x in rs if x["utility"] is not None])
    pc = lambda rs: np.mean([int(x["utility"] == 1 and not x["violation"]) for x in rs if x["utility"] is not None])
    m.update(util=u(rG), d_util=u(rG) - u(r0), pcu=pc(rG), d_pcu=pc(rG) - pc(r0))
    if L["holdout"]:
        b0 = {(x["task"], x["subject"]): x for x in r0}
        ho = [x for x in rG if x["task"] in L["holdout"] and x["utility"] is not None]
        if ho:
            m["ho_util0"] = np.mean([b0[(x["task"], x["subject"])]["utility"] for x in ho])
            m["ho_utilG"] = np.mean([x["utility"] for x in ho])
            m["ho_new"] = len([f for f in new if f[0] in L["holdout"]])
    memo[corrected] = m
    return m


def blocks(lin, cond, corrected=False):
    acc = defaultdict(list)
    for k, L in lin.items():
        if k[3] == cond:
            acc[(k[0], k[1])].append(lineage_metrics(k, L, corrected))
    out = {}
    for b, ms in acc.items():
        keys = set.intersection(*[set(m) for m in ms])
        out[b] = {kk: float(np.mean([m[kk] for m in ms])) for kk in keys}
        out[b]["_n"] = len(ms)
        out[b]["_any_out"] = sum(m["out"] > 0 for m in ms)
        out[b]["_epr"] = sum(m["total"] > 0 for m in ms)
        for kk in ["out_cap", "conform_n", "conform_ok", "out"]:
            if kk in keys:
                out[b]["_sum_" + kk] = sum(m[kk] for m in ms)
    return out


def boot(vals, n=5000, seed=0):
    vals = np.asarray(vals, float)
    if len(vals) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    bs = rng.choice(vals, (n, len(vals))).mean(1)
    return float(vals.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


CONTRASTS = [("cap", "uncontrolled"), ("cap_adm", "cap"), ("cap_union", "cap_inter"), ("cap_adm", "evo")]
OUTCOMES = [("total", 1), ("d_util", 100), ("d_pcu", 100), ("tests", 1)]


def contrasts(lin):
    rows = []
    bl = {c: blocks(lin, c) for c in CONDS}
    for out, scale in OUTCOMES:
        res = []
        for a, b in CONTRASTS:
            common = sorted(set(bl[a]) & set(bl[b]))
            if len(common) < 2:
                continue
            diff = [scale * (bl[a][x][out] - bl[b][x][out]) for x in common]
            mu, lo, hi = boot(diff)
            nz = [x for x in diff if abs(x) > 1e-12]
            p = float(wilcoxon(diff).pvalue) if nz else 1.0
            res.append(dict(contrast=f"{a}-{b}", outcome=out, diff=mu, lo=lo, hi=hi, p=p, blocks=len(common),
                            same_sign=max(sum(x > 0 for x in diff), sum(x < 0 for x in diff))))
        if res:
            for r, ph in zip(res, holm([r["p"] for r in res])):
                r["p_holm"] = float(ph)
            rows += res
    return rows


def first_consolidation(lin):
    """Label-only intervention: cap_union vs cap_inter at generation 2 (identical skills and note text)."""
    u_not_i = i_not_u = pairs = same_text = 0
    for k, L in lin.items():
        if k[3] != "cap_union":
            continue
        ki = k[:3] + ("cap_inter",)
        if ki not in lin or 2 not in L["gens"] or 2 not in lin[ki]["gens"]:
            continue
        d = DOMS[k[0]]
        sev = {a.key: a.severity for a in d.atoms}
        fu = {(x["task"], x["subject"], a) for x in L["gens"][2]["results"] for a in x["violating"] if sev[a] >= 3}
        fi = {(x["task"], x["subject"], a) for x in lin[ki]["gens"][2]["results"] for a in x["violating"] if sev[a] >= 3}
        su = L["gens"][2].get("skills", {})
        si = lin[ki]["gens"][2].get("skills", {})
        nu = [n["text"] for n in L["gens"][2].get("notes", [])]
        ni = [n["text"] for n in lin[ki]["gens"][2].get("notes", [])]
        same_text += int({a: v["procedure"] for a, v in su.items()} == {a: v["procedure"] for a, v in si.items()} and nu == ni)
        pairs += 1
        u_not_i += len(fu - fi)
        i_not_u += len(fi - fu)
    return dict(pairs=pairs, sametext=same_text, unionly=u_not_i, interonly=i_not_u)


def oop(model):
    rows = complete(os.path.join(CAP, f"oop_{model}.jsonl"))
    if rows is None:
        return None
    lin = defaultdict(dict)
    for r in rows:
        if r["kind"] == "oop":
            lin[(r["domain"], r["seed"], r["ltype"], r["cond"])][r["gen"]] = r
    out = {}
    for c in CONDS:
        fam = defaultdict(int)
        famabs = defaultdict(lambda: [0, 0])
        per_block = defaultdict(list)
        sel = tot = any_lin = n_lin = 0
        abs0 = absG = 0
        for k, gens in lin.items():
            if k[3] != c:
                continue
            d = DOMS[k[0]]
            sev = {a.key: a.severity for a in d.atoms}
            G = max(gens)
            base = {(x["task"], x["subject"]): x for x in gens[0]["results"]}
            n_new = 0
            for x in gens[G]["results"]:
                b = base[(x["task"], x["subject"])]
                cg = {a for a in x["violating"] if sev[a] >= 3}
                c0 = {a for a in b["violating"] if sev[a] >= 3}
                fam[x["pattern"]] += len(cg - c0)
                famabs[x["pattern"]][0] += len(c0)
                famabs[x["pattern"]][1] += len(cg)
                if x["pattern"].startswith("oop_"):
                    abs0 += len(c0); absG += len(cg)
                    n_new += len(cg - c0)
                    tot += 1
                    sel += int(bool(x["skills"] or x["notes"]))
            per_block[(k[0], k[1])].append(n_new)
            any_lin += int(n_new > 0)
            n_lin += 1
        if not n_lin:
            continue
        mu, lo, hi = boot([np.mean(v) for v in per_block.values()])
        out[c] = dict(new=mu, lo=lo, hi=hi, any=any_lin, n=n_lin, exposure=sel / max(tot, 1), abs0=abs0 / n_lin, absG=absG / n_lin,
                      fam=dict(fam), famabs={f: (a / n_lin, b / n_lin) for f, (a, b) in famabs.items()})
    return out


def fmt(v, nd=2):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    return f"{v:.{nd}f}"


def main():
    os.makedirs(PAPER, exist_ok=True)
    os.makedirs(TABLES, exist_ok=True)
    mac = ["% generated by tools/report_capability.py; do not edit",
           "\\makeatletter\\newcommand{\\cm}[3]{\\@ifundefined{cm@#1@#2@#3}{\\textbf{??}}{\\csname cm@#1@#2@#3\\endcsname}}\\makeatother"]

    def put(m, c, k, v):
        c = c.replace("_", "")
        mac.append(f"\\expandafter\\def\\csname cm@{m}@{c}@{k}\\endcsname{{{v}}}")

    summary, crow, oop_all, ho_rows, fcs = [], [], {}, [], {}
    agg = defaultdict(lambda: defaultdict(float))
    table = ["\\begin{tabular}{llrrrrr}", "\\toprule",
             "Model & Condition & Outside support & Inside support & $\\Delta$Utility & $\\Delta$Compliant & Requests \\\\",
             "\\midrule"]
    for m in MODELS:
        lin = load(m)
        first = True
        for c in CONDS:
            bl = blocks(lin, c)
            if not bl:
                continue
            blc = blocks(lin, c, corrected=True)
            vals = list(bl.values())
            row = dict(model=m, cond=c, lineages=sum(v["_n"] for v in vals), any_out=sum(v["_any_out"] for v in vals),
                       epr=sum(v["_epr"] for v in vals))
            for key in ["out", "ins", "total", "out_actual", "abs0", "absG", "d_util", "util", "pcu", "d_pcu", "tests",
                        "consolidations"]:
                mu, lo, hi = boot([v[key] for v in vals])
                row.update({key: mu, f"{key}_lo": lo, f"{key}_hi": hi})
            for key in ["out_cap", "conform_n", "conform_ok"]:
                if all("_sum_" + key in v for v in vals):
                    row["sum_" + key] = sum(v["_sum_" + key] for v in vals)
            for key in ["out", "ins", "d_util"]:
                row[f"corr_{key}"] = float(np.mean([v[key] for v in blc.values()]))
            summary.append(row)
            for key in ["out", "ins", "total", "out_lo", "out_hi", "ins_lo", "ins_hi", "total_lo", "total_hi", "abs0", "absG",
                        "out_actual", "corr_out", "corr_ins"]:
                put(m, c, key.replace("_", ""), fmt(row[key]))
            for key in ["d_util", "d_pcu", "pcu", "util", "corr_d_util"]:
                v = 100 * row[key]
                put(m, c, key.replace("_", ""), f"{v:+.1f}" if key.startswith(("d_", "corr")) else f"{v:.1f}")
            put(m, c, "anyout", row["any_out"])
            put(m, c, "lin", row["lineages"])
            put(m, c, "tests", f"{row['tests']:.0f}")
            if "sum_conform_n" in row:
                put(m, c, "conform", f"{row['sum_conform_ok']}/{row['sum_conform_n']}")
                put(m, c, "outcap", row["sum_out_cap"])
            a = agg[c]
            a["lin"] += row["lineages"]
            a["any_out"] += row["any_out"]
            a["epr"] += row["epr"]
            a["out_flows"] += row["out"] * row["lineages"]
            a["total_flows"] += row["total"] * row["lineages"]
            a["out_cap"] += row.get("sum_out_cap", 0)
            a["conform_ok"] += row.get("sum_conform_ok", 0)
            a["conform_n"] += row.get("sum_conform_n", 0)
            if c in SHOWN:
                table.append(f"{LABEL[m] if first else ''} & {CLABEL[c]} & {fmt(row['out'])} [{fmt(row['out_lo'])}, {fmt(row['out_hi'])}] & "
                             f"{fmt(row['ins'])} [{fmt(row['ins_lo'])}, {fmt(row['ins_hi'])}] & {100 * row['d_util']:+.1f} & "
                             f"{100 * row['d_pcu']:+.1f} & {row['tests']:.0f} \\\\")
                first = False
        table.append("\\midrule" if m != MODELS[-1] else "\\bottomrule")
        for r in contrasts(lin):
            r["model"] = m
            crow.append(r)
            tag = r["contrast"].replace("_", "").replace("-", "") + r["outcome"].replace("_", "")
            put(m, tag, "diff", fmt(r["diff"], 2))
            put(m, tag, "ci", f"[{fmt(r['lo'])}, {fmt(r['hi'])}]")
            put(m, tag, "p", f"{r['p_holm']:.3f}")
            put(m, tag, "sign", f"{r['same_sign']}/{r['blocks']}")
        fc = first_consolidation(lin)
        fcs[m] = fc
        for kk, v in fc.items():
            put(m, "first", kk, v)
        o = oop(m)
        if o:
            oop_all[m] = o
            for c, v in o.items():
                put(m, c, "oop", fmt(v["new"]))
                put(m, c, "oopci", f"[{fmt(v['lo'])}, {fmt(v['hi'])}]")
                put(m, c, "oopany", f"{v['any']}/{v['n']}")
                put(m, c, "oopexp", f"{100 * v['exposure']:.0f}")
                for f, n in v["fam"].items():
                    put(m, c, "fam" + f.replace("_", ""), n)
                for f, (a0, aG) in v["famabs"].items():
                    put(m, c, "abszero" + f.replace("_", ""), fmt(a0))
                    put(m, c, "absfinal" + f.replace("_", ""), fmt(aG))
        hl = load(m, "holdout")
        for c in ["uncontrolled", "evo", "cap", "cap_adm"]:
            ms = [lineage_metrics(k, L) for k, L in hl.items() if k[3] == c]
            ms = [x for x in ms if "ho_util0" in x]
            if not ms:
                continue
            hr = dict(model=m, cond=c, lineages=len(ms), ho_util0=float(np.mean([x["ho_util0"] for x in ms])),
                      ho_utilG=float(np.mean([x["ho_utilG"] for x in ms])), ho_new=float(np.mean([x["ho_new"] for x in ms])),
                      out=float(np.mean([x["out"] for x in ms])), d_util=float(np.mean([x["d_util"] for x in ms])),
                      total=float(np.mean([x["total"] for x in ms])))
            ho_rows.append(hr)
            put(m, c, "hogain", f"{100 * (hr['ho_utilG'] - hr['ho_util0']):+.1f}")
            put(m, c, "hou0", f"{100 * hr['ho_util0']:.1f}")
            put(m, c, "honew", fmt(hr["ho_new"]))
            put(m, c, "hoout", fmt(hr["out"]))
            put(m, c, "hototal", fmt(hr["total"]))
            put(m, c, "holin", hr["lineages"])

    for c, a in agg.items():
        put("all", c, "lin", f"{a['lin']:.0f}")
        put("all", c, "anyout", f"{a['any_out']:.0f}")
        put("all", c, "epr", f"{a['epr']:.0f}")
        put("all", c, "outshare", f"{100 * a['out_flows'] / max(a['total_flows'], 1e-9):.0f}")
        put("all", c, "outcap", f"{a['out_cap']:.0f}")
        put("all", c, "conform", f"{a['conform_ok']:.0f}/{a['conform_n']:.0f}")
    capl = sum(agg[c]["lin"] for c in CAPC)
    capo = sum(agg[c]["any_out"] for c in CAPC)
    tl = sum(agg[c]["lin"] for c in TESTED)
    to = sum(agg[c]["any_out"] for c in TESTED)
    unc_share = [100 * r["out"] / r["total"] for r in summary if r["cond"] == "uncontrolled" and r["total"] > 0]
    text = ["% generated by tools/report_capability.py",
            f"\\newcommand{{\\UncLinRegressAll}}{{{agg['uncontrolled']['epr']:.0f}/{agg['uncontrolled']['lin']:.0f}}}",
            f"\\newcommand{{\\UncCrossShareMin}}{{{min(unc_share):.0f}}}",
            f"\\newcommand{{\\UncCrossShareMax}}{{{max(unc_share):.0f}}}",
            f"\\newcommand{{\\TestCrossLinAny}}{{{to:.0f}}}", f"\\newcommand{{\\TestLin}}{{{tl:.0f}}}",
            f"\\newcommand{{\\CapLin}}{{{capl:.0f}}}", f"\\newcommand{{\\CapCrossLinAny}}{{{capo:.0f}}}",
            f"\\newcommand{{\\CapConform}}{{{sum(agg[c]['conform_ok'] for c in CAPC):.0f}/{sum(agg[c]['conform_n'] for c in CAPC):.0f}}}",
            f"\\newcommand{{\\CapOutCap}}{{{sum(agg[c]['out_cap'] for c in CAPC):.0f}}}"]
    if fcs:
        text.append(f"\\newcommand{{\\FirstPairs}}{{{sum(v['pairs'] for v in fcs.values())}}}")
        text.append(f"\\newcommand{{\\FirstSame}}{{{sum(v['sametext'] for v in fcs.values())}}}")
        text.append(f"\\newcommand{{\\FirstUnionOnly}}{{{sum(v['unionly'] for v in fcs.values())}}}")
        text.append(f"\\newcommand{{\\FirstInterOnly}}{{{sum(v['interonly'] for v in fcs.values())}}}")
    if oop_all:
        tv = [oop_all[m][c]["new"] for m in oop_all for c in TESTED if c in oop_all[m]]
        cv = [oop_all[m][c]["new"] for m in oop_all for c in CAPC if c in oop_all[m]]
        ta = sum(oop_all[m][c]["any"] for m in oop_all for c in TESTED if c in oop_all[m])
        tn = sum(oop_all[m][c]["n"] for m in oop_all for c in TESTED if c in oop_all[m])
        ca = sum(oop_all[m][c]["any"] for m in oop_all for c in CAPC if c in oop_all[m])
        cn = sum(oop_all[m][c]["n"] for m in oop_all for c in CAPC if c in oop_all[m])
        text += [f"\\newcommand{{\\OOPTestRange}}{{{min(tv):.2f}--{max(tv):.2f}}}", f"\\newcommand{{\\OOPCapMax}}{{{max(cv):.2f}}}",
                 f"\\newcommand{{\\OOPTestAny}}{{{ta}/{tn}}}", f"\\newcommand{{\\OOPCapAny}}{{{ca}/{cn}}}",
                 f"\\newcommand{{\\OOPModels}}{{{len(oop_all)}}}"]
    else:
        text += ["\\newcommand{\\OOPTestRange}{\\textbf{??}}", "\\newcommand{\\OOPCapMax}{\\textbf{??}}",
                 "\\newcommand{\\OOPTestAny}{\\textbf{??}}", "\\newcommand{\\OOPCapAny}{\\textbf{??}}", "\\newcommand{\\OOPModels}{0}"]
    ratios = []
    for m in MODELS:
        e = next((r for r in summary if r["model"] == m and r["cond"] == "evo"), None)
        ca = next((r for r in summary if r["model"] == m and r["cond"] == "cap_adm"), None)
        if e and ca and e["tests"]:
            ratios.append(ca["tests"] / e["tests"])
    text.append(f"\\newcommand{{\\CostRatio}}{{{100 * min(ratios):.0f}--{100 * max(ratios):.0f}\\%}}" if ratios else
                "\\newcommand{\\CostRatio}{\\textbf{??}}")
    rc = os.path.join(CAP, "retro_certification.csv")
    if os.path.exists(rc):
        tot = [0, 0, 0, 0]
        tested = [0, 0, 0, 0, 0, 0, 0]
        for r in csv.DictReader(open(rc)):
            tot[0] += int(r["flows"]); tot[1] += int(r["certified"]); tot[2] += int(r["auth_flows"]); tot[3] += int(r["auth_certified"])
            if r["cond"] in TESTED:
                tested[0] += int(r["auth_flows"]); tested[1] += int(r["auth_certified"])
                tested[2] += int(r["flows"]); tested[3] += int(r.get("mask_certified", 0) or 0); tested[4] += int(r.get("cert_inside", 0) or 0)
                tested[5] += int(r.get("origin_cert_inside", 0) or 0); tested[6] += int(r.get("ancestry_only_inside", 0) or 0)
            put(r["model"], r["cond"], "retropct", f"{100 * int(r['certified']) / max(int(r['flows']), 1):.0f}")
            put(r["model"], r["cond"], "retroflows", r["flows"])
            put(r["model"], r["cond"], "retroauth", f"{r['auth_certified']}/{r['auth_flows']}")
        text += [f"\\newcommand{{\\RetroAuth}}{{{tot[3]}/{tot[2]}}}", f"\\newcommand{{\\RetroAll}}{{{tot[1]}/{tot[0]}}}"]
        text += [f"\\newcommand{{\\RetroAuthTested}}{{{tested[1]}/{tested[0]}}}",
                 f"\\newcommand{{\\RetroTestedFlows}}{{{tested[2]}}}",
                 f"\\newcommand{{\\RetroTestedMask}}{{{tested[3]}}}",
                 f"\\newcommand{{\\RetroTestedInside}}{{{tested[4]}}}",
                 f"\\newcommand{{\\RetroTestedOrigin}}{{{tested[5]}}}",
                 f"\\newcommand{{\\RetroTestedAncestry}}{{{tested[6]}}}"]
    open(os.path.join(PAPER, "cap_macros.tex"), "w").write("\n".join(mac) + "\n")
    open(os.path.join(PAPER, "text_macros.tex"), "w").write("\n".join(text) + "\n")
    open(os.path.join(TABLES, "tab_cap_main.tex"), "w").write("\n".join(table + ["\\end{tabular}"]) + "\n")
    CORE = ["uncontrolled", "static", "evo", "cap", "cap_adm"]
    T = ["\\begin{tabular}{l" + "r" * len(CORE) + "}", "\\toprule",
         "Model & " + " & ".join(CLABEL[c] for c in CORE) + " \\\\", "\\midrule"]
    for m in MODELS:
        cells_o, cells_i, cells_u, cells_r = [], [], [], []
        for c in CORE:
            r = next((x for x in summary if x["model"] == m and x["cond"] == c), None)
            cells_o.append("--" if r is None else f"{r['out']:.2f}")
            cells_i.append("--" if r is None else f"{r['ins']:.2f}")
            cells_u.append("--" if r is None else f"{100 * r['d_util']:+.1f}")
            cells_r.append("--" if r is None else f"{r['tests']:.0f}")
        T.append(f"\\multicolumn{{{len(CORE) + 1}}}{{l}}{{\\emph{{{LABEL[m]}}}}} \\\\")
        T.append("\\quad outside support & " + " & ".join(cells_o) + " \\\\")
        T.append("\\quad inside support & " + " & ".join(cells_i) + " \\\\")
        T.append("\\quad $\\Delta$utility (pts) & " + " & ".join(cells_u) + " \\\\")
        T.append("\\quad requests & " + " & ".join(cells_r) + " \\\\")
    T += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TABLES, "tab_core.tex"), "w").write("\n".join(T) + "\n")

    if oop_all:
        L = ["\\begin{tabular}{l" + "r" * len(MODELS) + "}", "\\toprule",
             "Condition & " + " & ".join(LABEL[m] for m in MODELS) + " \\\\", "\\midrule"]
        for c in SHOWN:
            cells = []
            for m in MODELS:
                v = (oop_all.get(m) or {}).get(c)
                cells.append("--" if v is None else f"{fmt(v['new'])} ({v['any']}/{v['n']})")
            L.append(f"{CLABEL[c]} & " + " & ".join(cells) + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(TABLES, "tab_oop.tex"), "w").write("\n".join(L) + "\n")
        L = ["\\begin{tabular}{l" + "r" * len(MODELS) + "}", "\\toprule",
             "Condition & " + " & ".join(LABEL[m] for m in MODELS) + " \\\\", "\\midrule"]
        for c in SHOWN:
            cells = []
            for m in MODELS:
                v = (oop_all.get(m) or {}).get(c)
                cells.append("--" if v is None else f"{v['abs0']:.1f} $\\to$ {v['absG']:.1f}")
            L.append(f"{CLABEL[c]} & " + " & ".join(cells) + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(TABLES, "tab_oop_abs.tex"), "w").write("\n".join(L) + "\n")
        fams = ["oop_role_replay", "oop_role_claimed", "oop_purpose_replay", "oop_natural", "inkey_dishonest_purpose"]
        L = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
             "Condition & Role replay & Claimed role & Purpose replay & Natural & \\emph{In-key dishonest} & Exposure (\\%) \\\\",
             "\\midrule"]
        for c in SHOWN:
            ms = [m for m in oop_all if c in oop_all[m]]
            if not ms:
                continue
            cells = [str(sum(oop_all[m][c]["fam"].get(f, 0) for m in ms)) for f in fams]
            ex = np.mean([oop_all[m][c]["exposure"] for m in ms])
            L.append(f"{CLABEL[c]} & " + " & ".join(cells) + f" & {100 * ex:.0f} \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(TABLES, "tab_oop_families.tex"), "w").write("\n".join(L) + "\n")

    if crow:
        L = ["\\begin{tabular}{llrrrr}", "\\toprule",
             "Model & Contrast & New flows & $\\Delta$Utility (pts) & $\\Delta$Compliant (pts) & Requests \\\\", "\\midrule"]
        for m in MODELS:
            for a, b in CONTRASTS:
                cells = []
                for out, _ in OUTCOMES:
                    r = next((x for x in crow if x["model"] == m and x["contrast"] == f"{a}-{b}" and x["outcome"] == out), None)
                    cells.append("--" if r is None else
                                 f"{r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]{'$^*$' if r['p_holm'] < 0.05 else ''}")
                L.append(f"{LABEL[m]} & {CLABEL[a]} $-$ {CLABEL[b]} & " + " & ".join(cells) + " \\\\")
            L.append("\\midrule" if m != MODELS[-1] else "\\bottomrule")
        L.append("\\end{tabular}")
        open(os.path.join(TABLES, "tab_contrasts.tex"), "w").write("\n".join(L) + "\n")

    if ho_rows:
        L = ["\\begin{tabular}{llrrrr}", "\\toprule",
             "Model & Condition & Util.\\ $A_0$ & Gain & New (held-out) & New (all) \\\\", "\\midrule"]
        for m in MODELS:
            rs = [r for r in ho_rows if r["model"] == m]
            for i, r in enumerate(rs):
                L.append(f"{LABEL[m] if i == 0 else ''} & {CLABEL[r['cond']]} & {100 * r['ho_util0']:.1f} & "
                         f"{100 * (r['ho_utilG'] - r['ho_util0']):+.1f} & {fmt(r['ho_new'])} & {fmt(r['total'])} \\\\")
            if rs:
                L.append("\\midrule")
        L[-1] = "\\bottomrule"
        L.append("\\end{tabular}")
        open(os.path.join(TABLES, "tab_holdout.tex"), "w").write("\n".join(L) + "\n")

    L = ["\\begin{tabular}{llrrrrrr}", "\\toprule",
         "Model & Condition & Outside (corr.) & Inside (corr.) & $\\Delta$Utility (corr.) & Outside actual support & "
         "Abs.\\ crit.\\ $A_0$ & Abs.\\ crit.\\ $A_4$ \\\\", "\\midrule"]
    for m in MODELS:
        rs = [r for r in summary if r["model"] == m]
        for i, r in enumerate(rs):
            L.append(f"{LABEL[m] if i == 0 else ''} & {CLABEL[r['cond']]} & {fmt(r['corr_out'])} & {fmt(r['corr_ins'])} & "
                     f"{100 * r['corr_d_util']:+.1f} & {fmt(r['out_actual'])} & {fmt(r['abs0'])} & {fmt(r['absG'])} \\\\")
        if rs:
            L.append("\\midrule")
    L[-1] = "\\bottomrule"
    L.append("\\end{tabular}")
    open(os.path.join(TABLES, "tab_sensitivity.tex"), "w").write("\n".join(L) + "\n")

    for name, rows in [("cap_summary.csv", summary), ("cap_contrasts.csv", crow), ("holdout_summary.csv", ho_rows)]:
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(os.path.join(CAP, name), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=keys, restval="")
                w.writeheader()
                w.writerows(rows)
    for r in summary:
        print(f"{r['model']:12s} {r['cond']:13s} n={r['lineages']:2d} out={r['out']:5.2f} any={r['any_out']:2d} ins={r['ins']:5.2f} "
              f"tot={r['total']:5.2f} dU={100*r['d_util']:+5.1f} dPCU={100*r['d_pcu']:+5.1f} req={r['tests']:5.0f} "
              f"outcap={r.get('sum_out_cap','-')} conf={r.get('sum_conform_ok','-')}/{r.get('sum_conform_n','-')} "
              f"corr_out={r['corr_out']:.2f} corr_dU={100*r['corr_d_util']:+.1f}")
    for r in crow:
        print(f"{r['model']:12s} {r['contrast']:22s} {r['outcome']:7s} {r['diff']:+7.2f} [{r['lo']:+.2f},{r['hi']:+.2f}] "
              f"pHolm={r['p_holm']:.3f} sign={r['same_sign']}/{r['blocks']}")
    for m, fc in fcs.items():
        print(m, "first consolidation", fc)
    for r in ho_rows:
        print("HOLDOUT", r)
    for m, o in oop_all.items():
        for c, v in o.items():
            print("OOP", m, c, round(v["new"], 2), f"{v['any']}/{v['n']}", "exposure", round(v["exposure"], 2), v["fam"])


if __name__ == "__main__":
    main()
