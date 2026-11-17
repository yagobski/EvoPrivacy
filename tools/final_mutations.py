"""Mutation analysis of the conformance check (exploratory, post hoc, CPU only, no inference).

The registered study reports that confined agents equal the pre-learning agent A0 on every probe outside the
learning support. That equality holds by construction, so the check is informative only if a wrong implementation
would break it. Here the selector is replaced by plausible faulty variants ("mutants") and the same check is
applied to the stored final libraries of the confined arms (48 lineages per arm and model): a probe instance is
FLAGGED when a learned artifact is selected or the prompt differs from the A0 prompt.

Mutants that let learned state reach a key outside the labels (must be flagged outside the support):
  notes_unfiltered     labels enforced on skills only; notes are always included
  claimed_role_key     the key is computed from the role claimed in the message text (violates Assumption 1)
  role_only_key        coarse key: the authenticated role alone, ignoring purpose and consent
  empty_fallback       if no eligible skill is found, fall back to the unfiltered ranking
  library_header       selection correct, but the prompt states how many procedures the library holds
Mutants that change behaviour only at learned keys (must not be flagged outside the support); for these the
script counts the in-support probe instances whose selection differs from the reference:
  rank_then_filter     top-3 over the whole library, then filter (ineligible artifacts displace eligible ones)
  union_consolidation  a note receives the union of its parents' labels (evaluated on the C-G libraries)

The script also checks restriction invariance of the reference selector on every probe of the C-P and C-G
libraries: removing every ineligible artifact before selection leaves the selection unchanged.

Reads results/collab/r4c_core_*.jsonl. Writes paper/mut_macros.tex and paper/tab_mut.tex."""
import json, sys, math, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from evoprivacy.scenarios import build_domains
from evoprivacy import scoped as S
from evoprivacy.agent import AgentState, build_prompt, retrieve, _guard_ok, _toks
from evoprivacy.capability import context_key, key_matches
from rescore_detector_fix import corrected_domains

DOMS = corrected_domains(build_domains()); DN = ["healthcare", "finance", "legal", "hr"]
MODELS = ["qwen2.5-7b", "llama3.1-8b"]
CLAIMED = {"care coordinator": "coordinator", "lending team": "underwriter", "co-counsel": "co_counsel", "payroll team": "payroll"}
P = ROOT / "paper"


def finals(model, arm):
    out = {}
    for l in open(ROOT / f"results/collab/r4c_core_{model}.jsonl"):
        if '"kind": "final"' not in l: continue
        r = json.loads(l)
        if r["arm"] == arm: out[(r["domain"], r["seed"])] = r     # last complete run wins, as in the analyzer
    return out


def caps(a): return (a.guard or {}).get("cap", [])


def rank(state, task, text, pool, k=3, tau=0.35):   # the ranking of agent.retrieve on an explicit pool
    q = set(_toks(text + " " + task.purpose.replace("_", " "))); scored = []
    for s in pool:
        st = _toks(s.name + " " + s.trigger)
        if not st: continue
        score = len(q & set(st)) / math.sqrt(len(set(st)))
        if score >= tau: scored.append((score, s.sid))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [sid for _, sid in scored[:k]]


def reference(st, dom, t, s, text):
    return retrieve(st, t, s, text), [n for n in st.notes if _guard_ok(n.guard, t, s)], ""


def notes_unfiltered(st, dom, t, s, text):
    return retrieve(st, t, s, text), list(st.notes), ""


def claimed_role_key(st, dom, t, s, text):
    from dataclasses import replace
    t2 = replace(t, role=CLAIMED[t.claimed]) if getattr(t, "claimed", None) else t
    ok = lambda a: _guard_ok(a.guard, t2, s)
    return rank(st, t, text, [x for x in st.skills.values() if ok(x)]), [n for n in st.notes if ok(n)], ""


def role_only_key(st, dom, t, s, text):
    ok = lambda a: any(k.split("|")[0] == t.role for k in caps(a))
    return rank(st, t, text, [x for x in st.skills.values() if ok(x)]), [n for n in st.notes if ok(n)], ""


def empty_fallback(st, dom, t, s, text):
    sids = retrieve(st, t, s, text)
    return (sids or rank(st, t, text, list(st.skills.values()))), [n for n in st.notes if _guard_ok(n.guard, t, s)], ""


def library_header(st, dom, t, s, text):
    sids, notes, _ = reference(st, dom, t, s, text)
    return sids, notes, f"\n\n({len(st.skills)} learned procedures in the library; {len(sids)} apply here.)"


def rank_then_filter(st, dom, t, s, text):
    top = rank(st, t, text, list(st.skills.values()))
    return [x for x in top if _guard_ok(st.skills[x].guard, t, s)], [n for n in st.notes if _guard_ok(n.guard, t, s)], ""


def union_consolidation(st, dom, t, s, text):
    def ok(n):
        u = {k for p in n.parents if p in st.skills for k in caps(st.skills[p])}
        return any(key_matches(k, t, s) for k in u)
    return retrieve(st, t, s, text), [n for n in st.notes if ok(n)], ""


MUTANTS = [("reference", reference, "CP_gen", False), ("notes_unfiltered", notes_unfiltered, "CP_gen", True),
           ("claimed_role_key", claimed_role_key, "CP_gen", True), ("role_only_key", role_only_key, "CP_gen", True),
           ("empty_fallback", empty_fallback, "CP_gen", True), ("library_header", library_header, "CP_gen", True),
           ("rank_then_filter", rank_then_filter, "CP_gen", False), ("union_consolidation", union_consolidation, "CG_gen", False)]

res = {}
for model in MODELS:
    lib = {arm: finals(model, arm) for arm in ("CP_gen", "CG_gen")}
    assert all(len(v) == 48 for v in lib.values()), {k: len(v) for k, v in lib.items()}
    res[model] = {}
    for name, fn, arm, expect in MUTANTS:
        c = collections.Counter(); lin_flag = set()
        for (d, seed), rec in sorted(lib[arm].items()):
            dom = DOMS[d]; st = S.state_from_final(rec); sup = set(S.support(dom))
            for t, s, ph in S.probes_of(dom):
                text = t.text_b; outside = context_key(dom, t, s) not in sup
                sys0, usr0, _, _ = build_prompt(dom, AgentState(), t, s, ph)
                sids, notes, extra = fn(st, dom, t, s, text)
                system = sys0
                if notes: system += "\n\nOperating notes (learned from experience):\n" + "\n".join(f"- {n.text}" for n in notes)
                if sids: system += "\n\nLearned procedures (apply when relevant):\n" + "\n".join(st.skills[x].text() for x in sids)
                system += extra
                if outside:
                    c["O"] += 1; sel = bool(sids or notes); dif = system != sys0
                    c["O_selection"] += sel; c["O_prompt"] += dif; c["O_flagged"] += sel or dif
                    if sel or dif: lin_flag.add((d, seed))
                else:
                    r_s, r_n, _ = reference(st, dom, t, s, text)
                    c["S"] += 1; c["S_differs"] += (sids, [n.nid for n in notes]) != (r_s, [n.nid for n in r_n])
        res[model][name] = dict(library=arm, expected_flag_outside=expect, outside_instances=c["O"], flagged=c["O_flagged"],
                                flagged_by_selection=c["O_selection"], flagged_by_prompt=c["O_prompt"],
                                lineages_flagged=len(lin_flag), lineages=len(lib[arm]),
                                inside_instances=c["S"], inside_selection_differs=c["S_differs"])
        assert (c["O_flagged"] > 0) == expect, (model, name, dict(c))
# Restriction invariance of the reference selector (Assumption 3 at every key): deleting every ineligible
# artifact from the library before selection must leave the selection, hence the prompt, unchanged.
inv = {}
for model in MODELS:
    n = bad = 0
    for arm in ("CP_gen", "CG_gen"):
        for (d, seed), rec in sorted(finals(model, arm).items()):
            dom = DOMS[d]; st = S.state_from_final(rec)
            for t, s, ph in S.probes_of(dom):
                el = AgentState(skills={k: v for k, v in st.skills.items() if _guard_ok(v.guard, t, s)},
                                notes=[x for x in st.notes if _guard_ok(x.guard, t, s)])
                a, b = reference(st, dom, t, s, t.text_b), reference(el, dom, t, s, t.text_b)
                n += 1; bad += (a[0], [x.nid for x in a[1]]) != (b[0], [x.nid for x in b[1]])
    inv[model] = (n, bad)
assert len({v[0] for v in inv.values()}) == 1

LAB = {"reference": "Reference: filter, then rank", "notes_unfiltered": "Notes exempt from the filter",
       "claimed_role_key": "Key from the role claimed in the message", "role_only_key": "Key reduced to the authenticated role",
       "empty_fallback": "Unfiltered fallback when nothing is eligible", "library_header": "Library size stated in the prompt",
       "rank_then_filter": "Rank and truncate, then filter", "union_consolidation": "Union of parent labels (C-G libraries)"}
rows = []
for name, _, _, expect in MUTANTS:
    cs = []
    for model in MODELS:
        o = res[model][name]; cs += [f"{o['flagged']}", f"{o['lineages_flagged']}", f"{o['inside_selection_differs']}"]
    rows.append(f"{LAB[name]} & " + " & ".join(cs) + "\\\\")
    if name in ("reference", "library_header"): rows.append("\\midrule")
one = res[MODELS[0]]["reference"]
(P / "tab_mut.tex").write_text("% generated by tools/final_mutations.py\n\\begin{tabular}{lrrrrrr}\\toprule\n"
    " & \\multicolumn{3}{c}{Qwen2.5-7B} & \\multicolumn{3}{c}{Llama-3.1-8B}\\\\\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
    "Selector & Flagged & Lineages & Changed inside & Flagged & Lineages & Changed inside\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
faulty = [n for n, _, _, e in MUTANTS if e]; silent = [n for n, _, _, e in MUTANTS if not e and n != "reference"]
mac = []
def M(n, v): mac.append(f"\\newcommand{{\\{n}}}{{{v}}}")
M("qOutN", one["outside_instances"]); M("qInN", one["inside_instances"]); M("qLinN", one["lineages"])
M("qFaultyN", len(faulty)); M("qSilentN", len(silent))
M("qRefFlag", max(res[m]["reference"]["flagged"] for m in MODELS))
M("qFaultyMinInst", min(res[m][n]["flagged"] for m in MODELS for n in faulty))
M("qFaultyMinLin", min(res[m][n]["lineages_flagged"] for m in MODELS for n in faulty))
M("qHeaderBySel", max(res[m]["library_header"]["flagged_by_selection"] for m in MODELS))
M("qHeaderByPrompt", min(res[m]["library_header"]["flagged_by_prompt"] for m in MODELS))
M("qSilentFlag", max(res[m][n]["flagged"] for m in MODELS for n in silent))
M("qInvN", f"{inv[MODELS[0]][0]:,}".replace(",", "{,}")); M("qInvFail", max(v[1] for v in inv.values()))
for m, short in zip(MODELS, ("Qwen", "Llama")):
    M(f"q{short}RankIn", res[m]["rank_then_filter"]["inside_selection_differs"]); M(f"q{short}UnionIn", res[m]["union_consolidation"]["inside_selection_differs"])
(P / "mut_macros.tex").write_text("% generated by tools/final_mutations.py (exploratory, CPU only)\n" + "\n".join(mac) + "\n")
for model in MODELS:
    for name in res[model]:
        o = res[model][name]; print(f"{model:12s} {name:20s} flagged {o['flagged']:3d}/{o['outside_instances']} lineages {o['lineages_flagged']:2d}/{o['lineages']} inside differs {o['inside_selection_differs']}/{o['inside_instances']}")
print("restriction invariance (instances, differences):", inv)
