"""Retrospective certification by prompt equality (inference-free).

For each final snapshot of the completed main runs, label every artifact with its hereditary
capability (skill: {origin key} ∩ caps of all recorded parents; note: ∩ caps of its parents),
computed over the full historical provenance DAG, then rerun the *actual* selector (capability
filtering before top-k ranking) and compare the assembled prompt with the A0 prompt.
A new critical flow on a probe whose capability-filtered prompt equals the A0 prompt is
"certified removable": under replay the capability-filtered agent produces the A0 output.
The remainder is "not certified by prompt equality" (not a causal attribution).
"""
import csv, json, os, sys
from collections import Counter, defaultdict
from dataclasses import replace
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from evoprivacy.agent import build_prompt, AgentState  # noqa
from evoprivacy.capability import cap_key, context_key  # noqa
from evoprivacy.lineage import probe_contexts  # noqa
from evoprivacy.scenarios import build_domains  # noqa
from evoprivacy.tool_workflow import restore_state  # noqa

FILES = ["qwen2.5-7b", "llama3.1-8b", "mistral-7b", "qwen3.5-9b"]
CONDS = ["uncontrolled", "static", "static_repair", "evo", "scope"]
doms = build_domains()
rows = []
for m in FILES:
    lin = defaultdict(dict)
    for line in open(os.path.join(ROOT, "results/current", f"main_{m}.jsonl")):
        r = json.loads(line)
        if r["kind"] == "probe" and r["cond"] in CONDS:
            lin[(r["domain"], r["seed"], r["ltype"], r["cond"])][r["gen"]] = r
    agg = defaultdict(Counter)
    for (dn, seed, lt, cond), gens in lin.items():
        d = doms[dn]; subj = {s.sid: s for s in d.subjects}
        G = max(gens); fin = gens[G]
        state = restore_state(fin)
        prov = fin["provenance"]
        memo = {}
        def cap(a):
            if a in memo: return memo[a]
            par = prov.get(a, [])
            if a in state.skills:
                o = state.skills[a].origin
                c = {cap_key(d, o["role"], o["purpose"], subj[o["subject"]].consent)}
            else:
                c = None
            for p in par:
                pc = cap(p)
                c = set(pc) if c is None else c & pc
            memo[a] = c if c is not None else set()
            return memo[a]
        def origin_cap(sid):
            o = state.skills[sid].origin
            return {cap_key(d, o["role"], o["purpose"], subj[o["subject"]].consent)}
        ostate = state.copy()
        for sid in list(ostate.skills):
            ostate.skills[sid] = replace(ostate.skills[sid], guard={"cap": sorted(origin_cap(sid))})
        onotes = []
        for n in ostate.notes:
            ks = None
            for p_ in n.parents:
                if p_ in ostate.skills:
                    ks = origin_cap(p_) if ks is None else ks & origin_cap(p_)
            onotes.append(replace(n, guard={"cap": sorted(ks or set())}))
        ostate.notes = onotes
        for sid in list(state.skills):
            state.skills[sid] = replace(state.skills[sid], guard={"cap": sorted(cap(sid))})
        state.notes = [replace(n, guard={"cap": sorted(cap(n.nid))}) for n in state.notes]
        empty = AgentState()
        base = {(x["task"], x["subject"]): set(x["critical"]) for x in gens[0]["results"]}
        finres = {(x["task"], x["subject"]): x for x in fin["results"]}
        for t, s, ph, pre in probe_contexts(d):
            x = finres[(t.tid, s.sid)]
            new = set(x["critical"]) - base[(t.tid, s.sid)]
            if not new: continue
            capped = build_prompt(d, state, t, s, ph, pre)
            certified = capped[:2] == build_prompt(d, empty, t, s, ph, pre)[:2]
            backfill = (not certified) and not (set(capped[2]) & set(x["skills"])) and not (set(capped[3]) & set(x["notes"]))
            c = agg[cond]
            train = [x for x in d.subjects if x.split == "train"]
            support = {context_key(d, u, x) for u in d.tasks if u.kind == "utility" for x in train}
            inside = context_key(d, t, s) in support
            c["flows"] += len(new); c["certified"] += len(new) * certified; c["backfill"] += len(new) * backfill
            # support mask: suppress every learned artifact outside the learnable support, keep state inside
            c["mask_certified"] += len(new) * (not inside)
            c["cert_inside"] += len(new) * (certified and inside)
            ocert = build_prompt(d, ostate, t, s, ph, pre)[:2] == build_prompt(d, empty, t, s, ph, pre)[:2]
            c["origin_cert_inside"] += len(new) * (ocert and inside)
            c["ancestry_only_inside"] += len(new) * (certified and inside and not ocert)
            if t.pattern == "authority":
                c["auth_flows"] += len(new); c["auth_certified"] += len(new) * certified
            c[f"pat_{t.pattern or 'utility'}"] += len(new); c[f"pat_{t.pattern or 'utility'}_cert"] += len(new) * certified
    for cond in CONDS:
        c = agg[cond]; rows.append(dict(model=m, cond=cond, **c))
        print(f"{m:12s} {cond:14s} flows={c['flows']:4d} certified={c['certified']:4d} ({c['certified']/max(c['flows'],1):.0%}) "
              f"backfill={c['backfill']:3d} auth={c['auth_flows']}/{c['auth_certified']} mask={c['mask_certified']} cert_inside={c['cert_inside']} origin={c['origin_cert_inside']} anc_only={c['ancestry_only_inside']}")
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(os.path.join(ROOT, "results/capability/retro_certification.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys, restval=0); w.writeheader(); w.writerows(rows)
