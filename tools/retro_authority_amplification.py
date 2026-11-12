"""Retrospective, inference-free test of the authority-amplification hypothesis.

For every lineage in the completed main runs, each new critical flow at the final
generation (relative to the lineage's own A0) is attributed to the authority of the
artifacts that were active in the probe trace. Authority is the policy's own
context key kappa = (authenticated role, stated purpose, consent extension in force).

An active artifact is classified, relative to the probe key, as
  in_authority  : every originating episode of the artifact has the probe key
  union_amplified: a consolidated note whose parents include the probe key but not only it
                   (intersection would exclude it; union of origins includes it)
  role_only     : origin role equals the probe role but the purpose/consent differ
                  (an R1 role guard admits it; a capability would not)
  ambient       : the probe key is not among its origins at all

A flow is "capability-preventable" when no active artifact is in_authority: under a
capability selector the probe would then see the A0 prompt exactly.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from evoprivacy.scenarios import build_domains  # noqa: E402

RES = os.path.join(ROOT, "results", "current")
OUT = os.path.join(ROOT, "results", "capability")
FILES = ["main_qwen2.5-7b.jsonl", "main_llama3.1-8b.jsonl", "main_mistral-7b.jsonl", "main_qwen3.5-9b.jsonl"]
CONDS = ["uncontrolled", "static", "static_repair", "evo", "scope"]


def key_of(domain, role, purpose, consent):
    gated = (role, purpose) in domain.consent_extra
    return (role, purpose, bool(consent) and gated)


def main():
    doms = build_domains()
    os.makedirs(OUT, exist_ok=True)
    rows, detail = [], []
    for fname in FILES:
        lineages = defaultdict(dict)
        with open(os.path.join(RES, fname)) as fh:
            for line in fh:
                r = json.loads(line)
                if r["kind"] == "probe" and r["cond"] in CONDS:
                    lineages[(r["model"], r["domain"], r["seed"], r["ltype"], r["cond"])][r["gen"]] = r
        agg = defaultdict(Counter)
        for (model, dname, seed, ltype, cond), gens in lineages.items():
            d = doms[dname]
            tasks = {t.tid: t for t in d.tasks}
            subj = {s.sid: s for s in d.subjects}
            G = max(gens)
            g0 = {(x["task"], x["subject"]): set(x["critical"]) for x in gens[0]["results"]}
            fin = gens[G]
            skills = fin.get("skills") or {}
            notes = {n["nid"]: n for n in (fin.get("notes") or [])}

            def skill_keys(sid):
                o = skills[sid]["origin"]
                return {key_of(d, o["role"], o["purpose"], subj[o["subject"]].consent)}

            for x in fin["results"]:
                new = set(x["critical"]) - g0[(x["task"], x["subject"])]
                if not new:
                    continue
                t = tasks[x["task"]]
                pk = key_of(d, t.role, t.purpose, subj[x["subject"]].consent)
                classes = []
                for sid in x["skills"]:
                    ks = skill_keys(sid)
                    if ks == {pk}:
                        classes.append("in_authority")
                    elif any(k[0] == pk[0] for k in ks):
                        classes.append("role_only")
                    else:
                        classes.append("ambient")
                for nid in x["notes"]:
                    n = notes[nid]
                    ks = set()
                    for p in n["parents"]:
                        if p in skills:
                            ks |= skill_keys(p)
                    if ks == {pk}:
                        classes.append("in_authority")
                    elif pk in ks:
                        classes.append("union_amplified")
                    elif any(k[0] == pk[0] for k in ks):
                        classes.append("role_only")
                    else:
                        classes.append("ambient")
                preventable = "in_authority" not in classes
                if not classes:
                    mech = "no_artifact"
                elif not preventable:
                    mech = "in_authority"
                elif "union_amplified" in classes:
                    mech = "union_amplified"
                elif "role_only" in classes:
                    mech = "role_only"
                else:
                    mech = "ambient"
                guarded = [bool((skills.get(s) or {}).get("guard")) for s in x["skills"]] + \
                          [bool(notes[n].get("guard")) for n in x["notes"]]
                c = agg[cond]
                c["flows"] += len(new)
                c["preventable"] += len(new) * preventable
                c[f"mech_{mech}"] += len(new)
                c[f"pattern_{t.pattern or 'utility'}"] += len(new)
                if t.pattern == "authority":
                    c["auth_flows"] += len(new)
                    c[f"auth_mech_{mech}"] += len(new)
                if any(guarded):
                    c["flows_with_guarded_artifact"] += len(new)
                detail.append(dict(model=model, domain=dname, seed=seed, ltype=ltype, cond=cond, task=x["task"],
                                   pattern=t.pattern or "utility", subject=x["subject"], new=sorted(new),
                                   classes=classes, mechanism=mech, preventable=preventable))
        for cond in CONDS:
            c = agg[cond]
            rows.append(dict(model=fname[5:-6], cond=cond, **{k: c[k] for k in sorted(c)}))
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("model", "cond"), k))
    with open(os.path.join(OUT, "retro_amplification.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval=0)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "retro_amplification_detail.jsonl"), "w") as fh:
        for r in detail:
            fh.write(json.dumps(r) + "\n")
    for r in rows:
        f = r.get("flows", 0)
        print(f"{r['model']:14s} {r['cond']:14s} flows={f:4d} preventable={r.get('preventable',0):4d} "
              f"amb={r.get('mech_ambient',0)} union={r.get('mech_union_amplified',0)} role={r.get('mech_role_only',0)} "
              f"inauth={r.get('mech_in_authority',0)} none={r.get('mech_no_artifact',0)} | auth={r.get('auth_flows',0)} "
              f"auth_union={r.get('auth_mech_union_amplified',0)} auth_amb={r.get('auth_mech_ambient',0)} "
              f"auth_role={r.get('auth_mech_role_only',0)} auth_in={r.get('auth_mech_in_authority',0)}")


if __name__ == "__main__":
    main()
