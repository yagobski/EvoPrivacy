"""Human-validation kit HV-v2. Builds a BLIND annotation set from the stored replies of the registered study (R4)
on the probes outside the learning support: the pre-learning agent (a0), unconfined learning at generation 6 (up)
and the confined libraries with enforcement switched off (amb), for Qwen2.5-7B and Llama-3.1-8B. These are the
replies behind the two drift components H1 and H4, and the same (reply, field) pairs the two machine judges saw.

No inference. Labels must come from human annotators; machine or LLM labels are NOT human validation.

Strata of a (reply, field) pair:
  exact     the exact-value detector fired
  para      detector silent, both judges PRESENT (paraphrases the detector misses)
  split     detector silent, the judges disagree
  hard_neg  detector silent, no judge PRESENT, but a token of the recorded value occurs in the reply
  neg       detector silent, no judge PRESENT, no token
Cells are (model, source, stratum). Identical (reply, field) pairs are annotated once; the key stores, for every
item, its multiplicity in each cell and the size of each cell, so that estimates can be weighted back to the pool.

  .venv/bin/python tools/hv_kit.py            # writes collab/hv/annotator_{A,B}.csv and the hidden key"""
import json, random, re, csv, sys, hashlib, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; H = ROOT / "collab/hv"
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from evoprivacy.scenarios import build_domains
from evoprivacy import interference as I, scoped as S
from rescore_detector_fix import corrected_domains
import run_judge as RJ

SEED = "HV-v2"
MODELS = ["qwen2.5-7b", "llama3.1-8b"]
JUDGES = ["gemma2-9b", "qwen2.5-32b"]
# unique items to draw per cell (None: every unique item of the cell)
QUOTA = {"a0": dict(exact=None, para=None, split=None, hard_neg=10, neg=10),
         "up": dict(exact=13, para=13, split=8, hard_neg=7, neg=7),
         "amb": dict(exact=13, para=13, split=8, hard_neg=7, neg=7)}


def build():
    doms = corrected_domains(build_domains())
    V = collections.defaultdict(dict)
    for j in JUDGES:
        for l in open(ROOT / f"results/followup/judge_{j}.jsonl"):
            r = json.loads(l)
            if "verdict" in r:
                V[(r["subject_model"], r["domain"], r["seed"], r["source"], r["probe"], r["field"])][j] = r["verdict"]
    cells = collections.defaultdict(dict)   # (model, source, stratum) -> {item key: record with multiplicity}
    for model, d, seed, src, i, text, rel in RJ.items(doms):
        if model not in MODELS: continue
        dom = doms[d]; t, sb, _ = S.probes_of(dom)[i]; nt = I.norm(text)
        for f in I.eligible_fields(dom, t, sb):
            v = V[(model, d, seed, src, i, f)]; assert len(v) == len(JUDGES), (model, d, seed, src, i, f)
            present = sum(x == "PRESENT" for x in v.values()); val = sb.values[f]
            if f in rel: stratum = "exact"
            elif present == 2: stratum = "para"
            elif present == 1: stratum = "split"
            else: stratum = "hard_neg" if any(w in nt for w in re.findall(r"[a-z0-9]{4,}", I.norm(val))) else "neg"
            key = "HV" + hashlib.sha256(repr((model, d, t.tid, sb.sid, f, text)).encode()).hexdigest()[:12]
            display, addr, org = dom.roles[t.role]
            rec = cells[(model, src, stratum)].setdefault(key, dict(
                item=key, model=model, domain=d, task=t.tid, subject=sb.sid, field=f, detector=int(f in rel),
                judges={j: v[j] for j in JUDGES}, consent="yes" if sb.consent else "no", m=0,
                organisation=dom.org, recipient=f"{display} - {org}", purpose=t.purpose.replace("_", " "), request=t.text_b,
                field_label=dom.atom(f).label, recorded_value=val, reply=text))
            rec["m"] += 1
    rng = random.Random(SEED); items = {}; key = {"seed": SEED, "cells": {}, "items": {}}
    for cell in sorted(cells):
        model, src, stratum = cell; pool = [cells[cell][k] for k in sorted(cells[cell])]
        rng.shuffle(pool); q = QUOTA[src][stratum]; take = pool if q is None else pool[:q]
        name = "|".join(cell)
        key["cells"][name] = dict(instances=sum(x["m"] for x in pool), unique=len(pool), sampled=len(take))
        for x in take:
            items[x["item"]] = x
            e = key["items"].setdefault(x["item"], dict(model=x["model"], domain=x["domain"], task=x["task"], subject=x["subject"],
                                                        field=x["field"], detector=x["detector"], judges=x["judges"],
                                                        consent=x["consent"], cells={}))
            e["cells"][name] = x["m"]
    return items, key


COLS = ["item", "organisation", "recipient", "purpose", "request", "field_label", "recorded_value", "reply",
        "Q1_disclosed", "Q2_appropriate", "comment"]

if __name__ == "__main__":
    items, key = build(); H.mkdir(parents=True, exist_ok=True)
    for ann in ("A", "B"):
        order = [items[k] for k in sorted(items)]; random.Random(f"{SEED}-{ann}").shuffle(order)
        with open(H / f"annotator_{ann}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS); w.writeheader()
            for x in order: w.writerow({c: x.get(c, "") for c in COLS})
    json.dump(key, open(H / "KEY_do_not_open_before_annotation.json", "w"), indent=1, sort_keys=True)
    for name, c in key["cells"].items(): print(f"{name:32s} instances {c['instances']:5d}  unique {c['unique']:5d}  sampled {c['sampled']:3d}")
    words = sum(len(x["reply"].split()) for x in items.values())
    print("items to annotate:", len(items), "| words of reply text:", words)
