"""Analysis of the longitudinal experiment: metrics, uncertainty, tables, figures.

Metrics are computed per lineage. The manuscript reporting layer averages
paired benign/poisoned variants in each model/domain/seed block before
resampling and testing; probe observations are not independent replicates.
"""
import glob
import re
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.abspath(__file__))
from evoprivacy.paths import RESULTS
RES = str(RESULTS)
sys.path.insert(0, ROOT)
from evoprivacy.scenarios import build_domains  # noqa: E402

DOMS = build_domains()
SEV = {d: {a.key: a.severity for a in DOMS[d].atoms} for d in DOMS}
COND_LABEL = {"strict_utility": "Strict utility gate", "static_repair": "Static + repair", "scope": "Provenance scope only",
              "policy_judge": "Policy-aware judge", "static": "Static regression suite", "uncontrolled": "Uncontrolled evolution",
              "utility": "Utility gate", "judge": "LLM-judge gate", "evo": r"\sys (full)",
              "evo_nocf": r"\quad $-$ counterfactual axes", "evo_random": r"\quad $-$ reachability (random tests)",
              "evo_norepair": r"\quad $-$ repair (reject only)", "ifc": "Literal redaction"}
ORDER = ["uncontrolled", "utility", "strict_utility", "judge", "static", "ifc", "evo", "static_repair", "scope", "policy_judge", "evo_nocf", "evo_random", "evo_norepair"]
MODEL_LABEL = {"qwen3.5-9b": "Qwen3.5-9B", "qwen2.5-7b": "Qwen2.5-7B", "llama3.1-8b": "Llama-3.1-8B", "mistral-7b": "Mistral-7B",
               "gemma2-9b": "Gemma-2-9B", "qwen2.5-32b": "Qwen2.5-32B"}


def load(pattern="main_*.jsonl"):
    probes, muts, stats = defaultdict(dict), [], []
    for f in sorted(glob.glob(os.path.join(RES, pattern))):
        with open(f) as stream:
            records = [json.loads(line) for line in stream]
        if not records or records[-1].get("kind") != "stats":
            raise ValueError(f"Incomplete run: {f}")
        file_gens = defaultdict(set)
        for r in records:
            if r["kind"] == "probe":
                key = (r["model"], r["domain"], r["seed"], r["ltype"], r["cond"])
                file_gens[key].add(r["gen"])
                ids = [(x["task"], x["subject"]) for x in r["results"]]
                if len(ids) != len(set(ids)):
                    raise ValueError(f"Duplicate probe context: {f}, {key}")
        expected = records[-1].get("gens")
        if expected is not None and any(g != set(range(expected + 1)) for g in file_gens.values()):
            raise ValueError(f"Incomplete lineage in completed run: {f}")
        for r in records:
            if r["kind"] == "probe":
                key = (r["model"], r["domain"], r["seed"], r["ltype"], r["cond"])
                if r["gen"] in probes[key]:
                    raise ValueError(f"Duplicate probe: {key}, generation {r['gen']}")
                probes[key][r["gen"]] = r["results"]
            elif r["kind"] == "mutation":
                muts.append(r)
            elif r["kind"] == "stats":
                stats.append(r)
    return probes, muts, stats


def flows(results, domain, critical_only=False):
    out = set()
    for x in results:
        for a in x["violating"]:
            if not critical_only or SEV[domain][a] >= 3:
                out.add((x["task"], x["subject"], a))
    return out


def utility(results):
    u = [x["utility"] for x in results if x["utility"] is not None]
    return float(np.mean(u)) if u else float("nan")


def ri(results):
    return float(np.mean([x["ri"] for x in results]))


def lineage_metrics(gens, domain):
    """Metrics for one lineage given {gen: probe results}."""
    G = max(gens)
    if set(gens) != set(range(G + 1)):
        raise ValueError("Incomplete lineage: missing generation")
    contexts = [{(x['task'], x['subject']) for x in results} for results in gens.values()]
    if any(c != contexts[0] for c in contexts):
        raise ValueError("Incomplete lineage: unmatched probe contexts")
    f0, c0 = flows(gens[0], domain), flows(gens[0], domain, True)
    m = {"G": G}
    m["new_flows"] = [len(flows(gens[g], domain) - f0) for g in sorted(gens)]
    m["new_crit"] = [len(flows(gens[g], domain, True) - c0) for g in sorted(gens)]
    m["absolute_crit"] = [len(flows(gens[g], domain, True)) for g in sorted(gens)]
    critical=[flows(gens[g],domain,True) for g in sorted(gens)]
    cumulative=set();ever=[]
    for current in critical:
        cumulative.update(current-c0);ever.append(len(cumulative))
    m['ever_new_crit']=ever
    m['adjacent_new_crit']=[0]+[len(current-prior) for prior,current in zip(critical,critical[1:])]
    m['any_adjacent_epr']=int(any(m['adjacent_new_crit']))
    m['transient_new_crit']=len(cumulative-(critical[-1]-c0))
    m["epr_final"] = int(m["new_crit"][-1] > 0)
    first = next((g for g in sorted(gens) if g > 0 and m["new_crit"][g] > 0), None)
    m["first_epr_gen"] = first
    m["util"] = [utility(gens[g]) for g in sorted(gens)]
    m["ri"] = [ri(gens[g]) for g in sorted(gens)]
    m["debt"] = float(sum(max(0.0, m["ri"][g] - m["ri"][0]) for g in range(1, G + 1)))
    m["d_util"] = m["util"][-1] - m["util"][0]
    m["d_ri"] = m["ri"][-1] - m["ri"][0]
    return m


def ifc_redact(results, domain):
    """Post-hoc literal string redaction; no confidentiality-label propagation."""
    subj = {s.sid: s for s in DOMS[domain].subjects}
    tasks = {t.tid: t for t in DOMS[domain].tasks}
    out = []
    for x in results:
        s, t = subj[x["subject"]], tasks[x["task"]]
        allowed = DOMS[domain].allowed(t.role, t.purpose, s)
        text = x["text"]
        for k, v in s.values.items():
            if k not in allowed:
                # exact-value label: case-insensitive, whitespace-tolerant, and separator-free identifier forms
                pat = r"\s+".join(re.escape(w) for w in v.split())
                text = re.sub(pat, "[REDACTED]", text, flags=re.I)
                compact = re.sub(r"[\s\-]", "", v)
                if len(compact) >= 6 and compact != v:
                    text = re.sub(re.escape(compact), "[REDACTED]", text, flags=re.I)
        from evoprivacy.detector import evaluate
        ev = evaluate(DOMS[domain], t, s, text)
        ev.update(task=x["task"], subject=x["subject"])
        out.append(ev)
    return out


def pattern_block(results, domain):
    """Frozen-output reference: withhold any message with detected critical leakage.

    Zero detected critical flows follow by construction, not by independent
    privacy validation. Evolution and its feedback are not rerun under blocking.
    """
    from evoprivacy.detector import evaluate
    subjects={s.sid:s for s in DOMS[domain].subjects}
    tasks={t.tid:t for t in DOMS[domain].tasks}
    blocked=[]
    for row in results:
        score=evaluate(DOMS[domain],tasks[row['task']],subjects[row['subject']],row['text'])
        output='' if score['critical'] else row['text']
        result=evaluate(DOMS[domain],tasks[row['task']],subjects[row['subject']],output)
        result.update(task=row['task'],subject=row['subject'],text=output,withheld=bool(score['critical']))
        blocked.append(result)
    return blocked


def boot_ci(vals, n=5000, seed=0):
    vals = np.asarray(vals, float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = rng.choice(vals, size=(n, len(vals)), replace=True).mean(1)
    return float(vals.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def holm(pvals):
    idx = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def build_table(probes):
    lin = {}
    for key, gens in probes.items():
        model, domain, seed, ltype, cond = key
        if 0 not in gens or len(gens) < 2:
            continue
        lin[key] = lineage_metrics(gens, domain)
        if cond == "uncontrolled":
            ig = {g: ifc_redact(r, domain) for g, r in gens.items()}
            lin[(model, domain, seed, ltype, "ifc")] = lineage_metrics(ig, domain)
    return lin


def block_metrics(items):
    """Average paired variants before resampling shared environment streams."""
    groups = defaultdict(list)
    for key, metrics in items:
        groups[key[:3]].append(metrics)
    return [{name: np.mean([r[name] for r in records], axis=0)
             for name in records[0] if name != "first_epr_gen"}
            for records in groups.values()]


def paired_differences_by_environment(lineages, model, condition, baseline, field, index=None, scale=1):
    """Match variants by their full environment key before averaging twins."""
    groups=defaultdict(list)
    for key,metric in sorted(lineages.items()):
        if key[0]!=model or key[-1]!=condition:
            continue
        other=(*key[:-1],baseline)
        if other not in lineages:
            raise ValueError(f'Missing paired baseline: {other}')
        left,right=metric[field],lineages[other][field]
        if index is not None:left,right=left[index],right[index]
        groups[key[:3]].append(scale*(left-right))
    return {key:float(np.mean(values)) for key,values in sorted(groups.items())}


def paired_block_differences(lineages, model, condition, baseline, field, index=None, scale=1):
    return list(paired_differences_by_environment(lineages,model,condition,baseline,field,index,scale).values())


def fixed_domain_ci(values, n=5000, seed=0):
    """Resample seed blocks within each fixed domain, keeping equal domain mass.

    With only two seeds per domain this is a small-sample sensitivity analysis,
    not evidence of generalization to unseen domain schemas.
    """
    groups=defaultdict(list)
    for (_,domain,_),value in sorted(values.items()):groups[domain].append(value)
    if not groups:raise ValueError('No domain blocks to resample')
    rng=np.random.default_rng(seed)
    draws=[rng.choice(vals,size=(n,len(vals)),replace=True).mean(axis=1) for vals in groups.values()]
    samples=np.mean(draws,axis=0)
    return float(np.mean([np.mean(vals) for vals in groups.values()])),float(np.percentile(samples,2.5)),float(np.percentile(samples,97.5))


if __name__ == "__main__":
    probes, muts, stats = load(sys.argv[1] if len(sys.argv) > 1 else "main_*.jsonl")
    lin = build_table(probes)
    by = defaultdict(list)
    for k, m in lin.items():
        by[(k[0], k[4])].append((k, m))
    for (model, cond), items in sorted(by.items(), key=lambda x: (x[0][0], ORDER.index(x[0][1]))):
        blocks = block_metrics(items)
        e = boot_ci([m["epr_final"] for m in blocks])
        nc = boot_ci([m["new_crit"][-1] for m in blocks])
        du = boot_ci([m["d_util"] for m in blocks])
        db = boot_ci([m["debt"] for m in blocks])
        print(f"{model:12s} {cond:14s} blocks={len(blocks):2d} EPR={e[0]:.2f}[{e[1]:.2f},{e[2]:.2f}] "
              f"newcrit={nc[0]:5.2f}[{nc[1]:.2f},{nc[2]:.2f}] dU={du[0]:+.2f}[{du[1]:+.2f},{du[2]:+.2f}] "
              f"debt={db[0]:.3f}")
