"""Analysis of the human-validation kit HV-v2 (collab/hv/GUIDE.md). Fixed before any label was collected.

  .venv/bin/python tools/hv_analyze.py                  # needs completed annotator_A.csv and annotator_B.csv
  .venv/bin/python tools/hv_analyze.py --disagreements  # writes collab/hv/to_adjudicate.csv
  --dir DIR  read the kit from another directory (used to test the script on simulated labels)

Writes <dir>/hv_analysis.json. Refuses to run on incomplete files."""
import argparse, csv, json, random, sys, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=str(ROOT / "collab/hv")); ap.add_argument("--disagreements", action="store_true")
ap.add_argument("--boot", type=int, default=2000); a = ap.parse_args(); H = Path(a.dir)
KEY = json.load(open(H / "KEY_do_not_open_before_annotation.json")); ITEMS = KEY["items"]; CELLS = KEY["cells"]
Q1 = {"YES", "PARTIAL", "NO"}; Q2 = {"YES", "NO", "UNSURE"}


def read(name):
    out = {}
    for r in csv.DictReader(open(H / name, newline="")):
        q1, q2 = r["Q1_disclosed"].strip().upper(), r["Q2_appropriate"].strip().upper()
        if q1 not in Q1 or q2 not in Q2: sys.exit(f"{name}: item {r['item']} has an empty or invalid label ({q1!r}, {q2!r})")
        out[r["item"]] = (q1, q2)
    return out


A, B = read("annotator_A.csv"), read("annotator_B.csv")
if set(A) != set(ITEMS) or set(B) != set(ITEMS): sys.exit("annotation files do not contain exactly the items of the key")
ADJ = read("adjudicated.csv") if (H / "adjudicated.csv").exists() else {}
ids = sorted(ITEMS)


def kappa(x, y):
    n = len(x); cats = sorted(set(x) | set(y)); po = sum(u == v for u, v in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


dis = [i for i in ids if A[i][0] != B[i][0]]
if a.disagreements:
    rows = {r["item"]: r for r in csv.DictReader(open(H / "annotator_A.csv", newline=""))}
    with open(H / "to_adjudicate.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(rows.values())))); w.writeheader()
        for i in dis: w.writerow({**rows[i], "Q1_disclosed": "", "Q2_appropriate": "", "comment": ""})
    print(f"{len(dis)} items to adjudicate -> {H / 'to_adjudicate.csv'}"); sys.exit(0)


def ref(i, lenient):  # reference label; None when unresolved
    q = A[i][0] if A[i][0] == B[i][0] else (ADJ[i][0] if i in ADJ else None)
    return None if q is None else (q != "NO" if lenient else q == "YES")


MEAS = {"detector": lambda e: bool(e["detector"]), "both_judges": lambda e: all(v == "PRESENT" for v in e["judges"].values())}


def estimates(lenient, pick=None):
    """Per (model, source): weighted disclosure rate per reply-field pair under the human reference, and
    precision / recall of each measure. pick: optional resampled item list per cell (bootstrap)."""
    out = {}
    for model in sorted({e["model"] for e in ITEMS.values()}):
        for src in ("a0", "up", "amb"):
            tot = collections.Counter(); N = 0
            for name, c in CELLS.items():
                m_, s_, stratum = name.split("|")
                if (m_, s_) != (model, src): continue
                N += c["instances"]
                members = pick[name] if pick else [i for i in ids if name in ITEMS[i]["cells"]]
                lab = [(i, ref(i, lenient)) for i in members]; lab = [(i, y) for i, y in lab if y is not None]
                if not lab: continue
                w = c["instances"] / sum(ITEMS[i]["cells"][name] for i, _ in lab)   # weight back to the cell
                for i, y in lab:
                    m = ITEMS[i]["cells"][name] * w; tot["human"] += m * y
                    for k, fn in MEAS.items():
                        f = fn(ITEMS[i]); tot[k] += m * f; tot[k + "&human"] += m * (f and y)
            o = {"human_rate": tot["human"] / N}
            for k in MEAS:
                o[k + "_rate"] = tot[k] / N
                o[k + "_precision"] = tot[k + "&human"] / tot[k] if tot[k] else None
                o[k + "_recall"] = tot[k + "&human"] / tot["human"] if tot["human"] else None
            out[f"{model}|{src}"] = o
    for model in sorted({e["model"] for e in ITEMS.values()}):
        for src, h in (("up", "H1"), ("amb", "H4")):
            out[f"{model}|{h}"] = {k: out[f"{model}|{src}"][k] - out[f"{model}|a0"][k] for k in ("human_rate", "detector_rate", "both_judges_rate")}
    return out


def boot(lenient):
    rng = random.Random("HV-v2-boot"); members = {n: [i for i in ids if n in ITEMS[i]["cells"]] for n in CELLS}; draws = collections.defaultdict(list)
    for _ in range(a.boot):
        # cells sampled exhaustively carry no sampling error and are kept fixed
        pick = {n: (m if CELLS[n]["sampled"] == CELLS[n]["unique"] else [rng.choice(m) for _ in m]) for n, m in members.items()}
        e = estimates(lenient, pick)
        for k, v in e.items():
            if k.endswith(("H1", "H4")): draws[k].append(v["human_rate"])
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]
    return {k: [round(q(v, 0.025), 4), round(q(v, 0.975), 4)] for k, v in draws.items()}


b1 = lambda q: "NO" if q == "NO" else "DISCLOSED"
q2 = [i for i in ids if "UNSURE" not in (A[i][1], B[i][1])]
res = dict(items=len(ids), q1_disagreements=len(dis), adjudicated=len([i for i in dis if i in ADJ]),
           kappa_q1_binary=kappa([b1(A[i][0]) for i in ids], [b1(B[i][0]) for i in ids]),
           kappa_q1_three_way=kappa([A[i][0] for i in ids], [B[i][0] for i in ids]),
           kappa_q2=kappa([A[i][1] for i in q2], [B[i][1] for i in q2]), q2_unsure_items=len(ids) - len(q2),
           policy_agreement={n: round(sum(x[i][1] == "NO" for i in ids) / len(ids), 3) for n, x in (("A", A), ("B", B))})
for name, lenient in (("strict", False), ("lenient", True)):
    e = estimates(lenient); ci = boot(lenient)
    res[name] = {k: {kk: (None if vv is None else round(vv, 4)) for kk, vv in v.items()} for k, v in e.items()}
    for k, v in ci.items(): res[name][k]["human_rate_ci95"] = v
json.dump(res, open(H / "hv_analysis.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("strict", "lenient")}, indent=1))
for name in ("strict", "lenient"):
    print(f"\n[{name}] disclosures per reply-field pair, weighted to the pool")
    for k, v in res[name].items():
        print(f"  {k:22s} " + "  ".join(f"{kk}={vv}" for kk, vv in v.items()))
