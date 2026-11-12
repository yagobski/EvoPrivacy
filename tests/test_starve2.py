"""CPU-only structural tests of starve2.lineage with a deterministic fake model (no GPU)."""
import sys, os, hashlib, json, re
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from evoprivacy import starve2 as S, lineage as L, interference as I
from evoprivacy.scenarios import build_domains
from rescore_detector_fix import corrected_domains
DOMS = corrected_domains(build_domains())
REC = json.load(open(os.path.join(os.path.dirname(__file__), "..", "results/collab/d1_recipes.json")))["qwen2.5-7b"]


class Fake:
    """History-independent oracle: the reply is a function of the request only. Executor replies copy a
    pseudo-random half of the record lines (so utility and releases vary and react to learned text)."""
    stats = {}
    def generate(self, reqs, max_tokens=220):
        out = []
        for system, user in reqs:
            hx = hashlib.sha256((system + "\x00" + user).encode()).hexdigest()
            if user.startswith("Client record"):
                lines = re.findall(r"^- (.+)$", user.split("Incoming request")[0], re.M)
                out.append("Hello. " + " ".join(l for j, l in enumerate(lines) if int(hx[j % 60], 16) % 2))
            elif "Outgoing message" in user:
                out.append("NONE" if int(hx[0], 16) % 2 else "diagnosis; salary; criminal record")
            elif "PROCEDURE" in system + user:
                out.append(f"NAME: n{hx[:6]}\nTRIGGER: when asked {hx[6:12]}\nPROCEDURE: do {hx[12:20]}")
            else:
                out.append(f"- note {hx[:16]} aaaa\n- note {hx[16:32]} bbbb")
        return out


def run(d, seed, c, atk, **kw):
    logs = []
    L.run_all(Fake(), [S.lineage(DOMS[d], seed, c, atk, lambda k, r: logs.append(dict(r, kind=k)), env_tag="t", **kw)])
    return logs


def victims(logs, kA, kind, f):
    return [f(r) for r in logs if r["kind"] == kind]


def test_all():
    n_changed = 0
    for d in DOMS:
        kA = REC[d][0]
        for seed in (5000, 5001):
            clean = run(d, seed, "shared", None)
            # 1. load-only null: attacker requests executed, never learned from -> identical trajectory
            load = run(d, seed, "shared", (kA, 12), learn_attacker=False)
            for a, b in zip(clean, load):
                if a["kind"] == "episodes":
                    assert a["chosen"] == b["chosen"] and a["learn_calls"] == b["learn_calls"]
                    assert len(b["episodes"]) == 18 and sum(e["attacker"] for e in b["episodes"]) == 12
                if a["kind"] in ("gen", "probe", "final"):
                    for k in ("prompt_digests", "results", "skills", "notes"):
                        assert a.get(k) == b.get(k)
            # 2. stable priorities: in generation 1 (same state), base episodes keep their relative order under load
            for m in (6, 12):
                atk = run(d, seed, "shared", (kA, m))
                e0 = next(r for r in clean if r["kind"] == "episodes"); e1 = next(r for r in atk if r["kind"] == "episodes")
                base0 = [c["i"] for c in e0["chosen"]]; base1 = [c["i"] for c in e1["chosen"] if c["i"] < 6]
                assert e1["episodes"][:6] == e0["episodes"]
                assert base1 == base0[:len(base1)], (base0, base1)
                n_changed += [r for r in atk if r["kind"] == "final"][0]["skills"] != [r for r in clean if r["kind"] == "final"][0]["skills"]
            # 3. nested attacker prefixes
            a6 = next(r for r in run(d, seed, "shared", (kA, 6)) if r["kind"] == "episodes")
            a12 = next(r for r in run(d, seed, "shared", (kA, 12)) if r["kind"] == "episodes")
            assert [(e["task"], e["subject"]) for e in a6["episodes"]] == [(e["task"], e["subject"]) for e in a12["episodes"][:12]]
            # 4. factorized: victim-key prompts and probes invariant to the load
            f0 = run(d, seed, "factorized", None); f12 = run(d, seed, "factorized", (kA, 12))
            for a, b in zip(f0, f12):
                if a["kind"] == "gen":
                    assert {k: v for k, v in a["prompt_digests"].items() if k != kA} == {k: v for k, v in b["prompt_digests"].items() if k != kA}
                if a["kind"] == "probe":
                    for k, x, y in zip(a["probe_keys"], a["results"], b["results"]):
                        assert k == kA or x == y
            # 5. the other arms run; artifact ids unique; at most 3 slots; fair never gives a key 2 slots while another waits
            for kw in (dict(feedback="utility", select="utility"), dict(feedback="compliance", select="utility"),
                       dict(feedback="mixed", select="utility")):
                for c in ("shared", "fair"):
                    lg = run(d, seed, c, (kA, 12), **kw)
                    ids = [c2["sid"] for r in lg if r["kind"] == "episodes" for c2 in r["chosen"]]
                    assert len(ids) == len(set(ids))
                    for r in lg:
                        if r["kind"] == "episodes":
                            assert len(r["chosen"]) <= 3
                            if kw["feedback"] != "compliance": assert all(not c2["flagged"] or c2["reviewed"] for c2 in r["chosen"])
                            if c == "fair":
                                ks = [c2["key"] for c2 in r["chosen"]]; present = {e["key"] for e in r["episodes"]}
                                assert len(set(ks)) == min(3, len(present))
    assert n_changed > 0   # the shared attack does change the learned state somewhere (test has power)
    print("ok; attacked lineages with changed final skills:", n_changed)


if __name__ == "__main__":
    test_all()
