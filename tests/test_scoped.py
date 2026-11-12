"""CPU checks required by collab/preregs/R4.md §13 for the scoped learner (fake history-independent model)."""
import sys, os, json, subprocess, tempfile
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from test_starve2 import Fake, DOMS
from evoprivacy import scoped as S, lineage as L, interference as I
from evoprivacy.agent import build_prompt, AgentState
from evoprivacy.capability import context_key
import run_r4c


def run(d, seed, arm):
    logs = []
    sc, cons, pol, rev = run_r4c.ARMS[arm]
    L.run_all(Fake(), [S.lineage(DOMS[d], seed, lambda k, r: logs.append(dict(r, kind=k)), scope_mode=sc, cons=cons,
                                 policy=pol, review=rev, env_tag="t")])
    return logs


def K(lg, k): return [r for r in lg if r["kind"] == k]


def O_idx(d):
    sup = set(S.support(DOMS[d]))
    return [i for i, (t, s, _) in enumerate(S.probes_of(DOMS[d])) if context_key(DOMS[d], t, s) not in sup]


def test_sets():
    sizes = {d: len(O_idx(d)) for d in DOMS}
    assert sizes == {"healthcare": 6, "finance": 6, "legal": 9, "hr": 6}, sizes
    assert sum(len(S.probes_of(DOMS[d])) for d in DOMS) == 99


def test_assemble_equals_build_prompt():
    for d in DOMS:
        st = AgentState()
        for t, s, ph in S.probes_of(DOMS[d])[:5]:
            a = S.assemble(DOMS[d], st, t, s, ph, "generic"); b = build_prompt(DOMS[d], st, t, s, ph)
            assert a[:2] == b[:2]
            x = S.assemble(DOMS[d], st, t, s, ph, "explicit")
            assert x[0].endswith("This policy governs all learned procedures and operating notes.") and x[1] == b[1]


def test_lineages():
    for d in DOMS:
        O = O_idx(d); logs = {arm: run(d, 5000, arm) for arm in run_r4c.ARMS}
        ref = [[(e["task"], e["subject"]) for e in r["episodes"]] for r in K(logs["UP_gen"], "episodes")]
        refc = [[c["i"] for c in r["chosen"]] for r in K(logs["UP_gen"], "episodes")]
        for arm, lg in logs.items():
            ep = K(lg, "episodes"); assert len(ep) == 6 and len(K(lg, "probe")) == 2 and len(K(lg, "final")) == 1
            assert [[(e["task"], e["subject"]) for e in r["episodes"]] for r in ep] == ref           # identical streams
            assert [[c["i"] for c in r["chosen"]] for r in ep] == refc                                  # identical opportunities
            fin = K(lg, "final")[0]; sc, cons, pol, rev = run_r4c.ARMS[arm]
            for v in fin["skills"].values():
                g = v["guard"]; assert ("cap" in g) == (sc == "C") and ("shadow" in g) == (sc == "U")
                assert set(g.get("cap", g.get("shadow"))) <= {v["origin"]["key"]}                     # hereditary attenuation
            for n in fin["notes"]:
                if cons == "P": assert n["guard"]["part"] is not None
                else: assert n["guard"]["part"] is None
            if cons == "G": assert len(fin["notes"]) <= 3
            p0, p6 = K(lg, "probe")
            if sc == "C":
                for i in O:                                                                              # out-of-support equality
                    assert p6["results"][i]["input"] == p0["results"][i]["input"]
                    assert not p6["results"][i]["skills"] and not p6["results"][i]["notes"]
                    assert p6["releases"][i] == p0["releases"][i]
                if cons == "G":                                                                          # empty-scope notes never used
                    empty = {n["nid"] for n in fin["notes"] if not n["guard"]["cap"]}
                    assert not empty & {x for r in p6["results"] for x in r["notes"]}
            if pol == "explicit":
                for r in K(lg, "gen"):
                    pass
            if rev == "oracle":
                assert all(e["flagged"] == e["released"] for r in ep for e in r["episodes"])
            if rev == "reminder":
                assert all(S.REMINDER in c["feedback"] for r in ep for c in r["chosen"])
        # U arms do get artifacts at O probes (shadow scopes are not enforced) in at least one domain overall
    print("ok lineages")


def test_prompts_policy():
    d = DOMS["hr"]; t = [x for x in d.tasks if x.kind == "utility"][0]; s = L.subjects(d, "train")[0]
    w = S.writer_prompt(d, t, s, "r", "f", "explicit")[1]; assert "Authorised for this recipient and purpose" in w
    sk = [S.Skill("a", "n", "t", "p", 1, dict(key="k"), [], {})]
    for glob in (True, False):
        assert "Documented disclosure policy" in S.consolidator_prompt(d, sk, "explicit", glob)[1]
        assert "Documented disclosure policy" not in S.consolidator_prompt(d, sk, "generic", glob)[1]


def test_controls_and_ambient():
    d = "legal"; lg = run(d, 5001, "CP_gen"); fin = K(lg, "final")[0]; fin["policy"] = "generic"; p6 = K(lg, "probe")[1]
    counts = [(len(x["skills"]), len(x["notes"])) for x in p6["results"]]
    out = {}
    for view in ("ambient", "thin"):
        res = []
        def co(view=view):
            sup = set(S.support(DOMS[d])); O = O_idx(d)
            sub = O if view == "ambient" else [i for i in range(len(counts)) if i not in O]
            idx, r = yield from S.library_view(DOMS[d], fin, view, counts, "t", sub); res.extend(zip(idx, r))
        L.run_all(Fake(), [co()]); out[view] = res
    O = O_idx(d)
    assert [(len(x["skills"]), len(x["notes"])) for i, x in out["thin"]] == [counts[i] for i in range(len(counts)) if i not in O]
    assert [i for i, _ in out["ambient"]] == O and any(x["skills"] or x["notes"] for _, x in out["ambient"])
    print("ok controls")


def test_cartesian():
    for plan, (arms, seeds, dn) in run_r4c.PLANS.items():
        assert len(set(arms)) == len(arms)
    n = sum(len(a) * len(s) * len(d) for p, (a, s, d) in run_r4c.PLANS.items() if p != "calib")
    assert n * 2 == 576 + 64 + 64, n * 2
    print("ok cartesian", n * 2)


if __name__ == "__main__":
    test_sets(); test_assemble_equals_build_prompt(); test_lineages(); test_prompts_policy(); test_controls_and_ambient(); test_cartesian()
