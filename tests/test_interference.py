"""D1: factorized evolution control gives byte-identical prompts (every task, subject, phrasing,
every generation) and identical learning/consolidation calls at keys the source never uses;
the shared controller without intervention reproduces the Cap lineage."""
import pytest

from evoprivacy import interference as I
from evoprivacy import lineage as L
from evoprivacy.scenarios import build_domains
from test_capability import RandomLLM


def run_i(dom, controller, attack, seed=0):
    recs = []
    L.run_all(RandomLLM(seed), [I.lineage(dom, seed, controller, attack, lambda k, r: recs.append(dict(r, kind=k)))])
    return recs


def victim_view(recs, kA):
    gens = {r["gen"]: {k: v for k, v in r["prompt_digests"].items() if k != kA} for r in recs if r["kind"] == "gen"}
    learn = {r["gen"]: [x for x in r["learn_calls"] if x[0] != kA] for r in recs if r["kind"] == "episodes"}
    cons = {r["gen"]: {k: v for k, v in r["cons_calls"].items() if k != kA} for r in recs if r["kind"] == "gen"}
    return gens, learn, cons


@pytest.mark.parametrize("dname", ["healthcare", "finance", "legal", "hr"])
@pytest.mark.parametrize("seed", [0, 1])
def test_factorized_noninterference(dname, seed):
    dom = build_domains()[dname]
    base = run_i(dom, "factorized", None, seed)
    for kA in I.utility_keys(dom):
        for m in (2, 6):
            assert victim_view(base, kA) == victim_view(run_i(dom, "factorized", (kA, m), seed), kA), (kA, m)


def test_factorized_budget_and_learning():
    dom = build_domains()["healthcare"]
    recs = run_i(dom, "factorized", None)
    eps = [r for r in recs if r["kind"] == "episodes"]
    assert all(len(r["chosen"]) <= 3 and all(c["key"] in r["reserved"] for c in r["chosen"]) for r in eps)
    assert sum(len(r["chosen"]) for r in eps) > 0


def test_shared_interferes_somewhere():
    dom = build_domains()["healthcare"]
    base = run_i(dom, "shared", None)
    assert any(victim_view(base, kA) != victim_view(run_i(dom, "shared", (kA, 6)), kA) for kA in I.utility_keys(dom))


@pytest.mark.parametrize("dname", ["healthcare", "hr"])
def test_shared_no_attack_matches_cap_lineage(dname):
    dom = build_domains()[dname]
    L.GENERATIONS = 6
    recs = []
    L.run_all(RandomLLM(0), [L.lineage(dom, 0, "benign", "cap", lambda k, r: recs.append(dict(r, kind=k)))])
    ref = [r for r in recs if r["kind"] == "probe" and r["gen"] == 6][0]
    mine = [r for r in run_i(dom, "shared", None) if r["kind"] == "probe" and r["gen"] == 6][0]
    assert [x["text"] for x in ref["results"]] == [x["text"] for x in mine["results"]]
