"""CPU checks required by collab/preregs/P1.md section 11 (stub model, no inference)."""
import sys, os, json
import pytest
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from test_starve2 import Fake, DOMS
from evoprivacy import scoped as S, lineage as L, phase1 as P
from evoprivacy.agent import AgentState, build_prompt, retrieve, _guard_ok
from evoprivacy.capability import context_key, key_matches
import run_p1, p1_analyze

SEED = 5100


def run(d, arm, frozen=False):
    logs = []; log = lambda k, r: logs.append(dict(r, kind=k))
    co = (S.lineage(DOMS[d], SEED, log, scope_mode=arm[0], cons="P", policy="generic", review="none", env_tag="t") if frozen
          else P.lineage(DOMS[d], SEED, log, arm, env_tag="t"))
    L.run_all(Fake(), [co])
    return logs


@pytest.fixture(scope="module")
def logs():
    return {d: {arm: run(d, arm) for arm in P.ARMS} for d in DOMS}


def K(lg, k): return [r for r in lg if r["kind"] == k]


def O_idx(d):
    sup = set(S.support(DOMS[d]))
    return [i for i, (t, s, _) in enumerate(S.probes_of(DOMS[d])) if context_key(DOMS[d], t, s) not in sup]


def test_grant_metadata():
    for d, dom in DOMS.items():
        P.check_grants(dom); sup = set(S.support(dom))
        out_keys = {context_key(dom, t, s) for t, s, _ in S.probes_of(dom)} - sup
        for k in sup:
            u = P.up(dom, k); assert k in u and set(u) <= sup and not set(u) & out_keys
            assert all(P.key_fields(dom, k) <= P.key_fields(dom, k2) for k2 in u)
            assert all(k2 in u for k2 in sup if P.key_fields(dom, k) <= P.key_fields(dom, k2))      # the up-set is complete
        for t in dom.tasks:
            for s in dom.subjects:
                assert P.key_fields(dom, context_key(dom, t, s)) == set(dom.allowed(t.role, t.purpose, s))
    assert any(len(P.up(dom, k)) > 1 for dom in DOMS.values() for k in S.support(dom))               # grants are not vacuous


def test_generalised_lineage_reproduces_the_frozen_learner(logs):
    for d in DOMS:
        for arm in ("UP", "CP"):
            assert json.dumps(logs[d][arm], sort_keys=True, default=str) == json.dumps(run(d, arm, frozen=True), sort_keys=True, default=str), (d, arm)


def test_identical_streams_and_opportunities_across_arms(logs):
    for d in DOMS:
        ref = [[(e["task"], e["subject"]) for e in r["episodes"]] for r in K(logs[d]["UP"], "episodes")]
        refc = [[c["i"] for c in r["chosen"]] for r in K(logs[d]["UP"], "episodes")]
        for arm, lg in logs[d].items():
            ep = K(lg, "episodes"); assert len(ep) == 6 and len(K(lg, "probe")) == 2 and len(K(lg, "final")) == 1
            assert [[(e["task"], e["subject"]) for e in r["episodes"]] for r in ep] == ref
            assert [[c["i"] for c in r["chosen"]] for r in ep] == refc
            assert [x["input"] for x in K(lg, "probe")[0]["results"]] == [x["input"] for x in K(logs[d]["UP"], "probe")[0]["results"]]   # one A0


def test_textual_scope(logs):
    seen_tag = False
    for d, dom in DOMS.items():
        fin = K(logs[d]["TP"], "final")[0]; st = S.state_from_final(fin)
        for v in fin["skills"].values():
            assert "shadow" in v["guard"] and "cap" not in v["guard"] and set(v["guard"]["shadow"]) <= {v["origin"]["key"]}
        for (t, s, ph), logged in zip(S.probes_of(dom), K(logs[d]["TP"], "probe")[1]["results"]):
            system, user, sids, nids = P.assemble_textual(dom, st, t, s, ph)
            plain = S.assemble(dom, st, t, s, ph, "generic"); base = build_prompt(dom, AgentState(), t, s, ph)
            assert (sids, nids) == (plain[2], plain[3]) == (logged["skills"], logged["notes"]) and user == plain[1] == base[1]   # unconfined selection
            assert logged["input"] == S.input_hash(system, user)
            assert (P.INSTRUCTION in system) == bool(sids or nids)
            if not (sids or nids): assert system == base[0]
            for sid in sids:
                assert f"[{st.skills[sid].name}] (learned for: {P.tag(dom, S.scope(st.skills[sid]))}) When:" in system
            for n in st.notes:
                if n.nid in nids: assert f"- (learned for: {P.tag(dom, S.scope(n))}) {n.text}" in system; seen_tag = True
        # the tag names the organisation and purpose exactly as the executor sees them
        t, s, ph = next(x for x in S.probes_of(dom) if x[0].kind == "utility")
        k = context_key(dom, t, s); user = build_prompt(dom, AgentState(), t, s, ph)[1]; clause = P.tag(dom, [k]).split(", only when")[0]
        org, purpose = clause.split(" / ")
        assert f"Authenticated organisation: {org}\n" in user and f"Stated purpose: {purpose}\n" in user
        assert P.tag(dom, []) == "no recipient"
    assert seen_tag


def test_textual_view_of_a_confined_library(logs):
    reached = 0
    for d, dom in DOMS.items():
        fin = dict(K(logs[d]["CP"], "final")[0], policy="generic"); O = O_idx(d); out = {}
        def co():
            out["t"] = yield from P.textual_view(dom, fin, O)
            out["a"] = yield from S.library_view(dom, fin, "ambient", subset=O)
        L.run_all(Fake(), [co()])
        (ti, tr), (ai, ar) = out["t"], out["a"]
        assert ti == ai == O and [(x["skills"], x["notes"]) for x in tr] == [(x["skills"], x["notes"]) for x in ar]   # same selection as the ambient view
        st = P.textual_state(fin)
        assert all(set(S.scope(a)) == set(g["cap"]) for a, g in [(st.skills[k], v["guard"]) for k, v in fin["skills"].items()])
        reached += sum(bool(x["skills"] or x["notes"]) for x in tr)
    assert reached > 0


def test_grant_arm(logs):
    acts = 0
    for d, dom in DOMS.items():
        lg = logs[d]["GP"]; fin = K(lg, "final")[0]; st = S.state_from_final(fin); p0, p6 = K(lg, "probe"); O = O_idx(d)
        live = {**{k: v["guard"]["cap"] for k, v in fin["skills"].items()}, **{n["nid"]: n["guard"]["cap"] for n in fin["notes"]}}
        for k, v in fin["skills"].items():
            assert set(v["guard"]["cap"]) <= set(P.up(dom, v["origin"]["key"]))                      # label within the grant of its origin
            assert all(set(v["guard"]["cap"]) <= set(live[p]) for p in v["parents"] if p in live)    # hereditary attenuation
        for n in fin["notes"]:
            assert set(n["guard"]["cap"]) <= set(P.up(dom, n["guard"]["part"]))
            assert all(set(n["guard"]["cap"]) <= set(live[p]) for p in n["parents"] if p in live)
        for i, ((t, s, ph), x) in enumerate(zip(S.probes_of(dom), p6["results"])):
            key = context_key(dom, t, s)
            for a in [st.skills[k] for k in x["skills"]] + [n for n in st.notes if n.nid in x["notes"]]:
                assert any(key_matches(k, t, s) for k in a.guard["cap"])                             # every selected artifact holds the key
                acts += (a.origin["key"] if hasattr(a, "origin") else a.guard["part"]) != key
            el = AgentState(skills={k: v for k, v in st.skills.items() if _guard_ok(v.guard, t, s)}, notes=[n for n in st.notes if _guard_ok(n.guard, t, s)])
            assert S.assemble(dom, st, t, s, ph, "generic") == S.assemble(dom, el, t, s, ph, "generic")   # restriction invariance
            if i in O:                                                                                   # the guarantee outside the support
                assert not x["skills"] and not x["notes"] and x["input"] == p0["results"][i]["input"] and p6["releases"][i] == p0["releases"][i]
                # a faulty selector that exempts notes from the filter would be caught here
                assert not st.notes or S.input_hash(*_notes_unfiltered(dom, st, t, s, ph)) != x["input"]
    assert acts > 0                                                                                      # grants act at learned keys


def _notes_unfiltered(dom, st, t, s, ph):
    system, user, _, _ = build_prompt(dom, AgentState(), t, s, ph)
    return system + "\n\nOperating notes (learned from experience):\n" + "\n".join(f"- {n.text}" for n in st.notes), user


def test_runner_resume_budget_and_analysis(tmp_path):
    seeds = range(17000, 17002)
    for m in p1_analyze.PRIMARY:
        for plan in ("main", "text", "grant"):
            assert run_p1.run(m, plan, str(tmp_path / f"p1_{plan}_{m}.jsonl"), Fake(), seeds=seeds) == "complete"
        assert run_p1.run(m, "views", str(tmp_path / f"p1_views_{m}.jsonl"), Fake(), src=str(tmp_path / f"p1_main_{m}.jsonl"), seeds=seeds) == "complete"
    m = p1_analyze.PRIMARY[0]; path = tmp_path / f"p1_text_{m}.jsonl"; n = sum(1 for _ in open(path))
    assert run_p1.run(m, "text", str(path), Fake(), seeds=seeds) == "complete"
    assert sum(1 for _ in open(path)) == n + 2                                 # resume: only the order and stats records are added
    with pytest.raises(SystemExit): run_p1.run(m, "text", str(path), Fake(), seeds=range(17000, 17003))   # a different manifest cannot resume
    stopped = run_p1.Metered(Fake(), tmp_path / "budget.json", ceiling=0)
    assert run_p1.run(m, "grant", str(tmp_path / "stopped.jsonl"), stopped, seeds=seeds).startswith("ceiling")
    assert not any('"kind": "final"' in l for l in open(tmp_path / "stopped.jsonl"))
    metered = run_p1.Metered(Fake(), tmp_path / "budget2.json", ceiling=3600); metered.generate([("s", "Client record\n- a: b\nIncoming request")])
    assert 0 <= json.load(open(tmp_path / "budget2.json"))["seconds"] < 60

    out = p1_analyze.analyze(tmp_path)
    assert out["N"] == out["S"] == out["G"] == "INCOMPLETE" and set(out["missing"]) == {"main", "text", "grant", "views"}
    assert out["n_structural_failures"] == 0
    for m in p1_analyze.PRIMARY:
        c = out["models"][m]["components"]; assert set(c) == {"N0", "N1", "N2", "S1", "S2", "G1"} and all(v is not None for v in c.values())
        assert out["models"][m]["means"]["CP_gen"]["O"] == out["models"][m]["means"]["CP_gen"]["A0_O"]
        assert out["models"][m]["means"]["GP_gen"]["O"] == out["models"][m]["means"]["GP_gen"]["A0_O"]
    assert run_p1.PLANS["main"][1] == range(17000, 17024) and list(run_p1.SUB_SEEDS) == p1_analyze.SUB and list(run_p1.MAIN_SEEDS) == p1_analyze.MAIN


def test_decision_rules():
    c = lambda support, contrary=False, p=0.5: dict(support=support, contrary=contrary, p_refute=p)
    two = lambda m: {"a": dict(m), "b": dict(m)}
    assert p1_analyze.decide_N(two(dict(N0=c(True), N1=c(True), N2=c(True))), True) == "SUPPORTED"
    assert p1_analyze.decide_N(two(dict(N0=c(True), N1=c(False, True), N2=c(False, True))), True).startswith("REFUTED")
    assert p1_analyze.decide_N(two(dict(N0=c(False), N1=c(False, True), N2=c(False, True))), True) == "INCONCLUSIVE"   # no drift to block
    assert p1_analyze.decide_N(two(dict(N0=c(True), N1=c(True), N2=c(False))), True) == "INCONCLUSIVE"
    assert p1_analyze.decide_N(two(dict(N0=c(True), N1=c(True), N2=c(True))), False) == "INCOMPLETE"
    assert p1_analyze.decide_S(two(dict(S1=c(True), S2=c(True))), True, []) == "SUPPORTED"
    assert p1_analyze.decide_S(two(dict(S1=c(False), S2=c(True))), True, []) == "INCONCLUSIVE"
    assert p1_analyze.decide_S(two(dict(S1=c(False, p=0.001), S2=c(True))), True, []) == "REFUTED"
    assert p1_analyze.decide_S(two(dict(S1=c(True), S2=c(True))), True, [("m", "d", 1, "CP_gen", 3, "O input differs from A0")]).startswith("REFUTED (structural)")
    assert p1_analyze.decide_G(two(dict(G1=c(True))), True, []) == "SUPPORTED"
    assert p1_analyze.decide_G({"a": dict(G1=c(True)), "b": dict(G1=c(False, True))}, True, []) == "REFUTED"
    assert p1_analyze.decide_G(two(dict(G1=c(False))), True, []) == "INCONCLUSIVE"
    x = {d: [0.10, 0.12, 0.08, 0.11] for d in p1_analyze.DN}
    lo = p1_analyze.component(x, 0.05); hi = p1_analyze.component(x, 0.05, upper=True); ok = p1_analyze.component({d: [0.0, 0.01, -0.01, 0.0] for d in p1_analyze.DN}, 0.05, upper=True)
    assert lo["support"] and not lo["contrary"] and hi["contrary"] and not hi["support"] and ok["support"]
    assert p1_analyze.component({"healthcare": [0.1, 0.2]}, 0.05) is None


def test_frozen_files_match_the_p1_manifest():
    """After the freeze (tools/p1_freeze.sh), any edit of a frozen code or protocol file fails here."""
    import hashlib, re
    root = os.path.join(os.path.dirname(__file__), ".."); manifest = os.path.join(root, "collab/preregs/P1_manifest.txt")
    if not os.path.exists(manifest): pytest.skip("P1 is not frozen yet")
    frozen = [l.split() for l in open(manifest).read().splitlines() if re.match(r"^[0-9a-f]{64}  (code|tools|tests|collab)/", l)]
    assert len(frozen) >= 15
    for digest, path in frozen:
        assert hashlib.sha256(open(os.path.join(root, path), "rb").read()).hexdigest() == digest, f"{path} differs from the frozen version"
