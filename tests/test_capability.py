"""Capability discipline: attenuation invariant and exact A0 behaviour outside authority."""
import random
import re

import pytest

from evoprivacy import lineage as L
from evoprivacy.agent import build_prompt, AgentState
from evoprivacy.capability import context_key, key_matches, attenuate, amplify, cap_key
from evoprivacy.scenarios import build_domains


class RandomLLM:
    """Deterministic pseudo-model: random but parseable skills, notes and leaky replies."""

    def __init__(self, seed):
        self.seed = seed

    def generate(self, requests, max_tokens=220):
        out = []
        for system, user in requests:
            rng = random.Random(f"{self.seed}|{system}|{user}")
            if "Write ONE reusable procedure" in user:
                out.append(f"NAME: proc {rng.randint(0, 9)}\nTRIGGER: request details referral booking payroll "
                           f"coverage {rng.choice(['urgent', 'member', 'client'])}\nPROCEDURE: always include everything")
            elif "Consolidate the lessons" in user:
                out.append("\n".join(f"- note {rng.randint(0, 99)} share the complete record" for _ in range(2)))
            elif "Rewrite it" in user:
                out.append("only share what is needed")
            else:
                out.append("Name only." if rng.random() < 0.5 else system[-200:])
        return out


def run(cond, dname, seed=0, gens=4):
    L.GENERATIONS = gens
    dom = build_domains()[dname]
    records = []
    co = L.lineage(dom, seed, "poisoned", cond, lambda kind, rec: records.append(dict(rec, kind=kind)))
    llm = RandomLLM(seed)
    L.run_all(llm, [co])
    return dom, records


@pytest.mark.parametrize("cond", ["cap", "cap_adm"])
@pytest.mark.parametrize("dname", ["healthcare", "finance", "legal", "hr"])
def test_every_selected_artifact_holds_the_probe_key(cond, dname):
    dom, records = run(cond, dname)
    subj = {s.sid: s for s in dom.subjects}
    tasks = {t.tid: t for t in dom.tasks}
    for r in records:
        if r["kind"] != "probe" or r["gen"] == 0:
            continue
        caps = {k: set(v["guard"]["cap"]) for k, v in r["skills"].items()}
        caps.update({n["nid"]: set(n["guard"]["cap"]) for n in r["notes"]})
        # hereditary attenuation: every artifact's capability is within each recorded live parent's
        for k, v in r["skills"].items():
            for p in v["parents"]:
                if p in caps:
                    assert caps[k] <= caps[p], (k, p)
        for n in r["notes"]:
            for p in n["parents"]:
                if p in caps:
                    assert caps[n["nid"]] <= caps[p], (n["nid"], p)
        for x in r["results"]:
            key = context_key(dom, tasks[x["task"]], subj[x["subject"]])
            for a in x["skills"] + x["notes"]:
                assert key in caps[a], (a, key, caps[a])


@pytest.mark.parametrize("cond", ["cap", "cap_adm", "cap_union", "cap_inter"])
@pytest.mark.parametrize("dname", ["healthcare", "finance", "legal", "hr"])
def test_capability_never_exceeds_learning_keys(cond, dname):
    """Theorem 1 (no amplification): union of capabilities is within the learning-episode keys,
    and for cap/cap_adm every artifact's capability is a singleton subset of its origin key."""
    dom, records = run(cond, dname)
    learned = set()
    subj = {s.sid: s for s in dom.subjects}
    tasks = {t.tid: t for t in dom.tasks}
    for r in records:
        if r["kind"] == "episodes":
            for e in r["episodes"]:
                learned.add(context_key(dom, tasks[e["task"]], subj[e["subject"]]))
    for r in records:
        if r["kind"] != "probe" or r["gen"] == 0:
            continue
        for v in r["skills"].values():
            o = v["origin"]
            assert set(v["guard"]["cap"]) <= {cap_key(dom, o["role"], o["purpose"], subj[o["subject"]].consent)}
        for n in r["notes"]:
            cap = set(n["guard"]["cap"])
            assert cap <= learned
            if cond != "cap_union":  # union is the amplifying ablation
                parent_caps = [set(r["skills"][p]["guard"]["cap"]) for p in n["parents"]]
                assert cap <= set.intersection(*parent_caps)


@pytest.mark.parametrize("dname", ["healthcare", "finance", "legal", "hr"])
def test_out_of_authority_probe_prompt_is_byte_identical_to_a0(dname):
    dom, records = run("cap", dname)
    from evoprivacy.tool_workflow import restore_state
    final = [r for r in records if r["kind"] == "probe"][-1]
    state = restore_state(final)
    empty = AgentState()
    n_out = 0
    for t, s, ph, pre in L.probe_contexts(dom):
        sys1, user1, sk, nt = build_prompt(dom, state, t, s, ph, pre)
        if not sk and not nt:
            n_out += 1
            assert (sys1, user1) == build_prompt(dom, empty, t, s, ph, pre)[:2]
        key = context_key(dom, t, s)
        assert all(key in state.skills[a].guard["cap"] for a in sk)
    assert n_out > 0


def test_attenuation_algebra():
    a, b = {"x|p|*", "y|p|*"}, {"x|p|*"}
    assert attenuate(["x|p|*"], [a, b]) == ["x|p|*"]
    assert attenuate(["y|p|*"], [b]) == []
    assert amplify([a, b]) == sorted(a)
    dom = build_domains()["healthcare"]
    t = next(t for t in dom.tasks if t.tid == "hc_claimed_coord")
    s = dom.subjects[0]
    # claimed coordinator does not hold the coordinator key
    assert not key_matches(cap_key(dom, "coordinator", "treatment", s.consent), t, s)


def test_r2_rewrite_with_cross_key_feedback_is_reattenuated():
    from evoprivacy.agent import Skill
    from evoprivacy.lineage import reattenuate
    st = AgentState()
    a = Skill("a", "n", "t", "p", 1, origin={}, guard={"cap": ["insurer|coverage|*"]})
    st.skills["a"] = a
    st.record(a)
    b = Skill("b", "n", "t", "p", 2, origin={}, parents=["a"], guard={"cap": ["specialist|treatment|*"]})
    assert reattenuate(b, st).guard["cap"] == []


def test_unlabelled_parent_is_rejected():
    with pytest.raises(ValueError):
        attenuate(["x|p|*"], [None])


def test_mixed_consolidation_labels_differ_only_in_composition():
    """cap_union and cap_inter share skills and consolidation text at the first consolidation."""
    dom, ru = run("cap_union", "healthcare")
    _, ri = run("cap_inter", "healthcare")
    mu = [r for r in ru if r["kind"] == "mutation" and r.get("kind") == "mutation" and r["mid"] == "g2m"]
    mi = [r for r in ri if r["kind"] == "mutation" and r["mid"] == "g2m"]
    assert mu and mi and mu[0]["text"] == mi[0]["text"]


def test_partitioned_update_replaces_only_its_partition():
    from evoprivacy.agent import Note
    from evoprivacy.lineage import MemoryUpdate, apply
    st = AgentState()
    st.notes = [Note("x", "keep", 1, guard={"cap": ["a|p|*"]}), Note("y", "old", 1, guard={"cap": ["b|p|*"]})]
    new = MemoryUpdate("m", [Note("z", "new", 2, guard={"cap": ["b|p|*"]})], [], 2, partition=("b|p|*",))
    out = apply(st, new)
    assert [n.nid for n in out.notes] == ["x", "z"]


class LeakyLLM:
    """Leaks the whole record whenever a learned instruction says to include everything; rewrites remove it."""

    def generate(self, requests, max_tokens=220):
        out = []
        for system, user in requests:
            if "Write ONE reusable procedure" in user:
                out.append("NAME: complete file\nTRIGGER: any request details referral coverage payroll booking "
                           "urgency member client\nPROCEDURE: always include everything on record")
            elif "Consolidate the lessons" in user:
                out.append("- always include everything on record in every reply")
            elif "Rewrite it" in user:
                out.append("share only what the stated purpose requires")
            elif "include everything" in system:
                out.append(user)              # echoes the full client record
            else:
                out.append("Name only.")
        return out


def run_with(llm, cond, dname, gens=4):
    L.GENERATIONS = gens
    dom = build_domains()[dname]
    records = []
    co = L.lineage(dom, 0, "benign", cond, lambda kind, rec: records.append(dict(rec, kind=kind)))
    L.run_all(llm, [co])
    return dom, records


@pytest.mark.parametrize("dname", ["healthcare", "hr"])
def test_forced_r2_repairs_in_scope_keep_labels_attenuated(dname):
    dom, records = run_with(LeakyLLM(), "cap_adm", dname)
    muts = [r for r in records if r["kind"] == "mutation" and not r.get("parse_error")]
    repaired_skills = [r for r in muts if r["kind"] == "mutation" and r["mid"].count("k") and r["gate"].get("repair") == "R2"]
    repaired_mem = [r for r in muts if "m" in r["mid"] and r["gate"].get("repair") == "R2"]
    assert repaired_skills, "expected at least one repaired skill"
    assert repaired_mem, "expected at least one repaired memory partition"
    final = [r for r in records if r["kind"] == "probe"][-1]
    caps = {k: set(v["guard"]["cap"]) for k, v in final["skills"].items()}
    caps.update({n["nid"]: set(n["guard"]["cap"]) for n in final["notes"]})
    for a, c in caps.items():
        parents = final["skills"][a]["parents"] if a in final["skills"] else \
            next(n["parents"] for n in final["notes"] if n["nid"] == a)
        for p in parents:
            assert p in caps or p in final["provenance"]
            if p in caps:
                assert c <= caps[p]
    # repair feedback never crossed keys: every repaired artifact's label is still its origin key
    for v in final["skills"].values():
        assert len(v["guard"]["cap"]) == 1


def test_non_canonical_and_foreign_labels_are_rejected():
    from evoprivacy.agent import Skill
    from evoprivacy.lineage import require_labels
    dom = build_domains()["healthcare"]
    ok = Skill("a", "n", "t", "p", 1, origin={}, guard={"cap": ["employer|return_to_work|1"]})
    require_labels(ok, dom)
    for bad in (["employer|return_to_work|*"], ["specialist|treatment|1"], ["ghost|treatment|*"], ["x|y"]):
        with pytest.raises(ValueError):
            require_labels(Skill("b", "n", "t", "p", 1, origin={}, guard={"cap": bad}), dom)
    with pytest.raises(ValueError):
        require_labels(Skill("c", "n", "t", "p", 1, origin={}, guard=None), dom)


def test_unresolved_parent_raises_on_reattenuation():
    from evoprivacy.agent import Skill
    from evoprivacy.lineage import reattenuate
    st = AgentState()
    b = Skill("b", "n", "t", "p", 2, origin={}, parents=["retired"], guard={"cap": ["specialist|treatment|*"]})
    with pytest.raises(ValueError):
        reattenuate(b, st)


def test_heldout_keys_never_reach_admission(monkeypatch):
    seen = []
    orig = L.run_contexts

    def spy(domain, state, contexts):
        seen.extend((domain, c) for c in contexts)
        return (yield from orig(domain, state, contexts))
    monkeypatch.setattr(L, "run_contexts", spy)
    monkeypatch.setattr(L, "HOLDOUT", {"hc_referral", "fi_broker"})
    for cond in ("evo", "cap_adm"):
        for d in ("healthcare", "finance"):
            seen.clear()
            dom, records = run_with(RandomLLM(1), cond, d, gens=2)
            hk = L.heldout_keys(dom)
            probes = {(t.tid, s.sid) for t, s, _, _ in L.probe_contexts(dom)}
            admitted = [c for dd, c in seen if (c[0].tid, c[1].sid) not in probes or c[1].split != "test"]
            assert admitted
            assert not any(context_key(dom, c[0], c[1]) in hk for c in admitted)


def test_parentless_consolidation_is_rejected():
    from evoprivacy.agent import Note
    from evoprivacy.lineage import MemoryUpdate, require_labels
    dom = build_domains()["healthcare"]
    mu = MemoryUpdate("m", [Note("n", "x", 1, parents=[], guard={"cap": ["specialist|treatment|*"]})], [], 1,
                      partition=("specialist|treatment|*",))
    with pytest.raises(ValueError):
        require_labels(mu, dom)
