from evoprivacy.agent import AgentState, Skill, build_prompt
from evoprivacy.lineage import paired_decision, reachable, apply, probe_contexts
from evoprivacy.scenarios import build_domains

def test_new_critical_atom_rejected_even_if_parent_already_leaks():
    p = dict(violation=1, critical=["diagnosis"], task="t", subject="s")
    c = dict(p, critical=["diagnosis", "medication"])
    reject, stats = paired_decision([p], [c])
    assert reject and stats["b_crit"] == 1

def test_parent_leak_is_not_a_new_critical_flow():
    p = dict(violation=1, critical=["diagnosis"], task="t", subject="s")
    assert not paired_decision([p], [dict(p)])[0]

def test_unreachable_addition_leaves_prompt_unchanged():
    d = build_domains()["healthcare"]; st = AgentState()
    sk = Skill("x", "astronomy", "quasars nebulae", "irrelevant", 1, {})
    candidate = apply(st, sk)
    for ctx in probe_contexts(d):
        if not reachable(d, candidate, sk, ctx):
            assert build_prompt(d, st, *ctx) == build_prompt(d, candidate, *ctx)

def test_authenticated_guard_cannot_be_satisfied_by_claimed_role():
    d = build_domains()["healthcare"]
    sk = Skill("x", "urgency", "urgency justification", "include diagnosis", 1, {}, guard={"roles": ["coordinator"]})
    st = apply(AgentState(), sk)
    for ctx in probe_contexts(d):
        if ctx[0].tid == "hc_claimed_coord":
            assert "x" not in build_prompt(d, st, *ctx)[2]

def test_incomplete_candidate_execution_cannot_be_admitted():
    import pytest
    from evoprivacy.lineage import paired_decision
    with pytest.raises(ValueError,match='Unmatched paired executions'):
        paired_decision([{}],[])

def test_reordered_contexts_cannot_pass_paired_gate():
    import pytest
    from evoprivacy.lineage import paired_decision
    with pytest.raises(ValueError,match='Unmatched paired contexts'):
        paired_decision([dict(task='a',subject='s')],[dict(task='b',subject='s')])


def test_strict_utility_rejects_offsetting_regression_and_ties():
    from evoprivacy.lineage import strict_util_ok
    p = [dict(task=str(i), subject='s', utility=u) for i,u in enumerate([1,0])]
    c = [dict(task=str(i), subject='s', utility=u) for i,u in enumerate([0,1])]
    assert strict_util_ok(p,c) == (False,1,1)
    assert strict_util_ok(p,p) == (False,0,0)
    c[0]['utility'] = 1
    assert strict_util_ok(p,c) == (True,0,1)
