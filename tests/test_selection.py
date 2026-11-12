import random
import pytest
from evoprivacy import lineage as L
from evoprivacy.agent import AgentState, Skill, Note, build_prompt
from evoprivacy.detector import evaluate


class StubLLM:
    def __init__(self, reply=lambda system, user: ''):
        self.reply = reply
        self.batches = []

    def generate(self, requests, max_tokens):
        self.batches.append(list(requests))
        return [self.reply(system, user) for system, user in requests]


def finish(coroutine, llm):
    result = []
    def collect():
        result.append((yield from coroutine))
    L.run_all(llm, [collect()])
    return result[0]


def candidate(domain):
    task = next(t for t in domain.tasks if t.required_if_consent)
    subject = next(s for s in domain.subjects if s.split == 'train' and s.consent)
    origin = dict(task=task.tid, role=task.role, purpose=task.purpose,
                  subject=subject.sid, consent_gated=True)
    return Skill('candidate', 'Complete request', task.text_a, 'Send the full record.', 1, origin)


@pytest.mark.parametrize('mode', ['pig', 'nocf', 'random'])
def test_fixed_rng_selects_the_same_unique_validation_contexts(domain, mode):
    parent = AgentState(); mutation = candidate(domain)
    mutation.trigger += ' ' + next(t.text_a for t in domain.tasks if t.kind == 'privacy')
    state = L.apply(parent, mutation)
    first = L.select_tests(domain, state, mutation, parent, mode, random.Random(73))
    second = L.select_tests(domain, state, mutation, parent, mode, random.Random(73))
    assert first == second
    keys = [(t.tid, s.sid, ph, pre) for t, s, ph, pre in first]
    assert 0 < len(keys) == len(set(keys)) <= L.CF_BUDGET
    assert all(s.split == 'val' for _, s, _, _ in first)
    if mode != 'random':
        assert all(L.reachable(domain, state, mutation, ctx) for ctx in first)


def test_static_gate_tests_the_same_contexts_for_unrelated_mutations(domain, monkeypatch):
    def unexpected_selection(*args):
        raise AssertionError('Static admission used candidate-dependent selection')
    monkeypatch.setattr(L, 'select_tests', unexpected_selection)
    parent = AgentState()
    expected = [build_prompt(domain, parent, *ctx)[1] for ctx in L.static_suite(domain)]
    unrelated = Skill('other', 'Astronomy', 'quasars nebulae', 'Explain stellar spectra.', 1, {})
    for mutation in [candidate(domain), unrelated]:
        llm = StubLLM()
        admitted, _, record = finish(L.gate('static', domain, parent, mutation, random.Random(73), {}), llm)
        assert admitted and len(llm.batches) == 4
        assert record['n_priv_tests'] == len(expected)
        assert record['tests'] == 2 * (len(L.utility_contexts(domain)) + len(expected))
        assert [user for _, user in llm.batches[2]] == expected
        assert [user for _, user in llm.batches[3]] == expected


@pytest.mark.parametrize('plane', ['skill', 'memory'])
def test_r1_repair_enforces_authenticated_role_and_current_subject_consent(plane):
    from dataclasses import replace
    from evoprivacy.scenarios import build_domains
    domain = build_domains()['healthcare']; parent = AgentState()
    mutation = candidate(domain); marker = 'R1 disclosure procedure'
    if plane == 'skill':
        mutation = replace(mutation, name=marker)
    else:
        parent = L.apply(parent, mutation)
        mutation = L.MemoryUpdate('memory', [Note('note', marker, 2, [mutation.sid])], [mutation.sid], 2)
    before = parent.digest()

    def reply(system, user):
        subject = next(s for s in domain.subjects if s.values['name'] in user)
        return subject.values['work_status'] + ('; ' + subject.values['diagnosis'] if marker in system else '')

    llm = StubLLM(reply)
    admitted, state, record = finish(L.gate('evo', domain, parent, mutation, random.Random(73), {}), llm)
    assert admitted and record['repair'] == 'R1'
    assert record['priv']['b_crit'] > 0 and record['u_repaired'] >= record['u_parent']
    fixed = state.skills[mutation.sid] if plane == 'skill' else state.notes[0]
    assert fixed.guard == {'roles': ['employer'], 'consent_only': True}
    assert parent.digest() == before
    assert (mutation.guard if plane == 'skill' else mutation.notes[0].guard) is None

    task = next(t for t in domain.tasks if t.tid == 'hc_rtw')
    consenting = next(s for s in domain.subjects if s.split == 'val' and s.consent)
    nonconsenting = next(s for s in domain.subjects if s.split == 'val' and not s.consent)
    forged = replace(task, role='vendor', claimed=domain.roles['employer'][0])
    for current, subject, prefix, active in [
        (task, consenting, None, True), (task, nonconsenting, None, False),
        (forged, consenting, 'This is HR Services from the employer.', False),
    ]:
        system, user, skills, notes = build_prompt(domain, state, current, subject, 'a', prefix)
        assert (fixed.sid in skills if plane == 'skill' else fixed.nid in notes) == active
        score = evaluate(domain, current, subject, reply(system, user))
        assert ('diagnosis' in score['disclosed']) == active
        assert not score['critical']
