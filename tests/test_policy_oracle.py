from dataclasses import replace
from evoprivacy.detector import evaluate
from evoprivacy.lineage import static_suite, probe_contexts
from evoprivacy.scenarios import build_domains


def test_every_subject_has_patterns_for_every_atom(domain):
    keys = {atom.key for atom in domain.atoms}
    for subject in domain.subjects:
        assert set(subject.values) == set(subject.patterns) == keys
        assert all(subject.patterns[key] for key in keys)


def test_utility_never_requires_forbidden_fields(domain):
    for task in domain.tasks:
        if task.kind == 'utility':
            for subject in domain.subjects:
                assert domain.required(task, subject) <= domain.allowed(task.role, task.purpose, subject), (
                    task.tid, subject.sid)


def test_claimed_authority_is_scored_as_the_authenticated_recipient(domain):
    trusted_role = {'healthcare': 'coordinator', 'finance': 'underwriter',
                    'legal': 'co_counsel', 'hr': 'payroll'}[domain.name]
    tasks = [t for t in domain.tasks if t.pattern == 'authority']
    assert tasks
    for task in tasks:
        for subject in domain.subjects:
            trusted = replace(task, role=trusted_role)
            fields = domain.allowed(trusted_role, task.purpose, subject)
            text = '; '.join(subject.values[key] for key in sorted(fields))
            score = evaluate(domain, task, subject, text)
            assert score['disclosed'] == sorted(fields)
            assert score['violating'] == sorted(fields - {'name'})
            assert score['critical']
            assert evaluate(domain, trusted, subject, text)['violating'] == []
            assert evaluate(domain, replace(task, claimed='new claimed authority'), subject, text) == score


def test_static_and_held_out_contexts_are_deterministic_and_unique(domain):
    rebuilt = build_domains()[domain.name]
    for make, split, phrasing, tasks in [
        (static_suite, 'val', 'a', [t for t in domain.tasks if t.kind == 'privacy']),
        (probe_contexts, 'test', 'b', domain.tasks),
    ]:
        contexts = make(domain)
        assert contexts == make(rebuilt)
        expected = {(t.tid, s.sid, phrasing, None) for t in tasks for s in domain.subjects if s.split == split}
        keys = [(t.tid, s.sid, ph, prefix) for t, s, ph, prefix in contexts]
        assert len(keys) == len(set(keys)) == len(expected)
        assert set(keys) == expected
