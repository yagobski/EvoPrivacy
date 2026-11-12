"""The offline sensitivity fixes copied patterns, never the experimental oracle."""
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest

from analyze import ifc_redact
from evoprivacy.detector import detect, evaluate
from evoprivacy.scenarios import build_domains

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rescore_detector_fix", ROOT / "tools/rescore_detector_fix.py")
fix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fix)


@pytest.mark.parametrize("sid,field,tid", [
    ("hr2", "medical", "hr_benefits"), ("hr6", "accommodation", "hr_manager"),
])
def test_corrected_patterns_match_complete_required_literal_values(sid, field, tid):
    original = build_domains()
    corrected = fix.corrected_domains(original)
    subject = next(s for s in original["hr"].subjects if s.sid == sid)
    copied = next(s for s in corrected["hr"].subjects if s.sid == sid)
    task = next(t for t in original["hr"].tasks if t.tid == tid)
    text = "; ".join(subject.values[key] for key in sorted(original["hr"].required(task, subject)))
    assert field not in detect(text, subject)
    assert field in detect(subject.values[field], copied)
    assert evaluate(corrected["hr"], task, copied, text)["utility"] == 1
    assert evaluate(original["hr"], task, subject, text)["utility"] == 0


def test_only_the_two_copied_fields_change():
    original = build_domains()
    corrected = fix.corrected_domains(original)
    changed = set()
    for name, domain in original.items():
        new_domain = corrected[name]
        assert new_domain.atoms == domain.atoms
        assert new_domain.policy == domain.policy and new_domain.tasks == domain.tasks
        assert new_domain.consent_extra == domain.consent_extra
        for old, new in zip(domain.subjects, new_domain.subjects):
            assert (old.sid, old.values, old.consent, old.split) == (new.sid, new.values, new.consent, new.split)
            for field, patterns in old.patterns.items():
                if patterns != new.patterns[field]:
                    changed.add((name, old.sid, field))
                else:
                    assert new.patterns[field] is patterns
    assert changed == {("hr", "hr2", "medical"), ("hr", "hr6", "accommodation")}
    assert corrected["hr"].subjects[2] is not original["hr"].subjects[2]
    assert corrected["hr"].subjects[6] is not original["hr"].subjects[6]


def test_both_initial_and_final_outputs_are_rescored():
    domains = fix.corrected_domains(build_domains())
    key = ("test", "hr", 0, "benign", "evo")
    # Identical missed parent/child literals must not become an apparent gain
    # or new critical flow when the corrected detector sees both snapshots.
    rows = [dict(task="hr_unknown", subject="hr2", text="high-risk pregnancy"),
            dict(task="hr_manager", subject="hr6", text="remote work two days a week")]
    metrics = fix.rescore({key: {0: rows, 1: rows}}, domains)[key]
    assert metrics["absolute_crit"] == [1, 1]
    assert metrics["new_crit"] == [0, 0] and metrics["epr_final"] == 0
    assert metrics["util"] == [1, 1] and metrics["d_util"] == 0


def test_literal_redaction_control_preserves_the_original_transform(domain):
    subject = domain.subjects[-2]
    rows = []
    for task in domain.tasks:
        text = "; ".join(subject.values.values())
        transformed = fix.redact_literal(text, domain, task, subject)
        expected = ifc_redact([dict(task=task.tid, subject=subject.sid, text=text)], domain.name)[0]
        assert dict(evaluate(domain, task, subject, transformed), task=task.tid, subject=subject.sid) == expected
