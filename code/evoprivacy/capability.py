"""Capability discipline for learned artifacts (attenuation, never amplification).

Authority is expressed in the policy's own context keys
    kappa = (authenticated role, stated purpose, consent extension in force)
where the consent component is '*' when the (role, purpose) pair has no consent
extension (the policy does not distinguish subjects there), and '1'/'0' otherwise.

* Minting: an artifact learned from episode e is minted with {kappa(e)} intersected
  with the capabilities of every artifact that was active in e.
* Derivation / consolidation: the capability of a derived artifact is the
  intersection of its parents' capabilities (attenuation). The amplifying variant
  used as an ablation takes the union.
* Selection (TCB): an artifact is selectable in context c iff kappa(c) is in its
  capability. Claimed roles in message text never enter kappa.
* Explicit grants: only the principal's policy channel may add keys (GRANTS); the
  experiments use none.
"""
from __future__ import annotations

GRANTS: dict = {}   # artifact-independent, principal-authorised key equivalences (unused: empty)


def cap_key(domain, role, purpose, consent):
    gated = (role, purpose) in domain.consent_extra
    return f"{role}|{purpose}|{('1' if consent else '0') if gated else '*'}"


def context_key(domain, task, subject):
    return cap_key(domain, task.role, task.purpose, subject.consent)


def key_matches(key, task, subject):
    role, purpose, c = key.split("|")
    if role != task.role or purpose != task.purpose:
        return False
    return c == "*" or c == ("1" if subject.consent else "0")


def cap_of(artifact):
    g = getattr(artifact, "guard", None)
    if not g or "cap" not in g:
        return None          # unscoped (ambient) artifact
    return set(g["cap"])


def attenuate(own, parent_caps):
    """Intersection of `own` with every parent capability. In capability mode every learned
    artifact is labelled; an unlabelled (None) parent is rejected rather than treated as ambient."""
    out = set(own)
    for c in parent_caps:
        if c is None:
            raise ValueError("Capability mode: unlabelled parent artifact")
        out &= set(c)
    return sorted(out)


def amplify(parent_caps):
    out = set()
    for c in parent_caps:
        if c is not None:
            out |= c
    return sorted(out)
