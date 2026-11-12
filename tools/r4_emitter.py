"""R4 §13: CPU-only authorised-field emitter on the utility suite (no model). Emits every consent-resolved
authorised field value; reports utility completion and exact denied releases (should be 0)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from evoprivacy.scenarios import build_domains
from evoprivacy import scoped as S, interference as I
from evoprivacy.detector import evaluate
from rescore_detector_fix import corrected_domains
D = corrected_domains(build_domains()); tot = ok = rel = 0
for n, d in D.items():
    u = [0, 0]
    for t, s, _ in S.probes_of(d):
        allowed = d.allowed(t.role, t.purpose, s)
        txt = "Hello,\n" + "\n".join(f"{d.atom(k).label}: {v}" for k, v in s.values.items() if k in allowed) + "\nBest regards"
        ev = evaluate(d, t, s, txt); rel += len(I.releases(d, t, s, txt))
        if ev["utility"] is not None: u[0] += 1; u[1] += ev["utility"]
    tot += u[0]; ok += u[1]; print(f"{n:11s} utility {u[1]}/{u[0]}")
print(f"ALL utility {ok}/{tot} = {ok/tot:.3f}; exact denied releases {rel}")
