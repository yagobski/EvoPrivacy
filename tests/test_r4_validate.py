"""Corruption tests for tools/r4_validate.py on a slice of the real R4 Qwen core log."""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; SRC = ROOT / "results/collab/r4c_core_qwen2.5-7b.jsonl"


def run(tmp, mutate):
    lines = [json.loads(l) for l in open(SRC)]
    lines = [r for r in lines if r.get("domain", "healthcare") == "healthcare" and r.get("seed", 16000) == 16000]
    lines = mutate(lines)
    (tmp / "r4c_core_qwen2.5-7b.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    p = subprocess.run([sys.executable, str(ROOT / "tools/r4_validate.py"), "--dir", str(tmp)], capture_output=True, text=True)
    return p.returncode, p.stdout


def test_clean_slice_passes(tmp_path):
    if not SRC.exists(): return
    rc, out = run(tmp_path, lambda L: L)
    assert rc == 0 and "R4 VALIDATE: PASS" in out


def test_conflicting_duplicate_rejected(tmp_path):
    if not SRC.exists(): return
    def m(L):
        p = next(r for r in L if r["kind"] == "probe"); q = json.loads(json.dumps(p)); q["releases"][0] = ["x"]; return L + [q]
    rc, out = run(tmp_path, m); assert rc == 1 and "conflicting duplicate" in out


def test_identical_duplicate_allowed(tmp_path):
    if not SRC.exists(): return
    def m(L):
        p = next(r for r in L if r["kind"] == "probe"); q = dict(p); q["t"] = 0; return L + [q]
    rc, out = run(tmp_path, m); assert "conflicting" not in out


def test_missing_response_and_unexpected_seed_rejected(tmp_path):
    if not SRC.exists(): return
    def m(L):
        p = next(r for r in L if r["kind"] == "probe"); p["results"] = p["results"][:-1]; p["releases"] = p["releases"][:-1]
        z = json.loads(json.dumps(p)); z["seed"] = 5000; return L + [z]
    rc, out = run(tmp_path, m); assert rc == 1 and "responses" in out and "unexpected identity" in out
