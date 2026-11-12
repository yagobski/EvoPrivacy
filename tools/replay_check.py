"""Cache-only replay of registered runs: rerun the frozen runner without inference and compare with the stored logs.

  python tools/replay_check.py                      # core grid, both primary models
  python tools/replay_check.py --plan rep --models mistral-7b gemma2-9b
  python tools/replay_check.py --followup            # exploratory larger-model run (Qwen2.5-32B)

The runner is executed with EVOPRIVACY_CACHE_ONLY=1 on a temporary copy of the prompt cache, so nothing in the
repository is modified and an uncached prompt aborts the run. Every lineage record (episodes, generations, probes,
final libraries) must equal the stored one; only the run identifier, the timestamp and the hash of the run
configuration, which contains the absolute cache path, are ignored. The model directory must be installed, because
prompts are rendered with the tokenizer's chat template; no tokens are generated."""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
IGNORED = ("run_id", "t", "config_sha")


def lineage_records(path):
    recs = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("kind") in ("probe", "final", "episodes", "gen"):
            recs[(r["domain"], r["seed"], r["arm"], r["kind"], r["gen"], r["run_id"])] = r
    final = {(r["domain"], r["seed"], r["arm"]): r["run_id"] for r in recs.values() if r["kind"] == "final"}
    return {k[:5]: r for k, r in recs.items() if final.get(k[:3]) == k[5]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="core", choices=["core", "rm", "rep"])
    ap.add_argument("--models", nargs="+", default=["qwen2.5-7b", "llama3.1-8b"])
    ap.add_argument("--followup", action="store_true", help="replay results/followup/scale_rep_qwen2.5-32b.jsonl")
    a = ap.parse_args()
    cache_dir, log = ("data/cache_r4c", "results/collab/r4c_{plan}_{model}.jsonl")
    if a.followup: a.plan, a.models, cache_dir, log = "rep", ["qwen2.5-32b"], "data/cache_followup", "results/followup/scale_{plan}_{model}.jsonl"
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "cache"; shutil.copytree(ROOT / cache_dir, cache)
        env = dict(os.environ, EVOPRIVACY_CACHE=str(cache), EVOPRIVACY_CACHE_ONLY="1")
        for model in a.models:
            out = Path(tmp) / f"{a.plan}_{model}.jsonl"
            subprocess.run([sys.executable, str(ROOT / "code/run_r4c.py"), "--model", model, "--out", str(out), "--plan", a.plan],
                           check=True, env=env, cwd=ROOT, stdout=subprocess.DEVNULL)
            stored = lineage_records(ROOT / log.format(plan=a.plan, model=model)); replayed = lineage_records(out)
            same = sum(k in replayed and all(v[f] == replayed[k].get(f) for f in v if f not in IGNORED) for k, v in stored.items())
            ok = same == len(stored) == len(replayed); failed |= not ok
            print(f"{model} {a.plan}: {same}/{len(stored)} stored records reproduced, {len(replayed)} replayed -> {'OK' if ok else 'MISMATCH'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
