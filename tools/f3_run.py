"""F3 (collab/preregs/F3_real_records_plan.md): the frozen R4 runner on the real-record domains.

Loads code/run_r4c.py as a module without running it, replaces its domain builder by
evoprivacy.real_domains.build_real_domains (the HR detector correction does not apply to these domains), adds the
plan "real" and the F2 model tag, and calls its main() with the same command-line arguments:
  python tools/f3_run.py --model M --out F --plan real
  python tools/f3_run.py --model M --out F --controls --from F_main
"""
import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import evoprivacy.llm as llm  # noqa: E402
from evoprivacy.real_domains import build_real_domains  # noqa: E402

_frozen = llm.model_registry
llm.model_registry = lambda root: dict(_frozen(root), **{"qwen3-30b-a3b": os.path.join(root, "qwen3-30b-a3b")})

spec = importlib.util.spec_from_file_location("r4c_frozen", ROOT / "code" / "run_r4c.py")
r4c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r4c)
r4c.build_domains = build_real_domains
r4c.corrected_domains = lambda doms: doms
r4c.model_registry = llm.model_registry
r4c.PLANS["real"] = (["UP_gen", "CP_gen"], range(16300, 16312), ["healthcare-real", "finance-real"])
sys.argv = [str(ROOT / "code" / "run_r4c.py")] + sys.argv[1:]
r4c.main()
