"""F2 (collab/preregs/F2_followup_plan.md): run the frozen R4 runner on a model that its frozen registry does not list.

The registry in code/evoprivacy/llm.py is a frozen file. This wrapper adds one tag in memory and then executes
code/run_r4c.py unchanged, with the same command-line arguments:
  python tools/f2_run.py --model qwen3-30b-a3b --out F --plan core|calib
  python tools/f2_run.py --model qwen3-30b-a3b --out F --controls --from F_core
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import evoprivacy.llm as llm  # noqa: E402

EXTRA = {"qwen3-30b-a3b": "qwen3-30b-a3b"}
_frozen = llm.model_registry


def model_registry(root: str):
    reg = dict(_frozen(root))
    reg.update({tag: os.path.join(root, sub) for tag, sub in EXTRA.items()})
    return reg


llm.model_registry = model_registry
sys.argv = [str(ROOT / "code" / "run_r4c.py")] + sys.argv[1:]
runpy.run_path(str(ROOT / "code" / "run_r4c.py"), run_name="__main__")
