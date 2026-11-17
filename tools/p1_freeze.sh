#!/bin/bash
# Freezes P1 (collab/preregs/P1.md section 12): writes collab/preregs/P1_manifest.txt once, before any P1 inference.
# Run from anywhere:  tools/p1_freeze.sh
set -euo pipefail
cd "$(dirname "$0")/.."
M=collab/preregs/P1_manifest.txt
[ -e "$M" ] && { echo "P1 is already frozen ($M exists); changes need a dated amendment."; exit 1; }
[ -e data/cache_p1 ] && { echo "data/cache_p1 exists: the P1 cache namespace must be fresh."; exit 1; }
[ -e results/p1 ] && { echo "results/p1 exists: no P1 output may precede the freeze."; exit 1; }
if grep -lE '"seed": 17(0[0-9]{2}|200)\b' results/*/*.jsonl 2>/dev/null; then echo "seed collision: amend the protocol"; exit 1; fi
.venv/bin/python -m pytest tests -q
{
  echo "# P1 manifest (frozen $(date))"
  shasum -a 256 collab/preregs/P1.md code/evoprivacy/phase1.py code/run_p1.py tools/p1_analyze.py tools/p1_run.sh \
    tools/p1_freeze.sh tests/test_phase1.py code/evoprivacy/scoped.py code/evoprivacy/interference.py \
    code/evoprivacy/lineage.py code/evoprivacy/agent.py code/evoprivacy/llm.py code/evoprivacy/capability.py \
    code/evoprivacy/scenarios.py code/evoprivacy/detector.py tools/rescore_detector_fix.py
  for m in qwen2.5-7b llama3.1-8b; do
    shasum -a 256 models/$m/config.json models/$m/tokenizer.json models/$m/tokenizer_config.json \
      models/$m/chat_template.jinja models/$m/model.safetensors
  done
  .venv/bin/python -c "import mlx.core as mx, mlx_lm, platform; print('# mlx', mx.__version__, 'mlx_lm', mlx_lm.__version__, platform.platform())"
  echo "# $(sysctl -n machdep.cpu.brand_string)"
  echo "# cache namespace data/cache_p1 (fresh); singleton; greedy; max_tokens 220; ceiling 14 h of generation time"
} > "$M.tmp"
mv "$M.tmp" "$M"
echo "frozen: $M"
