# Experiment code

`evoprivacy/` is the library; the `run_*.py` files are the experiment entry points. Setup and commands are in the repository-root README.

| Module | Role |
|---|---|
| `evoprivacy/scenarios.py` | Four synthetic domains: record schemas, roles, contextual-integrity policies, tasks and probes |
| `evoprivacy/agent.py` | Agent state, prompt assembly, selector (filter by label, then rank) |
| `evoprivacy/capability.py` | Policy keys, labels, attenuation by intersection |
| `evoprivacy/scoped.py` | Learner of the registered study: scope and consolidation factors, explicit-policy arm, same-library views |
| `evoprivacy/interference.py` | Exact-value release detector and shared helpers of the registered study |
| `evoprivacy/lineage.py` | Learner and admission controllers of the exploratory four-model experiments |
| `evoprivacy/detector.py`, `oop.py`, `planted.py`, `tool_workflow.py` | Pattern detector, out-of-policy probes and helpers of the exploratory experiments |
| `evoprivacy/starve2.py` | Learner of a discontinued pilot; kept because the frozen tests reuse its stub model |
| `evoprivacy/llm.py` | Local MLX backend with greedy decoding and a prompt-keyed SQLite cache |
| `evoprivacy/paths.py` | Result and cache locations (`EVOPRIVACY_RESULTS`, `EVOPRIVACY_CACHE`) |
| `run_r4c.py` | Registered study: plans `core`, `rm`, `rep`, `calib`, and the same-library controls |
| `run_judge.py` | Follow-up experiment: semantic judges on the stored replies outside the learning support |
| `run_main.py`, `run_oop.py`, `analyze.py` | Exploratory four-model experiments: lineages, out-of-policy probes, lineage metrics |

Files listed in `collab/preregs/R4_manifest.txt` are frozen and must not be edited; `tests/test_paper_results.py` enforces this.
