# Learned Behavior as Ambient Authority

Code, data and manuscript for **"Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents"**.

Self-evolving LLM agents distill procedures and memory notes from their own interactions and reuse them on later requests. This repository contains

- a prototype of **context-bound learned artifacts**: every learned skill or note carries the policy key of the episode it came from (authenticated role, declared purpose, consent state), labels are intersected through every derivation, and a trusted selector filters ineligible artifacts before ranking;
- a **preregistered factorial study** (Qwen2.5-7B and Llama-3.1-8B, 576 core lineages, with a registered replication on Mistral-7B and Gemma-2-9B) of what this confinement prevents and what it costs;
- **follow-up experiments** planned after the registered studies: a 32B model and two semantic judges (F1), the full registered design on the 30B mixture-of-experts model Qwen3-30B-A3B (F2), the drift test on records of real people from the MIMIC-IV Clinical Database Demo and the PKDD'99 Czech bank data (F3), and the drift after every generation of learning on the registered histories (F4); and earlier **exploratory experiments** on four models;
- every log, cache and script needed to regenerate each number, table and figure of the paper without a GPU.

The registered verdict is **inconclusive**: unconfined learning drifted outside its learning support, confinement removed that drift exactly and confined learning remained useful, but non-inferiority of its utility to unconfined learning was not established. The paper reports that verdict unchanged.

## Layout

| Path | Content |
|---|---|
| `paper/` | LaTeX manuscript. Hand-written sections plus generated macros (`*_macros.tex`), tables (`tab_*.tex`) and figures |
| `code/evoprivacy/` | Agent, selector, labels (`capability.py`), learners (`scoped.py` for the registered study, `lineage.py` for the exploratory experiments), synthetic domains and policies (`scenarios.py`), detector, local MLX backend with prompt cache (`llm.py`) |
| `code/run_r4c.py` | Runner of the registered study |
| `code/run_judge.py` | Semantic judges of the follow-up experiment |
| `code/run_main.py`, `code/run_oop.py` | Runners of the exploratory four-model experiments |
| `tools/` | Frozen analyzer, validators, report generators, replay check, campaign scripts |
| `tests/` | Conformance tests of the mechanism, analysis tests, and reproduction tests of the paper's numbers |
| `collab/preregs/` | Preregistration (`R4.md`), its amendment, the frozen manifest, the hash ledger, and the plan of the follow-up experiments (`F1_followup_plan.md`) |
| `collab/results/R4_confirm.md`, `collab/logs/` | Campaign record with deviations, and campaign logs |
| `results/collab/` | Logs of the registered study (`r4c_*.jsonl`) and the analyzer outputs (`r4_analysis*.json`) |
| `results/followup/` | Logs of the follow-up experiments: larger-model run and judge verdicts |
| `results/current/`, `results/capability/` | Logs of the exploratory four-model experiments |
| `data/cache_r4c/`, `data/cache_r4c_calib/`, `data/cache_followup/`, `data/cache/` | Prompt-keyed caches of every model generation |
| `data/manifests/` | Environment inventory and upstream sources of the checkpoints |

The protocol calls the registered study "R4"; file names keep that label. `collab/preregs/FROZEN.sha256` is a cumulative ledger and also lists hashes of earlier protocols that are not part of this release (see the appendix "Development History" of the paper).

## Three classes of evidence

The paper keeps three kinds of results apart, and so does the repository.

| Class | Where | Status |
|---|---|---|
| Registered study | `collab/preregs/R4*.md`, `code/run_r4c.py`, `results/collab/r4c_*.jsonl`, `tools/r4_analyze.py` | Protocol, code and analysis frozen before inference; the verdict is the frozen analyzer's |
| Follow-up experiments | `collab/preregs/F{1,2,3,4}_*.md`, `tools/followup_*.sh`, `tools/f2_*`, `tools/f3_*`, `tools/f4_*`, `code/run_judge.py`, `code/evoprivacy/real_domains.py`, `data/real/`, `results/followup/` | Planned after the registered results were known, plan fixed before their own inference; exploratory |
| Earlier four-model experiments | `code/run_main.py`, `code/run_oop.py`, `results/current/`, `results/capability/` | Run while the design was still changing; exploratory |

Post hoc analyses of the registered logs (`tools/final_extra.py`, `tools/final_robustness.py`, `tools/final_mutations.py`) are exploratory as well and are labelled so in the paper.

## Setup

Python 3.12. Analysis, tests and report generation need only the packages in `requirements-analysis.txt`; `requirements-lock.txt` records the complete environment of the experiments.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-analysis.txt
make test
```

Building the PDF needs [Tectonic](https://tectonic-typesetting.github.io) on the `PATH`, or `make paper TECTONIC=/absolute/path/to/tectonic`.

## Reproducing the paper

| Command | What it does | Needs |
|---|---|---|
| `make test` | Conformance tests; regenerates every generated paper file in a scratch copy and compares it byte for byte with the committed one; reruns the frozen analyzer; checks the frozen files against the preregistration manifest | CPU |
| `make analyze` | Frozen registered analysis, `results/collab/r4c_*.jsonl` → `results/collab/r4_analysis.json` | CPU |
| `make validate` | Stricter structural validation of the registered logs | CPU |
| `make report` | Regenerates all macros, tables and the results figure in `paper/` | CPU |
| `make figure` | Regenerates the concept figure (schematic, committed as PDF) | `cairosvg`, Liberation Sans and DejaVu Sans fonts |
| `make paper` | Compiles `build/paper/main.pdf` | Tectonic |
| `make replay` | Reruns the registered runner with inference disabled and compares every lineage record with the stored logs | model directories |

Which generator writes which file is listed at the top of `paper/main.tex`. Registered estimates are read from the frozen analyzer's output; `tools/report_final.py` recomputes them independently from the raw logs and aborts on any disagreement. `tools/final_extra.py`, `tools/final_robustness.py` and `tools/followup_report.py` contain the analyses made after the campaign, which the paper labels exploratory.

### Fresh inference

Fresh runs need Apple silicon, `mlx-lm`, and 4-bit MLX conversions of the checkpoints under `models/<name>/` (`qwen2.5-7b`, `llama3.1-8b`, `mistral-7b`, `gemma2-9b`, `qwen3.5-9b`); `data/manifests/` lists the upstream repositories and revisions. Model weights are not distributed here.

```sh
EVOPRIVACY_CACHE=/path/to/new/cache .venv/bin/python code/run_r4c.py --model qwen2.5-7b --out /path/to/core.jsonl --plan core
```

`EVOPRIVACY_CACHE` selects the cache directory; with the released cache, recorded generations are reused. `EVOPRIVACY_CACHE_ONLY=1` forbids inference and fails on an uncached prompt. Fresh greedy inference is not guaranteed to match the recorded outputs bit for bit across hardware and runtime versions; exact replay of the recorded generations is what `make replay` verifies.

The campaign scripts `tools/r4_calib.sh`, `tools/r4_confirm.sh` and `tools/r4_complete.sh` document how the registered study was executed; `tools/followup_scale.sh` and `tools/followup_judges.sh` do the same for the follow-up experiments. `tools/r4_confirm.sh` is one of the files frozen by the preregistration manifest and is therefore kept byte for byte, including the absolute project path of the machine it ran on.

## Integrity of the registered study

- `collab/preregs/R4_manifest.txt` lists the SHA-256 of the protocol, the runner, the learner, the analyzer, the policy and detector code and the tokenizer and configuration files, frozen before any confirmatory inference. `tests/test_paper_results.py` checks that the released files still have these hashes.
- Every record of the registered logs carries a hash of the code that produced it.
- Deviations from the protocol are listed in the paper (appendix "Deviations from the Protocol") and in `collab/results/R4_confirm.md`. The most important one: 96 of the 704 registered lineages (secondary arms on Llama and the replication) were run one day after the campaign, with the same frozen code, after the primary results were known. They enter no primary component. `results/collab/r4_analysis.campaign.json` is the analyzer output on the campaign's incomplete grid.

## Scope and limitations

All records, organizations and identifiers are synthetic. Privacy outcomes come from an exact-value detector that does not see paraphrases, and no human validation of the measurements exists. The testbed's utility tasks can also be solved by a static program that emits the authorized fields (`tools/r4_emitter.py`), so the experiments measure what learning does to a drafting agent, not whether learning is necessary for these tasks. No complete published defense was executed. See the paper's Limitations paragraph.
