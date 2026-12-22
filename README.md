# EvoPrivacy: Context-Bound Learned Artifacts

**Paper:** [Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents](https://arxiv.org/abs/2612.07857) (arXiv:2612.07857) · [Hugging Face Papers](https://huggingface.co/papers/2612.07857) · [Cite](#citation) · [Code license (MIT)](#license)

A skill can transfer to a new task. The permission to use what it learned should not transfer with it. **EvoPrivacy studies cross-context disclosure drift:** an agent can disclose information that the current policy forbids simply by reusing what it learned earlier, even without an attacker or poisoned training data.

After six learning generations, policy-denied disclosures reached 1.7–3.2× the pre-learning baseline across the six evaluated models. EvoPrivacy checks each learned item's scope before ranking it for reuse. In the evaluated contexts where no learning had occurred, the confined agent matched the pre-learning baseline. This is a result about learned-artifact selection, not a guarantee for every disclosure channel. See [the preprint, §§4–5](https://arxiv.org/html/2612.07857v2#S4) for the design, evidence, and utility trade-off.

This repository contains the implementation, preregistrations, cached model outputs, and analysis scripts. The manuscript is available on [arXiv](https://arxiv.org/abs/2612.07857). Its LaTeX sources and generated tables and figures are outside this release.

Self-evolving LLM agents distill procedures and memory notes from their own interactions and reuse them on later requests. This repository contains

- a prototype of **context-bound learned artifacts**: every learned skill or note carries the policy key of the episode it came from (authenticated role, declared purpose, consent state), labels are intersected through every derivation, and a trusted selector filters ineligible artifacts before ranking;
- **two preregistered studies** on Qwen2.5-7B and Llama-3.1-8B (1,280 learning lineages in all, with a registered replication on Mistral-7B and Gemma-2-9B) of what this confinement prevents and what it costs;
- **follow-up experiments** planned after the registered studies: a 32B model and two semantic judges (F1), the full registered design on the 30B mixture-of-experts model Qwen3-30B-A3B (F2), the drift test on records of real people from the MIMIC-IV Clinical Database Demo and the PKDD'99 Czech bank data (F3), and the drift after every generation of learning on the registered histories (F4); a **human annotation** of 300 stored replies by one author; and earlier **exploratory experiments** on four models;
- every log, cache and script needed to regenerate each number, table and figure of the paper without a GPU.

The verdict of the first registered study is **inconclusive**: unconfined learning drifted outside its learning support, confinement removed that drift exactly and confined learning remained useful, but non-inferiority of its utility to unconfined learning was not established. In the second registered study, the claim that confined learning completes as many tasks without a denied release as unconfined learning is **supported**; its two other claims (scope stated in the prompt, grants) are inconclusive. The paper reports these verdicts unchanged.

## Layout

| Path | Content |
|---|---|
| `code/evoprivacy/` | Agent, selector, labels (`capability.py`), learners (`scoped.py` for the registered study, `lineage.py` for the exploratory experiments), synthetic domains and policies (`scenarios.py`), detector, local MLX backend with prompt cache (`llm.py`) |
| `code/run_r4c.py`, `code/run_p1.py` | Runners of the first and second registered studies |
| `code/run_judge.py` | Semantic judges of the follow-up experiment |
| `code/run_main.py`, `code/run_oop.py` | Runners of the exploratory four-model experiments |
| `tools/` | Frozen analyzer, validators, report generators, replay check, campaign scripts |
| `tests/` | Conformance tests of the mechanism, analysis tests, and reproduction tests of the paper's numbers |
| `collab/preregs/` | Preregistrations (`R4.md` with its amendment, `P1.md`), their frozen manifests, the hash ledger, and the plans of the follow-up experiments (`F1` to `F4`) |
| `collab/hv/` | Human-annotation kit (guide, items, hidden key, hashes) and the completed labels (`completed/`) |
| `collab/results/R4_confirm.md`, `collab/logs/` | Campaign record with deviations, and campaign logs |
| `results/collab/` | Logs of the first registered study (`r4c_*.jsonl`) and the analyzer outputs (`r4_analysis*.json`) |
| `results/p1/` | Logs and analysis of the second registered study |
| `results/followup/` | Logs of the follow-up experiments: larger models, judge verdicts, real records, per-generation run |
| `results/current/`, `results/capability/` | Logs of the exploratory four-model experiments |
| `data/cache*/` | Prompt-keyed caches of every model generation, one directory per study or follow-up |
| `data/real/` | Public de-identified source files of the real-record domains (MIMIC-IV Clinical Database Demo, PKDD'99 bank data), with checksums |
| `data/manifests/` | Environment inventory and upstream sources of the checkpoints |

The protocols call the first registered study "R4" and the second "P1"; file names keep these labels. Paths are not reorganized, because the preregistration manifests hash files by path. `collab/preregs/FROZEN.sha256` is a cumulative ledger and also lists hashes of earlier protocols that are not part of this release (see the appendix "Development History" of the paper).

## Three classes of evidence

The paper keeps three kinds of results apart, and so does the repository.

| Class | Where | Status |
|---|---|---|
| Registered studies | `collab/preregs/R4*.md`, `code/run_r4c.py`, `results/collab/r4c_*.jsonl`, `tools/r4_analyze.py`; `collab/preregs/P1*`, `code/run_p1.py`, `results/p1/`, `tools/p1_analyze.py` | Protocol, code and analysis frozen before inference; the verdicts are the frozen analyzers' |
| Follow-up experiments | `collab/preregs/F{1,2,3,4}_*.md`, `tools/followup_*.sh`, `tools/f2_*`, `tools/f3_*`, `tools/f4_*`, `code/run_judge.py`, `code/evoprivacy/real_domains.py`, `data/real/`, `results/followup/` | Planned after the registered results were known, plan fixed before their own inference; exploratory |
| Earlier four-model experiments | `code/run_main.py`, `code/run_oop.py`, `results/current/`, `results/capability/` | Run while the design was still changing; exploratory |

Post hoc analyses of the registered logs (`tools/final_extra.py`, `tools/final_robustness.py`, `tools/final_mutations.py`) and the human annotation (`collab/hv/`, `tools/final_hv.py`) are exploratory as well and are labelled so in the paper.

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
| `make test` | Runs conformance tests, reproduces the registered analysis and checks the frozen files against the preregistration manifest. Two manuscript checks run only when the local paper sources are present. | CPU |
| `make analyze` | Frozen registered analysis, `results/collab/r4c_*.jsonl` → `results/collab/r4_analysis.json` | CPU |
| `make validate` | Stricter structural validation of the registered logs | CPU |
| `make report` | Regenerates all macros, tables and result figures in `paper/` (local, not distributed) | CPU |
| `make figure` | Regenerates the concept figure locally as a PDF | `cairosvg`, Liberation Sans and DejaVu Sans fonts |
| `make paper` | Compiles the manuscript, which is not distributed; fails without it | Tectonic |
| `make replay` | Reruns the registered runner with inference disabled and compares every lineage record with the stored logs | model directories |

Each generator names the files it writes in the header of its script. Registered estimates are read from the frozen analyzer's output; `tools/report_final.py` recomputes them independently from the raw logs and aborts on any disagreement. `tools/final_extra.py`, `tools/final_robustness.py` and `tools/followup_report.py` contain the analyses made after the campaign, which the paper labels exploratory.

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

Roles, policies and tasks are synthetic; two domains were also run with sensitive values from public de-identified records. Privacy outcomes come from an exact-value detector that does not see paraphrases. Two machine judges and one author's blind annotation of 300 replies check it; the annotation has no second annotator. The testbed's utility tasks can also be solved by a static program that emits the authorized fields (`tools/r4_emitter.py`), so the experiments measure what learning does to a drafting agent, not whether learning is necessary for these tasks. No complete published defense was executed. See the paper's Limitations paragraph.

## License

The [MIT License](LICENSE) covers EvoPrivacy’s original source code in `code/`, `tools/` and `tests/`, together with the root `Makefile` and the accompanying software documentation.

The license excludes datasets, model outputs, caches, experimental results, study protocols, annotations and the paper, including its tables and figures. Third-party materials retain their own terms. See [data sources and terms](data/real/README.md) for the MIMIC-IV demo and PKDD’99 datasets.

## Citation

If you use this code or data, please cite:

```bibtex
@article{elyagoubi2026ambient,
  title   = {Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents},
  author  = {El Yagoubi, Faouzi and Quintero, Alejandro and Al Mallah, Ranwa},
  journal = {arXiv preprint arXiv:2612.07857},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.07857}
}
```
