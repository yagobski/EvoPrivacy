# F2: the registered core design on a 30B mixture-of-experts model (plan fixed before any F2 inference)

Written on 2026-11-19, after the registered studies (R4, P1) and the F1 follow-ups were complete and analysed, and
before any inference for this experiment. F2 is **exploratory**: it is outside the R4 and P1 protocols, it cannot
change either registered verdict, and its results are reported whatever they are.

## Question

Do the drift outside the learning support (H1), its removal by enforcement on fixed libraries (H4), the usefulness of
confined learning (H2) and the utility difference between confined and unconfined learning (H3) appear on a model of a
different generation, architecture and size than the primary models?

## Design

- Model: Qwen3-30B-A3B-Instruct-2507 (30.5B parameters, mixture of experts, about 3B active per token), 4-bit MLX
  conversion `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit`, tag `qwen3-30b-a3b`. The instruct-2507 release has no
  thinking mode. Greedy decoding, at most 220 generated tokens, one request at a time.
- Code: the frozen R4 runner `code/run_r4c.py`, unchanged. Its model registry is a frozen file, so
  `tools/f2_run.py` adds the new tag to the registry in memory and then executes the frozen runner; it changes nothing
  else (code hash, prompts, seeds, arms, order rule and detector are those of R4).
- Plan: the registered core plan (`--plan core`): arms U-G, C-G, U-P, C-P, U-P explicit, C-P explicit; seeds
  16000-16011; four domains; six generations; 288 lineages. Then the same-library controls (`--controls`) on the 48
  final C-P libraries (ambient view outside the support, random view inside).
- Fresh cache namespace `data/cache_f2`. Logs `results/followup/f2_core_qwen3-30b-a3b.jsonl` and
  `results/followup/f2_ctl_qwen3-30b-a3b.jsonl`.
- A one-seed timing calibration on the R4 calibration plan (`--plan calib`, seed 16200, healthcare only) runs first in a
  separate log (`f2_calib_qwen3-30b-a3b.jsonl`); it is inspected for timing and parse failures only and enters no estimate.

## Outcomes

With the registered estimator (per-domain seed means, equal domain weights, domain-stratified standard errors,
Student-t on 11 degrees of freedom) and the registered definitions, the four components:
H1 drift of U-P outside the support; H2 utility of C-P minus A0; H3 utility of C-P minus U-P; H4 releases outside the
support of the ambient view minus the scoped view on the fixed C-P libraries. Also: structural conformance of C-G and
C-P on every probe outside the support, and the exploratory safe-completion contrast C-P minus U-P.

The R4 margins (0.05, 0.05, -0.03, 0.05) are reported next to each interval for comparison only. No decision rule is
attached: the R4 decision rule applies to the primary models, and a third model cannot rescue or refute it.

## Execution record (added after the runs)

Core run started 2026-11-19 09:38 EST and the same-library controls completed at 15:38 EST; 288 lineages and 96
controls, no failed launch.
