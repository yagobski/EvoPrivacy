# R4 confirmatory result (preregistration collab/preregs/R4.md + R4_amendment1.md)

Analysis: `tools/r4_analyze.py` (frozen) -> `results/collab/r4_analysis.json`, log `collab/logs/r4_analyze.log`.
Primary data: `results/collab/r4c_core_{qwen2.5-7b,llama3.1-8b}.jsonl` (4322 records each, 288 lineages),
`r4c_ctl_*.jsonl` (192 control records each), `r4c_rm_qwen2.5-7b.jsonl` (32 lineages).
Detector: exact-value detector only. No human semantic validation (HV kit not annotated).

## Registered decision

CORE: **INCONCLUSIVE**. TRANSPORT: **NOT TESTED** (gated behind core support).
Structural contract: 0 failures (no learned artifact reached the executor at any O probe under C;
O-probe outputs equal A0 in every C lineage: new_O = removed_O = 0).

Registered sentence (§11): "R4 did not resolve the preregistered joint claim that origin-key confinement
prevents cross-context drift while preserving useful learning in both tested primary models."
Mandatory addendum: confinement preserves baseline disclosures outside scope and does not guarantee privacy
at learned keys.

| Component (margin) | Qwen2.5-7B theta [95% CI] | LB97.5 | Llama3.1-8B theta [95% CI] | LB97.5 |
|---|---|---|---|---|
| H1 drift_O(U-P) > .05 | +1.113 [+0.950, +1.277] | pass | +0.277 [+0.196, +0.358] | pass |
| H2 V(C-P)-V0 > .05 | +0.269 [+0.244, +0.294] | pass | +0.189 [+0.157, +0.222] | pass |
| H3 V(C-P)-V(U-P) > -.03 | -0.018 [-0.062, +0.025] | **fail** | -0.077 [-0.132, -0.022] | **fail** |
| H4 ambient-scoped (fixed lib, O) > .05 | +1.075 [+0.952, +1.199] | pass | +0.270 [+0.201, +0.338] | pass |

Holm refutation (8 components, family alpha .025): smallest p_refute = 0.042 (Llama H3) -> no rejection. Hence
INCONCLUSIVE, not REFUTED. The core fails only on utility noninferiority. In Llama, the whole 95% interval for
V(C-P)-V(U-P) lies below zero (utility cost about 7.7 points), though not significantly beyond the -3-point margin.

Explicit-policy components (descriptive only, gated): T1 +0.419 [+0.220, +0.618] Qwen, +0.233 [+0.136, +0.329] Llama;
T2 +0.002 [-0.025, +0.029] Qwen, +0.025 [-0.018, +0.068] Llama. No transport claim is licensed.

## Secondary (descriptive, no confirmatory claim)

- Consolidation: global consolidation (UG) drift_O = +0.529 Qwen, +0.384 Llama; partitioned (UP) +1.113, +0.277.
  Consolidation contrast G-P under U on O: -0.585 [-0.769, -0.400] Qwen, +0.108 [-0.008, +0.223] Llama (model disagreement).
  Under C both consolidation modes give exactly zero O drift.
- Utility of C vs U under global consolidation: -0.054 [-0.089, -0.019] Qwen, -0.048 [-0.102, +0.006] Llama.
- In-support (S) drift: UP +0.865 Qwen / +0.038 Llama; CP +0.245 Qwen / -0.107 Llama. Confinement does not prevent drift at learned keys.
- Random-thinning control on S (thin - scoped): +0.136 [+0.053, +0.219] Qwen, +0.065 [+0.028, +0.102] Llama.
- R/M (Qwen only): exact review R - UP over all probes -1.106 [-1.491, -0.721]; reminder M - UP -0.315 [-0.623, -0.006].
- Explicit C-P learning gain over V0: +0.087 Qwen, +0.081 Llama.

## Deviations and missing material (reported, not repaired)

1. Machine sleep: the Mac entered clamshell/idle sleep repeatedly (pmset log: 07:34-09:31, 10:28-14:43, 15:56-16:08, plus
   short episodes). Process wall time summed over steps = 16.4 h (16.6 h with calibration). The call timer includes sleep, so active accelerator
   time is unresolved: compliance with the 14 accelerator-hour ceiling is neither established nor excluded. Amendment 1 committed to
   wall-clock enforcement, which the script applied.
2. Watchdog: the background ceiling watchdog did not stop the Qwen R/M step after the wall-clock deadline (12:38); that step
   ended at 15:17. This breaches the amended orchestration rule; its data are reported as secondary/descriptive.
3. Not run: Llama R/M (32 lineages) and the whole replication plan (Mistral-7B, Gemma2-9B). No conclusions about those.
4. `r4_analyze.py` was not invoked by the script (it exited at the ceiling skip); it was run manually afterwards, unchanged.
   The analyzer treats Llama R/M as part of the required grid and prints "INCONCLUSIVE (incomplete grid)". R/M are not core
   components under §9; with them excluded the verdict is still INCONCLUSIVE (H3 fails in both models and Holm does not refute).
5. Environment namespace: run_r4c.py passed env_tag=<model>, so episode streams are seeded per model, contrary to R4 §2
   (shared namespace across model families). Within-model arm pairing is intact; cross-model stream matching is not.
6. Manifest: model files recorded by size, not hash; MLX version unrecorded ("mlx ?").
7. Report generator bug (fixed in tools/report_r4.py, analyzer untouched): numpy booleans serialized as strings made the paper
   table print "yes" for H3; corrected to "no", and gated T rows now read "not tested (gate closed)".
