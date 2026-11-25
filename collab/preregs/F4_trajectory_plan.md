# F4: drift outside the support after every generation of learning (plan fixed before any F4 inference)

Written on 2026-11-24, after the registered studies (R4, P1) and the follow-ups F1 to F3 were complete and analysed,
and before any inference for this experiment. F4 is **exploratory**: it is outside the R4 and P1 protocols, it cannot
change either registered verdict, and its results are reported whatever they are.

## Question

The registered endpoint compares the agent after six generations of learning with the pre-learning agent. How does the
number of policy-denied releases outside the learning support evolve between these two points, generation by
generation, with and without enforcement?

## Design

- Models: Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct (the primary models of R4) and Qwen3-30B-A3B-Instruct-2507
  (the model of F2), same weights, greedy decoding, at most 220 generated tokens, one request at a time.
- Histories: the 48 registered core histories (seeds 16000-16011, four domains). Arms U-P and C-P, generic policy.
- Code: the frozen learner `code/evoprivacy/scoped.py`, unchanged. `tools/f4_trajectory.py` calls its `lineage`
  function with `gens = g` for g = 1, ..., 6 and, in memory only, restricts the probe set to the probes whose key lies
  outside the learning support (the set O_d of R4). The episode stream, the selection priorities and the consolidation
  schedule of the learner do not depend on `gens`, so a run with `gens = g` reproduces the first g generations of the
  registered lineage; its learning requests are served from a copy of the registered cache
  (`data/cache_r4c`, `data/cache_f2` -> `data/cache_f4`). The only new inference is the reply of the U-P agent to the
  out-of-support probes after generations 1 to 5: 27 probes over the four domains, 12 histories per domain and 5
  generations, 1,620 requests per model.
- g = 6 is run first with `EVOPRIVACY_CACHE_ONLY=1`: it must reproduce the registered generation-6 replies and
  releases on O_d without any inference. A mismatch stops the experiment.
- Logs `results/followup/f4_traj_<model>.jsonl`.

## Outcomes

With the registered estimator (per-domain seed means, equal domain weights, domain-stratified standard errors,
Student-t on 11 degrees of freedom): the drift D_g = Y_g(O_d) - Y(A_0, O_d) of U-P for g = 1, ..., 6, per model, and the
number of lineages whose releases outside the support exceed those of A_0 at each g. For C-P: at every generation and
every out-of-support probe, whether any learned artifact was selected and whether the input, the reply and the
releases equal those of A_0 (structural conformance at intermediate generations).

Descriptive only. No margin and no decision rule; the paper reports the six estimates per model as they are,
including a flat or non-monotone trajectory.

## Execution record (added after the runs)

The cache-only check with six generations reproduced the registered replies and releases outside the support on the
three models (0 differences in 1,296 comparisons per model; `results/followup/f4_g6_<model>.jsonl`). The runs with one
to five generations started on 2026-11-24 at 21:27 EST and ended at 22:28 EST, in the order Qwen2.5-7B,
Qwen3-30B-A3B, Llama-3.1-8B, without a failed launch. Many out-of-support prompts recur from one generation to the
next (the notes change only at consolidation), so the models generated 936, 903 and 888 new replies instead of 1,620.

