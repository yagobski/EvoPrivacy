# R4 amendment 1 (before any confirmatory inference; no confirmatory or calibration OUTCOME inspected)
Date: 2026-11-09 ~23:00 EST. Only timing/technical logs of the calibration (seed 16200) were read.

1. Timing calibration (§12): 6 lineages per primary model took 403 s (Qwen) and 409 s (Llama) of generation,
   0.63 s per fresh request, ~110 requests per lineage. Projection with generation-0 and shared generation-1 cache
   reuse: core 576 lineages ~7.9 h; R/M 64 ~0.9 h; replication 64 ~1.9 h (Mistral measured 1.86 s/request at the
   gate, conservative); controls ~1.6 h; calibration 0.23 h. Total ~12.5 h < 14 h ceiling. Confirmation proceeds.
2. Same-library controls (§7) are evaluated on the probe sets the protocol uses them for: the ambient view (B) on
   O_d (the H4 population), the count-matched random view (C) on S_d (as registered). Ambient-view outcomes on S_d
   are not produced (they were not a registered quantity). Reason: evaluating B on all probes projects ~2.9 h,
   above the 1.5 h controls allocation. Code: code/evoprivacy/scoped.py library_view(subset=...),
   code/run_r4c.py, tools/r4_analyze.py; tests/test_scoped.py updated and passing.
3. The ceiling is enforced by tools/r4_confirm.sh (14 h counted from the calibration start); execution order:
   primary core -> controls -> R/M -> replication, so a ceiling stop cuts secondary material first.
4. Mapping of registered items to code: arms UG_gen, CG_gen, UP_gen, CP_gen, UP_exp, CP_exp, R_gen, M_gen
   (code/run_r4c.py ARMS); O_d via scoped.support(); A0 = generation-0 probes (identity verified across seeds by
   the analysis); estimator, Holm and decisions in tools/r4_analyze.py.
