# Protocol records

| File | Content |
|---|---|
| `preregs/R4.md` | Preregistration: hypotheses, arms, seeds, endpoints, estimator, decision rule, mandatory reporting |
| `preregs/R4_amendment1.md` | The one amendment, made before any confirmatory inference |
| `preregs/R4_manifest.txt` | SHA-256 of the frozen protocol, code, tokenizer and configuration files |
| `preregs/P1.md`, `preregs/P1_manifest.txt` | Preregistration of the second registered study and its frozen manifest |
| `preregs/F2_followup_plan.md`, `preregs/F3_real_records_plan.md` | Plans of the 30B-model and real-record follow-ups, fixed before their inference; exploratory |
| `hv/` | Human-annotation kit: guide, the two item files, hidden key and hashes (`FROZEN.sha256`); `hv/completed/` holds the labels of the one annotator and the workbook they were recovered from |
| `preregs/F1_followup_plan.md` | Plan of the two follow-up experiments (larger model, semantic judges), fixed before their inference; exploratory |
| `preregs/F4_trajectory_plan.md` | Plan of the per-generation follow-up (drift outside the support after each generation), fixed before its inference; exploratory |
| `preregs/FROZEN.sha256` | Cumulative ledger of frozen protocol hashes (also lists earlier protocols outside this release) |
| `results/R4_confirm.md` | Campaign record: registered decision, secondary estimates, deviations |
| `logs/r4_calib.log`, `logs/r4_confirm.log` | Calibration and campaign orchestration logs |
| `logs/r4_complete.log` | Log of the late completion of the secondary grid (a reported deviation) |
| `logs/r4_analyze.log` | Output of the frozen analyzer on the campaign's grid |
| `logs/p1_launch.log`, `logs/p1_run.log`, `logs/p1_analyze.log` | Logs of the second registered study |
| `logs/f1_*.log`, `logs/f2_*.log`, `logs/f3_real.log`, `logs/f4_traj.log` | Logs of the follow-up experiments |

`results/R4_confirm.md` was written at the end of the campaign, before the 96 late lineages were run; the paper's appendix "Deviations from the Protocol" describes the complete grid.
