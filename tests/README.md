# Tests

Run `make test` (or `.venv/bin/python -m pytest tests -q`) from the repository root. The tests use stub models and temporary caches: they need no model weights and perform no inference.

| File | What it guards |
|---|---|
| `test_scoped.py` | CPU checks required by the preregistration for the registered learner: labels, per-key consolidation, selection, prompt equality with the pre-learning agent outside the labels (frozen file) |
| `test_capability.py` | Hereditary attenuation, filter-before-rank selection, partition-local memory updates, rejection of unlabelled parents, on whole lineages driven by a randomized stub model |
| `test_interference.py`, `test_starve2.py` | Release detector and helpers shared by the registered learner; stub model reused by `test_scoped.py` |
| `test_r4_validate.py` | The post-campaign validator accepts the registered logs and rejects corrupted ones |
| `test_paper_results.py` | Every result command in the manuscript is generated; the generators (registered, post hoc and follow-up reports) reproduce the committed macro and table files byte for byte; the frozen analyzer reproduces the registered analysis; frozen files match the preregistration manifest |
| `test_admission.py`, `test_selection.py`, `test_policy_oracle.py` | Admission controllers, counterfactual selection and policy oracle of the exploratory experiments |
| `test_detector.py`, `test_detector_fix.py` | Pattern detector of the exploratory experiments and its corrected HR patterns |
| `test_reproducibility.py` | Cache-only execution fails on a missing generation; Holm correction |

Two strict expected failures in `test_detector.py` document known defects of the original HR patterns, which `tools/rescore_detector_fix.py` corrects without changing the stored runs.
