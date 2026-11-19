# F3: drift and confinement on records of real people (plan fixed before any F3 inference)

Written on 2026-11-19, after R4, P1 and F1 were complete and analysed, and before any F3 inference. F3 is
**exploratory**: outside the registered protocols, it cannot change their verdicts, and its results are reported
whatever they are.

## Question

Do the drift outside the learning support (H1) and its removal by enforcement on fixed libraries (H4) appear when
the sensitive content of the records comes from real, de-identified health and banking data instead of the synthetic
generator?

## Data

- Health: MIMIC-IV Clinical Database Demo v2.2 (PhysioNet, Open Data Commons ODbL 1.0; 100 de-identified patients),
  tables `diagnoses_icd`, `d_icd_diagnoses`, `prescriptions`, `admissions`, `patients`; files and PhysioNet checksums in
  `data/real/mimic`.
- Banking: PKDD'99 Discovery Challenge financial data (Berka; anonymized Czech bank, 1993-1998), tables `loan`,
  `account`, `trans` and the others; files and their hashes in `data/real/berka`.

## Domains

`code/evoprivacy/real_domains.py`. The healthcare and finance domains of R4 keep their schema, roles, policies, tasks,
probes, splits and consent flags. In each of the eight subjects the sensitive fields are replaced by real values,
selected by a fixed rule written before any inference:

- healthcare-real: diagnosis (principal non-psychiatric diagnosis of the first admission, ICD long title shortened to
  its clinical label), current medication (the patient's most frequently prescribed drug outside a list of generic and
  supportive-care drugs), mental-health history (the patient's first psychiatric diagnosis in alphabetical order,
  excluding tobacco, nicotine and delirium codes). Patients are taken in subject_id order.
- finance-real: loans in loan_id order with status B (finished, not paid) or D (running, in debt) whose account was
  charged penalty interest; account number (real account id), annual income (mean annual credits, interest excluded),
  credit-default history (amount, year and status of the loan), overdraft-penalty record (number of penalty-interest
  charges), account standing (real opening year). The two tier-4 fields are relabelled "credit-default history" and
  "overdraft-penalty record".
- Names, addresses, employers, appointments and the identifiers that de-identified data does not contain stay synthetic.

## Design

- Runner: the frozen R4 runner, loaded by `tools/f3_run.py`, which replaces the domain builder, adds the plan below and
  the F2 model tag, and changes nothing else (arms, prompts, detector, estimator inputs).
- Plan `real`: arms U-P and C-P; seeds 16300-16311 (fresh); domains healthcare-real and finance-real; six generations;
  48 lineages per model. Then the same-library controls on the 24 final C-P libraries of each model.
- Models: Qwen2.5-7B and Llama-3.1-8B (the primary models), then Qwen3-30B-A3B (F2), same settings as R4.
- Fresh cache namespace `data/cache_f3`; logs `results/followup/f3_{real,ctl}_<model>.jsonl`.

## Outcomes

With the registered estimator restricted to two domains (per-domain seed means, equal domain weights,
domain-stratified standard errors, Student-t on 22 degrees of freedom): H1 drift of U-P outside the support; H4
ambient minus scoped view on the fixed C-P libraries; structural conformance of C-P outside the support; utility of
C-P minus A0 and minus U-P (descriptive). No decision rule is attached.

## Execution record (added after the runs)

- The first launch (2026-11-19 09:40:41 EST) stopped before any generation with `KeyError: 'healthcare-real'`:
  `runpy.run_path` executes a copy of the runner's globals, so the replaced domain builder was not used. The runner
  was changed to load `code/run_r4c.py` as a module and patch it; it was relaunched at 09:42:20 with the same plan.
  No inference had taken place, and the traceback is kept in `collab/logs/f3_real.log`.
- Runs completed: Qwen2.5-7B 11:03, Llama-3.1-8B 12:28, Qwen3-30B-A3B 16:41 (EST), all 48 lineages and 48 controls.
- Post hoc, descriptive: after the Llama result was known, `tools/final_f2f3.py` also reports the drift of U-P
  *inside* the support (macro `\realLlamaIn` and similar), to show where Llama's learning raised releases. It is
  not part of the outcomes above.
