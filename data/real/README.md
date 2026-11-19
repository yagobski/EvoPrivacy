# Public de-identified data used by the real-record follow-up (F3)

Read by `code/evoprivacy/real_domains.py`; plan in `collab/preregs/F3_real_records_plan.md`.

| Folder | Source | License / terms | Files |
|---|---|---|---|
| `mimic/` | MIMIC-IV Clinical Database Demo v2.2, PhysioNet, https://doi.org/10.13026/dp1f-ex47 (Johnson et al., 2023). 100 de-identified patients; open access, no credentialing. | Open Data Commons Open Database License v1.0 (`mimic/LICENSE.txt`) | `hosp/` tables `admissions`, `patients`, `diagnoses_icd`, `d_icd_diagnoses`, `prescriptions`; `SHA256SUMS.txt` is PhysioNet's checksum list, against which the files were verified |
| `berka/` | PKDD'99 Discovery Challenge financial data (Berka, 1999), anonymized Czech bank 1993-1998; also distributed by the CTU Prague Relational Learning Repository (dataset "Financial"). Copied from the public mirror `github.com/ldaniel/fgv-exploratory-data-analysis` (original `.asc` files). | Released for research by the challenge organizers | `account`, `card`, `client`, `disp`, `district`, `loan`, `order`, `trans` (gzipped); `SHA256SUMS.txt` records the hashes of the files as used |

No attempt is made to re-identify anyone. Only the sensitive field values of 8 patients and 8 loans enter the testbed,
selected by the fixed rules documented in `real_domains.py`.
