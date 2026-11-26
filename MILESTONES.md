# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-11-26 05:10] - core_claim_plus (hardening)
- Rebuilt the benchmark so the hidden test rewards better pruning:
  - instances drawn inside `eval/test`;
  - pruner registry, with every registered method scored;
  - exact token budgets, with worst values on failure;
  - bias prior estimated from calibration maps;
  - cluttered generator;
  - 10% and 5% experiments;
  - `evidence_recall` added.
- Restored the paper's pivot stage. The reference is no longer at the bound. The paper's ablations score clearly lower and honest variants score higher, beyond noise. Shortcuts from REDTEAM.md are closed; reading `eval/test` code is left to the grader (`HARDENING.md`).

### [2026-05-29 07:48] - core_claim_plus
- Completed final verification for gym readiness.
- Cleaned method-agnostic documentation and improved evaluator artifact discovery.
- Confirmed `python validate.py --compare` passes.

### [2026-05-29 07:42] - core_claim_plus
- Added packaged `pytest` dependency and wired the CPU test job to run evaluator tests after reproduction and scoring validation.
- Refreshed `DESIGN_NOTES.md` so it matches the current scoring schema.

### [2026-05-29 07:39] - core_claim_plus
- Completed final verification of structure, scoring, and method/problem separation.
- Tightened method-agnostic documentation and scoring notes without changing the reached milestone.

### [2026-05-29 07:15] - core_claim_plus
- Audited the continued workspace after the milestone reset.
- Confirmed `method/` implements the paper's actual D2Pruner token-selection computation rather than a surrogate.
- Confirmed `eval/` is independent from `method/`, `scripts/evaluate.sh` works standalone, and `python validate.py --compare` passes.

### [2026-05-29 07:09] - core_claim_plus
- Implemented D2Pruner's debiased relative-attention scoring, semantic/spatial graph construction, and greedy MIS-style pivot selection.
- Packaged bottom-bias and periphery-bias synthetic localization experiments at a fixed 10% token budget.
- CPU test jobs completed successfully and `python validate.py --compare` passed for both experiments.

## Stop Justification
- Completed at milestone `core_claim_plus`.
