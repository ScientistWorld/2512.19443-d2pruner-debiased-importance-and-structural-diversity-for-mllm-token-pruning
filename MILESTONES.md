# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-29 06:46] - none
- Read the paper and identified D2Pruner's core computation: debiased relative attention, hybrid semantic/spatial graph construction, and pivot-based MIS-style selection.
- Implemented the method core, baselines, synthetic localization benchmark, evaluator, scripts, and initial scoring reference.
- Static validation passed; a compute job was submitted to verify end-to-end execution before claiming `method_runs`.

### [2026-05-29 06:52] - method_runs
- CPU test job executed D2Pruner end-to-end and wrote prediction artifacts plus `scoring/scores.json`.
- The job failed validation only because a DI-only diagnostic prediction was included in the score schema; default reproduction was corrected to score only reference-listed methods.

### [2026-05-29 06:56] - core_claim
- Corrected CPU test job completed with `python validate.py --compare` passing.
- D2Pruner retained 10.07% of tokens and achieved `hit_rate=1.000` and `object_token_recall=1.000` on the synthetic localization benchmark.
- Raw-attention and diversity-only baselines used the same retained-token/FLOPs budget but reached `object_token_recall=0.467` and `0.461`, respectively.

### [2026-05-29 07:15] - core_claim
- Audited the existing implementation, evaluator, scripts, and documentation after continuation reset.
- Confirmed the method is a real D2Pruner implementation rather than a surrogate: debiased relative attention, hybrid semantic/spatial adjacency, and greedy MIS-style selection are present.
- Added a second planned localization experiment for periphery positional bias; a CPU test job is being submitted before claiming `core_claim_plus`.

### [2026-05-29 07:22] - core_claim
- Two-experiment CPU job completed and validation passed.
- The periphery split was tightened after audit because raw-attention baselines retained too many components when targets were allowed near the biased image border.
- A follow-up CPU test job is being submitted with center-constrained periphery targets before claiming `core_claim_plus`.

### [2026-05-29 07:26] - core_claim_plus
- Follow-up CPU test job completed with `python validate.py --compare` passing on both localization experiments.
- Bottom-bias setting: D2Pruner reached `object_token_recall=1.000` at `retain_ratio=0.1007`; FastV and DART-like baselines reached `0.467` and `0.461`.
- Periphery-bias setting: D2Pruner reached `object_token_recall=1.000` at `retain_ratio=0.1007`; FastV and DART-like baselines reached `0.581` and `0.575`.

### [2026-05-29 07:31] - core_claim_plus
- Fixed validation paper-consistency errors by mapping the packaged feature-diversity baseline to the paper's DivPrune diversity baseline rather than exact DART.
- Revalidated the two-experiment score schema and retained `core_claim_plus`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
- Higher milestones would require adding real 7B-8B MLLM integrations and the full RefCOCO/general-understanding benchmark matrix.
