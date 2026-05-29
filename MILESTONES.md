# Reproduction Milestones

**Current: core_claim**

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

## Stop Justification
- Completed at milestone `core_claim`.
- Higher milestones would require adding real 7B-8B MLLM integrations and the full RefCOCO/general-understanding benchmark matrix.
