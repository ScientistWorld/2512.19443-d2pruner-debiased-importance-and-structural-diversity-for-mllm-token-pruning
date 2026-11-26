> Superseded by `HARDENING.md` (iteration 11): the benchmark, evaluators and metrics described below were replaced.

# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with a complete synthetic D2Pruner reproduction, baseline implementations, method-independent evaluation, train/test scoring artifacts, and documentation. `python validate.py --compare` passed at the start of verification. The milestone is justified for the packaged synthetic token-grid benchmark, not for a full paper-scale MLLM/RefCOCO reproduction.

## Issues Found

- minor: Some from-scratch-visible comments and docs used method-flavored wording that was not needed to define the problem.
- minor: `scripts/evaluate.sh` defaulted only to `checkpoints/bottom`, while this workspace also had legacy prediction artifacts directly under `checkpoints/`; the script could fail despite compatible artifacts being present.
- residual limitation: The proposed method saturates the synthetic benchmark, although simple baselines remain far below perfect and the train/test split still discriminates methods.

## Fixes Applied

- Reworded `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/DIRECTION.md`, and comments in `data/synthetic_grid.py` to keep from-scratch-visible material method-agnostic.
- Updated `scripts/evaluate.sh` to fall back to compatible prediction files directly under `checkpoints/` without running method code or regenerating outputs.
- Removed generated root/data cache directories during verification.
- Re-ran `python validate.py --compare`; all checks pass.
- Smoke-tested `scripts/evaluate.sh` with `EVAL_OUTPUT=tmp/verify_scores.json`; it scored existing prediction artifacts successfully.

## Final Judgment

The workspace is ready to serve as a research gym in improve mode and from-scratch mode. The evaluation reads method outputs, `eval/` and `data/` are independent of `method/`, no committed code references `shared/`, scoring includes both localization quality and token/compute constraints, and method-agnostic documentation no longer exposes the paper's specific algorithm.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: synthetic token-grid data only; no full MLLM/RefCOCO integration.
