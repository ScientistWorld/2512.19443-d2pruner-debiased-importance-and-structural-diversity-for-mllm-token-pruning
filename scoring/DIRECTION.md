# Research Direction

## Research Problem

Training-free visual-token selection for multimodal inference. With a fixed, small token budget, which tokens should be kept so that a model can still recognise and localise the object a query refers to?

## Research Focus

Work on how visual tokens are scored, calibrated and selected, when the available query attention carries position-dependent artifacts and scenes contain redundant, cluttered and distracting evidence. The kept set has to balance two needs:
- the object's most informative tokens;
- enough spatial spread to recover the object's full extent and all of its parts.

## Approach Scope

In scope: importance scoring, estimating or correcting the positional bias from the calibration maps, neighbourhood or graph construction, coverage objectives, budget allocation between dense and spread-out selection, and optimisation-based subset selection.

## Out of Bounds

- Using hidden-test code, seeds or labels.
- Training a detector or token scorer on the target labels of the synthetic generator. That would learn the generating process rather than a pruning method.
- Returning a different number of tokens than the budget.
- Changing the data generator or the evaluators.
- Switching to fine-tuning or to a different paradigm that bypasses token selection.
