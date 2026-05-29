# Research Direction

## Research Problem

This benchmark is about training-free visual token selection for multimodal inference. The question is how to remove most visual tokens while preserving the small regions needed for localization.

## Core Contribution

The paper's contribution is better token scoring and subset selection under positional bias and visual redundancy. A scientist should improve the way tokens are ranked, calibrated, grouped, or selected under a fixed token budget.

## Approach Scope

Work should remain within visual token pruning or token compression for multimodal inference. Changes may alter importance scoring, bias calibration, neighborhood/grouping rules, coverage objectives, or optimization-based subset selection.

## Out of Bounds

Do not replace token pruning with a separate detector trained on the target labels. Do not solve the benchmark by changing the data generator, leaking target masks into predictions, or retaining more tokens than the fixed budget. Do not switch the task to full-model fine-tuning or a different localization paradigm that bypasses token selection.
