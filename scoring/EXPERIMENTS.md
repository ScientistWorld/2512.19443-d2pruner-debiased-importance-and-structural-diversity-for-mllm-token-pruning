# Experiment Overview

All four experiments ask one question: after a visual-token pruner keeps a fixed, small number of tokens, does the kept set still let a model localise the object a query refers to, and recognise it? The token count is enforced exactly, so every experiment holds compute and memory fixed and measures quality only. Each experiment scores four quantities, all computed from the kept token indices:
- whether the referred object's box is still recoverable (`loc_acc`, `box_iou`);
- whether every part of the object keeps some token (`part_recall`);
- how much of the object's query-relevant evidence survives (`evidence_recall`).

## localization_bottom_r10

Keep 10% of visual tokens (58 of 576) when the query attention carries a bottom-heavy positional bias, as reported for LLaVA. This is the main operating point, matching the paper's headline 10% retained-token localization result.

## localization_periphery_r10

The same 10% operating point, but the positional bias favours the image periphery, as reported for InternVL and Qwen-VL. It checks that a pruner copes with a structurally different bias family rather than one fixed artifact.

## localization_bottom_r05

Keep 5% of visual tokens (29 of 576) under the bottom-heavy bias. This stress setting lies beyond the paper's lowest reported ratio. Here the trade-off between covering the whole object and keeping its most informative tokens is sharpest, and the reference leaves the most room for improvement.

## localization_periphery_r05

The 5% stress setting under the periphery-heavy bias.
