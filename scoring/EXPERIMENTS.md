# Experiment Overview

## localization_retain10

Tests whether a visual-token pruning system can keep enough evidence for most parts of a small referred region when only a tenth of the image tokens are retained and raw attention is biased toward the bottom of the image. The experiment is designed to measure the main quality-versus-compression tradeoff behind the paper's localization claim.

## localization_periphery_retain10

Tests the same fixed-budget localization tradeoff when the content-independent attention prior favors image periphery tokens. This adds coverage for the second positional-bias family discussed in the paper without exposing method internals to the evaluation protocol.

## Baseline Mapping

`fastv` is mapped to the paper's FastV baseline. `dart_like` is the packaged feature-diversity baseline; for paper-number comparison it is mapped to the paper's DivPrune diversity baseline at 10% retained tokens on InternVL-2.5-8B localization, because both are diversity-oriented token-pruning baselines and the implemented baseline is not the paper's exact DART algorithm.
