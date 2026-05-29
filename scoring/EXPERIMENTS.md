# Experiment Overview

## localization_retain10

Tests whether a visual-token pruning system can keep enough evidence for most parts of a small referred region when only a tenth of the image tokens are retained and raw attention is biased toward the bottom of the image. The experiment measures the main quality-versus-compression tradeoff for localization.

## localization_periphery_retain10

Tests the same fixed-budget localization tradeoff when the content-independent attention prior favors image periphery tokens. This adds coverage for a distinct positional-bias family without exposing method internals to the evaluation protocol.
