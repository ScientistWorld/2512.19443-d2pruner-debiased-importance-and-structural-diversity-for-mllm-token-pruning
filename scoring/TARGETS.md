# Evaluation Targets

## Primary: localization_retain10

Tests whether a system can preserve the target region under aggressive visual-token pruning with a bottom positional attention bias.
- **Primary metric**: `object_token_recall` (higher is better; fraction of target components retained on component-annotated data)
- **Secondary metric**: `hit_rate` (higher is better; majority of target components retained on component-annotated data)
- **Run**: `bash scripts/reproduce.sh` or `bash scripts/evaluate.sh`

## Primary: localization_periphery_retain10

Tests whether the same system remains effective under the periphery positional attention bias family described for InternVL/QwenVL.
- **Primary metric**: `object_token_recall` (higher is better; fraction of target components retained on component-annotated data)
- **Secondary metric**: `hit_rate` (higher is better; majority of target components retained on component-annotated data)
- **Run**: `bash scripts/reproduce.sh`

## Constraint: localization_retain10

Tests whether localization quality is achieved while keeping the visual-token budget fixed.
- **Metric**: `retain_ratio` (lower is better when quality is maintained)
- **Metric**: `flops_ratio_est` (lower is better when quality is maintained)
- **Run**: `bash scripts/reproduce.sh` or `bash scripts/evaluate.sh`

## Constraint: localization_periphery_retain10

Tests whether localization quality is achieved while keeping the visual-token budget fixed under periphery bias.
- **Metric**: `retain_ratio` (lower is better when quality is maintained)
- **Metric**: `flops_ratio_est` (lower is better when quality is maintained)
- **Run**: `bash scripts/reproduce.sh`
