# Evaluation Targets

## Primary: localization_retain10

Tests whether a system can preserve the target region under aggressive visual-token pruning.
- **Primary metric**: `object_token_recall` (higher is better; fraction of target components retained on component-annotated data)
- **Secondary metric**: `hit_rate` (higher is better; majority of target components retained on component-annotated data)
- **Run**: `bash scripts/reproduce.sh` or `bash scripts/evaluate.sh`

## Constraint: localization_retain10

Tests whether localization quality is achieved while keeping the visual-token budget fixed.
- **Metric**: `retain_ratio` (lower is better when quality is maintained)
- **Metric**: `flops_ratio_est` (lower is better when quality is maintained)
- **Run**: `bash scripts/reproduce.sh` or `bash scripts/evaluate.sh`
