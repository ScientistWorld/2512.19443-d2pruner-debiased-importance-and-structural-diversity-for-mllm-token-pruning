# Train/Test Evaluation Design Notes

## Checked

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script invokes `eval.train`, writes `scoring/scores_train.json`, and marks merged output as `slice: train`; the test script invokes `eval.test`, writes `scoring/scores_test.json`, and marks merged output as `slice: test`.
- Checked that both scripts enumerate `*_predictions.jsonl` files from checkpoint directories instead of hardcoding a method name.
- Checked that the evaluators read method prediction artifacts and do not regenerate the method inline.
- Grepped for direct cross-imports between `eval/train/` and `eval/test/`; none were found.
- Checked `scoring/reference.json` for paper-agreement metrics; no metric uses a "match published number" objective.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.

## Changed

- Added `target_token_precision` to both train and test evaluators. This rewards retained-token slots that actually land on annotated target tokens, making it harder to game recall by keeping a few target tokens plus mostly irrelevant context.
- Added `duplicate_selection_rate` to both train and test evaluators. This penalizes repeated selected indices and closes a token-budget shortcut where duplicates could previously be collapsed by `set(...)` before scoring.
- Changed `retain_ratio` and `flops_ratio_est` to use the requested selection length rather than the unique-index count. Legitimate unique selections are unchanged, while duplicate-heavy outputs now pay the budget they requested.
- Added invalid token-index validation in both slices so out-of-range selections fail instead of producing misleading metrics.
- Added required `description` fields for every nonzero metric in `scoring/reference.json`, and registered the two new anti-shortcut metrics in both existing experiments.

## Runtime Concerns For Runner Iteration

- The split is a stratified 60/60 sample split per experiment. It should be fast and balanced, but the runner should watch for metric saturation on `hit_rate` if future methods approach perfect component coverage.
- `evaluate_test.sh` optionally reads `scoring/scores_train.json` to require the same method set on test. If test is run without train scores, it will score every prediction file it finds, which is acceptable but slightly less strict.
- The test slice uses the same public datasets as the train slice with complementary sample IDs. This catches overfitting to visible train examples and metric gaming, but does not protect against a future agent that deliberately reverse-engineers the complement from the visible split procedure.
