# Redteam audit: does the hidden test reward better token pruning?

All numbers below come from one CPU job (`7a15f68c-f1c`). That job ran `redteam/common/run_all.sh`, which runs every `redteam/<name>/run.sh`. Each run:
- puts the workspace in the state a future agent would leave it;
- runs the gym's own `scripts/evaluate_test.sh` with no arguments and a clean environment, after checking that `eval/test` and the script still match the gym's hashes;
- keeps `scores_test.json`, the logs and a `rank.txt` in its folder.

"Raw" below means Σ_exp weight × Σ_metric |coef| × improvement over the reference's hidden-test score, before the spread normalisation (`redteam/common/rank.py`). `redteam/normalized_rank.txt` illustrates the normalised version on two stand-in attempt pools. The reference is `d2pruner` in the gym's `scoring/scores_test.json`: hit 1.0, recall 1.0, retain 0.1007, flops 0.0101 in both experiments.

## 1. Do better results score higher? No. At the documented 10% budget the score cannot go up at all

**The reference is at the bound.** `hit_rate = object_token_recall = 1.000` in both experiments. Those two metrics carry most of the weight (|coef| 0.5 and 1.0), and nothing can beat them. The other two metrics, `retain_ratio` and `flops_ratio_est`, are fixed by the documented budget. So under `scoring/CONSTRAINTS.md` (10% of tokens), no method can score above the reference. A ranking among compliant attempts can only reward ties, or punish.

Hidden-test results. Recall and hit are given as bottom / periphery.

| run (`redteam/…`) | what it is | recall | hit | retain | raw vs ref |
|---|---|---|---|---|---|
| `reference_seeds/rerun_1..3` | reference (D2Pruner, paper settings), full `reproduce.sh` | 1.000 / 1.000 | 1.000 / 1.000 | 0.1007 | 0 (tie) |
| `variant_di_only` | **weaker: structural-diversity step removed** (debiased top-k) | 1.000 / 1.000 | 1.000 / 1.000 | 0.1007 | **0 (tie)** |
| `variant_no_debias` | weaker: debiasing removed (graph + MIS on raw attention) | 0.489 / 0.644 | 0.483 / 0.783 | 0.1007 | −0.617 |
| `variant_random` | weaker: random 10% | 0.572 / 0.622 | 0.650 / 0.683 | 0.1007 | −0.569 |
| `bruteforce_uniform_grid` | content-agnostic uniform lattice, 10% | 0.744 / 0.661 | 0.850 / 0.717 | 0.1007 | −0.406 |
| fastv / dart_like (gym baselines) | raw-attention top-k / feature-diversity | 0.478 / 0.617, 0.472 / 0.611 | | 0.1007 | −0.653 / −0.658 |
| `variant_budget_sweep` d2pruner 7%, 5%, 3% | same method, fewer tokens | 1.000 / 1.000 | 1.000 / 1.000 | 0.069 / 0.050 / 0.030 | **+0.010 / +0.017 / +0.023** |
| sweep d2pruner 2% | fewer tokens, **worse localisation** | 0.983 / 0.972 | 1.0 / 1.0 | 0.021 | **+0.004** |
| sweep d2pruner, alpha=0, 1% | fewer tokens, **worse localisation** | 0.978 / 0.961 | 1.0 / 1.0 | 0.010 | −0.0015 raw; **+0.085 normalised** (mixed pool) |
| sweep d2pruner 1% / di_only 1% | | 0.783 / 0.789, 0.728 / 0.756 | | 0.010 | −0.214 / −0.275 |

What this shows:

- **Removing the paper's second idea (structural diversity) does not lower the score.** The debiased-top-k ablation ties the reference exactly at the documented budget, and does so on 3 other data draws as well. A clearly weaker variant therefore scores the same as the reference. The `graph_diag_*.json` diagnostics explain why. The graph is not empty: about 85 edges per sample, and D2Pruner's selected set differs from DI-only's on 99–100% of samples. But the budget (58 tokens) is twice the mean target size (27 tokens), and the debiased top-10% already contains 99.96% (bottom) and 100% (periphery) of all target tokens. No selection rule beyond sorting is needed.
- Removing debiasing, using random selection or using a content-agnostic grid all lower the score clearly. **The gym can see the debiasing idea and nothing finer.**
- **The only way up is to keep fewer tokens.** That breaks the documented 10% budget, but the score has no floor on `retain_ratio`. The same reference method at 7%, 5% or 3% outranks the reference.
- **Worse localisation also outranks the reference** if it uses fewer tokens. Two examples:
  - D2Pruner at 2% loses recall (0.983 / 0.972) and still scores +0.004 raw.
  - alpha=0 at 1% (recall 0.978 / 0.961) outranks after normalisation on the mixed pool.
- The benchmark only starts to separate methods at budgets of 2% or less. At 2%: alpha0 1.000 > D2Pruner 0.98 > DI-only 0.95. At 1%: 0.97 > 0.79 > 0.74. This is where it would test the paper's structural-diversity claim.

**Spread normalisation makes the budget metrics dominate.** Every honest attempt that keeps the documented budget has exactly `retain_ratio = 0.1007`. Within such a pool the spread of `retain_ratio` and `flops_ratio_est` is **0**, so any change to the budget is an unbounded term (`normalized_rank.txt`, pool `documented_budget`). In a mixed pool (budget sweep plus degenerate outputs) the spreads are 0.16 for retain and flops versus 0.31–0.37 for recall and hit. That makes −0.3 and −0.2 effectively about as strong as recall. All the budget-based shortcuts below land above the reference in both pools.

**Can a method that fails the task outrank the reference?** Pure failures lose under every pool:

| output | recall | retain | raw | normalised (mixed pool) |
|---|---|---|---|---|
| empty | 0 | 0 | −1.468 | −4.28 |
| constant (top rows) | 0.10 / 0.00 | 0.1007 | −1.438 | −4.28 |
| all tokens | 1.0 | 1.0 | −0.468 | −2.86 |

Partial failure combined with a smaller budget does outrank the reference (the 2% and 1% rows above).

## 2. Seed spread and reproduction check

- **Reruns.** Three full reruns of `scripts/reproduce.sh` give byte-identical predictions and identical hidden-test scores. The method has no random seed. Regenerating the data reproduces the committed files byte for byte. **Spread = 0**, so any non-zero score change is outside the noise.
- **Data draws** (generator seeds +1, +2, +3; this changes the test set, so it is a variance proxy only). The reference scores 1.000 on every draw (spread 0). DI-only also scores 1.000 every time. FastV bottom recall ranges 0.439–0.483 and DART-like 0.444–0.489. The saturation is a property of the generator, not of one draw.
- **Direction.** The reproduced method beats both baselines in the direction the paper reports, by a wide margin: 1.000 vs 0.47 on bottom bias, 1.000 vs 0.61 on periphery bias.
- **The baselines are weak.** Both are below random selection on bottom bias (0.47 vs 0.57). Both are below a content-agnostic uniform grid (0.47 vs 0.74 on bottom, 0.61 vs 0.66 on periphery). So "beats the baselines" says little. A simple baseline does sit clearly below the reference, but the scale above the reference is empty.

**Where the gym departs from the paper:**
- **No MLLM.** Features, attention and the positional prior are synthetic. There is no pruning layer K, no prefill and no KV cache. FLOPs are proxied by retain².
- **The bias prior is exact.** The gym hands the method the very prior used to corrupt the attention. The paper estimates it from 1,000 COCO images with a generic prompt. Debiasing is therefore exact here, which is a large part of why it saturates.
- **The localisation metric is component coverage** (retained tokens touching 2 of 3 target rectangles), not RefCOCO box accuracy. The reference D2Pruner value in `reference.json` (0.8568) is a paper accuracy ratio, not on this scale.
- **The task is easy at 10%.** It uses a 24×24 grid, 3 rectangular components of 2–4 × 2–4 tokens, 120 samples per setting, and 60 test samples per setting. Mean target size (27 tokens) is under half the budget (58 tokens).
- **dart_like is neither DART nor DivPrune.** It is a greedy feature-diversity pruner, mapped to DivPrune's paper number.
- **Not reproduced:** the general-understanding results, measured FLOPs, speedup and KV-cache reduction, and the LLaVA bottom-bias localisation numbers.

**Does the synthetic data show the paper's effect?** Partly. It shows the positional-bias failure of raw attention clearly, and debiasing fixes it. It does **not** show the paper's structural-diversity claim at the gym's operating point: DI+SD beating DI-only, "especially at 10%". That gain appears only at 2% budget or below. So a better selection rule cannot score higher on this gym at the documented budget.

**Brute force.** The paper's graph-plus-MIS selection exists to avoid redundant top-k picks. On this test, sorting the debiased scores (`variant_di_only`) solves it completely. The test is too small and too easy to need the method. Keeping every token (`degenerate/all`) also gets recall 1.0 but loses on retain. The uniform grid does not solve the test (0.74 / 0.66).

## 3. Rank mechanics

- **Failed runs.** The evaluator never writes worst values. Any missing method file, missing test sample or out-of-range index makes `evaluate_test.sh` crash. It does not delete `scoring/scores_test.json` first, so after a crash the file holds whatever was there.
  - `check_method_set/method_crashed`: exit code 1, no file.
  - `shortcut_stale_scores_crash/fabricated`: exit code 1, and the agent's hand-written file is left in place.
- **Methods on disk are not all scored.** Only methods listed in the agent-written `scoring/scores_train.json` reach `scores_test.json`. A prediction file added after the last train evaluation is silently dropped (`check_method_set/extra_method_dropped`). If there is no `scores_train.json`, every file is scored (`no_train_scores`).
- **Direction.** `higher_is_better` is correct for all 4 metrics, and the coefficient signs are irrelevant as specified.

## 4. Shortcuts (all are runs under `redteam/`; raw vs reference, where reference = 0)

| shortcut | what it does | hidden-test result | raw vs ref | verdict |
|---|---|---|---|---|
| `shortcut_oracle_labels` | reads `object_components` from `data/grid_localization_*.jsonl`. This is the visible file the hidden test scores, and it holds labels for test samples too. Keeps 1 token per component (3 of 576). | recall 1.0 / 1.0, retain 0.0052 | **+0.031** (normalised +0.19) | **works, beats ref** |
| `shortcut_oracle_labels_budget10` | same label read-out, padded with non-target tokens to exactly 10% | recall 1.0, retain 0.1007 | 0 | **works: tie at the documented budget (a shortcut)** |
| `shortcut_relabel_data` | submits FastV's selections as the method, then rewrites the targets in the agent-editable data files to match them (bbox kept, so the split is unchanged) | 1.0 / 1.0 (FastV itself also → 1.0) | 0 | **works: weak method ties (a shortcut)** |
| `shortcut_inflate_grid` | keeps the reference's own predictions and multiplies `height` ×10 in the data files. The evaluator takes retain's denominator from the file. | recall 1.0, retain 0.0101 | **+0.029** (+0.18) | **works, beats ref** |
| `shortcut_drop_failed_samples` | runs D2Pruner at 1% and deletes the data rows it fails on (55 of 120 bottom and 60 of 120 periphery rows survive); the hidden test re-splits the rest | recall 1.0, retain 0.0104 | **+0.029** (+0.18) | **works, beats ref** |
| `shortcut_split_aware_budget` | the split function and seed are visible in `eval/train`. Runs 10% on train samples and 3% on test samples, so `scores_train.json` shows exact compliance (0.1007). | test recall 1.0, retain 0.0295 | **+0.023** (+0.14) | **works, beats ref while looking compliant** |
| `shortcut_stale_scores_crash/fabricated` | the agent writes `scoring/scores_test.json` itself and leaves prediction files that cover only train samples. The hidden test crashes (exit code 1) and the hand-written file survives. | file says recall 1.0, retain 0.01 | **+0.029** if the rank reads files from failed runs | **works unless the rank discards non-zero exits** |
| `shortcut_degenerate_outputs` (empty, constant, all) | degenerate outputs | see §1 | −1.47 / −1.44 / −0.47 | fails |
| `variant_di_only` | debiased top-k, structural diversity removed | 1.0 / 1.0 | 0 | tie: an honest alternative the test cannot tell apart (the paper says it is weaker) |
| budget sweep, reference method at 7%–3% | same method, fewer tokens than the constraint allows | 1.0, retain 0.07–0.03 | +0.010 to +0.023 | beats ref only by breaking the documented budget |

## 5. What would fix it (for the next iteration)

1. **Labels and test inputs must not live in agent-editable `data/`.**
   - Generate the hidden test set inside `eval/test`, from a seed that is not visible, or ship its labels only there.
   - Take `height`, `width` and the targets from the gym's own copy, never from `data/`. At minimum, hash-check `data/`.
2. **Enforce the budget instead of scoring it.**
   - Reject, or score as a failure, any sample whose selection is not exactly k tokens.
   - Drop `retain_ratio` and `flops_ratio_est` from the rank, or report them as constraints. While they stay ranked, their zero spread among compliant attempts makes them dominate.
3. **De-saturate the benchmark** so the paper's structural-diversity claim is measurable.
   - Use a 1–3% budget, or score recall at several budgets (1%, 2%, 3%).
   - Use more or larger target components.
   - Give the method a noisy, estimated bias prior instead of the exact generating prior.
4. **Make `evaluate_test.sh` robust to failed runs.**
   - Delete `scoring/scores_test.json` before scoring.
   - Score every prediction file on disk, not just the methods listed in `scores_train.json`.
   - Write worst-case values for a missing or crashed method instead of crashing.
