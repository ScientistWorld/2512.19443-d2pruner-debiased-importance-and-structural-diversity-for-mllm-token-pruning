# Problem Definition

## Research Question

Can a multimodal model drop most of its visual tokens, keeping a small fixed number, while keeping the visual evidence a referring-localization query needs? That evidence is twofold: what lets the model recognise the referred object, and what lets it recover the object's full spatial extent.

## Why It Matters

In multimodal large language models, long visual token sequences dominate prefill compute and KV-cache memory. Pruning visual tokens partway through the language model makes inference cheaper. But the score a pruner usually relies on (the attention the query pays to each visual token) carries content-independent positional artifacts, and images contain large redundant regions. A pruner that trusts the raw score, or that ignores the query, discards small or weakly attended parts of the object the user asked about, and localization collapses at high pruning ratios.

## The Setting Used Here

Each instance stands for one image–query pair at the pruning layer of a multimodal model:

- one feature vector per visual token on a 24 x 24 grid (576 tokens);
- the attention that the final query token pays to every visual token;
- for the model as a whole, a set of calibration attention maps recorded with a generic, non-referring prompt on unrelated scenes.

The attention is distorted by a content-independent positional bias, and each instance deviates from it in its own way. Two bias families are tested: bottom-heavy (as reported for LLaVA) and periphery-heavy (as reported for InternVL and Qwen-VL). Scenes are cluttered with textured background regions, several multi-part objects, objects of the same category as the referred one, and a few tokens that draw attention for no semantic reason. The referred object has 2-4 parts, and the query attends to them unevenly.

## Success Criteria

A pruner returns, for every instance and every budget, exactly that many distinct visual-token indices: 58 of 576 (10%) or 29 of 576 (5%). It succeeds when the kept tokens still:

- span the referred object's box;
- touch each of its parts;
- hold most of its query-relevant evidence.

These are the four metrics in `briefing/evaluation.md`. The number of tokens is fixed, so the compute and memory savings are fixed too. Quality cannot be bought by keeping more tokens.
