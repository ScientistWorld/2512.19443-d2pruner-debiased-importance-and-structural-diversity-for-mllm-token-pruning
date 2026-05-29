# Problem Definition

## Research Question

Can a multimodal inference system aggressively reduce the number of visual tokens while preserving the visual evidence needed for fine-grained localization and visual understanding?

## Why It Matters

Long visual token sequences dominate prefill compute and KV-cache memory in multimodal large language models. A useful solution should make inference cheaper without discarding small or spatially important regions.

## Success Criteria

A successful method keeps only a small fixed fraction of image tokens, retains tokens overlapping the referred object or salient region, and preserves strong localization performance. It should also report the retained-token fraction or a model-independent compute proxy so accuracy gains cannot be achieved by simply keeping more tokens.
