# <p align="center"> D²Pruner: Debiased Importance and Structural Diversity for MLLM Token Pruning (AAAI-2026)</p>

## 🔥 News
- `2025/11/08`🤗🤗 Our [paper](http://arxiv.org/abs/2512.19443) is accepted by AAAI-2026
- `2025/12/23` 💥💥 We release the [code](https://github.com/EvelynZhang-epiclab/D2Pruner) for our work about accelerating MLLMs. 

## 🌸 Abstract
<details>

<summary> CLICK for full abstract </summary>

> Processing long visual token sequences poses a significant computational burden on Multimodal Large Language Models (MLLMs). While token pruning offers a path to acceleration, we find that current methods, while adequate for general understanding, catastrophically fail on fine-grained localization tasks. We attribute this failure to the inherent flaws of the two prevailing strategies: importance-based methods suffer from a strong positional bias, an inherent model artifact that distracts from semantic content, while diversity-based methods exhibit structural blindness, disregarding the user's prompt and spatial redundancy. To address this, we introduce D²Pruner, a framework that rectifies these issues by uniquely combining debiased importance with a structural pruning mechanism. Our method first secures a core set of the most critical tokens as pivots based on a debiased attention score. It then performs a Maximal Independent Set (MIS) selection on the remaining tokens, which are modeled on a hybrid graph where edges signify spatial proximity and semantic similarity. This process iteratively preserves the most important and available token while removing its neighbors, ensuring that the supplementary tokens are chosen to maximize importance and diversity. Extensive experiments demonstrate that D²Pruner has exceptional efficiency and fidelity. Applied to LLaVA-1.5-7B for general understanding tasks, it reduces FLOPs by 74.2\% while retaining 99.2\% of its original performance. Furthermore, in challenging localization benchmarks with InternVL-2.5-8B, it maintains 85.7\% performance at a 90\% token reduction rate, marking a significant advancement with up to 63. 53\% improvement over existing methods. 

</details>


## 🚀Overview

- **Illustration of positional bias in MLLMs and our debiasing solution.**
<p align="center">
  <img src="https://github.com/EvelynZhang-epiclab/EvelynImgs/blob/main/d2_modelbias.png" alt="modelbias" style="width:88%">
  <br>
  <em> Left: Averaging attention maps over 1k images reveals a strong model bias prior (e.g., towards the bottom for LLaVA).  Right: This causes the naive attention-based method (e.g., FastV) to fail by pruning salient objects like the umbrella. Our relative attention, which normalizes by this model bias prior, rectifies the pruning decision and answer correctly.</em>
</p>

- **Qualitative and Quantitative Analysis of D²Pruner against Prior Methods.**
<p align="center">
  <img src="https://github.com/EvelynZhang-epiclab/EvelynImgs/blob/main/d2_motivation.png" alt="Qualitative and Quantitative Analysis of D²Pruner against Prior Methods." style="width:88%">
  <br>
  <em>Left: Visual comparison on localization tasks. Importance-based method, FastV, is misled by positional bias, concentrating tokens on the image bottom, while Diversity-based method, DART, suffers from structural blindness and semantic myopia. In contrast, our Debiased Importance (DI) component successfully overcomes positional bias. Our full model, D²Pruner (DI+SD), jointly addresses both semantic and spatial redundancy, resulting in a more balanced and informative token selection that enhances localization performance. Right: Quantitative evaluation of average performance on general understanding and fine-grained localization tasks. D²Pruner achieves the best performance across all reduction ratios, with notable improvements on localization tasks.</em>
</p>

- **Overall pipeline for our proposed D²Pruner.**
<p align="center">
  <img src="https://github.com/EvelynZhang-epiclab/EvelynImgs/blob/main/d2_overview.png" alt="overview" style="width:88%">
  <br>
  <em>(a) Debiased Importance Score: The original attention map $A_{ori}$ is adjusted by subtracting the model bias prior $A_{bias}$, resulting in the relative attention map $A_{rel}$, (b) Adjacency Graph Construction: The semantic similarity and spatial adjacency are fused to create the adjacency graph $S_{adj}$. (c) Pivot-based Diverse Token Selection:}} In Step 1, pivots are initialized using the top-K values from $A_{rel}$, excluding neighbors as defined by $S_{adj}$; In Step 2, tokens are iteratively selected based on the highest $A_{rel}$ values, with neighbors excluded according to the adjacency graph.</em>
</p>

## 📊 Quantitative Result
<p align="center">
  <img src="https://github.com/EvelynZhang-epiclab/EvelynImgs/blob/main/d2_exp.png" alt="Quantitative Result" style="width:88%">
  <br>
  <em>Performance comparisons on LLaVA-1.5-7B and LLaVA-Next-7B across several understanding benchmarks.</em>
</p>

## 🛠 Quick Start

1. **Install and set up the LLava virtual environment.**  
   Please follow the official LLava installation instructions to create and configure the required virtual environment.

2. **Add D²Pruner files.**  
   Create a new folder named `d2pruner` in your project directory, and place the following files into it:  
   - `__init__.py`  
   - `patch.py`  
   - `graph.py`  
   - `utils.py`

3. **Run the main script.**  
   Execute `vg_llava.py` to start using D²Pruner.



## 🔗 Citation
If you use this codebase, or  D²Pruner inspires your work, we would greatly appreciate it if you could star the repository and cite it using the following BibTeX entry.
```
@misc{zhang2025d2pruner,
      title={D²Pruner: Debiased Importance and Structural Diversity for MLLM Token Pruning}, 
      author={Evelyn Zhang and Fufu Yu and Aoqi Wu and Zichen Wen and Ke Yan and Shouhong Ding and Biqing Qi and Linfeng Zhang},
      year={2025},
      eprint={2512.19443},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2512.19443}, 
}
```
## :e-mail: Contact
If you have more questions or are seeking collaboration, feel free to contact me via email at [`evelynzhang2002@163.com`](mailto:evelynzhang2002@163.com).




