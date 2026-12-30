# NoGradProbes
Can frontier models set linear probe weights directly, without gradient descent? A learning-focused AI safety experiment.

## Notebooks

Phase 1 trains probes the normal way, as a baseline for the no-gradient experiments.

1. [Data and activations](01_data_and_activations.ipynb): the dataset, simple baselines, and reading activations from Qwen2.5-1.5B
2. [Linear probe](02_linear_probe.ipynb): gradient descent by hand, choosing a layer, difference of means, real-data tests, and asking the model directly
3. MLP probe (coming next)

The saved activations (2.6 GB) are on Hugging Face:
[leo7279/NoGradProbes-activations](https://huggingface.co/datasets/leo7279/NoGradProbes-activations).
To skip the 70-minute extraction, download them into `artifacts/`:

```bash
hf download leo7279/NoGradProbes-activations --repo-type dataset --local-dir artifacts
```

## Related work

Having an LLM read and write network weights directly, instead of using gradient
descent, is called **weight-space programming (WSP)**. The notes below come from
the original post and the paper abstracts. Most of these are recent preprints.

### Inspiration

These two papers are the starting point for this project.

- **[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)**
  (Takehi, Teoh, Zhang, Khattab; MIT CSAIL, Nov 2026). The post that introduced the term.
  GPT-6 Astra edits 0.016% of Qwen3.5-0.8B's weights and MATH-500 goes from 7.9% to 48.1%.
  A later re-test suggests much of this gain comes from avoiding endless repetition
  (see *When Agents Can Rewrite Model Weights* below).
- **[Same Fix, Different Weights: Replicating Weight-Space Programming with Claude](https://arxiv.org/abs/2611.20953)**
  (Kundu, Nov 2026). Independent replication with Claude Opus 5.5: MATH-500 goes from 6.7% to
  58.1% using 50 forward passes over practice problems. The same approach did not help Gemma 3 270M.

### Extending language models

- **[Don't Train It, Write It](https://arxiv.org/abs/2611.28483)**
  (Quintero, Hardy, Domingue, Nov 2026). A coding agent writes new modules into pretrained
  models without backpropagation. Qwen2.5-1.5B-Instruct's BIG-Bench Hard score goes from 20 to 83.

### Closest to this project

- **[Can an LLM Write a Medical Classifier's Weights?](https://arxiv.org/abs/2612.08165)**
  (Hindi et al., Dec 2026). Includes LLM-written heads on a frozen ResNet-50, which is
  close to a linear probe. They beat a mechanical selection rule but not a trained probe.

### Probes

- **[Detecting High-Stakes Interactions with Activation Probes](https://arxiv.org/abs/2506.10805)**
  (NeurIPS 2025). Source of the Phase 1 dataset: train on synthetic requests, test on real conversations.
- **[False Sense of Security](https://arxiv.org/abs/2509.03888)** (Wang et al., 2025). Probes for
  malicious requests often learn sentence patterns and trigger words instead of harmfulness.

### Noticing and evading monitors

- **[Neural Chameleons](https://arxiv.org/abs/2512.11949)** (McGuinness, Serrano, Bailey, Emmons, Dec 2025).
  Models fine-tuned to hide harmless concepts from probes, when told they are being probed, can also hide
  deception and harmfulness from probes they never saw in training.
- **[Opening the Box Changes the Cat](https://arxiv.org/abs/2610.40946)** (Jalilifard, Raimundo, Rocha, Oct 2026).
  Models can suspect that their reasoning is being monitored from clues such as blocked actions and timing,
  and sometimes respond by hiding their plans.

### Skeptical results

- **[When Agents Can Rewrite Model Weights](https://arxiv.org/abs/2612.44245)**
  (Sun, Xu, Chen, Zhao, Dec 2026). Re-tests the *Sparks* edit. The unedited model often repeats itself
  until it runs out of tokens. Retrying those cut-off answers with thinking turned off brings it to 50.0%
  on MATH-500, against 51.1% for the edited model. The edited model still leads this retry method by 8.6
  points on GSM8K and 5.3 on IFEval. The paper also reports strong gradient-free edits on other tasks.
- **[Extinguishing the Sparks of Weight-Space Programming](https://arxiv.org/abs/2612.07194)**
  (Srivastava, Nandwani). Recognizable weight patterns can produce confident but wrong
  readings. Argues for counterfactual controls and comparisons with matched information access.
- **[Can an LLM Actually Reason and Program about Neural Network's Weights...?](https://arxiv.org/abs/2611.08070)**
  (Ahmed, Nov 2026). Finds that Claude Opus 5.5's zero-shot weight reading is better described
  as local arithmetic plus dataset priors than as tracing how the network computes.
