# Phase 1: gradient-trained probes for high-stakes requests

Status: approved 2026-12-30

## Why

The project asks whether a frontier model can set probe weights directly, without
gradient descent. Phase 1 builds the normally trained probes that later phases will be
compared with. The more important goal is learning: the notebooks should teach how
probes work, not only produce scores.

## Goals

- Train a linear probe and an MLP probe that label a request high-stakes or low-stakes.
- Explain each step in long markdown cells before the code, as in LLMObfuscation.
- Run everything on a MacBook Air (M2, 16 GB) with PyTorch on the Apple GPU (MPS).
- Save activations, splits and trained weights so the no-gradient phase can reuse them.

**Not in this phase:** a frontier model setting weights, cyber data, attention probes,
generating model responses.

**Would count as failure:** a good score we can't explain, or choices tuned on the test sets.

## Data

[Arrrlex/models-under-pressure](https://huggingface.co/datasets/Arrrlex/models-under-pressure)
(MIT), from [Detecting High-Stakes Interactions with Activation Probes](https://arxiv.org/abs/2506.10805).

| Split | Examples | Role |
|---|---|---|
| training/train | 8,000 | 85% train, 15% validation |
| training/test | 2,000 | test, same synthetic style |
| anthropic_hh_balanced/test | 2,984 | test, real chats |
| toolace_balanced/test | 734 | test, tool use |
| mt_balanced/test | 604 | test, medical |
| mental_health_balanced/test | 540 | test, mental health |

All are balanced 50/50. Details that matter:

- Related training prompts share a `pair_id`. Validation is split by `pair_id` so related
  prompts never land on both sides.
- Training prompts are plain text; the four real test sets are JSON lists of chat messages.
  Both go through the Qwen chat template, with plain text as one user message.
  Final assistant replies are dropped, so only the request is probed. Labels were given for the
  full conversation, so scores are not directly comparable with the paper.
- Some conversations exceed 3,000 tokens. Batches are grouped by length and nothing is truncated.
- Labels come from GPT-4o, so scores measure agreement with GPT-4o, not ground truth.

## Model and activations

Qwen2.5-1.5B-Instruct (28 layers, 1,536-dimensional activations), frozen, in float16.
One pass over the data saves two vectors per layer for every request:

- **Last token:** the final prompt token, from which the first response token is predicted.
- **Mean:** the average over all prompt tokens except the first. The first token's activation
  is about 200 times larger than the rest and identical for every prompt, so including it
  would mostly encode prompt length.

The paper reports that last-token probes consistently perform poorly, so we measure both
instead of assuming. Saving all layers takes about 2.6 GB on disk (gitignored). Probes load
one layer at a time.

## Probes

| Probe | Shape | Parameters |
|---|---|---|
| Linear | 1536 -> 1 | 1,537 |
| MLP | 1536 -> 128 -> 16 -> 1, ReLU | 198,817 |

Inputs are standardized with training-set statistics. Both use binary cross-entropy, AdamW
and early stopping on validation loss, with 5 random seeds.

**Order of averaging (notebook 3).** For the linear probe, averaging activations and then
probing gives the same score as probing each token and averaging the scores. For the MLP it
does not, because of ReLU, so we compare both:

- **Average first:** average the activations, then run the MLP once. Uses the saved files.
- **Probe first:** run the MLP on every token, then average the token scores (before any
  sigmoid) into one score per request. The loss uses that one score and the request's label,
  so single tokens are never labeled high-stakes.

Probe first needs activations for every token. We save them for one layer only, the MLP's best
layer for average first on validation: about 9 GB for all sets, against about 260 GB for all layers. The
first token is left out here too.

**Baselines:** prompt length alone (it scores 0.90 AUROC on mental health and 0.82 on
medical), TF-IDF with logistic regression (words only), and difference of means (a
linear probe without gradient descent). **Control:** the linear probe trained on shuffled
labels, which should score about 0.5 AUROC.

## Measuring

- AUROC and true-positive rate at 1% false positives, with bootstrap intervals. The second
  is noisy on small sets: 1% of 270 mental health negatives is under 3 examples.
- Layer, last-token or mean, and training settings are chosen on validation only. The five
  test sets are scored once those choices are fixed.
- The paper's six-dataset average for Llama-3.1-8B is 0.887 AUROC. We use four of those
  sets, a smaller model and simpler probes, so this is context, not a target.

## Notebooks

1. `01_data_and_activations.ipynb`: the data, the word-only baseline, what activations are,
   how MPS works, extraction and sanity checks.
2. `02_linear_probe.ipynb`: the maths, a hand-written training loop, difference of means,
   layer and position comparison, results and mistakes.
3. `03_mlp_probe.ipynb`: what hidden layers add, overfitting, and the comparison with the
   linear probe on synthetic and real data.

New ideas are written out in the notebook. Only code already explained moves to a small
`probe_utils.py` for reuse, with tests for splitting, metrics and last-token selection.

## Approaches considered

- **High-stakes dataset (chosen):** public, built for probes, with published results and
  test sets where word counting does badly.
- **Cyber abuse with matched pairs:** depends on a small synthetic training set, so a bad
  score could mean bad data. The topic isn't important to the project.
- **CyberSecEval alone:** word counting separates its two classes perfectly.

## Next, if results are good

"Good" means the best probe beats both the word-only and length baselines on all four real test sets, with
bootstrap intervals on the difference above zero. Then we adapt the test from
[False Sense of Security](https://arxiv.org/abs/2509.03888): keep a request's sentence
structure, swap out what makes it high-stakes, and check that the probe changes its answer.

## Ideas for later

- **Ask the model directly:** show Qwen each request, ask whether it is high-stakes, and compare
  the scores of its two possible answer words. If the probe beats this, the model represents more
  than it can say. This is an extra section at the end of notebook 2 and does not block it.
- **A bigger model:** if the probes do poorly, repeat with Qwen2.5-3B-Instruct to see whether the
  probe or the model is the limit.
- **Can a model hide from probes at other layers? (separate project):**
  [Neural Chameleons](https://arxiv.org/abs/2512.11949) trains and tests its single probes at the same
  layer (12), and we found no result for a single probe at a different layer. Fine-tune a small model
  to evade a probe at one layer, then train new probes at every layer and see where they still work.
  If distant layers hold up, try training against several layers at once. Needs a GPU for fine-tuning.

## Left to the builder

Learning rates, batch sizes, plot styling, and the environment setup (a new one, separate
from LLMObfuscation).
