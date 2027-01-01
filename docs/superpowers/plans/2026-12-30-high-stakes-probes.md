# High-Stakes Probes (Phase 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Three teaching notebooks that train and compare a linear and an MLP probe for high-stakes requests on a MacBook.

**Architecture:** Notebook 1 runs frozen Qwen once and saves pooled activations per split, layer and position. Notebooks 2 and 3 train probes from those files. Code is explained in a notebook first; reusable pieces live in `probe_utils.py`.

**Tech Stack:** Python 3.12, PyTorch (MPS), transformers, datasets, scikit-learn, matplotlib, JupyterLab, pytest

**Spec:** `docs/superpowers/specs/2026-12-30-high-stakes-probes-design.md`

## Global Constraints

- Runs on an M2 MacBook Air with 16 GB. Device is `mps`, falling back to `cpu`.
- Model: `Qwen/Qwen2.5-1.5B-Instruct`, frozen, float16. No response generation.
- Data: `Arrrlex/models-under-pressure`; label 1 = `high-stakes`, 0 = `low-stakes`.
- Probes: linear 1536 -> 1 (1,537 parameters); MLP 1536 -> 128 -> 16 -> 1, ReLU (198,817).
- BCE loss, AdamW, early stopping on validation loss, seeds 0-4. Inputs standardized with training statistics only.
- Every choice uses validation data. It is written to `results/selection.json` before any test set is scored.
- Seed 0 is used for bootstrap intervals and the "good results" check. Tables also show mean and spread over 5 seeds.
- Every code cell is preceded by markdown explaining what it does, how it works and why. Plots and results are followed by markdown on how to read them, written after seeing the real output.
- `artifacts/` (activations) is gitignored. `results/` (scores, selection, probe weights) is committed.
- Do not push without the user's confirmation.

## Review Focus

- Batches mix lengths: last-token vectors must come from the last real token, never padding (Task 2).
- Batches are grouped by length: saved rows must return to dataset order, or labels silently mismatch (Task 2).
- float16 on MPS can overflow: extraction must stop on NaN or infinity, not save it (Task 2).
- A plain-text prompt may start with `[`: it must stay one user message unless it parses as a list of role/content messages (Task 1).
- Tiny test sets and tied scores: TPR at 1% FPR must never use a threshold above 1% FPR (Task 1).

## Files

| File | Responsibility |
|---|---|
| `requirements.txt`, `.gitignore` | Environment; ignore `.venv/`, `artifacts/` |
| `probe_utils.py` | Data, metrics, extraction, probes, training |
| `tests/test_data_metrics.py`, `tests/test_extraction.py`, `tests/test_probes.py` | Tests, using a tiny model |
| `01_data_and_activations.ipynb`, `02_linear_probe.ipynb`, `03_mlp_probe.ipynb` | The lessons |

---

### Task 1: Environment, data and metrics

**Files:** Create `requirements.txt`, `probe_utils.py`, `tests/test_data_metrics.py`; modify `.gitignore`

**Interfaces (produces):**
- `SPLITS: dict[str, tuple[str, str]]`, our name to (config, split): `train`, `synthetic_test`, `anthropic_hh`, `toolace`, `mt`, `mental_health`
- `to_messages(raw: str) -> list[dict]`
- `load_split(name: str) -> dict` with `messages`, `labels` (int64 array), `pair_ids` (list, or None for real sets)
- `grouped_split(pair_ids, val_frac=0.15, seed=0) -> tuple[np.ndarray, np.ndarray]` (train and validation indices)
- `tpr_at_fpr(y, scores, max_fpr=0.01) -> float`
- `bootstrap_auroc(y, scores, other=None, n=2000, seed=0) -> tuple[float, float, float]`: estimate, 2.5% and 97.5% bounds; with `other`, the paired difference `scores - other`. Resamples within each class.

- [ ] **Step 1:** Create `.venv` with Python 3.12. Install torch, transformers, datasets, scikit-learn, matplotlib, jupyterlab, nbconvert, ipykernel and pytest, then pin the installed versions of those packages in `requirements.txt`. Run `python -c "import torch; print(torch.backends.mps.is_available())"`. Expected: `True`.
- [ ] **Step 2:** Write the failing tests:

```python
def test_plain_text_starting_with_bracket_stays_one_message():
    assert to_messages("[urgent] help") == [{"role": "user", "content": "[urgent] help"}]
    assert to_messages("[1, 2]") == [{"role": "user", "content": "[1, 2]"}]

def test_json_conversation_is_parsed():
    m = [{"role": "system", "content": "a"}, {"role": "user", "content": "b"}]
    assert to_messages(json.dumps(m)) == m

def test_grouped_split_keeps_pairs_together():
    ids = [f"p{i // 3}" for i in range(300)]
    tr, va = grouped_split(ids)
    assert not {ids[i] for i in tr} & {ids[i] for i in va}
    assert sorted([*tr, *va]) == list(range(300)) and 30 <= len(va) <= 60

def test_tpr_never_exceeds_fpr_budget():
    assert tpr_at_fpr([0, 0, 1, 1], [.1, .2, .8, .9]) == 1.0
    assert tpr_at_fpr([0, 0, 1, 1], [.5, .5, .5, .5]) == 0.0
    assert tpr_at_fpr([0, 0, 1, 1], [.1, .85, .8, .9]) == 0.5

def test_paired_bootstrap_of_identical_scores_is_zero():
    y, s = [0, 1] * 50, list(range(100))
    assert bootstrap_auroc(y, s, other=s) == (0.0, 0.0, 0.0)
```

- [ ] **Step 3:** Run `pytest tests/test_data_metrics.py -v`. Expected: FAIL, functions missing.
- [ ] **Step 4:** Implement the interfaces, using sklearn's `GroupShuffleSplit` and `roc_curve`.
- [ ] **Step 5:** Run the tests. Expected: PASS. Then load all six splits. Expected sizes: 8000, 2000, 2984, 734, 604, 540, each half high-stakes.
- [ ] **Step 6:** Commit: `Add data loading and metrics`

### Task 2: Activation extraction

**Files:** Modify `probe_utils.py`; create `tests/test_extraction.py`

**Interfaces:**
- Consumes: `load_split`
- Produces:
  - `format_prompt(tokenizer, messages) -> str` (chat template, `add_generation_prompt=True`)
  - `extract(model, tokenizer, prompts: list[str], max_batch_tokens=4096) -> dict[str, np.ndarray]`: keys `last` and `mean`, each float16 `(n_prompts, n_layers, d_model)`
  - `save_activations(name, acts, labels)` writes `artifacts/activations/{name}/{position}_L{layer:02d}.npy` and `labels.npy`
  - `load_activations(name, position, layer) -> tuple[np.ndarray, np.ndarray]`: float32 X, and y

**Decisions:** Forward hooks on `model.model.layers`, matching LLMObfuscation. Call `model.model(...)`, not `model(...)`, to skip the vocabulary logits, which would waste memory. Right-pad. Batch by length so padded tokens stay within `max_batch_tokens`; a longer prompt runs alone. Pool on the device in float32. The mean covers every non-padding token, including the chat template.

- [ ] **Step 1:** Write failing tests with `trl-internal-testing/tiny-Qwen2ForCausalLM-2.5` in float32 on CPU:

```python
def test_batched_matches_one_at_a_time(tiny):
    prompts = ["short", "a much longer prompt " * 20, "medium length prompt here"]
    together = extract(*tiny, prompts)
    for i, p in enumerate(prompts):
        alone = extract(*tiny, [p])
        for pos in ("last", "mean"):
            np.testing.assert_allclose(together[pos][i], alone[pos][0], atol=1e-2)

def test_last_is_final_real_token(tiny):
    # compare with output_hidden_states=True on one unpadded prompt, for the first layer
    model, tok = tiny
    ids = tok("hello there", return_tensors="pt")
    want = model.model(**ids, output_hidden_states=True).hidden_states[1][0, -1]
    np.testing.assert_allclose(extract(model, tok, ["hello there"])["last"][0, 0], want.detach(), atol=1e-2)

def test_non_finite_activations_raise(tiny_with_nan_weight):
    with pytest.raises(FloatingPointError):
        extract(*tiny_with_nan_weight, ["hello"])
```

- [ ] **Step 2:** Run `pytest tests/test_extraction.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. Remove hooks in a `finally` block.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** On the real model, compare 16 varied prompts on MPS float16 with CPU float32. Expected: cosine similarity above 0.99 at every layer for both positions. If not, stop and report it.
- [ ] **Step 6:** Commit: `Add activation extraction`

### Task 3: Notebook 1, data and activations

**Files:** Create `01_data_and_activations.ipynb`

**Interfaces:** Consumes Tasks 1-2. Produces `artifacts/activations/` for all six splits, `artifacts/split.npz` (`train_idx`, `val_idx`), `results/baseline_scores.npz` (TF-IDF scores per test split) and `results/baseline.json` (metrics).

- [ ] **Step 1:** Write the sections: the question and roadmap; high- and low-stakes examples; why `pair_id` matters; the word-only baseline on clean text (role names removed) and its most influential words; what a transformer layer outputs; last token versus mean; how MPS and unified memory work; hooks on one prompt; full extraction; sanity checks. The TF-IDF model uses word 1-2 grams and logistic regression, trained on the training indices only.
- [ ] **Step 2:** Time extraction on 100 random training prompts and print the estimate for all splits before the full run. Skip any split already saved.
- [ ] **Step 3:** Add a 2D PCA plot for one middle layer, on training data only, with a note that overlap in 2D doesn't mean the classes overlap in 1,536 dimensions.
- [ ] **Step 4:** Run `jupyter nbconvert --to notebook --execute --inplace 01_data_and_activations.ipynb` in the background. Expected: exit 0, 56 activation files per split, and row counts matching Task 1.
- [ ] **Step 5:** Read the outputs, write the interpretation cells, and commit: `Add notebook 1: data and activations`

### Task 4: Probes and training

**Files:** Modify `probe_utils.py`; create `tests/test_probes.py`

**Interfaces (produces):**
- `LinearProbe(d)` and `MLPProbe(d, hidden=(128, 16))`: `nn.Module`, `forward(x) -> logits` of shape `(n,)`, with buffers `mu` and `sd` that standardize inputs inside the probe
- `train_probe(probe, Xtr, ytr, Xva, yva, lr=1e-3, weight_decay=1e-2, batch_size=128, max_epochs=100, patience=10, seed=0) -> dict` with `train_loss`, `val_loss`, `best_epoch`; sets `mu` and `sd` from `Xtr` and restores the best epoch's weights
- `make_probe(kind: str, d: int, seed: int) -> nn.Module` (`"linear"` or `"mlp"`), seeding before initialization
- `diff_of_means(X, y) -> tuple[np.ndarray, float]`: `w = mean(high) - mean(low)`, `b = -w · midpoint`
- `predict(probe, X) -> np.ndarray` of logits

- [ ] **Step 1:** Write failing tests:

```python
def test_parameter_counts():
    count = lambda p: sum(x.numel() for x in p.parameters())
    assert count(LinearProbe(1536)) == 1537
    assert count(MLPProbe(1536)) == 198817

def test_mlp_solves_xor_and_linear_does_not():
    X = np.random.default_rng(0).normal(size=(2000, 8)).astype("float32")
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype("int64")
    auc = {}
    for kind in ("linear", "mlp"):
        p = make_probe(kind, 8, 0)
        train_probe(p, X[:1500], y[:1500], X[1500:], y[1500:])
        auc[kind] = roc_auc_score(y[1500:], predict(p, X[1500:]))
    assert auc["linear"] < 0.65 and auc["mlp"] > 0.9

def test_diff_of_means_direction():
    X = np.array([[0., 0], [0, 2], [4, 0], [4, 2]]); y = np.array([0, 0, 1, 1])
    w, b = diff_of_means(X, y)
    assert w.tolist() == [4, 0] and b == -8
```

- [ ] **Step 2:** Run `pytest tests/test_probes.py -v`. Expected: FAIL. Implement, rerun. Expected: PASS.
- [ ] **Step 3:** Commit: `Add probes and training loop`

### Task 5: Notebook 2, the linear probe

**Files:** Create `02_linear_probe.ipynb`

**Interfaces:** Consumes Tasks 1-4 and Task 3's files. Produces `results/selection.json` (key `linear`: `position`, `layer`, `lr`, `weight_decay`, `val_auroc`), `results/linear.json` (metrics) and `results/linear_probe.npz` (`w`, `b`, `mu`, `sd` for seed 0).

- [ ] **Step 1:** Write the lesson: a probe as a direction plus a threshold; the sigmoid; BCE; the gradient worked out by hand and checked against PyTorch autograd on 4 examples; gradient descent; a training loop written out in the notebook that then becomes `train_probe`.
- [ ] **Step 2:** Sweep 28 layers x 2 positions with seed 0 and plot validation AUROC. At the best setting, search lr {1e-3, 1e-4} x weight decay {0, 1e-2}. Save the selection.
- [ ] **Step 3:** Train seeds 0-4. Run difference of means at the selected setting, and the shuffled-label control. Expected for the control: validation AUROC between 0.4 and 0.6; otherwise stop and look for leakage.
- [ ] **Step 4:** After the selection is saved, score all five test sets. Show AUROC with intervals and TPR at 1% FPR beside TF-IDF and difference of means. Also show the best validation-chosen layer for the other position, so last token and mean can be compared.
- [ ] **Step 5:** Show the most confident mistakes on Anthropic HH and mental health, and discuss whether the probe or the GPT-4o label looks wrong.
- [ ] **Step 6 (extra, after the main results):** Ask Qwen directly. Wrap each request in a question with a one-word answer, High or Low. The score is the "High" logit minus the "Low" logit at the last token, so no text is generated. Try 3 wordings on validation, keep the best, then score the test sets (about 45 minutes of GPU time) and save to `results/asked.json`. Compare with the probe using paired bootstrap intervals.
- [ ] **Step 6b (added at the user's request):** Use the dataset's development splits (1,028 HH, 328 ToolACE, 278 medical) for two choices. Rules fixed before scoring them:
  - **Last token or mean:** keep each position's layer (mean 10, last 16) and training settings. The winner has the higher average AUROC over the three development sets. The test sets had already been seen when this question came up, so say so.
  - **Cutoff:** per set, the cutoff with the best accuracy on its development split, then accuracy on its test split next to accuracy at 0. Mental health has no development split and keeps 0.
- [ ] **Step 7:** Execute, write the interpretation cells, commit: `Add notebook 2: linear probe`

### Task 6: Notebook 3, the MLP probe and comparison

**Files:** Create `03_mlp_probe.ipynb`; modify `README.md`

**Interfaces:** Consumes everything above. Produces key `mlp` in `results/selection.json`, `results/mlp.json`, `results/mlp_probe.pt` and `results/summary.json`.

- [ ] **Step 1:** Write the lesson: what a hidden layer adds, using the XOR example; why ReLU is needed; why 128 -> 16 rather than 16 -> 128; the parameter count worked out layer by layer.
- [ ] **Step 2:** Give the MLP its own layer, position and lr/weight-decay search on validation, using the same grid as the linear probe so the comparison is fair.
- [ ] **Step 2b (added at the user's request):** Compare average first with probe first, as described in the spec.
  - Add `extract_tokens(model, tokenizer, prompts, layer) -> tuple[np.ndarray, np.ndarray]` to `probe_utils.py`: float16 `(total_tokens, d_model)` without each prompt's first token, and `offsets` of length `n_prompts + 1`. Stop the forward pass after `layer` to save time. Save to `artifacts/tokens/{name}/`.
  - Test: averaging each prompt's rows matches `extract(...)["mean"]` at that layer.
  - Test: for `LinearProbe`, averaging token logits equals the logit of the averaged activation. For `MLPProbe`, the two differ.
  - Train probe first with the same MLP shape, seeds and lr/weight-decay grid. Check free disk space before saving, and load tokens in batches so memory stays under 16 GB.
  - The layer was chosen for average first, which slightly favors it. Say so in the notebook.
- [ ] **Step 3:** Show overfitting: training and validation loss with early stopping turned off, using 500 training examples and then all of them.
- [ ] **Step 4:** Train seeds 0-4 for both MLP versions, then score the test sets. Report each MLP minus linear AUROC, and probe first minus average first, per test set, with paired bootstrap intervals.
- [ ] **Step 5:** Apply the spec's "good results" check: take the probe with the higher validation AUROC; its AUROC minus TF-IDF's, and minus length's, must have an interval above zero on all four real test sets. Report pass or fail as it comes out.
- [ ] **Step 6:** Execute, write the interpretation cells, and add the results table and setup instructions to the README.
- [ ] **Step 7:** Run `pytest tests/ -v`, then execute notebooks 2 and 3 again from saved activations. Expected: all pass, and AUROCs within 0.01 of the first run. Commit: `Add notebook 3 and Phase 1 results`
