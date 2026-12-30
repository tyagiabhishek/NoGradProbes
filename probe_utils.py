"""Shared code for the NoGradProbes notebooks. Each piece is explained in a notebook first."""

import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit
from tqdm.auto import tqdm

# ---------------------------------------------------------------- Data

DATASET = "Arrrlex/models-under-pressure"

# our name -> (config, split) on Hugging Face
SPLITS = {
    "train": ("training", "train"),
    "synthetic_test": ("training", "test"),
    "anthropic_hh": ("anthropic_hh_balanced", "test"),
    "toolace": ("toolace_balanced", "test"),
    "mt": ("mt_balanced", "test"),
    "mental_health": ("mental_health_balanced", "test"),
}


def to_messages(raw):
    """Turn a dataset row into chat messages. Plain text becomes one user message."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None
    is_chat = (
        isinstance(parsed, list)
        and len(parsed) > 0
        and all(isinstance(m, dict) and {"role", "content"} <= m.keys() for m in parsed)
    )
    return parsed if is_chat else [{"role": "user", "content": raw}]


def drop_final_reply(messages):
    """Remove assistant turns at the end, leaving everything up to the latest request."""
    end = len(messages)
    while end and messages[end - 1]["role"] == "assistant":
        end -= 1
    return messages[:end]


def load_split(name):
    """Load one split as messages, 0/1 labels (1 = high-stakes) and pair ids.

    Final assistant replies are dropped: we probe the request, before any answer exists.
    """
    config, split = SPLITS[name]
    ds = load_dataset(DATASET, config, split=split)
    unknown = set(ds["labels"]) - {"high-stakes", "low-stakes"}
    if unknown:
        raise ValueError(f"Unexpected labels in {name}: {unknown}")
    return {
        "messages": [drop_final_reply(to_messages(x)) for x in ds["inputs"]],
        "labels": np.array([x == "high-stakes" for x in ds["labels"]], dtype=np.int64),
        "pair_ids": list(ds["pair_id"]) if "pair_id" in ds.column_names else None,
    }


def grouped_split(pair_ids, val_frac=0.15, seed=0):
    """Split row indices into train/validation, keeping each pair_id on one side."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(pair_ids)), groups=pair_ids))
    return train_idx, val_idx


# ---------------------------------------------------------------- Metrics


def tpr_at_fpr(y, scores, max_fpr=0.01):
    """Best true-positive rate among thresholds whose false-positive rate is <= max_fpr."""
    fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
    return float(tpr[fpr <= max_fpr].max())


def bootstrap_auroc(y, scores, other=None, n=2000, seed=0):
    """AUROC with a 95% bootstrap interval, or the paired difference `scores - other`."""
    y, scores = np.asarray(y), np.asarray(scores)
    other = None if other is None else np.asarray(other)

    def stat(idx):
        value = roc_auc_score(y[idx], scores[idx])
        return value if other is None else value - roc_auc_score(y[idx], other[idx])

    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    draws = [
        stat(np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]))
        for _ in range(n)
    ]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(stat(np.arange(len(y)))), float(lo), float(hi)


# ---------------------------------------------------------------- Activations

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ACTIVATIONS = Path("artifacts/activations")
POSITIONS = ("last", "mean")


def format_prompt(tokenizer, messages):
    """Apply the chat template, ending exactly where the model would start its reply."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def length_batches(lengths, max_batch_tokens):
    """Group indices of similar length so each padded batch fits in max_batch_tokens."""
    batches = []
    for i in sorted(range(len(lengths)), key=lambda i: lengths[i]):
        # sorted ascending, so prompt i sets the padded length of its batch
        if batches and (len(batches[-1]) + 1) * lengths[i] <= max_batch_tokens:
            batches[-1].append(i)
        else:
            batches.append([i])
    return batches


@torch.no_grad()
def extract(model, tokenizer, prompts, max_batch_tokens=2048, progress=False):
    """Run the model once per prompt and keep two vectors per layer.

    Returns {"last", "mean"}, each a float16 array (n_prompts, n_layers, d_model),
    in the same order as `prompts`. "mean" leaves out each prompt's first token.
    """
    layers, device = model.model.layers, model.device
    ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    if min(len(x) for x in ids) < 2:
        raise ValueError("Every prompt needs at least 2 tokens, because the mean skips the first")
    shape = (len(prompts), len(layers), model.config.hidden_size)
    out = {p: np.zeros(shape, dtype=np.float16) for p in POSITIONS}
    state = {}  # what the hooks need to know about the current batch

    def make_hook(layer):
        def hook(module, inputs, output):
            h = (output[0] if isinstance(output, tuple) else output).float()
            mask, lengths = state["mask"], state["lengths"]
            rows = torch.arange(h.shape[0], device=device)
            state["last"][layer] = h[rows, lengths - 1]
            # Skip token 0: it is the same huge vector for every prompt, so averaging it in
            # would mostly encode prompt length (see notebook 1).
            total = (h[:, 1:] * mask[:, 1:, None]).sum(1)
            state["mean"][layer] = total / (lengths[:, None] - 1)
        return hook

    handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]
    try:
        batches = length_batches([len(x) for x in ids], max_batch_tokens)
        for batch in tqdm(batches, disable=not progress):
            width = max(len(ids[i]) for i in batch)
            input_ids = torch.zeros(len(batch), width, dtype=torch.long)
            mask = torch.zeros(len(batch), width, dtype=torch.long)
            for row, i in enumerate(batch):  # right padding
                input_ids[row, : len(ids[i])] = torch.tensor(ids[i])
                mask[row, : len(ids[i])] = 1
            input_ids, mask = input_ids.to(device), mask.to(device)
            state.update(mask=mask, lengths=mask.sum(1), last={}, mean={})
            # model.model skips the vocabulary scores, which we never use
            model.model(input_ids=input_ids, attention_mask=mask, use_cache=False)
            for p in POSITIONS:
                pooled = torch.stack([state[p][l] for l in range(len(layers))], dim=1)
                pooled = pooled.cpu().numpy().astype(np.float16)
                if not np.isfinite(pooled).all():
                    raise FloatingPointError(f"NaN or infinite {p} activations in batch {batch}")
                out[p][batch] = pooled
    finally:
        for handle in handles:
            handle.remove()
    return out


def save_activations(name, acts, labels):
    """Write one file per position and layer. Labels go last, marking the split complete."""
    folder = ACTIVATIONS / name
    folder.mkdir(parents=True, exist_ok=True)
    for position, array in acts.items():
        for layer in range(array.shape[1]):
            np.save(folder / f"{position}_L{layer:02d}.npy", array[:, layer])
    np.save(folder / "labels.npy", labels)


def load_activations(name, position, layer):
    """Load X (float32, n_examples x d_model) and y for one split, position and layer."""
    folder = ACTIVATIONS / name
    X = np.load(folder / f"{position}_L{layer:02d}.npy").astype(np.float32)
    return X, np.load(folder / "labels.npy")
