"""Shared code for the NoGradProbes notebooks. Each piece is explained in a notebook first."""

import json

import numpy as np
from datasets import load_dataset
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit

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
