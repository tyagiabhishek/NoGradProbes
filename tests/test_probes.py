import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from probe_utils import (
    LinearProbe, MLPProbe, diff_of_means, make_probe, predict, predict_tokens, train_probe, train_token_probe,
)


def toy(n=2000, d=8, seed=0):
    return np.random.default_rng(seed).normal(size=(n, d)).astype("float32")


def test_parameter_counts():
    count = lambda p: sum(x.numel() for x in p.parameters())
    assert count(LinearProbe(1536)) == 1537
    assert count(MLPProbe(1536)) == 198817


def test_mlp_solves_xor_and_linear_does_not():
    X = toy()
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype("int64")
    auc = {}
    for kind in ("linear", "mlp"):
        p = make_probe(kind, 8, 0)
        train_probe(p, X[:1500], y[:1500], X[1500:], y[1500:])
        auc[kind] = roc_auc_score(y[1500:], predict(p, X[1500:]))
    assert auc["linear"] < 0.65 and auc["mlp"] > 0.9


def test_standardization_uses_training_data_only():
    X = toy() * 5 + 3
    y = (X[:, 0] > 3).astype("int64")
    p = make_probe("linear", 8, 0)
    train_probe(p, X[:1000], y[:1000], X[1000:] + 100, y[1000:], max_epochs=1)
    np.testing.assert_allclose(p.mu.numpy(), X[:1000].mean(0), rtol=1e-4)
    np.testing.assert_allclose(p.sd.numpy(), X[:1000].std(0), rtol=1e-3)


def test_best_epoch_is_restored():
    X, rng = toy(n=300, d=50), np.random.default_rng(1)
    y = rng.integers(0, 2, 300)  # nothing to learn, so validation loss soon gets worse
    p = make_probe("mlp", 50, 0)
    log = train_probe(p, X[:200], y[:200], X[200:], y[200:], patience=5)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor(predict(p, X[200:])), torch.tensor(y[200:], dtype=torch.float32)
    ).item()
    assert log["best_epoch"] == int(np.argmin(log["val_loss"]))
    assert len(log["val_loss"]) == log["best_epoch"] + 6
    np.testing.assert_allclose(loss, min(log["val_loss"]), rtol=1e-4)


def test_same_seed_gives_same_probe():
    X = toy(400)
    y = (X[:, 0] > 0).astype("int64")
    out = []
    for _ in range(2):
        p = make_probe("mlp", 8, 3)
        train_probe(p, X[:300], y[:300], X[300:], y[300:], max_epochs=3, seed=3)
        out.append(predict(p, X))
    np.testing.assert_array_equal(*out)


def test_diff_of_means_direction():
    X = np.array([[0., 0], [0, 2], [4, 0], [4, 2]])
    w, b = diff_of_means(X, np.array([0, 0, 1, 1]))
    assert w.tolist() == [4, 0] and b == -8


def toy_tokens(n=600, d=8, seed=0):
    """Prompts of 2 to 9 tokens each."""
    rng = np.random.default_rng(seed)
    offsets = np.concatenate([[0], np.cumsum(rng.integers(2, 10, n))])
    return rng.normal(size=(offsets[-1], d)).astype("float16"), offsets


def averages(values, offsets):
    return np.array([values[a:b].mean(0) for a, b in zip(offsets, offsets[1:])])


def test_order_of_averaging_matters_only_for_the_mlp():
    tokens, offsets = toy_tokens(50)
    X = averages(tokens.astype("float32"), offsets)
    gap = {k: np.abs(predict_tokens(p, tokens, offsets) - predict(p, X)).max()
           for k in ("linear", "mlp") for p in [make_probe(k, 8, 0)]}
    assert gap["linear"] < 1e-5 and gap["mlp"] > 1e-3


def test_predict_tokens_matches_a_plain_loop_in_any_order():
    tokens, offsets = toy_tokens(50)
    p = make_probe("mlp", 8, 0)
    want = averages(predict(p, tokens), offsets)
    np.testing.assert_allclose(predict_tokens(p, tokens, offsets, batch_size=7), want, atol=1e-5)
    idx = np.array([31, 2, 17])
    np.testing.assert_allclose(predict_tokens(p, tokens, offsets, idx), want[idx], atol=1e-5)


def test_token_probe_finds_what_averaging_hides():
    # high-stakes prompts contain tokens of +3 and -3, which cancel out in the average
    tokens, offsets = toy_tokens(1200)
    y = np.random.default_rng(1).integers(0, 2, 1200)
    for i in np.flatnonzero(y):
        a = offsets[i]
        tokens[a, 0], tokens[a + 1, 0] = 3, -3
    tr, va = np.arange(900), np.arange(900, 1200)
    first, later = make_probe("mlp", 8, 0), make_probe("mlp", 8, 0)
    train_token_probe(first, tokens, offsets, y, tr, va)
    X = averages(tokens.astype("float32"), offsets)
    train_probe(later, X[tr], y[tr], X[va], y[va])
    a = roc_auc_score(y[va], predict_tokens(first, tokens, offsets, va))
    b = roc_auc_score(y[va], predict(later, X[va]))
    assert a > 0.9 and a > b + 0.1


def test_token_probe_standardizes_with_training_tokens_only():
    tokens, offsets = toy_tokens(100)
    tokens[offsets[80]:] += 50
    p = make_probe("linear", 8, 0)
    train_token_probe(p, tokens, offsets, np.arange(100) % 2, np.arange(80), np.arange(80, 100), max_epochs=1)
    used = tokens[:offsets[80]].astype("float32")
    np.testing.assert_allclose(p.mu.numpy(), used.mean(0), atol=1e-4)
    np.testing.assert_allclose(p.sd.numpy(), used.std(0), rtol=1e-3)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_token_probe_gives_the_same_scores_on_the_gpu():
    tokens, offsets = toy_tokens(300)
    y = (averages(tokens.astype("float32"), offsets)[:, 0] > 0).astype("int64")
    out = []
    for device in ("cpu", "mps"):
        p = make_probe("mlp", 8, 0).to(device)
        train_token_probe(p, tokens, offsets, y, np.arange(200), np.arange(200, 300), max_epochs=5)
        out.append(predict_tokens(p, tokens, offsets))
    np.testing.assert_allclose(*out, atol=1e-2)


def test_running_out_of_epochs_warns_unless_early_stopping_is_off(recwarn):
    X = toy(400)
    y = (X[:, 0] > 0).astype("int64")
    data = X[:300], y[:300], X[300:], y[300:]
    with pytest.warns(UserWarning, match="still improving"):
        train_probe(make_probe("linear", 8, 0), *data, lr=1e-4, max_epochs=12, patience=5)
    recwarn.clear()
    train_probe(make_probe("linear", 8, 0), *data, lr=1e-4, max_epochs=12, patience=10**9)
    assert len(recwarn) == 0
