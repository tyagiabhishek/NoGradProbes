import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from probe_utils import LinearProbe, MLPProbe, diff_of_means, make_probe, predict, train_probe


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
