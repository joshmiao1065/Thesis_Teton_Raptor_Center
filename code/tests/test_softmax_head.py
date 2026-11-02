import numpy as np

from training.softmax_head import train_head, train_masked_rows


def test_learns_separable_classes():
    rng = np.random.default_rng(2)
    centers = rng.normal(size=(6, 16)) * 4
    y = rng.integers(0, 6, 600)
    X = centers[y] + rng.normal(size=(600, 16))
    for hidden in (0, 32):
        head = train_head(X, y, hidden=hidden, epochs=20, batch=64, lr=3e-3)
        assert (head.predict_proba(X).argmax(1) == y).mean() > 0.95


def test_masked_rows_start_at_pretrained_rows():
    rng = np.random.default_rng(7)
    W, b, X = rng.normal(size=(30, 8)), rng.normal(size=30), rng.normal(size=(10, 8))
    rows = [4, 0, 17]
    head = train_masked_rows(X, np.zeros((10, 3)), np.ones((10, 3)), W, b, rows, steps=0)
    assert np.allclose(head.logits(X), X @ W[rows].T + b[rows], atol=1e-5)


def test_masked_rows_mask_blocks_learning():
    rng = np.random.default_rng(8)
    W, b = rng.normal(size=(10, 8)) * 0.1, np.zeros(10)
    X = rng.normal(size=(200, 8))
    Y = np.ones((200, 2))
    M = np.zeros((200, 2)); M[:, 0] = 1  # only class 0 is ever said anything about
    head = train_masked_rows(X, Y, M, W, b, [3, 6], steps=200, batch=32, lr=3e-2, l2sp=0.0)
    w = head.net.w.detach().numpy()
    assert np.allclose(w[1], W[6]) and not np.allclose(w[0], W[3])
    assert (head.logits(X)[:, 0] > 0).mean() > 0.9


def test_masked_rows_learns_separable_classes():
    rng = np.random.default_rng(9)
    W, b = np.zeros((5, 16)), np.zeros(5)
    centers = rng.normal(size=(3, 16)) * 4
    y = rng.integers(0, 3, 600)
    X = centers[y] + rng.normal(size=(600, 16))
    Y = np.eye(3)[y]
    head = train_masked_rows(X, Y, np.ones_like(Y), W, b, [0, 1, 2], steps=500, batch=64, lr=3e-2, l2sp=0.0)
    assert (head.logits(X).argmax(1) == y).mean() > 0.95


def test_train_head_other_class_count_and_steps():
    rng = np.random.default_rng(10)
    centers = rng.normal(size=(5, 16)) * 4
    y = rng.integers(0, 5, 500)
    X = centers[y] + rng.normal(size=(500, 16))
    head = train_head(X, y, n_classes=5, steps=400, batch=64, lr=3e-3)
    p = head.predict_proba(X)
    assert p.shape == (500, 5) and (p.argmax(1) == y).mean() > 0.95
