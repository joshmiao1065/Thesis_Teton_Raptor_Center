import numpy as np
import pytest
import torch

from models import heads


def _head(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = 4 if model == "A" else 5
    h = {"model": model, "w": torch.randn(n, 16, generator=g), "b": torch.randn(n, generator=g)}
    if model == "B":
        h["mu"], h["sd"] = torch.randn(16, generator=g), torch.rand(16, generator=g) + 0.5
    return h


def test_sigmoid_rows_score_is_the_row_logit():
    h = _head("A")
    x = np.random.default_rng(0).normal(size=(7, 16)).astype(np.float32)
    want = x @ h["w"].numpy().T + h["b"].numpy()
    np.testing.assert_allclose(heads.score(h, x), want, rtol=1e-5, atol=1e-5)


def test_softmax_other_score_is_one_vs_rest_log_odds():
    h = _head("B")
    x = np.random.default_rng(1).normal(size=(9, 16)).astype(np.float32)
    z = ((x - h["mu"].numpy()) / h["sd"].numpy()) @ h["w"].numpy().T + h["b"].numpy()
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    want = np.log(p[:, :4] / (1 - p[:, :4]))
    np.testing.assert_allclose(heads.score(h, x), want, rtol=1e-4, atol=1e-4)


def test_chunking_and_empty_input():
    h = _head("B")
    x = np.random.default_rng(2).normal(size=(10, 16)).astype(np.float32)
    np.testing.assert_allclose(heads.score(h, x, chunk=3), heads.score(h, x), rtol=1e-6, atol=1e-6)
    assert heads.score(h, x[:0]).shape == (0, 4)


@pytest.mark.parametrize("model", ["A", "B"])
def test_save_load_round_trip(tmp_path, model):
    h = _head(model)
    heads.save_head(h, tmp_path / "h.safetensors")
    back = heads.load_head(tmp_path / "h.safetensors")
    assert back["model"] == model and back.keys() == h.keys()
    for k in h:
        if k != "model":
            assert torch.equal(back[k], h[k])


@pytest.mark.skipif(not (heads.RELEASE_DIR / "heads.json").exists(), reason="no published heads")
def test_published_release():
    rel = heads.load_release()
    assert rel["config"]["species"] == list(heads.SPECIES)
    x = np.zeros((2, 1024), np.float32)
    for name in heads.INTERNAL:
        assert len(rel[name]) == 3
        for h in rel[name]:
            assert h["w"].shape[1] == 1024 and heads.score(h, x).shape == (2, 4)
        for rule in rel["config"]["threshold_rules"]:
            assert np.isfinite(heads.thresholds(rel, name, rule)).all()
