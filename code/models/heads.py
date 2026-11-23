"""Retrained last layers on frozen ConvNeXT embeddings: loading, scoring and thresholds.

Two head types act on the pooled 1024-d embedding of a 5 s window (`evaluation.extract_features`, key `emb`):

- `sigmoid-rows` (internal name "A"): the pretrained classifier rows of the four target species, fine-tuned under the
  original per-class sigmoid loss. Score = the row logit.
- `softmax-other` (internal name "B"): a new linear softmax over the four targets plus "other" on standardised
  embeddings. Score of species k = log-odds of class k against all other classes, z_k - logsumexp(z_j, j != k).

Both scores are log-odds, one column per species in `SPECIES` order; a window is flagged for species k when its
score is at least the threshold of the chosen rule. Published heads: `checkpoints/v2/` (see its README).

    from models import heads
    release = heads.load_release()
    s = heads.score(release["sigmoid-rows"][0], emb)            # (n, 4) log-odds
    flags = s >= heads.thresholds(release, "sigmoid-rows")      # (n, 4) bool, rule keep_recall
"""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

SPECIES = ("flaowl", "grgowl", "norgos", "brdowl")  # flammulated, great gray, goshawk, barred owl
INTERNAL = {"sigmoid-rows": "A", "softmax-other": "B"}
RELEASE_DIR = Path(__file__).resolve().parents[1] / "checkpoints" / "v2"


def score(head, X, device="cpu", chunk=200_000):
    """(n, 4) log-odds of the four species for embeddings X (numpy or torch, (n, 1024)).

    head: dict with "model" ("A" sigmoid-rows or "B" softmax-other), "w", "b", and for B "mu", "sd".
    """
    out = []
    w, b = head["w"].to(device), head["b"].to(device)
    if head["model"] == "B":
        mu, sd = head["mu"].to(device), head["sd"].to(device)
        others = [[j for j in range(w.shape[0]) if j != k] for k in range(len(SPECIES))]
    for i in range(0, len(X), chunk):
        x = torch.as_tensor(X[i:i + chunk], device=device).float()
        if head["model"] == "A":
            out.append(x @ w.T + b)
        else:
            z = ((x - mu) / sd) @ w.T + b
            out.append(torch.stack([z[:, k] - torch.logsumexp(z[:, others[k]], 1) for k in range(len(SPECIES))], 1))
    return torch.cat(out).cpu().numpy() if out else np.zeros((0, len(SPECIES)), np.float32)


def save_head(head, path):
    """Write a head as safetensors (tensors) with its type in the metadata."""
    tensors = {k: v.detach().cpu().float().contiguous() for k, v in head.items() if torch.is_tensor(v)}
    save_file(tensors, str(path), metadata={"model": head["model"]})


def load_head(path):
    """Read a head written by `save_head`; returns the dict `score` takes."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        model = f.metadata()["model"]
    return dict(model=model, **load_file(str(path)))


def load_release(directory=RELEASE_DIR):
    """All heads of a release: {name: [head per seed]}, plus "config" (the parsed heads.json)."""
    directory = Path(directory)
    config = json.loads((directory / "heads.json").read_text())
    out = {"config": config}
    for name, spec in config["heads"].items():
        out[name] = [load_head(directory / f) for f in spec["files"]]
    return out


def thresholds(release, name, rule="keep_recall"):
    """(4,) log-odds thresholds of head `name` under `rule`, in `SPECIES` order."""
    t = release["config"]["heads"][name]["thresholds_logodds"][rule]
    return np.array([t[k] for k in SPECIES], dtype=np.float32)
