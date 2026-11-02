
"""Last-layer heads on ConvNeXT pooled embeddings, trained on expert-verified detections.

ConvNeXT-Base-BirdSet-XCL ends in one linear layer (pooled 1024-d embedding -> 9,736 logits) read through a
per-class sigmoid. Two ways to retrain that read-out for a few target species:

- `RowsHead` / `train_masked_rows`: selected rows of the pretrained layer (for example the target rows), read through
  the original per-class sigmoid and fine-tuned with a masked binary cross-entropy: each training row says 1, 0 or
  nothing (mask 0) about each selected class, so a label "not species k" teaches row k only. The other rows of the
  layer are untouched. Uniform sampling, a fixed number of optimizer steps, L2-SP to the pretrained rows.
- `train_head`: a new linear (or one-hidden-layer) softmax head over the targets plus an "other" class (the last
  class), on standardized embeddings. Options: per-sample weights, label smoothing, embedding mixup, a fixed number
  of optimizer steps.
"""
import numpy as np
import torch
from torch import nn

N_CLASSES = 6
OTHER = 5


class SoftmaxHead(nn.Module):
    def __init__(self, dim=1024, hidden=0, drop=0.2, n_classes=N_CLASSES):
        super().__init__()
        self.hidden = hidden
        if hidden:
            self.body = nn.Sequential(nn.Dropout(drop), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop))
            self.out = nn.Linear(hidden, n_classes)
        else:
            self.body = nn.Identity()
            self.out = nn.Linear(dim, n_classes)

    def forward(self, x):
        return self.out(self.body(x))


class Head:
    """A trained head plus the input standardization it needs; `predict_proba` gives (n, 6)."""

    def __init__(self, net, mu, sd):
        self.net, self.mu, self.sd = net.eval(), mu, sd

    def logits(self, X, chunk=50000):
        out = []
        with torch.no_grad():
            for i in range(0, len(X), chunk):
                x = (torch.as_tensor(np.asarray(X[i : i + chunk], np.float32)) - self.mu) / self.sd
                out.append(self.net(x).numpy())
        return np.concatenate(out)

    def predict_proba(self, X):
        z = self.logits(X)
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)


class RowsHead(nn.Module):
    """Rows `rows` of the pretrained layer (W, b) as a trainable linear map: (n, d) -> (n, len(rows)) logits, read
    through the per-class sigmoid. Before training it equals those rows of the pretrained layer."""

    def __init__(self, W, b, rows):
        super().__init__()
        rows = np.asarray(rows)
        self.register_buffer("rows", torch.as_tensor(rows))
        self.w = nn.Parameter(torch.as_tensor(W, dtype=torch.float32)[rows].clone())
        self.b = nn.Parameter(torch.as_tensor(b, dtype=torch.float32)[rows].clone())

    def forward(self, x):
        return x @ self.w.T + self.b


def _fit(net, Xt, yt, sample_weight, epochs, batch, lr, wd, label_smoothing, mixup, l2sp, rng, device,
         objective="softmax", steps=None, Mt=None):
    """Shared loop: weighted sampling with replacement, AdamW + cosine, optional mixup and L2-SP (squared distance
    of every trainable weight from its value at the start). Loss: cross-entropy over the net's classes
    (`objective="softmax"`), or binary cross-entropy on every logit against the 0/1 matrix `yt`, averaged over the
    entries where the mask `Mt` is 1 ("masked"). `steps` (optimizer steps) overrides `epochs`."""
    params = [q for q in net.parameters() if q.requires_grad]
    w0 = [q.detach().clone() for q in params]
    p = np.ones(len(Xt)) if sample_weight is None else np.asarray(sample_weight, np.float64)
    p = torch.as_tensor(p / p.sum(), dtype=torch.float32, device=device)
    if steps is None:
        steps = epochs * max(1, len(Xt) // batch)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0 if l2sp else wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1))
    ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    n_out = net.out.out_features if isinstance(net, SoftmaxHead) else None
    net.train()
    for _ in range(steps):
        i = torch.multinomial(p, batch, replacement=True)
        if objective == "masked":
            m = Mt[i]
            bce = nn.functional.binary_cross_entropy_with_logits(net(Xt[i]), yt[i], reduction="none")
            loss = (bce * m).sum() / m.sum().clamp(min=1)
        else:
            x, t = Xt[i], nn.functional.one_hot(yt[i], n_out).float()
            if mixup:
                lam = float(rng.beta(mixup, mixup))
                j = torch.randperm(batch, device=device)
                x, t = lam * x + (1 - lam) * x[j], lam * t + (1 - lam) * t[j]
            z = net(x)
            loss = ce(z, t)
        if l2sp:
            loss = loss + l2sp * sum(((a - a0) ** 2).sum() for a, a0 in zip(params, w0))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net


def train_masked_rows(X, Y, M, W, b, rows, steps=1000, batch=256, lr=3e-4, l2sp=1e-3, seed=0, device="cpu"):
    """Fine-tune rows `rows` of the pretrained layer under the per-class sigmoid with a masked loss (see `RowsHead`).

    X (n, d) raw embeddings; Y, M (n, len(rows)) in {0, 1}: target and mask (1 = this row says something about that
    class). Uniform sampling with replacement, `steps` AdamW steps (cosine schedule), L2-SP `l2sp` to the pretrained
    rows (no weight decay). Returns a `Head` whose `logits` are the fine-tuned rows' logits."""
    torch.manual_seed(seed)
    X = np.asarray(X, np.float32)
    Xt = torch.as_tensor(X, device=device)
    Yt = torch.as_tensor(np.asarray(Y, np.float32), device=device)
    Mt = torch.as_tensor(np.asarray(M, np.float32), device=device)
    net = RowsHead(W, b, rows).to(device)
    _fit(net, Xt, Yt, None, 0, batch, lr, 0.0, 0.0, 0.0, l2sp, np.random.default_rng(seed), device, "masked",
         steps=steps, Mt=Mt)
    d = X.shape[1]
    return Head(net.cpu(), torch.zeros(d), torch.ones(d))


def train_head(X, y, sample_weight=None, hidden=0, epochs=60, batch=512, lr=1e-3, wd=1e-4, label_smoothing=0.0,
               mixup=0.0, standardize=True, seed=0, threads=None, device="cpu",
               n_classes=N_CLASSES, steps=None):
    """Fit a softmax head (six classes by default; "other" is the last class).

    X (n, d) embeddings, y (n,) in 0..n_classes-1. `steps` (optimizer steps) overrides `epochs`. `sample_weight` (n,) are sampling probabilities (normalized here),
    so batches follow the weighting. `mixup` = Beta(a, a) parameter (0 = off).
    """
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = np.asarray(X, np.float32)
    mu = torch.as_tensor(X.mean(0) if standardize else np.zeros(X.shape[1], np.float32))
    sd = torch.as_tensor(X.std(0) + 1e-6 if standardize else np.ones(X.shape[1], np.float32))
    Xt = ((torch.as_tensor(X) - mu) / sd).to(device)
    yt = torch.as_tensor(np.asarray(y), dtype=torch.long, device=device)
    net = SoftmaxHead(X.shape[1], hidden, n_classes=n_classes).to(device)
    _fit(net, Xt, yt, sample_weight, epochs, batch, lr, wd, label_smoothing, mixup, 0.0, rng, device, steps=steps)
    return Head(net.cpu(), mu, sd)
