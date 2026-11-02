"""Extract ConvNeXT features for every 5 s window (1 s hop) of a folder of 8 kHz recordings.

Per file (npz, resumable): pooled embedding (N, 1024, float16), target-class logits (N, 5),
top-1 class/probability over all classes, largest probability among non-target classes,
sum of all class probabilities. Default input pipeline = the baseline's (`--pipeline baseline`): channels averaged,
librosa resampler, 16-bit rounding, read in pieces (`load_32k_chunks`). `--pipeline gpu` (first channel, GPU sinc
resampler) is the earlier, faster pipeline; ConvNeXT scores differ between the two, most at stereo sites.

    python -m evaluation.extract_features --root <dir> --out <dir> [--pipeline baseline|gpu]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from data_processing.audio import gpu_resample, load_32k_chunks, read_wav, windows
from models.convnext import Preprocessor, load_model, target_ids


def extract(model, prep, tids, y32, batch=32):
    """Features for every 5 s window (1 s hop) of a long 32 kHz signal."""
    return extract_windows(model, prep, tids, windows(y32), batch)


def extract_file(model, prep, tids, path, pipeline="baseline", batch=32):
    """Features for every 5 s window (1 s hop) of one recording, read through `pipeline`."""
    if pipeline == "gpu":
        y, sr = read_wav(path)
        return extract(model, prep, tids, gpu_resample(y, sr, 32000), batch)
    parts = [extract(model, prep, tids, y.cuda(), batch) for _, y in load_32k_chunks(path)]
    if not parts:
        return extract(model, prep, tids, torch.zeros(0, device="cuda"), batch)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "start_s"}
    out["start_s"] = np.arange(len(out["emb"]), dtype=np.int32)
    return out


@torch.no_grad()
def extract_windows(model, prep, tids, w, batch=32):
    """Features for a (N, 160000) matrix of independent 32 kHz windows."""
    n = w.shape[0]
    mask = torch.ones(model.config.num_labels, dtype=torch.bool, device=w.device)
    mask[tids] = False
    out = dict(emb=np.zeros((n, 1024), np.float16), tlogit=np.zeros((n, len(tids)), np.float32),
               top1_idx=np.zeros(n, np.int16), top1_p=np.zeros(n, np.float32),
               maxnon=np.zeros(n, np.float32), psum=np.zeros(n, np.float32))
    for i in range(0, n, batch):
        x = prep(w[i:i + batch])
        emb = model.convnext(x).pooler_output
        logits = model.classifier(emb)
        p = torch.sigmoid(logits)
        v, ix = p.max(1)
        sl = slice(i, i + len(x))
        out["emb"][sl] = emb.half().cpu().numpy()
        out["tlogit"][sl] = logits[:, tids].cpu().numpy()
        out["top1_idx"][sl] = ix.cpu().numpy()
        out["top1_p"][sl] = v.cpu().numpy()
        out["maxnon"][sl] = p[:, mask].max(1).values.cpu().numpy()
        out["psum"][sl] = p.sum(1).cpu().numpy()
    out["start_s"] = np.arange(n, dtype=np.int32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pipeline", choices=["baseline", "gpu"], default="baseline")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key = lambda f: f.relative_to(root).with_suffix("").as_posix().replace("/", "__")
    todo = [f for f in sorted(root.rglob("*.wav")) if not (out / (key(f) + ".npz")).exists()]
    print(f"{len(todo)} files to do", flush=True)
    model, prep = load_model(), Preprocessor().cuda()
    tids = target_ids(model)
    for k, f in enumerate(todo):
        t0 = time.time()
        res = extract_file(model, prep, tids, f, a.pipeline)
        tmp = out / (key(f) + ".npz.part")
        with open(tmp, "wb") as fh:
            np.savez(fh, **res)
        tmp.rename(out / (key(f) + ".npz"))  # complete files only, so a restart resumes safely
        print(f"[{k + 1}/{len(todo)}] {key(f)} {len(res['start_s'])} {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
