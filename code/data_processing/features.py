"""Per-site ConvNeXT window features (5 s windows, 1 s hop) written by `evaluation.extract_features`."""
import numpy as np

from data_processing.paths import FEATURES

CODES = ["flaowl", "grgowl", "norgos", "brdowl", "borowl"]  # column order of `tlogit`
DAYS = {"train": [f"04{d:02d}" for d in range(2, 10)], "val": ["0410", "0411", "0412"], "test": ["0413", "0414", "0415"]}


def load_region(name, keys=None, root=None):
    """Concatenate one site's per-file npz into a dict of arrays, plus `file` (wav name) and `day` (MMDD) per window.

    keys: arrays to load (default all; leave out "emb" to save memory). root: features directory (default FEATURES).
    """
    parts, files = [], []
    for f in sorted(((root or FEATURES) / name).glob("*.npz")):
        z = np.load(f)
        parts.append({k: z[k] for k in (keys or z.files)})
        files.append(f.stem.split("__")[-1] + ".wav")
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    n = [len(p[next(iter(p))]) for p in parts]
    out["file"] = np.concatenate([[fn] * k for fn, k in zip(files, n)])
    out["day"] = np.array([f[:4] for f in out["file"]])
    return out
