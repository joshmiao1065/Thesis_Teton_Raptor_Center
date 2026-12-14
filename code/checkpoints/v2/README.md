# Retrained last layers, release v2.1

Linear heads on the frozen pooled embedding of
[ConvNeXT-Base-BirdSet-XCL](https://huggingface.co/DBD-research-group/ConvNeXT-Base-BirdSet-XCL). They score four
species in 5 s windows of field recordings: flammulated owl (`flaowl`), great gray owl (`grgowl`), northern goshawk
(`norgos`) and barred owl (`brdowl`). Boreal owl is not covered because there were no confirmed calls to train on.

| Head | Files | What it is |
|---|---|---|
| `sigmoid-rows` | `sigmoid-rows_seed{0,1,2}.safetensors` | the pretrained classifier rows of the four species, fine-tuned under the original per-class sigmoid loss (masked to the species a window has a verdict for; windows with a confirmed call and background windows count for all four; L2-SP toward the pretrained rows) |
| `softmax-other` | `softmax-other_seed{0,1,2}.safetensors` | a new linear softmax over the four species plus "other", on standardised embeddings |

Seeds 0-2 differ only in the training seed. Seed 0 is the reference. `heads.json` holds the species order, the
expected input, the training settings and the thresholds.

## Use
```python
import numpy as np
from models import heads

emb = np.load("features/<recording>.npz")["emb"]       # (n, 1024), from evaluation.extract_features
release = heads.load_release()                         # this folder
s = heads.score(release["sigmoid-rows"][0], emb)       # (n, 4) log-odds, columns in heads.SPECIES order
flags = s >= heads.thresholds(release, "sigmoid-rows", "keep_recall")
```
The input must be produced the same way as the training input: `python -m evaluation.extract_features --pipeline
baseline` on 8 kHz recordings (channels averaged, librosa resampling to 32 kHz, 16-bit rounding, 5 s windows with
a 1 s hop).

## Training
- **Labels:** expert-verified detections (real call of species k / not species k) from every recorded night of each
  site. Unlabeled windows of the same nights serve as background negatives. (Release v2 used only the earlier nights;
  each species has calls on only a few nights, so v2.1 trains on all of them.)
  - `sigmoid-rows`: random windows.
  - `softmax-other`: only windows where every pretrained target probability is below 0.05.
- **Settings:** as in v2 (chosen by cross-validation over nights), recorded in `heads.json`.
  - `sigmoid-rows`: 3,000 steps, batch 256, lr 3e-4.
  - `softmax-other`: 1,000 steps, batch 256, lr 1e-3, weight decay 1e-4.
- **Thresholds:** in log-odds, from out-of-fold scores (5 folds grouped by recording, so a head never scores a
  recording it trained on), under one of three rules:
  - `keep_recall` (primary): keep the recall of the pretrained classifier's top-1 rule (top-1 over all classes is
    the species and p > 0.1).
  - `recall90`: keep 90 % of the real calls.
  - `equal_rate`: flag as much unlabeled audio per hour as the top-1 rule.

## Limitations
- Each species' confirmed training calls come from a single recording site, and the heads respond to that site's
  background spectrum as well as to the call. Check them before use with another recorder or habitat.
- There are few confirmed goshawk calls (one site, three nights), so the goshawk scores are the least reliable.
- No night or site was held out, so no measured performance comes with these heads; the thresholds come from
  recordings of the same nights and sites, which may be optimistic elsewhere.
- `softmax-other` can pass other raptors and woodpeckers as goshawk.

## License
These heads are derived from ConvNeXT-Base-BirdSet-XCL; `sigmoid-rows` starts from its classifier rows. Use them
under that model's terms.
