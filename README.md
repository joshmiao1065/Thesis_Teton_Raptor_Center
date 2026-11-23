# Master's thesis: reducing false positives in owl and raptor detection from field audio

Work in progress. This repository holds the code for a master's thesis on automatic detection of
five owl and raptor species (flammulated, great gray, boreal and barred owl; northern goshawk) in
long-term field recordings, using a pretrained bird-sound classifier (ConvNeXT, BirdSet XCL).

**Question.** Why does the classifier produce many false positives on field recordings from one
site, and can they be reduced without losing performance at other sites and on benchmark data?

**Approach.**
1. Score every 5 s window (1 s hop) of the recordings with ConvNeXT (and every 3 s window with
   BirdNET v2.4) and characterise the detections.
2. Test candidate explanations with controlled experiments (for example the 8 kHz band limit).
3. Retrain the classifier's last layer on the frozen embeddings, using expert-verified detections
   and unlabeled background as negatives, and compare it with the original decision rule on
   held-out recording nights. Two heads: `sigmoid-rows` (the pretrained rows of the target species,
   fine-tuned) and `softmax-other` (a new softmax over the targets plus "other").
4. Test whether the retrained heads depend on each recording site's background noise (calls
   injected into other sites' backgrounds; noise augmentation; a high-pass filter).

## Layout (`code/`)
| Folder | Contents |
|---|---|
| `data_processing/` | audio loading and resampling, call-in-background mixtures, path configuration, loading of the per-window features |
| `models/` | model loading and batched preprocessing; `heads.py`: loading, scoring and thresholds of the retrained last layers |
| `evaluation/` | window scoring (ConvNeXT and BirdNET), per-window feature extraction (embedding, target logits) with the baseline input pipeline, event building, overview / band-limit / gallery notebooks, model-free acoustic diagnostics (band SNR, tonality, pulse regularity) |
| `training/` | a zero-training discriminant-direction gate on frozen embeddings, with nested cross-validation for non-cherry-picked threshold selection; last-layer heads trained on expert-verified detections: the pretrained target rows fine-tuned under the original per-class sigmoid with a masked loss, or a new softmax layer over the targets plus "other" |
| `annotation/` | human-labelling tool: stratified sampling of what to label, a local web app (spectrogram, playback, hotkeys, reference and practice sets), label loading with inclusion weights |
| `analysis/` | plotting helpers |
| `environments/` | pinned `requirements-*.txt` (main and BirdNET venvs) and `birdnet_gpu.sh` (CUDA library path for BirdNET on a GPU) |
| `tests/` | unit tests (`python -m pytest code/tests`) |
| `checkpoints/v2/` | the retrained last-layer heads (`sigmoid-rows`, `softmax-other`, seeds 0-2) as safetensors, with `heads.json` (species, input, training settings, thresholds) and a model card |

Notebooks are [jupytext](https://jupytext.readthedocs.io) pairs; the tracked source is the `.py`
file (percent format), and `.ipynb` files with outputs are kept locally.

## Setup
Data locations are not stored in the repository. Copy the paths your machine uses into
`code/local_paths.json` (keys `murie_audio`, `kaleidoscope`, `synthetic_audio`, `region_audio`,
relative to `THESIS_ROOT`), then `pip install -e code`.

## Checkpoints
`code/checkpoints/v2/` holds the retrained last layers (under 30 kB each). They act on the 1024-d
embedding written by `python -m evaluation.extract_features --pipeline baseline`:

```python
from models import heads
release = heads.load_release()
scores = heads.score(release["sigmoid-rows"][0], emb)   # (n, 4) log-odds
flags = scores >= heads.thresholds(release, "sigmoid-rows", "keep_recall")
```
See `code/checkpoints/v2/README.md` for how they were trained and their limitations.
