"""Field-audio loading: resample to 32 kHz and cut 5 s windows every 1 s in memory."""
import librosa
import numpy as np
import torch

SAMPLE_RATE = 32_000
WINDOW = 5 * SAMPLE_RATE
STEP = 1 * SAMPLE_RATE


def load_32k(path, quantize16=True):
    """Load a wav resampled to 32 kHz (librosa default resampler, as in the baseline).

    quantize16 mimics the baseline writing each window to a 16-bit wav before scoring.
    """
    y, _ = librosa.load(path, sr=SAMPLE_RATE)
    if quantize16:
        y = np.clip(np.round(y * 32768.0), -32768, 32767).astype(np.float32) / 32768.0
    return torch.from_numpy(y)


def load_32k_chunks(path, chunk_windows=1800, margin_s=4, quantize16=True):
    """`load_32k` of a long file, in pieces: yields (first window index, 32 kHz samples of windows first..last).

    Each piece is read with `margin_s` extra seconds on both sides, resampled (channels averaged, librosa default
    resampler) and trimmed, so it matches the whole-file result away from the resampler's few-sample filter edge
    while keeping memory to one piece.
    """
    import soundfile as sf

    info = sf.info(str(path))
    sr, n_in = info.samplerate, info.frames
    n_out = int(np.ceil(n_in * SAMPLE_RATE / sr))
    n_win = 0 if n_out < WINDOW else (n_out - WINDOW) // STEP + 1
    for w0 in range(0, n_win, chunk_windows):
        w1 = min(w0 + chunk_windows, n_win)
        a_s, b_s = max(w0 - margin_s, 0), w1 - 1 + WINDOW // SAMPLE_RATE + margin_s
        y, _ = sf.read(str(path), start=a_s * sr, stop=min(b_s * sr, n_in), dtype="float32", always_2d=True)
        y = librosa.resample(y.mean(1), orig_sr=sr, target_sr=SAMPLE_RATE)
        off = (w0 - a_s) * SAMPLE_RATE
        y = y[off:off + (w1 - 1 - w0) * STEP + WINDOW]
        if quantize16:
            y = np.clip(np.round(y * 32768.0), -32768, 32767).astype(np.float32) / 32768.0
        yield w0, torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))


def windows(y):
    """(n_windows, WINDOW) view over y; window i starts at i seconds. Empty if y is short."""
    if y.numel() < WINDOW:
        return y.new_empty((0, WINDOW))
    return y.unfold(0, WINDOW, STEP)


def gpu_resample(x, orig_sr, new_sr, device="cuda"):
    """Sinc-resample a (samples,) or (B, samples) tensor on the GPU; returns a CPU-free tensor on device."""
    import torchaudio.functional as AF

    return AF.resample(x.to(device), orig_sr, new_sr)


def read_wav(path):
    """Read a mono wav as float32 tensor and its sample rate (first channel if stereo)."""
    import soundfile as sf

    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(y[:, 0].copy()), sr
