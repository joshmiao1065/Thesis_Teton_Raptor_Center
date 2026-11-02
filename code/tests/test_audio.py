import numpy as np
import soundfile as sf
import torch

from data_processing.audio import load_32k, load_32k_chunks


def _check(tmp_path, channels):
    rng = np.random.default_rng(0)
    y = (rng.standard_normal((8000 * 47, channels)) * 0.1).astype(np.float32)
    path = tmp_path / f"x{channels}.wav"
    sf.write(path, y, 8000, subtype="PCM_16")
    whole = load_32k(str(path))
    parts = list(load_32k_chunks(path, chunk_windows=10))
    n_win = (len(whole) - 160000) // 32000 + 1
    assert [w0 for w0, _ in parts] == list(range(0, n_win, 10))
    for w0, piece in parts:
        ref = whole[w0 * 32000:w0 * 32000 + len(piece)]
        assert len(piece) == len(ref)
        assert torch.abs(piece - ref).max() <= 1 / 32768 + 1e-7  # at most one 16-bit step


def test_chunks_match_whole_file_mono(tmp_path):
    _check(tmp_path, 1)


def test_chunks_match_whole_file_stereo(tmp_path):
    _check(tmp_path, 2)
