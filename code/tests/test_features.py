import numpy as np

from data_processing.features import load_region


def test_load_region_concatenates_files_and_tags_windows(tmp_path):
    (tmp_path / "s").mkdir()
    for name, n in (("a__0402_010000", 3), ("b__0413_020000", 2)):
        np.savez(tmp_path / "s" / f"{name}.npz", start_s=np.arange(n), tlogit=np.zeros((n, 5)), emb=np.zeros((n, 4)))
    d = load_region("s", keys=["start_s", "tlogit"], root=tmp_path)
    assert "emb" not in d
    assert d["start_s"].tolist() == [0, 1, 2, 0, 1]
    assert d["file"].tolist() == ["0402_010000.wav"] * 3 + ["0413_020000.wav"] * 2
    assert d["day"].tolist() == ["0402"] * 3 + ["0413"] * 2
