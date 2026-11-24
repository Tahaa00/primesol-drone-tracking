import numpy as np
import pytest

from synthue.run import linear_to_srgb8, sort_passes

OpenEXR = pytest.importorskip("OpenEXR")


def test_linear_to_srgb8_endpoints():
    assert linear_to_srgb8(np.array([0.0, 1.0, 0.5])).tolist() == [0, 255, 188]


def test_sort_passes_splits_multilayer_exr(tmp_path):
    rgba = np.full((4, 6, 4), 0.5, dtype=np.float32)
    ids = np.zeros((4, 6, 4), dtype=np.float32)
    for i in range(2):
        OpenEXR.File({"type": OpenEXR.scanlineimage}, {"RGBA": rgba, "ActorHitProxyMask00": ids}).write(str(tmp_path / f"{i:04d}.exr"))
    assert sort_passes(tmp_path) == (2, 2)
    assert not list(tmp_path.glob("*.exr"))
    from PIL import Image
    assert np.asarray(Image.open(tmp_path / "rgb" / "0001.png")).shape == (4, 6, 3)
