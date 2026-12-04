"""
unit tests for stereoigev.utils (CPU only)
"""

import numpy as np
import pytest
import torch

from stereoigev.utils import InputPadder


@pytest.mark.parametrize("height, width", [(994, 1482), (480, 640), (31, 33), (64, 64)])
@pytest.mark.parametrize("mode", ["sintel", "kitti"])
def test_input_padder_pad_is_divisible(height, width, mode):
    img = torch.rand(1, 3, height, width)
    padder = InputPadder(img.shape, mode=mode, divis_by=32)
    (padded,) = padder.pad(img)
    assert padded.shape[:2] == img.shape[:2]
    assert padded.shape[-2] % 32 == 0
    assert padded.shape[-1] % 32 == 0
    assert padded.shape[-2] - height < 32
    assert padded.shape[-1] - width < 32


@pytest.mark.parametrize("height, width", [(994, 1482), (31, 33), (64, 64)])
@pytest.mark.parametrize("mode", ["sintel", "kitti"])
def test_input_padder_unpad_restores_original(height, width, mode):
    img1 = torch.rand(1, 3, height, width)
    img2 = torch.rand(1, 3, height, width)
    padder = InputPadder(img1.shape, mode=mode, divis_by=32)
    padded1, padded2 = padder.pad(img1, img2)
    assert torch.equal(padder.unpad(padded1), img1)
    assert torch.equal(padder.unpad(padded2), img2)


def test_input_padder_unpad_numpy():
    """DisparityCalculator applies unpad() to a numpy array"""
    img = torch.rand(1, 1, 50, 70)
    padder = InputPadder(img.shape, divis_by=32)
    (padded,) = padder.pad(img)
    unpadded = padder.unpad(padded.numpy())
    assert isinstance(unpadded, np.ndarray)
    np.testing.assert_array_equal(unpadded, img.numpy())


def test_input_padder_rejects_non_4d():
    padder = InputPadder((1, 3, 50, 70))
    with pytest.raises(AssertionError):
        padder.pad(torch.rand(3, 50, 70))
