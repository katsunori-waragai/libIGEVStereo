"""
tests for stereoigev.lib_disparity (needs CUDA; DisparityCalculator also needs the pretrained model)
"""

import cv2
import numpy as np
import pytest
import torch

import stereoigev
from conftest import requires_cuda


@requires_cuda
def test_as_torch_img_bgr_to_rgb():
    bgr = np.zeros((10, 20, 3), dtype=np.uint8)
    bgr[:, :, 0] = 255  # blue
    img = stereoigev.as_torch_img(bgr, is_BGR_order=True)
    assert img.shape == (1, 3, 10, 20)
    assert img.dtype == torch.float32
    assert img.is_cuda
    rgb = img[0].cpu().numpy()
    assert np.all(rgb[2] == 255)  # blue is the last channel in RGB
    assert np.all(rgb[0] == 0)


@requires_cuda
def test_as_torch_img_keeps_rgb_order():
    rgb = np.zeros((10, 20, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255  # red
    img = stereoigev.as_torch_img(rgb, is_BGR_order=False)
    assert np.all(img[0, 0].cpu().numpy() == 255)


@requires_cuda
def test_as_torch_img_drops_alpha():
    bgra = np.full((10, 20, 4), 100, dtype=np.uint8)
    img = stereoigev.as_torch_img(bgra)
    assert img.shape == (1, 3, 10, 20)


def test_predict_by_name(disparity_calculator, stereo_pair):
    left, right = stereo_pair
    height, width = cv2.imread(str(left)).shape[:2]
    with torch.no_grad():
        disparity = disparity_calculator.predict(str(left), str(right))
    assert isinstance(disparity, np.ndarray)
    assert disparity.shape == (height, width)
    assert np.all(np.isfinite(disparity))
    # disparity is positive for most pixels of a rectified stereo pair
    assert np.median(disparity) > 0


def test_predict_input_types_are_consistent(disparity_calculator, stereo_pair):
    """str, Path and BGR image inputs give the same disparity"""
    left, right = stereo_pair
    with torch.no_grad():
        by_str = disparity_calculator.predict(str(left), str(right))
        by_path = disparity_calculator.predict(left, right)
        by_bgr = disparity_calculator.predict(cv2.imread(str(left)), cv2.imread(str(right)))
        by_torch = disparity_calculator.predict(
            stereoigev.as_torch_img(cv2.imread(str(left))), stereoigev.as_torch_img(cv2.imread(str(right)))
        )
    np.testing.assert_allclose(by_path, by_str, atol=1e-4)
    np.testing.assert_allclose(by_bgr, by_str, atol=1e-4)
    np.testing.assert_allclose(by_torch, by_str, atol=1e-4)


def test_predict_odd_size(disparity_calculator, stereo_pair):
    """image size not divisible by 32 is padded and restored"""
    left, right = stereo_pair
    bgr1 = cv2.imread(str(left))[:301, :417]
    bgr2 = cv2.imread(str(right))[:301, :417]
    with torch.no_grad():
        disparity = disparity_calculator.predict(bgr1, bgr2)
    assert disparity.shape == (301, 417)
