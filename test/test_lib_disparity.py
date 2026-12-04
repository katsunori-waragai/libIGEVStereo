"""
tests for stereoigev.lib_disparity (DisparityCalculator needs the pretrained model)

These tests also run without CUDA (on CPU).
"""

import os
import subprocess
import sys
import textwrap

import cv2
import numpy as np
import pytest
import torch

import stereoigev
from conftest import REPO_DIR, make_args, requires_cuda, requires_model


def test_default_device():
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert stereoigev.lib_disparity.DEVICE == expected


def test_as_torch_img_bgr_to_rgb():
    bgr = np.zeros((10, 20, 3), dtype=np.uint8)
    bgr[:, :, 0] = 255  # blue
    img = stereoigev.as_torch_img(bgr, is_BGR_order=True)
    assert img.shape == (1, 3, 10, 20)
    assert img.dtype == torch.float32
    assert img.device.type == stereoigev.lib_disparity.DEVICE
    rgb = img[0].cpu().numpy()
    assert np.all(rgb[2] == 255)  # blue is the last channel in RGB
    assert np.all(rgb[0] == 0)


def test_as_torch_img_cpu():
    img = stereoigev.as_torch_img(np.zeros((10, 20, 3), dtype=np.uint8), device="cpu")
    assert img.device.type == "cpu"


@requires_cuda
def test_as_torch_img_cuda():
    img = stereoigev.as_torch_img(np.zeros((10, 20, 3), dtype=np.uint8), device="cuda")
    assert img.is_cuda


def test_as_torch_img_keeps_rgb_order():
    rgb = np.zeros((10, 20, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255  # red
    img = stereoigev.as_torch_img(rgb, is_BGR_order=False)
    assert np.all(img[0, 0].cpu().numpy() == 255)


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


def small_crop(stereo_pair):
    """small crop of a stereo pair to keep CPU tests fast"""
    left, right = stereo_pair
    return cv2.imread(str(left))[300:556, 500:884], cv2.imread(str(right))[300:556, 500:884]


def test_predict_on_cpu(cpu_disparity_calculator, stereo_pair):
    assert cpu_disparity_calculator.device.type == "cpu"
    assert all(p.device.type == "cpu" for p in cpu_disparity_calculator.model.parameters())
    bgr1, bgr2 = small_crop(stereo_pair)
    with torch.no_grad():
        disparity = cpu_disparity_calculator.predict(bgr1, bgr2)
    assert disparity.shape == bgr1.shape[:2]
    assert np.all(np.isfinite(disparity))
    assert np.median(disparity) > 0


def test_predict_on_cpu_accepts_tensor_on_other_device(cpu_disparity_calculator, stereo_pair):
    """input tensors are moved to the device of the model"""
    bgr1, bgr2 = small_crop(stereo_pair)
    with torch.no_grad():
        by_bgr = cpu_disparity_calculator.predict(bgr1, bgr2)
        by_torch = cpu_disparity_calculator.predict(stereoigev.as_torch_img(bgr1), stereoigev.as_torch_img(bgr2))
    np.testing.assert_allclose(by_torch, by_bgr, atol=1e-4)


@requires_cuda
def test_cpu_and_cuda_give_similar_disparity(cpu_disparity_calculator, stereo_pair):
    cuda_calculator = stereoigev.DisparityCalculator(args=make_args(), device="cuda")
    bgr1, bgr2 = small_crop(stereo_pair)
    with torch.no_grad():
        on_cpu = cpu_disparity_calculator.predict(bgr1, bgr2)
        on_cuda = cuda_calculator.predict(bgr1, bgr2)
    diff = np.abs(on_cpu - on_cuda)
    assert diff.mean() < 0.05
    assert (diff > 1.0).mean() < 0.01


@requires_model
def test_works_without_cuda(stereo_pair):
    """
    run in a process where CUDA is hidden (as on a machine without GPU):
    the default device must be CPU and the prediction must work.
    """
    left, right = stereo_pair
    code = textwrap.dedent(f"""
        import cv2, numpy as np, torch
        import stereoigev
        from conftest import make_args
        assert not torch.cuda.is_available()
        assert stereoigev.lib_disparity.DEVICE == "cpu"
        calculator = stereoigev.DisparityCalculator(args=make_args())
        bgr1 = cv2.imread({str(left)!r})[300:556, 500:884]
        bgr2 = cv2.imread({str(right)!r})[300:556, 500:884]
        with torch.no_grad():
            disparity = calculator.predict(bgr1, bgr2)
        assert disparity.shape == (256, 384)
        assert np.all(np.isfinite(disparity))
        print("OK")
        """)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_DIR), str(REPO_DIR / "test"), env.get("PYTHONPATH", "")])
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout
