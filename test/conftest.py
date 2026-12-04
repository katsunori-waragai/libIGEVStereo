"""
shared fixtures for stereoigev tests

Tests that need the pretrained model are skipped when it is not available (run `make download` to get the model).
Tests that need a GPU are skipped when CUDA is not available; everything else must also pass on CPU only.
"""

from argparse import Namespace
from pathlib import Path

import pytest
import torch

TEST_DIR = Path(__file__).resolve().parent
REPO_DIR = TEST_DIR.parent
TEST_IMG_DIR = TEST_DIR / "test-imgs"
MODEL_PATH = REPO_DIR / "stereoigev" / "models" / "sceneflow.pth"

# cuDNN chooses non-deterministic algorithms by default, and the disparity of the same input
# can then differ by several pixels at some pixels between runs. Make results reproducible in tests.
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
requires_model = pytest.mark.skipif(not MODEL_PATH.is_file(), reason=f"{MODEL_PATH} not found (run `make download`)")


def make_args(**kwargs) -> Namespace:
    """default arguments, same as igev_for_presaved.py"""
    args = dict(
        corr_implementation="reg",
        corr_levels=2,
        corr_radius=4,
        hidden_dims=[128, 128, 128],
        left_imgs=str(TEST_IMG_DIR / "left" / "left*.png"),
        max_disp=192,
        mixed_precision=False,
        n_downsample=2,
        n_gru_layers=3,
        output_directory="./test-output/",
        restore_ckpt=str(MODEL_PATH),
        right_imgs=str(TEST_IMG_DIR / "right" / "right*.png"),
        save_numpy=True,
        shared_backbone=False,
        slow_fast_gru=False,
        valid_iters=32,
    )
    args.update(kwargs)
    return Namespace(**args)


@pytest.fixture(scope="session")
def disparity_calculator():
    """load the model only once for all tests (default device: CUDA if available, otherwise CPU)"""
    if not MODEL_PATH.is_file():
        pytest.skip(f"{MODEL_PATH} not found (run `make download`)")
    import stereoigev

    return stereoigev.DisparityCalculator(args=make_args())


@pytest.fixture(scope="session")
def cpu_disparity_calculator():
    """model on CPU, to check that the library works without CUDA"""
    if not MODEL_PATH.is_file():
        pytest.skip(f"{MODEL_PATH} not found (run `make download`)")
    import stereoigev

    return stereoigev.DisparityCalculator(args=make_args(), device="cpu")


@pytest.fixture(scope="session")
def stereo_pair():
    """(left, right) image paths of a test stereo pair"""
    return TEST_IMG_DIR / "left" / "left_motorcycle.png", TEST_IMG_DIR / "right" / "right_motorcycle.png"
