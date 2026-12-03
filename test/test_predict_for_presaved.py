"""
test script for IGEV Stereo
"""

import numpy as np

import stereoigev
from conftest import make_args, requires_cuda, requires_model


@requires_cuda
@requires_model
def test_all(tmp_path):
    args = make_args(output_directory=str(tmp_path / "test-output"))
    print(f"{args=}")
    stereoigev.predict_for_presaved(args)

    output_directory = tmp_path / "test-output"
    assert output_directory.is_dir()
    for stem in ["left_motorcycle", "left_playtablep"]:
        assert (output_directory / f"{stem}.png").is_file()
        disparity = np.load(output_directory / f"{stem}.npy")
        assert disparity.ndim == 2
