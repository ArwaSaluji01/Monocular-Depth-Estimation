import h5py
import numpy as np
import pytest
import torch

from src.depth_estimation.nyu_dataset import NYUDepthDataset


@pytest.fixture
def synthetic_mat(tmp_path):
    path = tmp_path / "synthetic.mat"

    # Simulate the MATLAB/HDF5 layout used by NYU Depth V2.
    images = np.random.default_rng(42).integers(
        0, 256, size=(3, 3, 8, 6), dtype=np.uint8
    )
    depths = np.full((3, 8, 6), 2.5, dtype=np.float32)
    depths[0, 0, 0] = 0
    depths[1, 1, 1] = np.nan

    with h5py.File(path, "w") as file:
        file.create_dataset("images", data=images)
        file.create_dataset("depths", data=depths)

    return path


def test_dataset_length(synthetic_mat):
    with NYUDepthDataset(synthetic_mat, (32, 40)) as dataset:
        assert len(dataset) == 3


def test_sample_shapes_and_types(synthetic_mat):
    with NYUDepthDataset(synthetic_mat, (32, 40)) as dataset:
        sample = dataset[0]

    assert sample["image"].shape == (3, 32, 40)
    assert sample["depth"].shape == (1, 32, 40)
    assert sample["valid_mask"].shape == (1, 32, 40)

    assert sample["image"].dtype == torch.float32
    assert sample["depth"].dtype == torch.float32
    assert sample["valid_mask"].dtype == torch.bool


def test_image_values_are_normalized(synthetic_mat):
    with NYUDepthDataset(synthetic_mat, (32, 40)) as dataset:
        image = dataset[0]["image"]

    assert image.min() >= 0
    assert image.max() <= 1


def test_depth_values_remain_in_meters(synthetic_mat):
    with NYUDepthDataset(synthetic_mat, (32, 40)) as dataset:
        sample = dataset[0]

    valid_depth = sample["depth"][sample["valid_mask"]]
    assert torch.allclose(
        valid_depth,
        torch.full_like(valid_depth, 2.5),
    )


def test_invalid_depth_is_masked(synthetic_mat):
    with NYUDepthDataset(synthetic_mat, (32, 40)) as dataset:
        first = dataset[0]
        second = dataset[1]

    assert not first["valid_mask"].all()
    assert not second["valid_mask"].all()


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        NYUDepthDataset(tmp_path / "missing.mat")


def test_missing_dataset_key_raises(tmp_path):
    path = tmp_path / "incomplete.mat"

    with h5py.File(path, "w") as file:
        file.create_dataset("images", data=np.zeros((1, 3, 8, 6)))

    with pytest.raises(KeyError):
        NYUDepthDataset(path)


def test_out_of_range_index_raises(synthetic_mat):
    with NYUDepthDataset(synthetic_mat, (32, 40)) as dataset:
        with pytest.raises(IndexError):
            dataset[100]