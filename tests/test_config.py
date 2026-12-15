import pytest

from src.depth_estimation.config import (
    load_config,
    validate_config,
)


def valid_config():
    return {
        "project": {
            "name": "test-project",
            "seed": 42,
        },
        "dataset": {
            "name": "nyu_depth_v2",
            "root": "data",
            "image_size": [256, 320],
        },
        "model": {
            "name": "pretrained_depth",
            "checkpoint_dir": "checkpoints",
        },
        "training": {
            "batch_size": 1,
            "epochs": 1,
            "learning_rate": 1e-5,
            "max_samples": 4,
        },
        "evaluation": {
            "metrics": ["abs_rel", "rmse"],
        },
        "paths": {
            "predictions": "outputs/predictions",
            "visualizations": "outputs/visualizations",
            "reports": "outputs/reports",
        },
    }


def test_default_config_loads():
    config = load_config()

    assert config["project"]["name"] == (
        "monocular-depth-estimation"
    )

    assert config["dataset"]["name"] == "nyu_depth_v2"


def test_valid_config_passes():
    config = valid_config()

    result = validate_config(config)

    assert result == config


def test_missing_section_raises():
    config = valid_config()
    del config["dataset"]

    with pytest.raises(
        ValueError,
        match="Missing configuration section",
    ):
        validate_config(config)


def test_invalid_image_size_raises():
    config = valid_config()
    config["dataset"]["image_size"] = [256]

    with pytest.raises(
        ValueError,
        match="image_size",
    ):
        validate_config(config)


def test_invalid_batch_size_raises():
    config = valid_config()
    config["training"]["batch_size"] = 0

    with pytest.raises(
        ValueError,
        match="batch_size",
    ):
        validate_config(config)


def test_invalid_learning_rate_raises():
    config = valid_config()
    config["training"]["learning_rate"] = -0.001

    with pytest.raises(
        ValueError,
        match="learning_rate",
    ):
        validate_config(config)


def test_empty_metrics_raises():
    config = valid_config()
    config["evaluation"]["metrics"] = []

    with pytest.raises(
        ValueError,
        match="metrics",
    ):
        validate_config(config)


def test_missing_config_file_raises(tmp_path):
    missing_file = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError):
        load_config(missing_file)