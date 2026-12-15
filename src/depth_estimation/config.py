from pathlib import Path

import yaml


REQUIRED_SECTIONS = [
    "project",
    "dataset",
    "model",
    "training",
    "evaluation",
    "paths",
]


def validate_config(config):
    """
    Validate the structure and essential values
    of the project configuration.
    """

    if not isinstance(config, dict):
        raise ValueError(
            "Configuration must be a YAML mapping."
        )

    for section in REQUIRED_SECTIONS:
        if section not in config:
            raise ValueError(
                f"Missing configuration section: {section}"
            )

        if not isinstance(config[section], dict):
            raise ValueError(
                f"Configuration section '{section}' "
                "must be a mapping."
            )

    # Project validation
    if not config["project"].get("name"):
        raise ValueError("Project name cannot be empty.")

    # Dataset validation
    dataset = config["dataset"]

    if not dataset.get("name"):
        raise ValueError("Dataset name cannot be empty.")

    image_size = dataset.get("image_size")

    if (
        not isinstance(image_size, list)
        or len(image_size) != 2
        or not all(
            isinstance(x, int) and x > 0
            for x in image_size
        )
    ):
        raise ValueError(
            "dataset.image_size must contain "
            "two positive integers."
        )

    # Model validation
    if not config["model"].get("name"):
        raise ValueError("Model name cannot be empty.")

    # Training validation
    training = config["training"]

    positive_fields = [
        "batch_size",
        "epochs",
        "learning_rate",
        "max_samples",
    ]

    for field in positive_fields:
        value = training.get(field)

        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or value <= 0
        ):
            raise ValueError(
                f"training.{field} must be positive."
            )

    # Evaluation validation
    metrics = config["evaluation"].get("metrics")

    if not isinstance(metrics, list) or not metrics:
        raise ValueError(
            "Evaluation metrics must be a non-empty list."
        )

    # Path validation
    for name, value in config["paths"].items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Invalid output path: {name}"
            )

    return config


def load_config(config_path="configs/default.yaml"):
    """
    Load and validate project configuration.
    """

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return validate_config(config)