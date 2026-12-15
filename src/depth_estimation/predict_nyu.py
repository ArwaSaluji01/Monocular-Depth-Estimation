import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.depth_estimation.model import MonocularDepthEstimator
from src.depth_estimation.nyu_dataset import NYUDepthDataset


def normalize_for_display(depth):
    """Normalize a relative depth map for visualization only."""
    low = np.percentile(depth, 2)
    high = np.percentile(depth, 98)

    if high <= low:
        return np.zeros_like(depth, dtype=np.float32)

    return np.clip(
        (depth - low) / (high - low),
        0,
        1,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        default="assets/visualizations",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load one sample only. No DataLoader or batch processing.
    with NYUDepthDataset() as dataset:
        if args.index < 0 or args.index >= len(dataset):
            raise IndexError(
                f"Index must be between 0 and {len(dataset) - 1}."
            )

        sample = dataset[args.index]

        image_array = (
            sample["image"]
            .permute(1, 2, 0)
            .numpy()
        )
        ground_truth = sample["depth"].squeeze(0).numpy()
        valid = sample["valid_mask"].squeeze(0).numpy()

    image = Image.fromarray(
        (image_array * 255).round().astype(np.uint8)
    )

    estimator = MonocularDepthEstimator()

    print("\nRunning inference...")
    start = time.perf_counter()
    prediction = estimator.predict(image)
    elapsed = time.perf_counter() - start

    if prediction.shape != ground_truth.shape:
        raise ValueError(
            f"Prediction shape {prediction.shape} does not match "
            f"ground truth {ground_truth.shape}."
        )

    stem = f"nyu_sample_{args.index:04d}"

    # Preserve raw model output. It is relative depth, not meters.
    np.save(
        output_dir / f"{stem}_predicted_relative_depth.npy",
        prediction,
    )

    normalized_prediction = normalize_for_display(prediction)

    plt.imsave(
        output_dir / f"{stem}_predicted_relative_depth.png",
        normalized_prediction,
        cmap="inferno",
    )

    # Ground truth is displayed in meters using a standard depth map.
    display_ground_truth = np.ma.masked_where(
        ~valid,
        ground_truth,
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].imshow(image_array)
    axes[0].set_title("RGB Input")
    axes[0].axis("off")

    axes[1].imshow(
        normalized_prediction,
        cmap="inferno",
        vmin=0,
        vmax=1,
    )
    axes[1].set_title("Predicted Relative Depth")
    axes[1].axis("off")

    ground_plot = axes[2].imshow(
        display_ground_truth,
        cmap="inferno",
        vmin=0,
        vmax=10,
    )
    axes[2].set_title("Ground-Truth Depth (meters)")
    axes[2].axis("off")

    fig.colorbar(
        ground_plot,
        ax=axes[2],
        fraction=0.046,
        pad=0.03,
        label="Depth (meters)",
    )

    fig.suptitle(
        "Monocular Depth Estimation — Depth Anything V2 Small"
    )
    fig.tight_layout()

    comparison_path = output_dir / f"{stem}_prediction_comparison.png"
    fig.savefig(comparison_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("\nInference completed.")
    print(f"Sample index: {args.index}")
    print(f"Input dimensions: {image.width} x {image.height}")
    print(f"Prediction shape: {prediction.shape}")
    print(
        f"Relative output range: "
        f"{prediction.min():.5f} to {prediction.max():.5f}"
    )
    print(f"Inference time: {elapsed:.2f} seconds")
    print(f"Saved outputs in: {output_dir}")


if __name__ == "__main__":
    main()