import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.depth_estimation.nyu_dataset import NYUDepthDataset


def create_figure(image, depth, valid, index):
    display_depth = np.ma.masked_where(~valid, depth)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(image)
    axes[0].set_title("RGB Input")
    axes[0].axis("off")

    depth_plot = axes[1].imshow(
        display_depth,
        cmap="inferno",
        vmin=0,
        vmax=10,
    )
    axes[1].set_title("Ground-Truth Depth")
    axes[1].axis("off")

    fig.colorbar(
        depth_plot,
        ax=axes[1],
        fraction=0.046,
        pad=0.03,
        label="Depth (meters)",
    )

    fig.suptitle(
        f"NYU Depth V2 — Sample {index:04d} "
        f"| Valid pixels: {valid.mean() * 100:.1f}%"
    )

    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--indices",
        nargs="+",
        type=int,
        default=[0, 10, 50],
    )
    parser.add_argument(
        "--output-dir",
        default="assets/visualizations",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = []

    with NYUDepthDataset() as dataset:
        for index in args.indices:
            if index < 0 or index >= len(dataset):
                print(f"Skipping invalid index: {index}")
                continue

            sample = dataset[index]

            image = sample["image"].permute(1, 2, 0).numpy()
            depth = sample["depth"].squeeze(0).numpy()
            valid = sample["valid_mask"].squeeze(0).numpy()

            fig = create_figure(image, depth, valid, index)

            path = output_dir / f"nyu_sample_{index:04d}.png"
            fig.savefig(path, dpi=180, bbox_inches="tight")
            plt.close(fig)

            print(f"Saved: {path}")
            saved.append((index, image, depth, valid))

    if saved:
        fig, axes = plt.subplots(
            len(saved), 2,
            figsize=(12, 4.5 * len(saved)),
            squeeze=False,
        )

        for row, (index, image, depth, valid) in enumerate(saved):
            axes[row, 0].imshow(image)
            axes[row, 0].set_title(f"RGB Input — {index:04d}")
            axes[row, 0].axis("off")

            display = np.ma.masked_where(~valid, depth)
            axes[row, 1].imshow(
                display,
                cmap="inferno",
                vmin=0,
                vmax=10,
            )
            axes[row, 1].set_title("Ground-Truth Depth")
            axes[row, 1].axis("off")

        fig.tight_layout()

        montage = output_dir / "nyu_dataset_montage.png"
        fig.savefig(montage, dpi=180, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved montage: {montage}")


if __name__ == "__main__":
    main()