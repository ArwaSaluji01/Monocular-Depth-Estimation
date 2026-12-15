import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from src.depth_estimation.nyu_dataset import NYUDepthDataset


PINK = "#D88193"
RED = "#AE1E25"
GREY = "#D9DDDF"
DEPTH_CMAP = LinearSegmentedColormap.from_list(
    "portfolio_depth",
    [GREY, PINK, RED],
)


def create_figure(image, depth, valid, index):
    depth_display = np.ma.masked_where(~valid, depth)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5),
        gridspec_kw={"width_ratios": [1, 1]},
    )

    fig.patch.set_facecolor("#F7F4F4")

    axes[0].imshow(image)
    axes[0].set_title("RGB INPUT", color=RED, fontweight="bold", pad=12)
    axes[0].axis("off")

    depth_plot = axes[1].imshow(
        depth_display,
        cmap=DEPTH_CMAP,
        vmin=0.1,
        vmax=10.0,
    )
    axes[1].set_title(
        "GROUND-TRUTH DEPTH",
        color=RED,
        fontweight="bold",
        pad=12,
    )
    axes[1].axis("off")

    colorbar = fig.colorbar(
        depth_plot,
        ax=axes[1],
        fraction=0.046,
        pad=0.03,
    )
    colorbar.set_label("Depth (meters)", color=RED)
    colorbar.ax.yaxis.set_tick_params(color=RED)
    plt.setp(colorbar.ax.get_yticklabels(), color=RED)

    coverage = valid.mean() * 100
    fig.suptitle(
        f"NYU Depth V2  |  Sample {index:04d}  |  "
        f"Valid pixels: {coverage:.1f}%",
        fontsize=14,
        fontweight="bold",
        color=RED,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.92])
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

    saved_figures = []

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
            fig.savefig(
                path,
                dpi=180,
                bbox_inches="tight",
                facecolor=fig.get_facecolor(),
            )
            plt.close(fig)

            print(f"Saved: {path}")
            saved_figures.append((index, image, depth, valid))

    if saved_figures:
        rows = len(saved_figures)
        fig, axes = plt.subplots(
            rows, 2,
            figsize=(12, 4.5 * rows),
            squeeze=False,
        )
        fig.patch.set_facecolor("#F7F4F4")

        for row, (index, image, depth, valid) in enumerate(saved_figures):
            axes[row, 0].imshow(image)
            axes[row, 0].set_title(
                f"RGB INPUT — {index:04d}",
                color=RED,
                fontweight="bold",
            )
            axes[row, 0].axis("off")

            display = np.ma.masked_where(~valid, depth)
            axes[row, 1].imshow(
                display,
                cmap=DEPTH_CMAP,
                vmin=0.1,
                vmax=10.0,
            )
            axes[row, 1].set_title(
                "GROUND-TRUTH DEPTH",
                color=RED,
                fontweight="bold",
            )
            axes[row, 1].axis("off")

        fig.tight_layout()
        montage_path = output_dir / "nyu_dataset_montage.png"
        fig.savefig(
            montage_path,
            dpi=180,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )
        plt.close(fig)

        print(f"Saved montage: {montage_path}")


if __name__ == "__main__":
    main()