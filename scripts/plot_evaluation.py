"""
Generate portfolio-ready diagnostic charts from the NYU evaluation JSON.

Run:
    python scripts/plot_evaluation.py

Optional:
    python scripts/plot_evaluation.py --report outputs/reports/nyu_relative_depth_evaluation.json
    python scripts/plot_evaluation.py --output-dir assets/visualizations
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# Requested LinkedIn / README palette
BG = "#F5EFE6"
PLUM = "#5C2C4D"
ORANGE = "#E87A24"
MAUVE = "#7d5671"
INK = "#342632"
GRID = "#D9CEC5"
WHITE = "#FFFDFC"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": GRID,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "grid.alpha": 0.65,
})


def load_report(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Evaluation report not found: {path}\n"
            "Run `python -m src.depth_estimation.evaluate_nyu` first."
        )

    report = json.loads(path.read_text(encoding="utf-8"))
    samples = report.get("sample_results", {})
    if not samples:
        raise ValueError("The report contains no sample_results.")

    rows = []
    required = (
        "abs_rel", "rmse", "rmse_log",
        "delta1", "delta2", "delta3",
        "spearman_correlation",
    )
    for sample_id, metrics in samples.items():
        missing = [key for key in required if key not in metrics]
        if missing:
            raise ValueError(
                f"Sample {sample_id} is missing metrics: {missing}"
            )
        row = {"sample_id": str(sample_id)}
        row.update({key: float(metrics[key]) for key in required})
        rows.append(row)

    rows.sort(key=lambda row: int(row["sample_id"]))
    for row in rows:
        for key in required:
            if not np.isfinite(row[key]):
                raise ValueError(
                    f"Non-finite value for {key} in sample {row['sample_id']}."
                )
    return report, rows


def finish(fig, output_path: Path):
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_scene_metrics(rows, output_dir):
    labels = [f"#{r['sample_id']}" for r in rows]
    x = np.arange(len(rows))
    abs_rel = [r["abs_rel"] for r in rows]
    delta1 = [r["delta1"] * 100 for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle(
        "PER-SCENE PERFORMANCE",
        color=PLUM, fontsize=16, fontweight="bold", x=0.06, ha="left"
    )

    bars = axes[0].bar(x, abs_rel, color=PLUM, width=0.62)
    axes[0].set_title("Absolute relative error  ↓")
    axes[0].set_ylabel("Abs Rel (lower is better)")
    axes[0].set_xticks(x, labels)
    axes[0].bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    axes[0].set_ylim(0, max(abs_rel) * 1.22 if max(abs_rel) > 0 else 1)

    bars = axes[1].bar(x, delta1, color=ORANGE, width=0.62)
    axes[1].set_title("Threshold accuracy  δ1  ↑")
    axes[1].set_ylabel("Pixels within 1.25× threshold (%)")
    axes[1].set_xticks(x, labels)
    axes[1].bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
    axes[1].set_ylim(0, 110)

    for ax in axes:
        ax.set_xlabel("NYU sample index")
        ax.set_axisbelow(True)
        ax.grid(axis="y")
        ax.grid(axis="x", visible=False)

    fig.text(
        0.06, 0.015,
        "Each bar represents one evaluated scene; this is a selected diagnostic subset.",
        color=MAUVE, fontsize=8
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.91))
    finish(fig, output_dir / "analysis_scene_performance.png")


def plot_threshold_accuracy(rows, output_dir):
    labels = [f"#{r['sample_id']}" for r in rows]
    x = np.arange(len(rows))
    series = [
        ("δ1  ·  1.25×", "delta1", PLUM, "o"),
        ("δ2  ·  1.25²×", "delta2", ORANGE, "s"),
        ("δ3  ·  1.25³×", "delta3", MAUVE, "D"),
    ]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for label, key, color, marker in series:
        values = [r[key] * 100 for r in rows]
        ax.plot(
            x, values, label=label, color=color,
            marker=marker, linewidth=2.2, markersize=7
        )
        for xi, yi in zip(x, values):
            ax.annotate(
                f"{yi:.0f}%", (xi, yi), xytext=(0, 8),
                textcoords="offset points", ha="center",
                fontsize=8, color=color
            )

    ax.set_title("PIXEL ACCURACY UNDER RELAXED DEPTH-RATIO THRESHOLDS",
                 loc="left", color=PLUM, fontsize=14, pad=16)
    ax.set_xlabel("NYU sample index")
    ax.set_ylabel("Valid pixels meeting threshold (%)")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 112)
    ax.legend(frameon=False, ncol=3, loc="lower right")
    ax.grid(axis="x", visible=False)
    fig.text(
        0.10, 0.015,
        "δ thresholds are nested: δ2 and δ3 are more permissive than δ1.",
        color=MAUVE, fontsize=8
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    finish(fig, output_dir / "analysis_threshold_accuracy.png")


def plot_rank_vs_error(rows, output_dir):
    x = np.array([r["spearman_correlation"] for r in rows], dtype=float)
    y = np.array([r["abs_rel"] for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(8.2, 6))
    ax.scatter(
        x, y, s=115, c=ORANGE, edgecolors=PLUM,
        linewidths=1.2, zorder=3
    )

    for row, xi, yi in zip(rows, x, y):
        ax.annotate(
            f"Sample {row['sample_id']}", (xi, yi),
            xytext=(8, 7), textcoords="offset points",
            fontsize=8, color=PLUM
        )

    if len(rows) >= 3 and np.ptp(x) > 1e-12:
        slope, intercept = np.polyfit(x, y, 1)
        line_x = np.linspace(x.min(), x.max(), 100)
        ax.plot(
            line_x, slope * line_x + intercept,
            color=MAUVE, linestyle="--", linewidth=1.6,
            label="Descriptive linear fit"
        )
        ax.legend(frameon=False)

    ax.set_title(
        "DEPTH ORDERING VS. SCALE-ALIGNED ERROR",
        loc="left", color=PLUM, fontsize=14, pad=16
    )
    ax.set_xlabel("Spearman rank correlation  ↑")
    ax.set_ylabel("Absolute relative error  ↓")
    ax.grid(axis="x", visible=True)
    fig.text(
        0.10, 0.015,
        f"n = {len(rows)} selected scenes. Exploratory association only; "
        "not a benchmark-level statistical claim.",
        color=MAUVE, fontsize=8
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    finish(fig, output_dir / "analysis_rank_vs_error.png")


def plot_metric_variability(rows, output_dir):
    specs = [
        ("abs_rel", "Abs Rel", "Lower is better", PLUM),
        ("rmse", "RMSE (m)", "Lower is better", ORANGE),
        ("rmse_log", "RMSE-log", "Lower is better", MAUVE),
        ("spearman_correlation", "Spearman correlation", "Higher is better", PLUM),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    fig.suptitle(
        "HOW MUCH DOES PERFORMANCE VARY BETWEEN SCENES?",
        color=PLUM, fontsize=15, fontweight="bold",
        x=0.06, ha="left"
    )

    for ax, (key, title, direction, color) in zip(axes.flat, specs):
        values = np.array([r[key] for r in rows], dtype=float)
        x = np.arange(1, len(values) + 1)
        ax.scatter(
            x, values, color=color, s=55,
            edgecolors=WHITE, linewidths=0.8, zorder=3
        )
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        ax.axhline(mean, color=INK, linewidth=1.3, linestyle="--")
        ax.axhspan(
            mean - std, mean + std,
            color=color, alpha=0.12, linewidth=0
        )
        ax.set_title(f"{title}  ·  {direction}", loc="left")
        ax.set_xlabel("Evaluated scene (ordered by sample index)")
        ax.set_ylabel(title)
        ax.set_xticks(x, [f"#{r['sample_id']}" for r in rows])
        ax.tick_params(axis="x", labelrotation=0)
        ax.text(
            0.98, 0.95, f"mean {mean:.3f}\nSD {std:.3f}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color=PLUM,
            bbox={"facecolor": BG, "edgecolor": GRID, "boxstyle": "round,pad=0.35"}
        )
        ax.grid(axis="x", visible=False)

    fig.text(
        0.06, 0.015,
        "Dots = individual scenes; dashed line = mean; shaded band = ±1 standard deviation. "
        "Different panels use different units.",
        color=MAUVE, fontsize=8
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    finish(fig, output_dir / "analysis_metric_variability.png")


def main():
    parser = argparse.ArgumentParser(
        description="Create analytical charts from the NYU evaluation report."
    )
    parser.add_argument(
        "--report",
        default="outputs/reports/nyu_relative_depth_evaluation.json"
    )
    parser.add_argument(
        "--output-dir",
        default="assets/visualizations"
    )
    args = parser.parse_args()

    report_path = Path(args.report)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report, rows = load_report(report_path)
    print(
        f"Loaded {len(rows)} evaluated scenes from "
        f"{report_path} ({report.get('model', 'model unspecified')})."
    )

    plot_scene_metrics(rows, output_dir)
    plot_threshold_accuracy(rows, output_dir)
    plot_rank_vs_error(rows, output_dir)
    plot_metric_variability(rows, output_dir)

    print("\nVisualization generation complete.")
    print(f"Output directory: {output_dir.resolve()}")
    print("Charts generated: 4")


if __name__ == "__main__":
    main()
