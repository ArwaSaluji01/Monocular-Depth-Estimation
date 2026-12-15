import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from src.depth_estimation.metrics import evaluate_depth
from src.depth_estimation.model import MonocularDepthEstimator
from src.depth_estimation.nyu_dataset import NYUDepthDataset


def evaluate_orientation(prediction, ground_truth, valid_mask, prediction_type):
    """Evaluate one interpretation of the model's relative-depth output."""
    valid = (
        valid_mask
        & np.isfinite(prediction)
        & np.isfinite(ground_truth)
        & (ground_truth > 0)
        & (ground_truth <= 10.0)
        & (prediction > 0)
    )

    pred = prediction[valid]
    gt = ground_truth[valid]

    if pred.size < 100:
        raise ValueError("Insufficient valid pixels for evaluation.")

    if prediction_type == "inverse_depth":
        interpreted_depth = 1.0 / np.maximum(pred, 1e-6)
    else:
        interpreted_depth = pred

    correlation = spearmanr(interpreted_depth, gt).statistic

    metrics = evaluate_depth(
        prediction=prediction,
        ground_truth=ground_truth,
        max_depth=10.0,
        prediction_type=prediction_type,
        median_align=True,
    )

    metrics["spearman_correlation"] = float(correlation)
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Diagnostic relative-depth evaluation on NYU samples."
    )
    parser.add_argument(
        "--indices",
        nargs="+",
        type=int,
        default=[0, 10, 50, 100, 200],
    )
    parser.add_argument(
        "--report",
        default="outputs/reports/nyu_relative_depth_evaluation.json",
    )
    args = parser.parse_args()

    results = {
        "model": "Depth Anything V2 Small",
        "dataset": "NYU Depth V2",
        "evaluation": "median-aligned diagnostic evaluation",
        "max_depth_meters": 10.0,
        "samples": {},
    }

    estimator = MonocularDepthEstimator()

    start_total = time.perf_counter()

    with NYUDepthDataset() as dataset:
        for index in args.indices:
            if index < 0 or index >= len(dataset):
                raise IndexError(
                    f"Index {index} is outside dataset range "
                    f"0 to {len(dataset) - 1}."
                )

            sample = dataset[index]

            image_array = (
                sample["image"]
                .permute(1, 2, 0)
                .numpy()
            )

            from PIL import Image

            image = Image.fromarray(
                (image_array * 255).round().astype(np.uint8)
            )

            ground_truth = sample["depth"].squeeze(0).numpy()
            valid_mask = sample["valid_mask"].squeeze(0).numpy()

            prediction = estimator.predict(image)

            sample_result = {}

            for interpretation in ("depth", "inverse_depth"):
                sample_result[interpretation] = evaluate_orientation(
                    prediction,
                    ground_truth,
                    valid_mask,
                    interpretation,
                )

            results["samples"][str(index)] = sample_result

            print(f"\nSample {index}")
            for interpretation, metrics in sample_result.items():
                print(
                    f"  {interpretation:13s} | "
                    f"Abs Rel: {metrics['abs_rel']:.4f} | "
                    f"RMSE: {metrics['rmse']:.4f} | "
                    f"δ1: {metrics['delta1']:.4f} | "
                    f"Spearman: {metrics['spearman_correlation']:.4f}"
                )

    # Average per-sample scores. Each image receives equal weight.
    for interpretation in ("depth", "inverse_depth"):
        metric_names = (
            "abs_rel",
            "rmse",
            "rmse_log",
            "delta1",
            "spearman_correlation",
        )

        results.setdefault("mean_metrics", {})[interpretation] = {
            metric: float(np.mean([
                sample[interpretation][metric]
                for sample in results["samples"].values()
            ]))
            for metric in metric_names
        }

    results["inference_seconds"] = round(
        time.perf_counter() - start_total, 2
    )
    results["sample_count"] = len(results["samples"])

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nMean metrics across samples:")
    for interpretation, metrics in results["mean_metrics"].items():
        print(f"\n{interpretation.upper()}")
        for name, value in metrics.items():
            print(f"  {name}: {value:.4f}")

    print(f"\nTotal inference and evaluation time: "
          f"{results['inference_seconds']} seconds")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()