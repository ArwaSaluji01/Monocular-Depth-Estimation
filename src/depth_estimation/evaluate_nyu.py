import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from PIL import Image

from src.depth_estimation.metrics import (
    evaluate_depth,
    relative_to_metric_depth,
)
from src.depth_estimation.model import MonocularDepthEstimator
from src.depth_estimation.nyu_dataset import NYUDepthDataset


def evaluate_sample(prediction, ground_truth, valid_mask):
    valid = (
        valid_mask
        & np.isfinite(prediction)
        & np.isfinite(ground_truth)
        & (ground_truth >= 0.1)
        & (ground_truth <= 10.0)
        & (prediction > 0)
    )

    if valid.sum() < 100:
        raise ValueError("Insufficient valid pixels.")

    correlation = spearmanr(
        1.0 / prediction[valid],
        ground_truth[valid],
    ).statistic

    bounded_depth = relative_to_metric_depth(
        prediction,
        min_depth=0.1,
        max_depth=10.0,
    )

    metrics = evaluate_depth(
        prediction=bounded_depth,
        ground_truth=ground_truth,
        max_depth=10.0,
        prediction_type="depth",
        median_align=True,
    )

    metrics["spearman_correlation"] = float(correlation)
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Scale-aligned NYU depth diagnostic evaluation."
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

    estimator = MonocularDepthEstimator()
    results = {
        "model": "Depth Anything V2 Small",
        "dataset": "NYU Depth V2",
        "protocol": "inverse-relative-depth conversion, clipping, median alignment",
        "prediction_depth_range_meters": [0.1, 10.0],
        "sample_results": {},
    }

    start = time.perf_counter()

    with NYUDepthDataset() as dataset:
        for index in args.indices:
            if index < 0 or index >= len(dataset):
                raise IndexError(f"Invalid dataset index: {index}")

            sample = dataset[index]

            image_array = (
                sample["image"].permute(1, 2, 0).numpy()
            )
            image = Image.fromarray(
                (image_array * 255).round().astype(np.uint8)
            )

            ground_truth = sample["depth"].squeeze(0).numpy()
            valid_mask = sample["valid_mask"].squeeze(0).numpy()

            prediction = estimator.predict(image)

            metrics = evaluate_sample(
                prediction,
                ground_truth,
                valid_mask,
            )

            results["sample_results"][str(index)] = metrics

            print(
                f"\nSample {index} | "
                f"Abs Rel: {metrics['abs_rel']:.4f} | "
                f"RMSE: {metrics['rmse']:.4f} | "
                f"δ1: {metrics['delta1']:.4f} | "
                f"Spearman: {metrics['spearman_correlation']:.4f}"
            )

    metric_names = (
        "abs_rel",
        "sq_rel",
        "rmse",
        "rmse_log",
        "delta1",
        "delta2",
        "delta3",
        "spearman_correlation",
    )

    results["mean_metrics"] = {
        name: float(np.mean([
            sample[name]
            for sample in results["sample_results"].values()
        ]))
        for name in metric_names
    }

    results["sample_count"] = len(results["sample_results"])
    results["elapsed_seconds"] = round(time.perf_counter() - start, 2)

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nMean metrics:")
    for name, value in results["mean_metrics"].items():
        print(f"  {name}: {value:.4f}")

    print(f"\nEvaluation time: {results['elapsed_seconds']} seconds")
    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()