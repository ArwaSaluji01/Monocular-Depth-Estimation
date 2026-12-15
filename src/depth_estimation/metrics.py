import numpy as np


def evaluate_depth(
    prediction,
    ground_truth,
    max_depth=None,
    prediction_type="depth",
    median_align=False,
    eps=1e-6,
):
    """
    Evaluate predicted depth against ground-truth depth.

    prediction_type:
        "depth"         - larger values mean farther away
        "inverse_depth" - larger values mean closer

    Non-finite and non-positive predictions are excluded.
    """
    pred = np.asarray(prediction, dtype=np.float64)
    gt = np.asarray(ground_truth, dtype=np.float64)

    if pred.ndim == 3 and pred.shape[0] == 1:
        pred = pred[0]
    elif pred.ndim == 3 and pred.shape[-1] == 1:
        pred = pred[..., 0]

    if gt.ndim == 3 and gt.shape[0] == 1:
        gt = gt[0]
    elif gt.ndim == 3 and gt.shape[-1] == 1:
        gt = gt[..., 0]

    if pred.shape != gt.shape:
        raise ValueError(
            f"Shape mismatch: prediction {pred.shape}, GT {gt.shape}"
        )

    if pred.ndim != 2:
        raise ValueError("Expected 2D depth maps.")

    if prediction_type not in ("depth", "inverse_depth"):
        raise ValueError(
            "prediction_type must be 'depth' or 'inverse_depth'."
        )

    # Exclude invalid predictions and invalid ground-truth pixels.
    valid = (
        np.isfinite(pred)
        & np.isfinite(gt)
        & (pred > 0)
        & (gt > 0)
    )

    if max_depth is not None:
        valid &= gt <= max_depth

    pred_valid = pred[valid]
    gt_valid = gt[valid]

    if pred_valid.size == 0:
        raise ValueError("No valid pixels available for evaluation.")

    if prediction_type == "inverse_depth":
        pred_valid = 1.0 / np.maximum(pred_valid, eps)

    if median_align:
        pred_median = np.median(pred_valid)
        gt_median = np.median(gt_valid)

        if pred_median <= eps:
            raise ValueError("Cannot median-align zero-valued predictions.")

        pred_valid = pred_valid * (gt_median / pred_median)

    diff = pred_valid - gt_valid

    ratio = np.maximum(
        pred_valid / gt_valid,
        gt_valid / pred_valid,
    )

    return {
        "abs_rel": float(np.mean(np.abs(diff) / gt_valid)),
        "sq_rel": float(np.mean(diff**2 / gt_valid)),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "rmse_log": float(
            np.sqrt(
                np.mean(
                    (np.log(pred_valid) - np.log(gt_valid)) ** 2
                )
            )
        ),
        "delta1": float(np.mean(ratio < 1.25)),
        "delta2": float(np.mean(ratio < 1.25**2)),
        "delta3": float(np.mean(ratio < 1.25**3)),
        "valid_pixels": int(pred_valid.size),
    }


def relative_to_metric_depth(relative_prediction, min_depth=0.1, max_depth=10.0):
    """
    Convert positive inverse-relative-depth values into bounded depth.

    The result is still not inherently metric depth. It is bounded
    for subsequent scale-aligned diagnostic evaluation.
    """
    pred = np.asarray(relative_prediction, dtype=np.float64)

    if min_depth <= 0 or max_depth <= min_depth:
        raise ValueError("Invalid depth range.")

    valid = np.isfinite(pred) & (pred > 0)

    if not valid.any():
        raise ValueError("No valid positive relative-depth values.")

    depth = np.full(pred.shape, np.nan, dtype=np.float64)
    depth[valid] = 1.0 / pred[valid]

    depth[valid] = np.clip(
        depth[valid],
        min_depth,
        max_depth,
    )

    return depth