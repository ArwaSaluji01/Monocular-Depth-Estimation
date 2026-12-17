# Monocular Depth Estimation with Depth Anything V2

A CPU-compatible computer vision project that evaluates pretrained **Depth Anything V2 Small** on indoor RGB images from **NYU Depth V2**. The repository includes a MATLAB/HDF5 dataset reader, inference pipeline, scale-aligned diagnostic evaluation, visual comparisons, and reproducible analytical charts.

> **Evaluation scope:** The currently documented experiment uses five selected NYU Depth V2 samples. These are diagnostic results, not official benchmark results and not a dataset-wide estimate.

## Project at a glance

| Component | Implementation |
|---|---|
| Depth model | `depth-anything/Depth-Anything-V2-Small-hf` |
| Dataset | NYU Depth V2 — labeled |
| Input | Single RGB image |
| Output | Relative-depth prediction |
| Inference | CPU |
| Evaluation | Scale-aligned diagnostic metrics |
| Input resolution | 256 × 320 |
| Frameworks | PyTorch, Hugging Face Transformers |

## Why monocular depth estimation?

Monocular depth estimation predicts scene geometry from one RGB image. It is useful when a second camera view or dedicated depth sensor is unavailable, but the output of a monocular model must be interpreted carefully: a plausible-looking depth map does not automatically imply metrically accurate distances.

This project examines both the visual structure of predictions and their quantitative relationship with NYU ground-truth depth.

## Dataset

**NYU Depth V2 — Labeled Dataset**

- 1,449 RGB-D samples in the labeled file used during development.
- Indoor scenes.
- Paired RGB images and depth maps.
- Original MATLAB v7.3/HDF5 storage.
- Project preprocessing resolution: 256 × 320.

The dataset file is not included in this repository. Place it at:

```text
data/raw/nyu_depth_v2_labeled.mat
```

The dataset reader uses `h5py` to handle MATLAB/HDF5 dimension ordering, aligns RGB and depth samples, resizes RGB images with area interpolation, and resizes depth maps with nearest-neighbour interpolation.

The dataset is not redistributed with this repository. Qualitative model output is generated separately in the reproduction steps below.

## Model and inference

The project uses the pretrained **Depth Anything V2 Small** checkpoint:

`depth-anything/Depth-Anything-V2-Small-hf`

The model is loaded through Hugging Face `AutoImageProcessor` and `AutoModelForDepthEstimation`. Inference runs in evaluation mode on CPU; no fine-tuning is performed for the reported experiment.

The model output is a relative-depth representation. It is not directly interpreted as calibrated distance in metres.

## Evaluation protocol

For the diagnostic comparison:

1. The model output is interpreted as inverse relative depth.
2. The output is converted through a reciprocal transformation.
3. Converted depth values are bounded to 0.1–10.0 metres.
4. Median scale alignment is applied using the valid ground-truth pixels.
5. Metrics are calculated over valid pixels.

The reported metrics are:

- **Abs Rel:** mean absolute error normalized by ground-truth depth.
- **Sq Rel:** squared depth error normalized by ground-truth depth.
- **RMSE:** root mean squared depth error.
- **RMSE-log:** root mean squared error in log-depth space.
- **δ1, δ2, δ3:** fractions of valid pixels whose predicted-to-ground-truth depth ratio is below 1.25, 1.25², and 1.25³ respectively.
- **Spearman correlation:** rank correlation between reciprocal model output and ground-truth depth, used here to inspect relative depth ordering.

**Interpretation matters:** median alignment and clipping influence the error metrics. The values therefore describe this specific diagnostic protocol; they should not be presented as raw metric-depth accuracy or official NYU benchmark scores.

## Current diagnostic results

The following are the mean per-sample values currently documented for five selected samples:

| Metric | Mean |
|---|---:|
| Abs Rel | 0.4528 |
| Sq Rel | 5.8277 |
| RMSE | 3.2202 |
| RMSE-log | 0.4707 |
| δ1 | 0.5847 |
| δ2 | 0.8064 |
| δ3 | 0.9046 |
| Spearman correlation | 0.8951 |

A useful observation from this selected subset is that depth ordering can be strongly associated with ground-truth ordering while scale-aligned depth errors remain substantial. These metrics describe different aspects of performance; one should not be substituted for another.

## Analytical visualizations

The charts below are generated directly from the per-sample evaluation JSON. They use a consistent palette: `#F5EFE6`, `#5C2C4D`, `#E87A24`, and `#7D5671`.

### 1. Per-scene performance

Compares Abs Rel and δ1 for each evaluated scene. This makes scene-to-scene variation visible instead of hiding it behind a single mean.

![Per-scene performance](assets/visualizations/analysis_scene_performance.png)

### 2. Threshold accuracy

Shows how the fraction of pixels meeting the depth-ratio criterion changes as the threshold becomes more permissive. The δ thresholds are nested, so δ2 and δ3 should normally be at least as high as δ1.

![Threshold accuracy](assets/visualizations/analysis_threshold_accuracy.png)

### 3. Depth ordering versus scale-aligned error

Plots Spearman rank correlation against Abs Rel for each evaluated scene. It helps inspect whether scenes with stronger relative ordering also show lower scale-aligned error. With only five selected scenes, this is exploratory rather than a statistically conclusive relationship.

![Rank correlation versus error](assets/visualizations/analysis_rank_vs_error.png)

### 4. Metric variability

Shows individual-scene values, the mean, and one standard deviation for selected metrics. The panels retain their own units and scales; compare variation within a metric rather than comparing vertical magnitudes across panels.

![Metric variability](assets/visualizations/analysis_metric_variability.png)

## Qualitative prediction

The following comparison illustrates the RGB input, predicted relative-depth structure, and NYU ground-truth depth for one sample. The predicted relative-depth display is normalized for visualization and is not a metric-depth map.

![NYU sample prediction comparison](assets/visualizations/nyu_sample_0000_prediction_comparison.png)

## Repository structure

```text
Monocular-Depth-Estimation/
├── assets/
│   └── visualizations/
├── configs/
│   └── default.yaml
├── data/
│   ├── raw/
│   └── processed/
├── scripts/
│   └── plot_evaluation.py
├── src/
│   └── depth_estimation/
│       ├── config.py
│       ├── model.py
│       ├── nyu_dataset.py
│       ├── metrics.py
│       ├── predict_nyu.py
│       ├── evaluate_nyu.py
│       ├── visualize_dataset.py
│       └── ...
├── tests/
├── checkpoints/
├── outputs/
├── main.py
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/ArwaSaluji01/Monocular-Depth-Estimation.git
cd Monocular-Depth-Estimation

python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The project was developed with Python 3.11 and CPU-based PyTorch.

## Reproducing the experiment

### 1. Validate configuration

```bash
python main.py
```

### 2. Inspect the dataset

```bash
python -m src.depth_estimation.inspect_dataset --samples 5
```

### 3. Generate a qualitative prediction

```bash
python -m src.depth_estimation.predict_nyu --index 0
```

This creates the RGB / predicted relative-depth / ground-truth comparison used below.

### 4. Run the documented five-sample diagnostic evaluation

```bash
python -m src.depth_estimation.evaluate_nyu
```

The evaluation JSON is written to:

```text
outputs/reports/nyu_relative_depth_evaluation.json
```

### 5. Generate analytical charts

Save the plotting utility as `scripts/plot_evaluation.py`, then run:

```bash
python scripts/plot_evaluation.py
```

Optional custom paths:

```bash
python scripts/plot_evaluation.py --report outputs/reports/nyu_relative_depth_evaluation.json --output-dir assets/visualizations
```

The script generates:

```text
assets/visualizations/
├── analysis_scene_performance.png
├── analysis_threshold_accuracy.png
├── analysis_rank_vs_error.png
└── analysis_metric_variability.png
```

The charts are generated from the evaluation JSON; they do not run model inference again.

### 6. Run tests

```bash
python -m pytest tests/ -v
```

## Limitations

- The documented experiment evaluates five selected samples, not the full NYU Depth V2 dataset.
- The model produces relative depth rather than inherently calibrated metric depth.
- Reciprocal conversion, clipping, and median alignment affect the diagnostic metrics.
- Results depend on the selected scenes and evaluation protocol.
- No model fine-tuning is included in the reported experiment.
- CPU inference time depends on the machine and processor configuration.

## Future work

- Expand evaluation to a larger, reproducibly selected subset.
- Compare additional pretrained monocular-depth models under a consistent protocol.
- Inspect failure cases by scene type and depth range.
- Investigate metric-depth calibration separately from relative-depth ordering.
- Benchmark CPU inference latency and memory use.

## Technologies

Python · PyTorch · Hugging Face Transformers · NumPy · OpenCV · h5py · SciPy · Matplotlib · PyYAML · pytest

## Author

**Arwa Saluji**

- GitHub: https://github.com/ArwaSaluji01
- LinkedIn: https://www.linkedin.com/in/arwasalujiwala/

---

This repository explores monocular depth estimation through pretrained vision inference, RGB-D dataset handling, and transparent quantitative evaluation.
