# Monocular Depth Estimation using Depth Anything V2

A computer vision project implementing monocular depth estimation on indoor RGB images using a pretrained **Depth Anything V2 Small** model and the **NYU Depth V2** dataset.

The project covers dataset inspection and preprocessing, pretrained model inference, depth-map visualization, and scale-aligned evaluation of relative-depth predictions.

## Overview

Monocular depth estimation predicts the scene's depth structure from a single RGB image. Unlike stereo-based approaches, it does not require a second camera view to infer spatial information.

This project uses Depth Anything V2 Small to generate relative-depth predictions from RGB images and evaluates their relationship with the ground-truth depth maps provided by NYU Depth V2.

The implementation is designed to run locally on CPU, without requiring model fine-tuning.

## Key Features

- **Pretrained depth estimation:** Inference using Depth Anything V2 Small.
- **NYU Depth V2 data pipeline:** Reads the labeled MATLAB/HDF5 dataset and handles RGB/depth alignment.
- **Image preprocessing:** Resizes RGB and depth inputs to a consistent resolution of 256 × 320.
- **Depth-map visualization:** Displays RGB inputs, predicted relative depth, and ground-truth depth.
- **Evaluation metrics:** Computes Abs Rel, Sq Rel, RMSE, RMSE-log, and threshold accuracy metrics (δ1, δ2, δ3).
- **Relative-depth handling:** Converts inverse-relative-depth predictions into bounded depth values and applies median scale alignment for diagnostic evaluation.
- **Configuration validation:** Uses a YAML configuration file with validation checks.
- **Automated tests:** Includes tests for configuration, dataset handling, loss functions, and evaluation metrics.

## Model and Dataset

### Model

**Depth Anything V2 Small**

- Model: `depth-anything/Depth-Anything-V2-Small-hf`
- Library: Hugging Face Transformers
- Inference device: CPU
- Output: Relative-depth prediction

The pretrained model is loaded through `AutoImageProcessor` and `AutoModelForDepthEstimation`.

The model is used for inference. No fine-tuning is included in the reported experiments.

### Dataset

**NYU Depth V2 — Labeled Dataset**

- 1,449 RGB-D samples
- Indoor scenes
- RGB images and corresponding depth maps
- Original data stored in MATLAB v7.3/HDF5 format
- Processed image resolution: 256 × 320

The dataset reader handles the dimension ordering encountered when reading the MATLAB file through `h5py`.

![NYU Dataset Montage](assets/visualizations/nyu_dataset_montage.png)

Place the labeled dataset file at:

```text
data/raw/nyu_depth_v2_labeled.mat
```

The dataset is not included in this repository.

## Project Structure

```text
monocular-depth-estimation/
│
├── assets/
│   └── visualizations/
│
├── configs/
│   └── default.yaml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   └── depth_estimation/
│       ├── config.py
│       ├── model.py
│       ├── nyu_dataset.py
│       ├── losses.py
│       ├── metrics.py
│       ├── predict_nyu.py
│       ├── evaluate_nyu.py
│       ├── evaluate.py
│       ├── train.py
│       ├── inspect_dataset.py
│       ├── visualize_dataset.py
│       └── visualize_results.py
│
├── tests/
│   ├── test_config.py
│   ├── test_dataset.py
│   ├── test_losses.py
│   └── test_metrics.py
│
├── checkpoints/
├── outputs/
├── main.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/ArwaSaluji01/Monocular-Depth-Estimation.git
cd Monocular-Depth-Estimation
```

Create and activate a virtual environment:

```bash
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

The project was tested with Python 3.11.9 and CPU-based PyTorch.

## Running the Project

### 1. Validate configuration

```bash
python main.py
```

### 2. Inspect the dataset

```bash
python -m src.depth_estimation.inspect_dataset --samples 5
```

### 3. Visualize RGB and ground-truth depth samples

```bash
python -m src.depth_estimation.visualize_dataset --indices 0 10 50
```

### 4. Run pretrained depth inference

```bash
python -m src.depth_estimation.predict_nyu --index 0
```

This generates:

- Raw predicted relative-depth array (`.npy`)
- Normalized predicted depth visualization (`.png`)
- RGB, prediction, and ground-truth comparison (`.png`)

### 5. Evaluate predictions

```bash
python -m src.depth_estimation.evaluate_nyu
```

The default evaluation uses sample indices:

```text
0, 10, 50, 100, 200
```

The evaluation report is saved to:

```text
outputs/reports/nyu_relative_depth_evaluation.json
```

### 6. Run automated tests

```bash
python -m pytest tests/ -v
```

## Evaluation Methodology

Depth Anything V2 produces relative-depth predictions rather than directly calibrated metric depth values.

For the diagnostic evaluation in this repository:

1. The model's output is interpreted as inverse relative depth.
2. It is converted into depth using reciprocal transformation.
3. Converted values are clipped to the range of 0.1–10 metres.
4. Median scale alignment is applied against the ground-truth depth.
5. Evaluation metrics are calculated over valid ground-truth pixels.

This protocol allows a scale-aligned comparison of predicted depth structure with the NYU ground truth.

**Important:** These results are diagnostic measurements on five selected samples. They should not be interpreted as official NYU Depth V2 benchmark results or as evidence of generalization across the full dataset.

## Experimental Results

The following values are the mean per-sample results from the five selected evaluation samples.

| Metric | Result |
|---|---:|
| Absolute Relative Error (Abs Rel) | 0.4528 |
| Squared Relative Error (Sq Rel) | 5.8277 |
| Root Mean Squared Error (RMSE) | 3.2202 |
| Root Mean Squared Log Error (RMSE-log) | 0.4707 |
| δ1 | 0.5847 |
| δ2 | 0.8064 |
| δ3 | 0.9046 |
| Spearman Correlation | 0.8951 |

The positive mean Spearman correlation indicates a strong relationship between the predicted depth ordering and ground-truth depth ordering across these selected samples.

The results also show variation between scenes, reinforcing the importance of evaluating predictions across a broader and more representative sample.

## Visual Results

Selected dataset visualizations and model predictions are available in:

```text
assets/visualizations/
```

![NYU Sample Prediction Comparison](assets/visualizations/nyu_sample_0000_prediction_comparison.png)

These include RGB inputs, ground-truth depth maps, predicted relative-depth maps, and comparison figures.

| Sample 10 | Sample 50 |
|---|---|
| ![Track Duration Distribution](assets/visualizations/nyu_sample_0010.png) | ![Path Length Distribution](assets/visualizations/nyu_sample_0050.png) |

## Limitations

- The reported evaluation uses only five selected samples, not the complete dataset.
- The model produces relative depth, not directly calibrated metric depth.
- Median alignment and clipping affect the reported metric values.
- Results are dependent on the selected scenes and evaluation protocol.
- No model fine-tuning was performed for the reported results.
- CPU inference performance may differ across hardware configurations.

## Future Improvements

- Evaluate on a larger, reproducible test subset.
- Compare against additional pretrained monocular depth models.
- Investigate prediction failures across different indoor scenes.
- Explore metric-depth calibration and more rigorous evaluation protocols.
- Benchmark inference latency across hardware configurations.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- NumPy
- OpenCV
- h5py
- SciPy
- Matplotlib
- PyYAML
- pytest

## Author

**Arwa Saluji**

- GitHub: https://github.com/ArwaSaluji01
- LinkedIn: https://www.linkedin.com/in/arwasalujiwala/

---

This project explores monocular depth estimation through pretrained vision models, RGB-D dataset engineering, inference pipelines, and quantitative evaluation.
