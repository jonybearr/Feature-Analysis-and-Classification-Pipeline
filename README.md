# Ultrasonic Testing Signal Classification Pipeline

A Jupyter notebook for automated defect detection in ultrasonic testing (UT) signals using machine learning. The pipeline classifies signals as **crack** or **normal** based on features extracted from two analysis windows.

---

## Prerequisites

- **Python 3.9+**
- **Jupyter Notebook or JupyterLab**

## Installation

```bash
pip install numpy pandas matplotlib scipy scikit-learn
```

## Directory Structure

```
project/
├── 20260506 code.ipynb       # This notebook
├── crack/                     # Directory of crack-defect CSV files
│   ├── sample_001.csv
│   ├── sample_002.csv
│   └── ...
├── normal/                    # Directory of normal (no defect) CSV files
│   ├── sample_001.csv
│   ├── sample_002.csv
│   └── ...
└── production_sample/         # (Optional) New samples for production inference
    └── *.csv
```

Each CSV should contain **two columns**: time and amplitude, with the first 4 rows as headers/metadata (for ultrasound sensors) or no header rows (for EMAT).

## Configuration

Open **Cell 1** and adjust these settings:

| Variable | Description |
|---|---|
| `SENSOR_TYPE` | Choose `'straight_beam_us'`, `'angle_beam_us'`, or `'emat'` |
| `W1_START`, `W1_END` | Time window 1 bounds (µs) — typically the first back-wall echo |
| `W2_START`, `W2_END` | Time window 2 bounds (µs) — typically the second back-wall echo |
| `FFT_PAD_SIZE` | Zero-padding size for FFT (default: 2048) |

The sensor profiles define default CSV skip rows and time conversion factors. Adjust the window boundaries using the **Raw Data Pre-Viewer** output in Cell 2.

## Notebook Workflow

Run cells **in order** from Cell 1 through Cell 12:

1. **Cell 1** — Configuration, sensor profiles, and helper functions
2. **Cell 2** — Plots each raw signal individually to help verify window placement
3. **Cell 3** — Discovers all CSV files, loads data, extracts and rebases the two analysis windows
4. **Cell 4** — Extracts 25 features per sample (time-domain, frequency-domain, Hilbert envelope, and relative/cross-window features)
5. **Cell 5** — Ranks features by Cohen's d effect size (**visualization only — do not use for feature selection**)
6. **Cell 6** — Overlays all signals per class and verifies the rebasing step
7. **Cell 7** — Defines jitter strip and distribution plotting helpers
8. **Cell 8** — Generates scatter and PDF/histogram plots for all 25 features
9. **Cell 9** — Verifies FFT spectra and frequency drop statistics
10. **Cell 10** — Evaluates each feature individually as a single-feature classifier (LOOCV if N≤40, else stratified 10-fold). Selects the top 4 features and reports confusion matrices
11. **Cell 11** — Runs a **repeated nested CV benchmark** comparing Logistic Regression (L1/L2) and Linear SVM with both **t-test feature selection** and **PCA**. Includes decision boundary plots, coefficient weights, and hyperparameter frequency charts
12. **Cell 12** — Final evaluation combining all strategies, permutation test (B=1000) for statistical significance, misclassification report, and a **production prediction pipeline**

## Production Inference

Cell 12 includes a production pipeline that:

1. Trains the best model on all available data
2. Reads CSV files from the `production_sample/` directory
3. Outputs predictions and confidence scores
4. Saves results to `production_predictions.csv`
5. Plots each sample with its predicted label

To use it, place your new CSV files in a folder called `production_sample/` and run Cell 12.

## Output Files

| File | Description |
|---|---|
| `raw signals/` | Individual raw signal plots per sample |
| `single_feature_evaluation.png` | Top-4 single-feature classifiers with ROC and confusion matrices |
| `nested_cv_evaluation_ttest.png` | ROC and PR curves for t-test strategy |
| `nested_cv_evaluation_pca.png` | ROC and PR curves for PCA strategy |
| `nested_cv_confusion_matrices_*.png` | Confusion matrices per strategy |
| `coef_weights_*.png` | Learned logistic regression coefficients |
| `hyperparam_freq_*.png` | Hyperparameter selection frequency across folds |
| `decision_boundary_*.png` | 2D decision boundary visualization |
| `production_predictions.csv` | Production inference results |

## Important Notes

- The **Cohen's d ranking** in Cell 5 is computed on the full dataset and must **not** be used for feature selection during model training — doing so would cause data leakage.
- Template correlation features were intentionally removed from Cell 4 to prevent data leakage.
- The nested CV approach in Cell 11 performs feature selection **inside** each fold to maintain leakage-free evaluation.
- Window boundaries should be calibrated using the pre-viewer (Cell 2) for your specific sensor and material.
