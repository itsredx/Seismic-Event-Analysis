# Seismic Event Classification and Magnitude Prediction

A machine learning system for analyzing seismic waveform data to:
1. Classify events as natural earthquakes vs non-natural seismic events
2. Predict earthquake magnitudes from waveform features

## Dataset

| Attachment | Description | Samples |
|------------|-------------|---------|
| 1-7 | Natural earthquakes (M4.2-8.0) | 20 each |
| 8 | Non-natural events | 30 |
| 9 | Test data (unknown magnitude) | 20 |

All waveforms sampled at 200 Hz.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run all tasks:
```bash
python3 train.py --task all
```

Run specific task:
```bash
python3 train.py --task 1  # Classification only
python3 train.py --task 2  # Magnitude prediction only
```

## Project Structure

```
├── data_loader.py          # Load waveform data
├── feature_extraction.py   # Extract time/frequency/statistical features
├── visualization.py        # Plotting functions
├── classifier.py           # Classification models (RF, SVM, CNN)
├── magnitude_predictor.py  # Magnitude regression models
├── train.py                # Main training script
├── dataset/                # Waveform data
└── output/
    ├── models/             # Saved models
    ├── figures/            # Generated plots
    └── test_magnitude_predictions.txt
```

## Results

### Task 1: Classification
- **Model**: Random Forest
- **Accuracy**: 100%
- **F1-Score**: 1.00

### Task 2: Magnitude Prediction
- **Model**: Random Forest
- **RMSE**: 0.72
- **R²**: 0.68

## Features Extracted (37 total)

**Time-domain**: max_amplitude, RMS, zero_crossing_rate, rise_time, crest_factor

**Frequency-domain**: dominant_frequency, spectral_centroid, band_energy ratios

**Statistical**: mean, std, variance, kurtosis, skewness, percentiles
