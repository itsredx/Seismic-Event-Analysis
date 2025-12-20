# Seismic Event Analysis Report

## 1. Introduction

This project addresses the challenge of distinguishing natural earthquakes from non-natural seismic events (explosions, mining-induced earthquakes, collapses) and predicting earthquake magnitudes from waveform data.

### Objectives
1. **Task 1**: Build an automated classification model for natural vs non-natural events
2. **Task 2**: Develop a magnitude prediction model for earthquake events

---

## 2. Data Description

### Dataset Overview
- **Attachments 1-7**: Natural earthquake waveforms with known magnitudes (4.2, 5.0, 6.0, 6.4, 7.0, 7.4, 8.0)
- **Attachment 8**: Non-natural seismic events (30 samples)
- **Attachment 9**: Test dataset with unknown magnitudes (20 samples)
- **Sampling Rate**: 200 Hz
- **Total Training Samples**: 170 (classification), 140 (magnitude prediction)

### Data Preprocessing
1. Loaded waveform data from text files (space-separated values)
2. Extracted 37 features across three domains
3. Applied standard scaling (zero mean, unit variance)

---

## 3. Feature Engineering

### 3.1 Time-Domain Features
| Feature | Description |
|---------|-------------|
| max_amplitude | Maximum absolute amplitude |
| rms | Root Mean Square energy |
| crest_factor | Peak/RMS ratio (spikiness) |
| zero_crossing_rate | Sign change frequency |
| rise_time | Time from 10% to 90% of max envelope |

### 3.2 Frequency-Domain Features
| Feature | Description |
|---------|-------------|
| dominant_frequency | Frequency with highest power |
| spectral_centroid | Center of mass of spectrum |
| spectral_bandwidth | Spread of spectrum |
| band_energy_* | Energy in frequency bands (very_low, low, mid, high) |

### 3.3 Statistical Features
| Feature | Description |
|---------|-------------|
| mean, variance, std | Basic statistics |
| kurtosis | Distribution tailedness |
| skewness | Distribution asymmetry |
| percentiles | Distribution shape at 5, 10, 90, 95% |

---

## 4. Methodology

### 4.1 Task 1: Classification

**Model**: Random Forest Classifier
- 100 trees, max depth 20
- Trained on 136 samples, tested on 34 samples
- Stratified split to maintain class balance

**Why Random Forest**:
- Handles non-linear relationships
- Provides feature importance
- Robust to overfitting

### 4.2 Task 2: Magnitude Prediction

**Model**: Random Forest Regressor
- 100 trees, max depth 15
- Trained on 112 samples, tested on 28 samples
- 5-fold cross-validation for stability assessment

---

## 5. Results

### 5.1 Classification Results

| Metric | Value |
|--------|-------|
| **Accuracy** | **100%** |
| Precision | 1.00 |
| Recall | 1.00 |
| F1-Score | 1.00 |

**Confusion Matrix**:
```
              Predicted
              Non-Nat  Natural
Actual Non-Nat    6       0
       Natural    0      28
```

**Top Discriminative Features**:
1. max_amplitude (8%)
2. spectral_flatness (7%)
3. abs_mean (7%)

### 5.2 Magnitude Prediction Results

| Metric | Value |
|--------|-------|
| **RMSE** | **0.72** |
| MAE | 0.57 |
| R² | 0.68 |

**Cross-Validation**: Mean RMSE = 1.05 (±0.69)

**Top Predictive Features**:
1. band_energy_very_low (26%)
2. iqr (22%)
3. rise_time (12%)

### 5.3 Test Set Predictions (Attachment 9)

| Sample | Predicted Magnitude |
|--------|---------------------|
| 1-5 | 6.36, 6.35, 5.65, 6.47, 6.43 |
| 6-10 | 5.95, 5.44, 5.44, 5.37, 5.32 |
| 11-15 | 5.77, 5.84, 6.32, 6.14, 6.06 |
| 16-20 | 5.23, 4.56, 4.51, 6.86, 6.84 |

**Summary**: Range 4.51-6.86, Mean 5.85

---

## 6. Discussion

### 6.1 Classification Analysis
The perfect classification accuracy suggests strong discriminative features between natural and non-natural events:
- Natural earthquakes show characteristic amplitude and spectral patterns
- Non-natural events have distinct spectral flatness values
- Time-domain features (rise_time) capture onset differences

### 6.2 Magnitude Prediction Analysis
The R² of 0.68 indicates moderate predictive power:
- Low-frequency energy (`band_energy_very_low`) is strongly correlated with magnitude
- Higher magnitude events show larger amplitude variability (`iqr`)
- Waveform rise characteristics relate to energy release

### 6.3 Limitations
- Limited training samples (20 per magnitude class)
- High variance in cross-validation suggests model sensitivity
- Feature extraction assumes stationary signals

---

## 7. Conclusion

1. **Task 1 Success**: Achieved 100% classification accuracy using extracted waveform features
2. **Task 2 Moderate Success**: Magnitude prediction with RMSE of 0.72 magnitude units
3. **Key Insight**: Frequency-domain and amplitude features are most discriminative

### Future Improvements
- Increase training data diversity
- Implement deep learning on raw waveforms
- Add ensemble methods for magnitude prediction

---

## 8. Files Submitted

| File | Description |
|------|-------------|
| `data_loader.py` | Waveform data loading |
| `feature_extraction.py` | Feature extraction (37 features) |
| `visualization.py` | Plotting utilities |
| `classifier.py` | Classification models |
| `magnitude_predictor.py` | Regression models |
| `train.py` | Main training script |
| `requirements.txt` | Dependencies |
| `output/models/` | Trained model files |
| `output/figures/` | Visualization outputs |
