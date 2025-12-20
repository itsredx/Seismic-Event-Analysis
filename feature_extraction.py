"""
Feature Extraction Module for Seismic Waveform Analysis
========================================================

This module extracts meaningful features from raw seismic waveforms
for machine learning classification and regression tasks.

Feature Categories (as specified in documentation):
1. Time-domain features: Amplitude, waveform shape
2. Frequency-domain features: Spectral features, band energy ratios
3. Statistical features: Mean, variance, peak values

Author: AI Assistant
Date: 2025-12-20
"""

import numpy as np
from scipy import signal
from scipy.fft import fft, fftfreq
from typing import Dict, List, Tuple, Optional


# =============================================================================
# CONFIGURATION
# =============================================================================

# Sampling rate of the seismic data (Hz)
SAMPLING_RATE = 200

# Frequency bands for band energy ratio calculation (Hz)
# These bands are typical for seismic analysis
FREQUENCY_BANDS = {
    'very_low': (0.1, 1),    # Very low frequency
    'low': (1, 5),           # Low frequency
    'mid': (5, 20),          # Mid frequency
    'high': (20, 50),        # High frequency
    'very_high': (50, 100),  # Very high frequency (up to Nyquist)
}


# =============================================================================
# TIME-DOMAIN FEATURES
# =============================================================================

def extract_time_domain_features(waveform: np.ndarray) -> Dict[str, float]:
    """
    Extract time-domain features from a waveform.
    
    Time-domain features capture the amplitude and shape characteristics
    of the waveform in the time domain.
    
    Parameters:
    -----------
    waveform : np.ndarray
        1D array of waveform samples
        
    Returns:
    --------
    Dict[str, float]
        Dictionary of feature names and values
        
    Features Extracted:
    -------------------
    - max_amplitude: Maximum absolute amplitude
    - min_amplitude: Minimum value
    - peak_to_peak: Difference between max and min
    - rms: Root Mean Square (signal energy measure)
    - crest_factor: Peak / RMS ratio (indicates signal spikiness)
    - zero_crossing_rate: Rate of sign changes (related to frequency)
    - duration_above_threshold: Time signal spends above 50% of max
    """
    features = {}
    
    # Basic amplitude features
    # -----------------------
    # Maximum absolute amplitude - indicates event strength
    features['max_amplitude'] = np.abs(waveform).max()
    
    # Minimum value - useful for asymmetry detection
    features['min_amplitude'] = waveform.min()
    
    # Peak-to-peak amplitude - total signal range
    features['peak_to_peak'] = waveform.max() - waveform.min()
    
    # RMS (Root Mean Square) - measure of signal power/energy
    # Calculated as sqrt(mean(x^2))
    features['rms'] = np.sqrt(np.mean(waveform ** 2))
    
    # Crest factor - ratio of peak to RMS
    # Higher values indicate more impulsive/spiky signals
    # Natural earthquakes may have different crest factors than explosions
    if features['rms'] > 0:
        features['crest_factor'] = features['max_amplitude'] / features['rms']
    else:
        features['crest_factor'] = 0
    
    # Zero-crossing rate
    # -----------------
    # Count how many times the signal crosses zero
    # Related to the dominant frequency of the signal
    sign_changes = np.diff(np.sign(waveform))
    zero_crossings = np.sum(sign_changes != 0)
    features['zero_crossing_rate'] = zero_crossings / len(waveform)
    
    # Duration above threshold
    # -----------------------
    # Fraction of time signal is above 50% of max amplitude
    # Explosions often have shorter high-amplitude duration
    threshold = 0.5 * features['max_amplitude']
    above_threshold = np.sum(np.abs(waveform) > threshold)
    features['duration_above_threshold'] = above_threshold / len(waveform)
    
    # Envelope features using Hilbert transform
    # -----------------------------------------
    # The analytic signal gives us the instantaneous amplitude envelope
    try:
        analytic_signal = signal.hilbert(waveform)
        envelope = np.abs(analytic_signal)
        
        # Rise time: time from 10% to 90% of max envelope
        max_env = envelope.max()
        t_10 = np.argmax(envelope > 0.1 * max_env)
        t_90 = np.argmax(envelope > 0.9 * max_env)
        features['rise_time'] = (t_90 - t_10) / SAMPLING_RATE
        
        # Envelope kurtosis
        features['envelope_kurtosis'] = compute_kurtosis(envelope)
    except:
        features['rise_time'] = 0
        features['envelope_kurtosis'] = 0
    
    return features


def compute_kurtosis(x: np.ndarray) -> float:
    """
    Compute the kurtosis of a signal.
    
    Kurtosis measures the "tailedness" of the distribution.
    - Normal distribution has kurtosis = 3
    - Higher values indicate heavier tails (more extreme values)
    - Useful for distinguishing impulsive vs sustained signals
    
    Parameters:
    -----------
    x : np.ndarray
        Input signal
        
    Returns:
    --------
    float
        Kurtosis value (excess kurtosis, so normal = 0)
    """
    n = len(x)
    mean = np.mean(x)
    std = np.std(x)
    
    if std == 0:
        return 0
    
    # Fourth standardized moment (excess kurtosis)
    kurtosis = np.mean(((x - mean) / std) ** 4) - 3
    
    return kurtosis


def compute_skewness(x: np.ndarray) -> float:
    """
    Compute the skewness of a signal.
    
    Skewness measures the asymmetry of the distribution.
    - 0 = symmetric
    - Positive = right-skewed (tail on right)
    - Negative = left-skewed (tail on left)
    
    Parameters:
    -----------
    x : np.ndarray
        Input signal
        
    Returns:
    --------
    float
        Skewness value
    """
    n = len(x)
    mean = np.mean(x)
    std = np.std(x)
    
    if std == 0:
        return 0
    
    # Third standardized moment
    skewness = np.mean(((x - mean) / std) ** 3)
    
    return skewness


# =============================================================================
# FREQUENCY-DOMAIN FEATURES
# =============================================================================

def extract_frequency_domain_features(waveform: np.ndarray,
                                       sampling_rate: int = SAMPLING_RATE) -> Dict[str, float]:
    """
    Extract frequency-domain features from a waveform.
    
    Uses Fast Fourier Transform (FFT) to analyze the frequency content
    of the signal. Different seismic events have characteristic frequency
    signatures.
    
    Parameters:
    -----------
    waveform : np.ndarray
        1D array of waveform samples
    sampling_rate : int
        Sampling rate in Hz (default: 200)
        
    Returns:
    --------
    Dict[str, float]
        Dictionary of feature names and values
        
    Features Extracted:
    -------------------
    - dominant_frequency: Frequency with maximum energy
    - spectral_centroid: Center of mass of the spectrum
    - spectral_bandwidth: Spread of the spectrum
    - spectral_rolloff: Frequency below which 85% of energy is contained
    - band_energy_*: Energy in different frequency bands
    """
    features = {}
    
    # Compute FFT
    # ----------
    n = len(waveform)
    
    # Apply Hanning window to reduce spectral leakage
    window = np.hanning(n)
    windowed_signal = waveform * window
    
    # Compute FFT (only positive frequencies)
    fft_values = fft(windowed_signal)
    fft_magnitude = np.abs(fft_values[:n // 2])
    frequencies = fftfreq(n, 1 / sampling_rate)[:n // 2]
    
    # Convert to power spectrum (magnitude squared)
    power_spectrum = fft_magnitude ** 2
    
    # Dominant frequency
    # -----------------
    # Frequency with the highest power
    dominant_idx = np.argmax(power_spectrum)
    features['dominant_frequency'] = frequencies[dominant_idx]
    
    # Spectral centroid
    # ----------------
    # Center of mass of the spectrum (weighted average frequency)
    # Higher centroid = more high-frequency content
    total_power = np.sum(power_spectrum)
    if total_power > 0:
        features['spectral_centroid'] = np.sum(frequencies * power_spectrum) / total_power
    else:
        features['spectral_centroid'] = 0
    
    # Spectral bandwidth
    # -----------------
    # Standard deviation of frequencies weighted by power
    # Measures how spread out the frequency content is
    if total_power > 0:
        centroid = features['spectral_centroid']
        variance = np.sum(((frequencies - centroid) ** 2) * power_spectrum) / total_power
        features['spectral_bandwidth'] = np.sqrt(variance)
    else:
        features['spectral_bandwidth'] = 0
    
    # Spectral rolloff
    # ---------------
    # Frequency below which 85% of total spectral energy is contained
    # Lower rolloff may indicate lower-frequency dominant events
    cumulative_power = np.cumsum(power_spectrum)
    rolloff_threshold = 0.85 * total_power
    rolloff_idx = np.searchsorted(cumulative_power, rolloff_threshold)
    if rolloff_idx < len(frequencies):
        features['spectral_rolloff'] = frequencies[rolloff_idx]
    else:
        features['spectral_rolloff'] = frequencies[-1]
    
    # Spectral flatness
    # ----------------
    # Measures how noise-like vs tone-like the spectrum is
    # Geometric mean / arithmetic mean of power spectrum
    # Values close to 1 = noisy, close to 0 = tonal
    geometric_mean = np.exp(np.mean(np.log(power_spectrum + 1e-10)))
    arithmetic_mean = np.mean(power_spectrum)
    if arithmetic_mean > 0:
        features['spectral_flatness'] = geometric_mean / arithmetic_mean
    else:
        features['spectral_flatness'] = 0
    
    # Band energy ratios
    # -----------------
    # Energy in specific frequency bands
    # Different events have different energy distributions across bands
    for band_name, (f_low, f_high) in FREQUENCY_BANDS.items():
        band_mask = (frequencies >= f_low) & (frequencies < f_high)
        band_energy = np.sum(power_spectrum[band_mask])
        
        # Store as ratio of total energy
        if total_power > 0:
            features[f'band_energy_{band_name}'] = band_energy / total_power
        else:
            features[f'band_energy_{band_name}'] = 0
    
    # Dominant band
    # ------------
    # Which frequency band has the most energy
    band_energies = {name: features[f'band_energy_{name}'] for name in FREQUENCY_BANDS.keys()}
    features['dominant_band'] = max(band_energies, key=band_energies.get)
    # Convert to numeric for ML
    band_to_num = {'very_low': 0, 'low': 1, 'mid': 2, 'high': 3, 'very_high': 4}
    features['dominant_band_num'] = band_to_num[features['dominant_band']]
    del features['dominant_band']  # Remove string feature
    
    return features


# =============================================================================
# STATISTICAL FEATURES
# =============================================================================

def extract_statistical_features(waveform: np.ndarray) -> Dict[str, float]:
    """
    Extract statistical features from a waveform.
    
    These features describe the statistical distribution of the
    waveform values.
    
    Parameters:
    -----------
    waveform : np.ndarray
        1D array of waveform samples
        
    Returns:
    --------
    Dict[str, float]
        Dictionary of feature names and values
        
    Features Extracted:
    -------------------
    - mean: Average value
    - std: Standard deviation
    - variance: Variance
    - median: Median value
    - iqr: Interquartile range (Q3 - Q1)
    - kurtosis: Distribution tailedness
    - skewness: Distribution asymmetry
    - percentile_*: Various percentiles
    """
    features = {}
    
    # Basic statistics
    # ---------------
    features['mean'] = np.mean(waveform)
    features['std'] = np.std(waveform)
    features['variance'] = np.var(waveform)
    features['median'] = np.median(waveform)
    
    # Quartiles and IQR
    # ----------------
    # Interquartile range is robust to outliers
    q1 = np.percentile(waveform, 25)
    q3 = np.percentile(waveform, 75)
    features['iqr'] = q3 - q1
    features['q1'] = q1
    features['q3'] = q3
    
    # Higher-order statistics
    # ----------------------
    features['kurtosis'] = compute_kurtosis(waveform)
    features['skewness'] = compute_skewness(waveform)
    
    # Percentiles
    # ----------
    # Capture the distribution shape at different points
    for p in [5, 10, 90, 95]:
        features[f'percentile_{p}'] = np.percentile(waveform, p)
    
    # Range statistics
    # ---------------
    features['range'] = waveform.max() - waveform.min()
    features['abs_mean'] = np.mean(np.abs(waveform))
    
    # Energy-related
    # -------------
    features['total_energy'] = np.sum(waveform ** 2)
    features['mean_energy'] = np.mean(waveform ** 2)
    
    return features


# =============================================================================
# COMBINED FEATURE EXTRACTION
# =============================================================================

def extract_all_features(waveform: np.ndarray,
                         sampling_rate: int = SAMPLING_RATE) -> Dict[str, float]:
    """
    Extract all features from a waveform.
    
    Combines time-domain, frequency-domain, and statistical features
    into a single feature dictionary.
    
    Parameters:
    -----------
    waveform : np.ndarray
        1D array of waveform samples
    sampling_rate : int
        Sampling rate in Hz (default: 200)
        
    Returns:
    --------
    Dict[str, float]
        Dictionary with all extracted features
    """
    features = {}
    
    # Extract features from each domain
    time_features = extract_time_domain_features(waveform)
    freq_features = extract_frequency_domain_features(waveform, sampling_rate)
    stat_features = extract_statistical_features(waveform)
    
    # Combine all features
    features.update(time_features)
    features.update(freq_features)
    features.update(stat_features)
    
    return features


def extract_features_batch(waveforms: List[np.ndarray],
                           sampling_rate: int = SAMPLING_RATE,
                           verbose: bool = True) -> Tuple[np.ndarray, List[str]]:
    """
    Extract features from a batch of waveforms.
    
    Parameters:
    -----------
    waveforms : List[np.ndarray]
        List of waveform arrays
    sampling_rate : int
        Sampling rate in Hz
    verbose : bool
        Whether to print progress
        
    Returns:
    --------
    Tuple[np.ndarray, List[str]]
        - 2D array of shape (n_samples, n_features)
        - List of feature names
    """
    if verbose:
        print(f"Extracting features from {len(waveforms)} waveforms...")
    
    all_features = []
    feature_names = None
    
    for i, waveform in enumerate(waveforms):
        # Extract features for this waveform
        features = extract_all_features(waveform, sampling_rate)
        
        # Store feature names on first iteration
        if feature_names is None:
            feature_names = list(features.keys())
        
        # Convert to array and store
        feature_values = [features[name] for name in feature_names]
        all_features.append(feature_values)
        
        # Progress update
        if verbose and (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(waveforms)} waveforms")
    
    # Convert to numpy array
    feature_array = np.array(all_features, dtype=np.float32)
    
    if verbose:
        print(f"Extracted {len(feature_names)} features from {len(waveforms)} samples")
        print(f"Feature matrix shape: {feature_array.shape}")
    
    return feature_array, feature_names


# =============================================================================
# FEATURE SCALING
# =============================================================================

def scale_features(features: np.ndarray,
                   method: str = 'standard') -> Tuple[np.ndarray, Dict]:
    """
    Scale features for machine learning.
    
    Parameters:
    -----------
    features : np.ndarray
        2D array of shape (n_samples, n_features)
    method : str
        Scaling method:
        - 'standard': Zero mean, unit variance
        - 'minmax': Scale to [0, 1]
        - 'robust': Use median and IQR (robust to outliers)
        
    Returns:
    --------
    Tuple[np.ndarray, Dict]
        - Scaled features
        - Scaling parameters (for applying to new data)
    """
    params = {'method': method}
    
    if method == 'standard':
        mean = features.mean(axis=0)
        std = features.std(axis=0)
        std = np.where(std == 0, 1, std)  # Avoid division by zero
        
        scaled = (features - mean) / std
        params['mean'] = mean
        params['std'] = std
        
    elif method == 'minmax':
        min_val = features.min(axis=0)
        max_val = features.max(axis=0)
        range_val = max_val - min_val
        range_val = np.where(range_val == 0, 1, range_val)
        
        scaled = (features - min_val) / range_val
        params['min'] = min_val
        params['range'] = range_val
        
    elif method == 'robust':
        median = np.median(features, axis=0)
        q1 = np.percentile(features, 25, axis=0)
        q3 = np.percentile(features, 75, axis=0)
        iqr = q3 - q1
        iqr = np.where(iqr == 0, 1, iqr)
        
        scaled = (features - median) / iqr
        params['median'] = median
        params['iqr'] = iqr
        
    else:
        raise ValueError(f"Unknown scaling method: {method}")
    
    return scaled, params


def apply_scaling(features: np.ndarray, params: Dict) -> np.ndarray:
    """
    Apply previously computed scaling to new features.
    
    Parameters:
    -----------
    features : np.ndarray
        New feature array to scale
    params : Dict
        Scaling parameters from scale_features()
        
    Returns:
    --------
    np.ndarray
        Scaled features
    """
    method = params['method']
    
    if method == 'standard':
        return (features - params['mean']) / params['std']
    elif method == 'minmax':
        return (features - params['min']) / params['range']
    elif method == 'robust':
        return (features - params['median']) / params['iqr']
    else:
        raise ValueError(f"Unknown scaling method: {method}")


# =============================================================================
# MAIN EXECUTION (for testing)
# =============================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    from data_loader import load_classification_dataset
    
    print("=" * 60)
    print("TESTING FEATURE EXTRACTION")
    print("=" * 60)
    
    # Load a few samples for testing
    dataset_path = "dataset"
    X, y = load_classification_dataset(dataset_path)
    
    # Test single waveform feature extraction
    print("\n--- Single Waveform Feature Extraction ---")
    sample_waveform = X[0]
    print(f"Waveform length: {len(sample_waveform)} samples")
    
    features = extract_all_features(sample_waveform)
    print(f"\nExtracted {len(features)} features:")
    for name, value in list(features.items())[:10]:
        print(f"  {name}: {value:.6f}")
    print("  ...")
    
    # Test batch extraction
    print("\n--- Batch Feature Extraction ---")
    X_features, feature_names = extract_features_batch(X[:20], verbose=True)
    print(f"\nFeature matrix shape: {X_features.shape}")
    print(f"Feature names (first 10): {feature_names[:10]}")
    
    # Test scaling
    print("\n--- Feature Scaling ---")
    X_scaled, params = scale_features(X_features, method='standard')
    print(f"Scaled mean: {X_scaled.mean():.6f}")
    print(f"Scaled std: {X_scaled.std():.6f}")
    
    print("\n" + "=" * 60)
    print("FEATURE EXTRACTION TEST COMPLETE")
    print("=" * 60)
