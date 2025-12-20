"""
Data Loader Module for Seismic Waveform Analysis
=================================================

This module handles loading and preprocessing of seismic waveform data
from the dataset. It reads .txt files containing space-separated floating
point values representing seismic signal amplitudes.

Dataset Structure:
- Attachments 1-7: Natural earthquake waveforms (20 samples each)
  - Magnitudes: 4.2, 5.0, 6.0, 6.4, 7.0, 7.4, 8.0
- Attachment 8: Non-natural seismic events (30 samples)
- Attachment 9: Test data with unknown magnitudes (20 samples)

All data sampled at 200 Hz.

Author: AI Assistant
Date: 2025-12-20
"""

import os
import numpy as np
from typing import Dict, List, Tuple, Optional


# =============================================================================
# CONFIGURATION
# =============================================================================

# Mapping of attachment numbers to their earthquake magnitudes
# Attachments 1-7 are natural earthquakes with known magnitudes
# Attachment 8 contains non-natural events (no magnitude)
MAGNITUDE_MAP = {
    1: 4.2,
    2: 5.0,
    3: 6.0,
    4: 6.4,
    5: 7.0,
    6: 7.4,
    7: 8.0,
    8: None,  # Non-natural events - no magnitude
    9: None,  # Test data - unknown magnitude
}

# Labels for classification task
# 1 = Natural earthquake, 0 = Non-natural event
LABEL_MAP = {
    1: 1,  # Natural
    2: 1,  # Natural
    3: 1,  # Natural
    4: 1,  # Natural
    5: 1,  # Natural
    6: 1,  # Natural
    7: 1,  # Natural
    8: 0,  # Non-natural
    9: None,  # Test data - no label
}


# =============================================================================
# FILE LOADING FUNCTIONS
# =============================================================================

def load_single_waveform(filepath: str) -> np.ndarray:
    """
    Load a single waveform file and parse it into a NumPy array.
    
    The waveform files contain a single line of space-separated floating
    point values representing the seismic signal amplitude over time.
    
    Parameters:
    -----------
    filepath : str
        Full path to the .txt waveform file
        
    Returns:
    --------
    np.ndarray
        1D array of float values representing the waveform
        
    Example:
    --------
    >>> waveform = load_single_waveform('dataset/Attachment1/1.txt')
    >>> print(waveform.shape)  # (N,) where N is number of samples
    """
    # Read the entire file content
    with open(filepath, 'r') as f:
        content = f.read().strip()
    
    # Split by whitespace and convert to float array
    # The values are in scientific notation (e.g., 3.1846860e-02)
    values = content.split()
    waveform = np.array([float(v) for v in values], dtype=np.float32)
    
    return waveform


def load_attachment_folder(folder_path: str) -> List[np.ndarray]:
    """
    Load all waveform files from a single attachment folder.
    
    Each folder contains numbered .txt files (1.txt, 2.txt, etc.)
    representing different station recordings of the same event.
    
    Parameters:
    -----------
    folder_path : str
        Path to the attachment folder (e.g., 'dataset/Attachment1')
        
    Returns:
    --------
    List[np.ndarray]
        List of waveform arrays, one per file in the folder
    """
    waveforms = []
    
    # List all .txt files in the folder
    files = [f for f in os.listdir(folder_path) if f.endswith('.txt')]
    
    # Sort numerically by filename (1.txt, 2.txt, ..., 10.txt, 11.txt, ...)
    files.sort(key=lambda x: int(x.replace('.txt', '')))
    
    # Load each file
    for filename in files:
        filepath = os.path.join(folder_path, filename)
        waveform = load_single_waveform(filepath)
        waveforms.append(waveform)
        
    return waveforms


# =============================================================================
# DATASET LOADING FUNCTIONS
# =============================================================================

def load_classification_dataset(base_path: str) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Load the complete dataset for the classification task (Task 1).
    
    This loads waveforms from Attachments 1-8:
    - Attachments 1-7: Natural earthquakes (labeled as 1)
    - Attachment 8: Non-natural events (labeled as 0)
    
    Parameters:
    -----------
    base_path : str
        Path to the dataset folder containing Attachment directories
        
    Returns:
    --------
    Tuple[List[np.ndarray], np.ndarray]
        - List of waveform arrays
        - Array of labels (1=natural, 0=non-natural)
        
    Example:
    --------
    >>> X, y = load_classification_dataset('dataset')
    >>> print(len(X))   # 170 samples (140 natural + 30 non-natural)
    >>> print(y.sum())  # 140 (number of natural earthquakes)
    """
    all_waveforms = []
    all_labels = []
    
    # Load Attachments 1-8 (1-7 = natural, 8 = non-natural)
    for attachment_num in range(1, 9):
        # Build folder path
        folder_name = f"Attachment{attachment_num}"
        folder_path = os.path.join(base_path, folder_name)
        
        # Skip if folder doesn't exist
        if not os.path.exists(folder_path):
            print(f"Warning: {folder_path} not found, skipping...")
            continue
            
        # Load waveforms from this attachment
        waveforms = load_attachment_folder(folder_path)
        
        # Get label for this attachment (1=natural, 0=non-natural)
        label = LABEL_MAP[attachment_num]
        
        # Add to dataset
        all_waveforms.extend(waveforms)
        all_labels.extend([label] * len(waveforms))
        
        print(f"Loaded {len(waveforms)} samples from {folder_name} "
              f"(label={label}, {'natural' if label == 1 else 'non-natural'})")
    
    return all_waveforms, np.array(all_labels, dtype=np.int32)


def load_magnitude_dataset(base_path: str) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Load the dataset for magnitude prediction (Task 2).
    
    This loads waveforms from Attachments 1-7 with their known magnitudes.
    Useful for training a regression model to predict earthquake magnitude.
    
    Parameters:
    -----------
    base_path : str
        Path to the dataset folder containing Attachment directories
        
    Returns:
    --------
    Tuple[List[np.ndarray], np.ndarray]
        - List of waveform arrays
        - Array of magnitude values
        
    Example:
    --------
    >>> X, magnitudes = load_magnitude_dataset('dataset')
    >>> print(len(X))  # 140 samples
    >>> print(np.unique(magnitudes))  # [4.2, 5.0, 6.0, 6.4, 7.0, 7.4, 8.0]
    """
    all_waveforms = []
    all_magnitudes = []
    
    # Load Attachments 1-7 (natural earthquakes with known magnitudes)
    for attachment_num in range(1, 8):
        # Build folder path
        folder_name = f"Attachment{attachment_num}"
        folder_path = os.path.join(base_path, folder_name)
        
        # Skip if folder doesn't exist
        if not os.path.exists(folder_path):
            print(f"Warning: {folder_path} not found, skipping...")
            continue
            
        # Load waveforms from this attachment
        waveforms = load_attachment_folder(folder_path)
        
        # Get magnitude for this attachment
        magnitude = MAGNITUDE_MAP[attachment_num]
        
        # Add to dataset
        all_waveforms.extend(waveforms)
        all_magnitudes.extend([magnitude] * len(waveforms))
        
        print(f"Loaded {len(waveforms)} samples from {folder_name} "
              f"(magnitude={magnitude})")
    
    return all_waveforms, np.array(all_magnitudes, dtype=np.float32)


def load_test_dataset(base_path: str) -> List[np.ndarray]:
    """
    Load the test dataset (Attachment 9) for prediction.
    
    These are waveforms with unknown magnitudes that we need to classify
    and predict magnitudes for.
    
    Parameters:
    -----------
    base_path : str
        Path to the dataset folder containing Attachment directories
        
    Returns:
    --------
    List[np.ndarray]
        List of waveform arrays from the test set
    """
    folder_path = os.path.join(base_path, "Attachment9")
    
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Test data folder not found: {folder_path}")
        
    waveforms = load_attachment_folder(folder_path)
    print(f"Loaded {len(waveforms)} test samples from Attachment9")
    
    return waveforms


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def pad_or_truncate(waveforms: List[np.ndarray], 
                    target_length: Optional[int] = None) -> np.ndarray:
    """
    Pad or truncate waveforms to a uniform length.
    
    Neural networks require fixed-size inputs, so we need to ensure all
    waveforms have the same length. This function either:
    - Pads shorter waveforms with zeros
    - Truncates longer waveforms
    
    Parameters:
    -----------
    waveforms : List[np.ndarray]
        List of waveform arrays (potentially different lengths)
    target_length : int, optional
        Desired output length. If None, uses the median length.
        
    Returns:
    --------
    np.ndarray
        2D array of shape (n_samples, target_length)
    """
    # Determine target length if not specified
    if target_length is None:
        lengths = [len(w) for w in waveforms]
        target_length = int(np.median(lengths))
        print(f"Using median length as target: {target_length} samples")
    
    # Create output array
    n_samples = len(waveforms)
    result = np.zeros((n_samples, target_length), dtype=np.float32)
    
    # Pad or truncate each waveform
    for i, waveform in enumerate(waveforms):
        if len(waveform) >= target_length:
            # Truncate: take first target_length samples
            result[i] = waveform[:target_length]
        else:
            # Pad: copy waveform and leave zeros at the end
            result[i, :len(waveform)] = waveform
            
    return result


def normalize_waveforms(waveforms: np.ndarray, 
                        method: str = 'zscore') -> np.ndarray:
    """
    Normalize waveforms for better model training.
    
    Parameters:
    -----------
    waveforms : np.ndarray
        2D array of shape (n_samples, n_timesteps)
    method : str
        Normalization method:
        - 'zscore': Zero mean, unit variance (per sample)
        - 'minmax': Scale to [0, 1] range (per sample)
        - 'global_zscore': Global mean/std across all samples
        
    Returns:
    --------
    np.ndarray
        Normalized waveforms with same shape as input
    """
    if method == 'zscore':
        # Per-sample z-score normalization
        mean = waveforms.mean(axis=1, keepdims=True)
        std = waveforms.std(axis=1, keepdims=True)
        # Avoid division by zero
        std = np.where(std == 0, 1, std)
        return (waveforms - mean) / std
        
    elif method == 'minmax':
        # Per-sample min-max normalization
        min_val = waveforms.min(axis=1, keepdims=True)
        max_val = waveforms.max(axis=1, keepdims=True)
        range_val = max_val - min_val
        # Avoid division by zero
        range_val = np.where(range_val == 0, 1, range_val)
        return (waveforms - min_val) / range_val
        
    elif method == 'global_zscore':
        # Global z-score across all samples
        mean = waveforms.mean()
        std = waveforms.std()
        return (waveforms - mean) / std
        
    else:
        raise ValueError(f"Unknown normalization method: {method}")


# =============================================================================
# MAIN EXECUTION (for testing)
# =============================================================================

if __name__ == "__main__":
    # Test the data loading functions
    import sys
    
    # Get dataset path from command line or use default
    if len(sys.argv) > 1:
        dataset_path = sys.argv[1]
    else:
        dataset_path = "dataset"
    
    print("=" * 60)
    print("TESTING DATA LOADER")
    print("=" * 60)
    
    # Test classification dataset loading
    print("\n--- Loading Classification Dataset ---")
    X_class, y_class = load_classification_dataset(dataset_path)
    print(f"Total samples: {len(X_class)}")
    print(f"Natural (1): {sum(y_class == 1)}, Non-natural (0): {sum(y_class == 0)}")
    
    # Test magnitude dataset loading
    print("\n--- Loading Magnitude Dataset ---")
    X_mag, y_mag = load_magnitude_dataset(dataset_path)
    print(f"Total samples: {len(X_mag)}")
    print(f"Magnitude range: {y_mag.min():.1f} - {y_mag.max():.1f}")
    
    # Test test dataset loading
    print("\n--- Loading Test Dataset ---")
    X_test = load_test_dataset(dataset_path)
    print(f"Test samples: {len(X_test)}")
    
    # Test padding
    print("\n--- Testing Padding ---")
    X_padded = pad_or_truncate(X_class)
    print(f"Padded shape: {X_padded.shape}")
    
    # Test normalization
    print("\n--- Testing Normalization ---")
    X_normalized = normalize_waveforms(X_padded, method='zscore')
    print(f"Normalized mean: {X_normalized.mean():.6f}")
    print(f"Normalized std: {X_normalized.std():.6f}")
    
    print("\n" + "=" * 60)
    print("DATA LOADER TEST COMPLETE")
    print("=" * 60)
