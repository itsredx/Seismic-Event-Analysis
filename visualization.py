"""
Visualization Module for Seismic Waveform Analysis
===================================================

This module provides visualization functions for:
- Raw waveform plotting
- Feature distribution analysis
- Model evaluation (confusion matrix, ROC curves)
- Comparison between natural and non-natural events

Author: AI Assistant
Date: 2025-12-20
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional, Tuple
import os


# =============================================================================
# CONFIGURATION
# =============================================================================

# Sampling rate for time axis calculations
SAMPLING_RATE = 200

# Default figure settings
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.grid'] = True

# Color scheme for natural vs non-natural events
COLORS = {
    'natural': '#2ecc71',      # Green
    'non_natural': '#e74c3c',  # Red
    'neutral': '#3498db',       # Blue
}


# =============================================================================
# WAVEFORM VISUALIZATION
# =============================================================================

def plot_single_waveform(waveform: np.ndarray,
                         title: str = "Seismic Waveform",
                         sampling_rate: int = SAMPLING_RATE,
                         save_path: Optional[str] = None) -> None:
    """
    Plot a single waveform with time axis.
    
    Parameters:
    -----------
    waveform : np.ndarray
        1D array of waveform samples
    title : str
        Plot title
    sampling_rate : int
        Sampling rate in Hz for time axis
    save_path : str, optional
        Path to save the figure
    """
    # Create time axis in seconds
    time = np.arange(len(waveform)) / sampling_rate
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 4))
    
    # Plot waveform
    ax.plot(time, waveform, color=COLORS['neutral'], linewidth=0.5)
    
    # Formatting
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Amplitude')
    ax.set_title(title)
    ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


def plot_waveform_comparison(waveforms: List[np.ndarray],
                             labels: List[str],
                             title: str = "Waveform Comparison",
                             sampling_rate: int = SAMPLING_RATE,
                             save_path: Optional[str] = None) -> None:
    """
    Plot multiple waveforms for comparison.
    
    Parameters:
    -----------
    waveforms : List[np.ndarray]
        List of waveform arrays to compare
    labels : List[str]
        Labels for each waveform
    title : str
        Overall plot title
    sampling_rate : int
        Sampling rate in Hz
    save_path : str, optional
        Path to save the figure
    """
    n_waveforms = len(waveforms)
    
    fig, axes = plt.subplots(n_waveforms, 1, figsize=(14, 3 * n_waveforms))
    if n_waveforms == 1:
        axes = [axes]
    
    for ax, waveform, label in zip(axes, waveforms, labels):
        time = np.arange(len(waveform)) / sampling_rate
        ax.plot(time, waveform, linewidth=0.5)
        ax.set_ylabel('Amplitude')
        ax.set_title(label)
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
    
    axes[-1].set_xlabel('Time (seconds)')
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


def plot_natural_vs_nonnatural(natural_waveforms: List[np.ndarray],
                                nonnatural_waveforms: List[np.ndarray],
                                n_samples: int = 3,
                                save_path: Optional[str] = None) -> None:
    """
    Visual comparison between natural and non-natural seismic events.
    
    This is crucial for understanding the differences between event types
    and why classification is possible.
    
    Parameters:
    -----------
    natural_waveforms : List[np.ndarray]
        Waveforms from natural earthquakes
    nonnatural_waveforms : List[np.ndarray]
        Waveforms from non-natural events
    n_samples : int
        Number of samples to show from each category
    save_path : str, optional
        Path to save the figure
    """
    fig, axes = plt.subplots(n_samples, 2, figsize=(14, 3 * n_samples))
    
    for i in range(n_samples):
        # Natural earthquake (left column)
        if i < len(natural_waveforms):
            waveform = natural_waveforms[i]
            time = np.arange(len(waveform)) / SAMPLING_RATE
            axes[i, 0].plot(time, waveform, color=COLORS['natural'], linewidth=0.5)
            axes[i, 0].set_title(f'Natural Earthquake #{i+1}')
        
        # Non-natural event (right column)
        if i < len(nonnatural_waveforms):
            waveform = nonnatural_waveforms[i]
            time = np.arange(len(waveform)) / SAMPLING_RATE
            axes[i, 1].plot(time, waveform, color=COLORS['non_natural'], linewidth=0.5)
            axes[i, 1].set_title(f'Non-Natural Event #{i+1}')
    
    # Labels
    for ax in axes[-1]:
        ax.set_xlabel('Time (seconds)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Amplitude')
    
    plt.suptitle('Natural vs Non-Natural Seismic Events', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


# =============================================================================
# FREQUENCY SPECTRUM VISUALIZATION
# =============================================================================

def plot_frequency_spectrum(waveform: np.ndarray,
                            sampling_rate: int = SAMPLING_RATE,
                            title: str = "Frequency Spectrum",
                            save_path: Optional[str] = None) -> None:
    """
    Plot the frequency spectrum of a waveform.
    
    Uses FFT to show the frequency content, which is important for
    understanding the differences between event types.
    
    Parameters:
    -----------
    waveform : np.ndarray
        1D array of waveform samples
    sampling_rate : int
        Sampling rate in Hz
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
    """
    from scipy.fft import fft, fftfreq
    
    n = len(waveform)
    
    # Compute FFT
    fft_values = fft(waveform)
    fft_magnitude = np.abs(fft_values[:n // 2])
    frequencies = fftfreq(n, 1 / sampling_rate)[:n // 2]
    
    # Convert to dB scale for better visualization
    fft_db = 20 * np.log10(fft_magnitude + 1e-10)
    
    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    
    # Linear scale
    axes[0].plot(frequencies, fft_magnitude, color=COLORS['neutral'])
    axes[0].set_xlabel('Frequency (Hz)')
    axes[0].set_ylabel('Magnitude')
    axes[0].set_title('Frequency Spectrum (Linear)')
    axes[0].set_xlim([0, sampling_rate / 2])
    
    # Log scale (dB)
    axes[1].plot(frequencies, fft_db, color=COLORS['neutral'])
    axes[1].set_xlabel('Frequency (Hz)')
    axes[1].set_ylabel('Magnitude (dB)')
    axes[1].set_title('Frequency Spectrum (dB)')
    axes[1].set_xlim([0, sampling_rate / 2])
    
    plt.suptitle(title, fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


def plot_spectrogram(waveform: np.ndarray,
                     sampling_rate: int = SAMPLING_RATE,
                     title: str = "Spectrogram",
                     save_path: Optional[str] = None) -> None:
    """
    Plot the spectrogram (time-frequency representation) of a waveform.
    
    Spectrograms show how the frequency content changes over time,
    which can reveal important patterns in seismic events.
    
    Parameters:
    -----------
    waveform : np.ndarray
        1D array of waveform samples
    sampling_rate : int
        Sampling rate in Hz
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
    """
    from scipy import signal
    
    # Compute spectrogram
    # nperseg: Length of each segment (window size)
    # noverlap: Overlap between segments
    nperseg = min(256, len(waveform) // 8)
    noverlap = nperseg // 2
    
    frequencies, times, Sxx = signal.spectrogram(
        waveform,
        fs=sampling_rate,
        nperseg=nperseg,
        noverlap=noverlap
    )
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Plot spectrogram in dB scale
    Sxx_db = 10 * np.log10(Sxx + 1e-10)
    
    im = ax.pcolormesh(times, frequencies, Sxx_db, shading='gouraud', cmap='viridis')
    
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Frequency (Hz)')
    ax.set_title(title)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, label='Power (dB)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


# =============================================================================
# FEATURE VISUALIZATION
# =============================================================================

def plot_feature_distributions(features: np.ndarray,
                               labels: np.ndarray,
                               feature_names: List[str],
                               n_features: int = 6,
                               save_path: Optional[str] = None) -> None:
    """
    Plot distributions of features for natural vs non-natural events.
    
    This helps understand which features are discriminative.
    
    Parameters:
    -----------
    features : np.ndarray
        2D array of shape (n_samples, n_features)
    labels : np.ndarray
        Array of labels (1=natural, 0=non-natural)
    feature_names : List[str]
        Names of the features
    n_features : int
        Number of features to plot
    save_path : str, optional
        Path to save the figure
    """
    # Select top features (first n_features)
    n_features = min(n_features, len(feature_names))
    
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    
    for i in range(n_features):
        ax = axes[i]
        
        # Separate by class
        natural_values = features[labels == 1, i]
        nonnatural_values = features[labels == 0, i]
        
        # Plot histograms
        ax.hist(natural_values, bins=20, alpha=0.6, 
                color=COLORS['natural'], label='Natural', density=True)
        ax.hist(nonnatural_values, bins=20, alpha=0.6,
                color=COLORS['non_natural'], label='Non-Natural', density=True)
        
        ax.set_xlabel(feature_names[i])
        ax.set_ylabel('Density')
        ax.legend()
    
    plt.suptitle('Feature Distributions: Natural vs Non-Natural Events',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


def plot_feature_importance(importance: np.ndarray,
                            feature_names: List[str],
                            top_n: int = 15,
                            title: str = "Feature Importance",
                            save_path: Optional[str] = None) -> None:
    """
    Plot feature importance from a trained model.
    
    Parameters:
    -----------
    importance : np.ndarray
        Array of importance scores
    feature_names : List[str]
        Names of the features
    top_n : int
        Number of top features to show
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
    """
    # Sort by importance
    indices = np.argsort(importance)[::-1][:top_n]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    y_pos = np.arange(top_n)
    ax.barh(y_pos, importance[indices], color=COLORS['neutral'])
    ax.set_yticks(y_pos)
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.invert_yaxis()
    ax.set_xlabel('Importance')
    ax.set_title(title)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


# =============================================================================
# MODEL EVALUATION VISUALIZATION
# =============================================================================

def plot_confusion_matrix(y_true: np.ndarray,
                          y_pred: np.ndarray,
                          class_names: List[str] = ['Non-Natural', 'Natural'],
                          title: str = "Confusion Matrix",
                          save_path: Optional[str] = None) -> None:
    """
    Plot confusion matrix for classification results.
    
    Parameters:
    -----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    class_names : List[str]
        Names of the classes
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
    """
    from sklearn.metrics import confusion_matrix
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Plot as heatmap
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    # Labels
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names,
           yticklabels=class_names,
           title=title,
           ylabel='True Label',
           xlabel='Predicted Label')
    
    # Rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=14)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


def plot_roc_curve(y_true: np.ndarray,
                   y_prob: np.ndarray,
                   title: str = "ROC Curve",
                   save_path: Optional[str] = None) -> None:
    """
    Plot ROC curve for binary classification.
    
    Parameters:
    -----------
    y_true : np.ndarray
        True labels
    y_prob : np.ndarray
        Predicted probabilities for positive class
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
    """
    from sklearn.metrics import roc_curve, auc
    
    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Plot ROC curve
    ax.plot(fpr, tpr, color=COLORS['neutral'], lw=2,
            label=f'ROC curve (AUC = {roc_auc:.3f})')
    
    # Plot diagonal (random classifier)
    ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--',
            label='Random Classifier')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.legend(loc="lower right")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


def plot_training_history(history: Dict,
                          title: str = "Training History",
                          save_path: Optional[str] = None) -> None:
    """
    Plot training and validation metrics over epochs.
    
    Parameters:
    -----------
    history : Dict
        Dictionary with 'loss', 'accuracy', 'val_loss', 'val_accuracy'
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    axes[0].plot(history['loss'], label='Training Loss', color=COLORS['neutral'])
    if 'val_loss' in history:
        axes[0].plot(history['val_loss'], label='Validation Loss',
                     color=COLORS['non_natural'])
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss Over Time')
    axes[0].legend()
    
    # Accuracy plot
    if 'accuracy' in history:
        axes[1].plot(history['accuracy'], label='Training Accuracy',
                     color=COLORS['neutral'])
        if 'val_accuracy' in history:
            axes[1].plot(history['val_accuracy'], label='Validation Accuracy',
                         color=COLORS['natural'])
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Accuracy Over Time')
        axes[1].legend()
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


# =============================================================================
# MAGNITUDE ANALYSIS VISUALIZATION
# =============================================================================

def plot_magnitude_distribution(magnitudes: np.ndarray,
                                title: str = "Magnitude Distribution",
                                save_path: Optional[str] = None) -> None:
    """
    Plot the distribution of earthquake magnitudes in the dataset.
    
    Parameters:
    -----------
    magnitudes : np.ndarray
        Array of magnitude values
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Count samples per magnitude
    unique_mags, counts = np.unique(magnitudes, return_counts=True)
    
    ax.bar(unique_mags, counts, width=0.3, color=COLORS['neutral'])
    ax.set_xlabel('Magnitude')
    ax.set_ylabel('Number of Samples')
    ax.set_title(title)
    
    # Add count labels on bars
    for mag, count in zip(unique_mags, counts):
        ax.text(mag, count + 0.5, str(count), ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


def plot_prediction_vs_actual(y_true: np.ndarray,
                               y_pred: np.ndarray,
                               title: str = "Predicted vs Actual Magnitude",
                               save_path: Optional[str] = None) -> None:
    """
    Scatter plot of predicted vs actual magnitudes.
    
    Parameters:
    -----------
    y_true : np.ndarray
        True magnitude values
    y_pred : np.ndarray
        Predicted magnitude values
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Scatter plot
    ax.scatter(y_true, y_pred, alpha=0.6, color=COLORS['neutral'])
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', 
            label='Perfect Prediction')
    
    ax.set_xlabel('Actual Magnitude')
    ax.set_ylabel('Predicted Magnitude')
    ax.set_title(title)
    ax.legend()
    
    # Compute and show R² score
    from sklearn.metrics import r2_score, mean_squared_error
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    ax.text(0.05, 0.95, f'R² = {r2:.3f}\nRMSE = {rmse:.3f}',
            transform=ax.transAxes, verticalalignment='top',
            fontsize=12, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


# =============================================================================
# MAIN EXECUTION (for testing)
# =============================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    from data_loader import load_classification_dataset
    
    print("=" * 60)
    print("TESTING VISUALIZATION MODULE")
    print("=" * 60)
    
    # Load data
    dataset_path = "dataset"
    X, y = load_classification_dataset(dataset_path)
    
    # Create output directory
    os.makedirs('figures', exist_ok=True)
    
    # Test waveform visualization
    print("\n--- Testing Waveform Visualization ---")
    plot_single_waveform(X[0], title="Sample Natural Earthquake Waveform")
    
    # Test natural vs non-natural comparison
    print("\n--- Testing Comparison Visualization ---")
    natural_waveforms = [X[i] for i in range(len(X)) if y[i] == 1][:3]
    nonnatural_waveforms = [X[i] for i in range(len(X)) if y[i] == 0][:3]
    plot_natural_vs_nonnatural(natural_waveforms, nonnatural_waveforms)
    
    # Test spectrogram
    print("\n--- Testing Spectrogram ---")
    plot_spectrogram(X[0], title="Spectrogram of Natural Earthquake")
    
    print("\n" + "=" * 60)
    print("VISUALIZATION TEST COMPLETE")
    print("=" * 60)
