"""
Main Training Script for Seismic Event Analysis
================================================

This script orchestrates the complete pipeline for:
1. Task 1: Classification of natural vs non-natural seismic events
2. Task 2: Magnitude prediction from waveform features

Usage:
    python train.py [--task {1,2,all}] [--model {rf,svm,cnn}]

Author: AI Assistant
Date: 2025-12-20
"""

import os
import sys
import argparse
import numpy as np
from datetime import datetime

# Import our modules
from data_loader import (
    load_classification_dataset,
    load_magnitude_dataset,
    load_test_dataset,
    pad_or_truncate,
    normalize_waveforms
)
from feature_extraction import (
    extract_features_batch,
    scale_features,
    apply_scaling
)
from classifier import (
    SeismicRandomForest,
    SeismicSVM,
    SeismicCNN,
    train_and_evaluate
)
from magnitude_predictor import (
    MagnitudeRandomForest,
    train_magnitude_model,
    predict_test_magnitudes
)
from visualization import (
    plot_natural_vs_nonnatural,
    plot_feature_distributions,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_prediction_vs_actual,
    plot_training_history,
    plot_magnitude_distribution
)


# =============================================================================
# CONFIGURATION
# =============================================================================

# Path to dataset
DATASET_PATH = "dataset"

# Output directories
OUTPUT_DIR = "output"
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")

# Create output directories
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# =============================================================================
# TASK 1: CLASSIFICATION
# =============================================================================

def run_classification_task(model_type: str = 'rf', 
                            generate_plots: bool = True) -> dict:
    """
    Run the complete classification pipeline (Task 1).
    
    Classifies seismic events as natural earthquakes or non-natural events.
    
    Parameters:
    -----------
    model_type : str
        Model to use: 'rf' (Random Forest), 'svm', or 'cnn'
    generate_plots : bool
        Whether to generate visualization plots
        
    Returns:
    --------
    dict
        Results including model, metrics, and predictions
    """
    print("\n" + "=" * 70)
    print("TASK 1: SEISMIC EVENT CLASSIFICATION")
    print("Natural Earthquakes vs Non-Natural Events")
    print("=" * 70)
    
    # Step 1: Load Data
    # -----------------
    print("\n[Step 1/5] Loading waveform data...")
    X_raw, y = load_classification_dataset(DATASET_PATH)
    
    print(f"\nDataset summary:")
    print(f"  Total samples: {len(X_raw)}")
    print(f"  Natural earthquakes (1): {sum(y == 1)}")
    print(f"  Non-natural events (0): {sum(y == 0)}")
    
    # Optional: Visualize sample waveforms
    if generate_plots:
        print("\n[Visualization] Generating waveform comparison plot...")
        natural = [X_raw[i] for i in range(len(X_raw)) if y[i] == 1][:3]
        nonnatural = [X_raw[i] for i in range(len(X_raw)) if y[i] == 0][:3]
        plot_natural_vs_nonnatural(
            natural, nonnatural,
            save_path=os.path.join(FIGURE_DIR, 'waveform_comparison.png')
        )
    
    # Step 2: Feature Extraction
    # --------------------------
    print("\n[Step 2/5] Extracting features from waveforms...")
    X_features, feature_names = extract_features_batch(X_raw, verbose=True)
    
    print(f"\nFeature extraction complete:")
    print(f"  Number of features: {len(feature_names)}")
    print(f"  Feature matrix shape: {X_features.shape}")
    
    # Step 3: Feature Scaling
    # -----------------------
    print("\n[Step 3/5] Scaling features...")
    X_scaled, scale_params = scale_features(X_features, method='standard')
    print(f"  Scaling method: StandardScaler (zero mean, unit variance)")
    
    # Optional: Visualize feature distributions
    if generate_plots:
        print("\n[Visualization] Generating feature distribution plot...")
        plot_feature_distributions(
            X_scaled, y, feature_names[:6],
            save_path=os.path.join(FIGURE_DIR, 'feature_distributions.png')
        )
    
    # Step 4: Model Training and Evaluation
    # -------------------------------------
    print(f"\n[Step 4/5] Training {model_type.upper()} classifier...")
    
    if model_type == 'cnn':
        # CNN uses raw padded waveforms
        X_padded = pad_or_truncate(X_raw)
        X_norm = normalize_waveforms(X_padded)
        model, metrics, X_test, y_test, y_pred = train_and_evaluate(
            X_norm, y, model_type='cnn'
        )
    else:
        # RF and SVM use extracted features
        model, metrics, X_test, y_test, y_pred = train_and_evaluate(
            X_scaled, y, model_type=model_type, feature_names=feature_names
        )
    
    # Get prediction probabilities for ROC curve
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = None
    
    # Step 5: Generate Evaluation Plots
    # ---------------------------------
    if generate_plots:
        print("\n[Step 5/5] Generating evaluation plots...")
        
        # Confusion Matrix
        plot_confusion_matrix(
            y_test, y_pred,
            title=f'{model_type.upper()} Confusion Matrix',
            save_path=os.path.join(FIGURE_DIR, f'confusion_matrix_{model_type}.png')
        )
        
        # ROC Curve (if probabilities available)
        if y_prob is not None:
            plot_roc_curve(
                y_test, y_prob,
                title=f'{model_type.upper()} ROC Curve',
                save_path=os.path.join(FIGURE_DIR, f'roc_curve_{model_type}.png')
            )
        
        # Feature Importance (for Random Forest)
        if model_type == 'rf' and hasattr(model, 'get_feature_importance'):
            importance, names = model.get_feature_importance()
            from visualization import plot_feature_importance
            plot_feature_importance(
                importance, names,
                title='Classification Feature Importance',
                save_path=os.path.join(FIGURE_DIR, 'feature_importance_classifier.png')
            )
    
    # Save Model
    # ----------
    model_path = os.path.join(MODEL_DIR, f'classifier_{model_type}.pkl')
    if hasattr(model, 'save'):
        model.save(model_path)
    
    # Results Summary
    # ---------------
    print("\n" + "=" * 70)
    print("TASK 1 COMPLETE: CLASSIFICATION RESULTS")
    print("=" * 70)
    print(f"\nModel: {model_type.upper()}")
    print(f"Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.1f}%)")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    
    return {
        'model': model,
        'metrics': metrics,
        'feature_names': feature_names,
        'scale_params': scale_params,
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred,
    }


# =============================================================================
# TASK 2: MAGNITUDE PREDICTION
# =============================================================================

def run_magnitude_task(model_type: str = 'rf',
                       generate_plots: bool = True) -> dict:
    """
    Run the complete magnitude prediction pipeline (Task 2).
    
    Predicts earthquake magnitude from waveform features.
    
    Parameters:
    -----------
    model_type : str
        Model to use: 'rf' (Random Forest) or 'gb' (Gradient Boosting)
    generate_plots : bool
        Whether to generate visualization plots
        
    Returns:
    --------
    dict
        Results including model, metrics, and test predictions
    """
    print("\n" + "=" * 70)
    print("TASK 2: EARTHQUAKE MAGNITUDE PREDICTION")
    print("=" * 70)
    
    # Step 1: Load Training Data
    # --------------------------
    print("\n[Step 1/5] Loading training data (Attachments 1-7)...")
    X_raw, y_mag = load_magnitude_dataset(DATASET_PATH)
    
    print(f"\nTraining data summary:")
    print(f"  Total samples: {len(X_raw)}")
    print(f"  Magnitude range: {y_mag.min():.1f} - {y_mag.max():.1f}")
    print(f"  Unique magnitudes: {np.unique(y_mag)}")
    
    # Visualize magnitude distribution
    if generate_plots:
        print("\n[Visualization] Generating magnitude distribution plot...")
        plot_magnitude_distribution(
            y_mag,
            save_path=os.path.join(FIGURE_DIR, 'magnitude_distribution.png')
        )
    
    # Step 2: Feature Extraction
    # --------------------------
    print("\n[Step 2/5] Extracting features...")
    X_features, feature_names = extract_features_batch(X_raw, verbose=True)
    
    # Step 3: Feature Scaling
    # -----------------------
    print("\n[Step 3/5] Scaling features...")
    X_scaled, scale_params = scale_features(X_features, method='standard')
    
    # Step 4: Train Model
    # -------------------
    print(f"\n[Step 4/5] Training {model_type.upper()} regressor...")
    
    model, metrics, X_test, y_test, y_pred = train_magnitude_model(
        X_scaled, y_mag, model_type=model_type, feature_names=feature_names
    )
    
    # Feature importance (for Random Forest)
    if model_type == 'rf' and hasattr(model, 'get_feature_importance'):
        model.get_feature_importance()
    
    # Cross-validation
    if hasattr(model, 'cross_validate'):
        model.cross_validate(X_scaled, y_mag)
    
    # Evaluation plots
    if generate_plots:
        print("\n[Visualization] Generating prediction plot...")
        plot_prediction_vs_actual(
            y_test, y_pred,
            title=f'{model_type.upper()} Magnitude Prediction',
            save_path=os.path.join(FIGURE_DIR, f'magnitude_prediction_{model_type}.png')
        )
    
    # Step 5: Predict on Test Data (Attachment 9)
    # -------------------------------------------
    print("\n[Step 5/5] Predicting magnitudes for test data (Attachment 9)...")
    
    # Load test data
    X_test_raw = load_test_dataset(DATASET_PATH)
    
    # Extract and scale features using same parameters
    X_test_features, _ = extract_features_batch(X_test_raw, verbose=False)
    X_test_scaled = apply_scaling(X_test_features, scale_params)
    
    # Predict
    test_predictions = predict_test_magnitudes(
        model, X_test_scaled,
        output_file=os.path.join(OUTPUT_DIR, 'test_magnitude_predictions.txt')
    )
    
    # Save Model
    model_path = os.path.join(MODEL_DIR, f'magnitude_predictor_{model_type}.pkl')
    if hasattr(model, 'save'):
        model.save(model_path)
    
    # Results Summary
    print("\n" + "=" * 70)
    print("TASK 2 COMPLETE: MAGNITUDE PREDICTION RESULTS")
    print("=" * 70)
    print(f"\nModel: {model_type.upper()}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(f"MAE:  {metrics['mae']:.4f}")
    print(f"R²:   {metrics['r2']:.4f}")
    print(f"\nTest set predictions saved to: {OUTPUT_DIR}/test_magnitude_predictions.txt")
    
    return {
        'model': model,
        'metrics': metrics,
        'feature_names': feature_names,
        'scale_params': scale_params,
        'test_predictions': test_predictions,
    }


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    """Main entry point for the training script."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Seismic Event Analysis Training Script'
    )
    parser.add_argument(
        '--task', type=str, default='all',
        choices=['1', '2', 'all'],
        help='Which task to run: 1 (classification), 2 (magnitude), or all'
    )
    parser.add_argument(
        '--model', type=str, default='rf',
        choices=['rf', 'svm', 'cnn', 'gb'],
        help='Model type: rf (Random Forest), svm, cnn, or gb (Gradient Boosting)'
    )
    parser.add_argument(
        '--no-plots', action='store_true',
        help='Disable plot generation'
    )
    
    args = parser.parse_args()
    generate_plots = not args.no_plots
    
    # Print header
    print("\n" + "=" * 70)
    print("SEISMIC EVENT ANALYSIS - MODEL TRAINING")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Task: {args.task}")
    print(f"Model: {args.model}")
    print(f"Dataset path: {DATASET_PATH}")
    print(f"Output directory: {OUTPUT_DIR}")
    
    # Check dependencies
    print("\n[Checking Dependencies]")
    try:
        import sklearn
        print(f"  scikit-learn: {sklearn.__version__}")
    except ImportError:
        print("  ERROR: scikit-learn not found. Install with: pip install scikit-learn")
        sys.exit(1)
    
    try:
        import scipy
        print(f"  scipy: {scipy.__version__}")
    except ImportError:
        print("  ERROR: scipy not found. Install with: pip install scipy")
        sys.exit(1)
    
    try:
        import matplotlib
        print(f"  matplotlib: {matplotlib.__version__}")
    except ImportError:
        print("  WARNING: matplotlib not found. Plots will be disabled.")
        generate_plots = False
    
    try:
        import tensorflow as tf
        print(f"  TensorFlow: {tf.__version__}")
        tf_available = True
    except ImportError:
        print("  TensorFlow: Not installed (CNN unavailable)")
        tf_available = False
    
    # Validate model selection
    if args.model == 'cnn' and not tf_available:
        print("\nERROR: TensorFlow required for CNN. Install with: pip install tensorflow")
        print("Falling back to Random Forest...")
        args.model = 'rf'
    
    results = {}
    
    # Run Task 1: Classification
    if args.task in ['1', 'all']:
        results['classification'] = run_classification_task(
            model_type=args.model if args.model != 'gb' else 'rf',
            generate_plots=generate_plots
        )
    
    # Run Task 2: Magnitude Prediction
    if args.task in ['2', 'all']:
        results['magnitude'] = run_magnitude_task(
            model_type='rf' if args.model == 'cnn' else args.model,
            generate_plots=generate_plots
        )
    
    # Final Summary
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE - SUMMARY")
    print("=" * 70)
    
    if 'classification' in results:
        m = results['classification']['metrics']
        print(f"\nTask 1 (Classification):")
        print(f"  Accuracy: {m['accuracy']:.4f}, F1-Score: {m['f1_score']:.4f}")
    
    if 'magnitude' in results:
        m = results['magnitude']['metrics']
        print(f"\nTask 2 (Magnitude Prediction):")
        print(f"  RMSE: {m['rmse']:.4f}, R²: {m['r2']:.4f}")
        print(f"  Test predictions: {len(results['magnitude']['test_predictions'])} samples")
    
    print(f"\nOutput files saved to: {OUTPUT_DIR}/")
    print("  - Models: output/models/")
    print("  - Figures: output/figures/")
    print("  - Predictions: output/test_magnitude_predictions.txt")
    
    return results


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    results = main()
