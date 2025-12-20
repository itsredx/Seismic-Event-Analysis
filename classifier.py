"""
Classification Model for Seismic Event Classification
======================================================

This module implements models to classify seismic events as:
- Natural earthquakes (label = 1)
- Non-natural seismic events (label = 0)

Models implemented:
1. Random Forest Classifier (feature-based)
2. 1D Convolutional Neural Network (raw waveform)

The documentation recommends SVM, Random Forest, and CNN as suitable models.

Author: AI Assistant
Date: 2025-12-20
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import os
import pickle

# Scikit-learn imports
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)


# =============================================================================
# CONFIGURATION
# =============================================================================

# Random seed for reproducibility
RANDOM_SEED = 42

# Default hyperparameters for Random Forest
RF_PARAMS = {
    'n_estimators': 100,      # Number of trees
    'max_depth': 20,          # Maximum depth of trees
    'min_samples_split': 5,   # Minimum samples to split a node
    'min_samples_leaf': 2,    # Minimum samples in a leaf
    'random_state': RANDOM_SEED,
    'n_jobs': -1,             # Use all CPU cores
}

# Default hyperparameters for SVM
SVM_PARAMS = {
    'C': 1.0,                 # Regularization parameter
    'kernel': 'rbf',          # Radial basis function kernel
    'gamma': 'scale',         # Kernel coefficient
    'random_state': RANDOM_SEED,
}


# =============================================================================
# RANDOM FOREST CLASSIFIER
# =============================================================================

class SeismicRandomForest:
    """
    Random Forest classifier for seismic event classification.
    
    This model uses extracted features (time-domain, frequency-domain,
    statistical) to classify events as natural or non-natural.
    
    Random Forest is chosen because:
    - Works well with tabular/feature data
    - Handles non-linear relationships
    - Provides feature importance scores
    - Robust to overfitting
    
    Attributes:
    -----------
    model : RandomForestClassifier
        The underlying sklearn model
    feature_names : List[str]
        Names of the input features
    is_trained : bool
        Whether the model has been trained
    """
    
    def __init__(self, **kwargs):
        """
        Initialize the Random Forest classifier.
        
        Parameters:
        -----------
        **kwargs : dict
            Additional parameters for RandomForestClassifier
        """
        # Merge default params with any custom params
        params = RF_PARAMS.copy()
        params.update(kwargs)
        
        self.model = RandomForestClassifier(**params)
        self.feature_names = None
        self.is_trained = False
        
        print("Random Forest Classifier initialized")
        print(f"  Parameters: {params}")
    
    def train(self, 
              X_train: np.ndarray, 
              y_train: np.ndarray,
              feature_names: Optional[List[str]] = None) -> Dict:
        """
        Train the Random Forest classifier.
        
        Parameters:
        -----------
        X_train : np.ndarray
            Training features of shape (n_samples, n_features)
        y_train : np.ndarray
            Training labels (0 or 1)
        feature_names : List[str], optional
            Names of the features
            
        Returns:
        --------
        Dict
            Training metrics including accuracy
        """
        print(f"\nTraining Random Forest on {X_train.shape[0]} samples...")
        
        # Store feature names
        self.feature_names = feature_names
        
        # Train the model
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Calculate training accuracy
        train_pred = self.model.predict(X_train)
        train_acc = accuracy_score(y_train, train_pred)
        
        print(f"Training complete!")
        print(f"  Training accuracy: {train_acc:.4f}")
        
        return {'train_accuracy': train_acc}
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for samples.
        
        Parameters:
        -----------
        X : np.ndarray
            Feature array of shape (n_samples, n_features)
            
        Returns:
        --------
        np.ndarray
            Predicted labels (0 or 1)
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Parameters:
        -----------
        X : np.ndarray
            Feature array of shape (n_samples, n_features)
            
        Returns:
        --------
        np.ndarray
            Probability array of shape (n_samples, 2)
            Column 0 = P(non-natural), Column 1 = P(natural)
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction")
        
        return self.model.predict_proba(X)
    
    def evaluate(self, 
                 X_test: np.ndarray, 
                 y_test: np.ndarray) -> Dict:
        """
        Evaluate the model on test data.
        
        Calculates accuracy, precision, recall, and F1-score as
        specified in the documentation.
        
        Parameters:
        -----------
        X_test : np.ndarray
            Test features
        y_test : np.ndarray
            True labels
            
        Returns:
        --------
        Dict
            Dictionary of evaluation metrics
        """
        # Get predictions
        y_pred = self.predict(X_test)
        y_prob = self.predict_proba(X_test)[:, 1]  # Probability of natural
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
        }
        
        # Print detailed report
        print("\n" + "=" * 50)
        print("CLASSIFICATION REPORT")
        print("=" * 50)
        print(classification_report(y_test, y_pred,
                                    target_names=['Non-Natural', 'Natural']))
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        print("\nMetrics Summary:")
        for name, value in metrics.items():
            print(f"  {name}: {value:.4f}")
        
        return metrics
    
    def get_feature_importance(self) -> Tuple[np.ndarray, List[str]]:
        """
        Get feature importance scores from the trained model.
        
        Random Forest provides built-in feature importance based on
        how much each feature reduces impurity across all trees.
        
        Returns:
        --------
        Tuple[np.ndarray, List[str]]
            - Array of importance scores
            - List of feature names
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained first")
        
        importance = self.model.feature_importances_
        
        # Sort by importance
        indices = np.argsort(importance)[::-1]
        
        print("\nTop 10 Most Important Features:")
        for i, idx in enumerate(indices[:10]):
            name = self.feature_names[idx] if self.feature_names else f"Feature {idx}"
            print(f"  {i+1}. {name}: {importance[idx]:.4f}")
        
        return importance, self.feature_names
    
    def cross_validate(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> Dict:
        """
        Perform cross-validation to assess model stability.
        
        Parameters:
        -----------
        X : np.ndarray
            Feature array
        y : np.ndarray
            Labels
        cv : int
            Number of folds
            
        Returns:
        --------
        Dict
            Cross-validation scores
        """
        print(f"\nPerforming {cv}-fold cross-validation...")
        
        scores = cross_val_score(self.model, X, y, cv=cv, scoring='accuracy')
        
        print(f"Cross-validation scores: {scores}")
        print(f"Mean accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
        
        return {
            'cv_scores': scores,
            'cv_mean': scores.mean(),
            'cv_std': scores.std(),
        }
    
    def save(self, filepath: str) -> None:
        """
        Save the trained model to disk.
        
        Parameters:
        -----------
        filepath : str
            Path to save the model
        """
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'feature_names': self.feature_names,
                'is_trained': self.is_trained,
            }, f)
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'SeismicRandomForest':
        """
        Load a trained model from disk.
        
        Parameters:
        -----------
        filepath : str
            Path to the saved model
            
        Returns:
        --------
        SeismicRandomForest
            Loaded model instance
        """
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        instance = cls()
        instance.model = data['model']
        instance.feature_names = data['feature_names']
        instance.is_trained = data['is_trained']
        
        print(f"Model loaded from {filepath}")
        return instance


# =============================================================================
# SUPPORT VECTOR MACHINE CLASSIFIER
# =============================================================================

class SeismicSVM:
    """
    Support Vector Machine classifier for seismic event classification.
    
    SVM is particularly good at:
    - Finding optimal decision boundaries
    - Handling high-dimensional feature spaces
    - Working with smaller datasets
    
    Uses RBF (Radial Basis Function) kernel for non-linear classification.
    """
    
    def __init__(self, **kwargs):
        """Initialize SVM classifier."""
        params = SVM_PARAMS.copy()
        params.update(kwargs)
        
        # Add probability estimation for ROC curves
        params['probability'] = True
        
        self.model = SVC(**params)
        self.is_trained = False
        
        print("SVM Classifier initialized")
        print(f"  Parameters: {params}")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict:
        """Train the SVM classifier."""
        print(f"\nTraining SVM on {X_train.shape[0]} samples...")
        
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        train_pred = self.model.predict(X_train)
        train_acc = accuracy_score(y_train, train_pred)
        
        print(f"Training complete! Accuracy: {train_acc:.4f}")
        return {'train_accuracy': train_acc}
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Evaluate the model."""
        y_pred = self.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
        }
        
        print("\nSVM Evaluation Metrics:")
        for name, value in metrics.items():
            print(f"  {name}: {value:.4f}")
        
        return metrics


# =============================================================================
# CNN CLASSIFIER (using TensorFlow/Keras)
# =============================================================================

def create_cnn_model(input_length: int, 
                     num_classes: int = 2) -> 'tf.keras.Model':
    """
    Create a 1D CNN model for waveform classification.
    
    The CNN learns features directly from raw waveforms, potentially
    discovering patterns that hand-crafted features might miss.
    
    Architecture:
    - Conv1D layers with increasing filters (32 -> 64 -> 128)
    - MaxPooling for downsampling
    - Batch normalization for training stability
    - Dropout for regularization
    - Dense layers for classification
    
    Parameters:
    -----------
    input_length : int
        Length of input waveforms
    num_classes : int
        Number of output classes (default: 2)
        
    Returns:
    --------
    tf.keras.Model
        Compiled CNN model
    """
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models
    except ImportError:
        print("TensorFlow not installed. CNN model not available.")
        print("Install with: pip install tensorflow")
        return None
    
    # Define the model architecture
    model = models.Sequential([
        # Input layer
        layers.Input(shape=(input_length, 1)),
        
        # First convolutional block
        # --------------------------
        # 32 filters of size 7, captures local patterns
        layers.Conv1D(filters=32, kernel_size=7, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.25),
        
        # Second convolutional block
        # --------------------------
        # 64 filters, captures more complex patterns
        layers.Conv1D(filters=64, kernel_size=5, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.25),
        
        # Third convolutional block
        # --------------------------
        # 128 filters, highest level features
        layers.Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.25),
        
        # Global pooling to reduce to fixed size
        layers.GlobalAveragePooling1D(),
        
        # Dense classification layers
        # ---------------------------
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(32, activation='relu'),
        
        # Output layer
        # For binary classification, use sigmoid activation
        layers.Dense(1, activation='sigmoid'),
    ])
    
    # Compile the model
    # -----------------
    # Binary crossentropy for 2-class classification
    # Adam optimizer with default learning rate
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    print("\nCNN Model Architecture:")
    model.summary()
    
    return model


class SeismicCNN:
    """
    1D CNN classifier for raw waveform classification.
    
    Processes raw seismic waveforms without manual feature extraction.
    The CNN learns discriminative features automatically.
    """
    
    def __init__(self, input_length: int = None):
        """
        Initialize CNN classifier.
        
        Parameters:
        -----------
        input_length : int
            Length of input waveforms (set during training if None)
        """
        self.input_length = input_length
        self.model = None
        self.history = None
        self.is_trained = False
    
    def train(self,
              X_train: np.ndarray,
              y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None,
              y_val: Optional[np.ndarray] = None,
              epochs: int = 50,
              batch_size: int = 32) -> Dict:
        """
        Train the CNN classifier.
        
        Parameters:
        -----------
        X_train : np.ndarray
            Training waveforms of shape (n_samples, length)
        y_train : np.ndarray
            Training labels
        X_val : np.ndarray, optional
            Validation waveforms
        y_val : np.ndarray, optional
            Validation labels
        epochs : int
            Number of training epochs
        batch_size : int
            Batch size
            
        Returns:
        --------
        Dict
            Training history
        """
        try:
            import tensorflow as tf
        except ImportError:
            raise ImportError("TensorFlow required for CNN. Install with: pip install tensorflow")
        
        # Set input length from data
        if self.input_length is None:
            self.input_length = X_train.shape[1]
        
        # Create model
        self.model = create_cnn_model(self.input_length)
        
        # Reshape for Conv1D: (samples, length, channels)
        X_train = X_train.reshape(-1, self.input_length, 1)
        
        # Prepare validation data
        validation_data = None
        if X_val is not None and y_val is not None:
            X_val = X_val.reshape(-1, self.input_length, 1)
            validation_data = (X_val, y_val)
        
        # Define callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss' if validation_data else 'loss',
                patience=10,
                restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss' if validation_data else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]
        
        # Train the model
        print(f"\nTraining CNN on {len(X_train)} samples...")
        history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        self.history = history.history
        self.is_trained = True
        
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        X = X.reshape(-1, self.input_length, 1)
        probs = self.model.predict(X, verbose=0)
        return (probs > 0.5).astype(int).flatten()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        X = X.reshape(-1, self.input_length, 1)
        probs = self.model.predict(X, verbose=0).flatten()
        # Return 2-column format for compatibility
        return np.column_stack([1 - probs, probs])
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Evaluate the model."""
        y_pred = self.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
        }
        
        print("\nCNN Evaluation Metrics:")
        for name, value in metrics.items():
            print(f"  {name}: {value:.4f}")
        
        return metrics
    
    def save(self, filepath: str) -> None:
        """Save the model."""
        self.model.save(filepath)
        print(f"CNN model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'SeismicCNN':
        """Load a saved model."""
        import tensorflow as tf
        
        instance = cls()
        instance.model = tf.keras.models.load_model(filepath)
        instance.input_length = instance.model.input_shape[1]
        instance.is_trained = True
        
        print(f"CNN model loaded from {filepath}")
        return instance


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def train_and_evaluate(X: np.ndarray,
                       y: np.ndarray,
                       model_type: str = 'rf',
                       test_size: float = 0.2,
                       feature_names: Optional[List[str]] = None) -> Tuple:
    """
    Complete training and evaluation pipeline.
    
    Parameters:
    -----------
    X : np.ndarray
        Features or waveforms
    y : np.ndarray
        Labels
    model_type : str
        'rf' for Random Forest, 'svm' for SVM, 'cnn' for CNN
    test_size : float
        Proportion of data for testing
    feature_names : List[str], optional
        Names of features (for feature importance)
        
    Returns:
    --------
    Tuple
        (model, metrics, X_test, y_test, y_pred)
    """
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_SEED, stratify=y
    )
    
    print(f"\nData split:")
    print(f"  Training: {len(X_train)} samples")
    print(f"  Testing: {len(X_test)} samples")
    print(f"  Class distribution (train): {dict(zip(*np.unique(y_train, return_counts=True)))}")
    
    # Create and train model
    if model_type == 'rf':
        model = SeismicRandomForest()
        model.train(X_train, y_train, feature_names)
    elif model_type == 'svm':
        model = SeismicSVM()
        model.train(X_train, y_train)
    elif model_type == 'cnn':
        # For CNN, need validation split
        X_train_cnn, X_val, y_train_cnn, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=RANDOM_SEED
        )
        model = SeismicCNN()
        model.train(X_train_cnn, y_train_cnn, X_val, y_val)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Evaluate
    metrics = model.evaluate(X_test, y_test)
    y_pred = model.predict(X_test)
    
    return model, metrics, X_test, y_test, y_pred


# =============================================================================
# MAIN EXECUTION (for testing)
# =============================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    
    from data_loader import load_classification_dataset, pad_or_truncate, normalize_waveforms
    from feature_extraction import extract_features_batch, scale_features
    
    print("=" * 60)
    print("TESTING CLASSIFICATION MODELS")
    print("=" * 60)
    
    # Load data
    dataset_path = "dataset"
    X_raw, y = load_classification_dataset(dataset_path)
    
    # Method 1: Feature-based classification with Random Forest
    print("\n" + "=" * 60)
    print("METHOD 1: RANDOM FOREST WITH EXTRACTED FEATURES")
    print("=" * 60)
    
    # Extract features
    X_features, feature_names = extract_features_batch(X_raw)
    X_scaled, _ = scale_features(X_features)
    
    # Train and evaluate Random Forest
    rf_model, rf_metrics, X_test_rf, y_test_rf, y_pred_rf = train_and_evaluate(
        X_scaled, y, model_type='rf', feature_names=feature_names
    )
    
    # Show feature importance
    rf_model.get_feature_importance()
    
    # Method 2: SVM classifier
    print("\n" + "=" * 60)
    print("METHOD 2: SVM WITH EXTRACTED FEATURES")
    print("=" * 60)
    
    svm_model, svm_metrics, _, _, _ = train_and_evaluate(
        X_scaled, y, model_type='svm'
    )
    
    # Summary
    print("\n" + "=" * 60)
    print("CLASSIFICATION RESULTS SUMMARY")
    print("=" * 60)
    print(f"\nRandom Forest: Accuracy={rf_metrics['accuracy']:.4f}, F1={rf_metrics['f1_score']:.4f}")
    print(f"SVM:           Accuracy={svm_metrics['accuracy']:.4f}, F1={svm_metrics['f1_score']:.4f}")
