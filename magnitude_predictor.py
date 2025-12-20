"""
Magnitude Prediction Model for Seismic Events
==============================================

This module implements regression models to predict earthquake magnitude
from seismic waveform data (Task 2).

Training Data:
- Attachments 1-7: Natural earthquakes with known magnitudes
  - Magnitudes: 4.2, 5.0, 6.0, 6.4, 7.0, 7.4, 8.0

Target:
- Predict magnitudes for Attachment 9 (unknown magnitude test data)

Author: AI Assistant
Date: 2025-12-20
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import pickle

# Scikit-learn imports for regression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# =============================================================================
# CONFIGURATION
# =============================================================================

RANDOM_SEED = 42

# Random Forest Regressor parameters
RF_REG_PARAMS = {
    'n_estimators': 100,
    'max_depth': 15,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'random_state': RANDOM_SEED,
    'n_jobs': -1,
}

# Gradient Boosting parameters
GB_PARAMS = {
    'n_estimators': 100,
    'max_depth': 5,
    'learning_rate': 0.1,
    'min_samples_split': 5,
    'random_state': RANDOM_SEED,
}


# =============================================================================
# RANDOM FOREST REGRESSOR
# =============================================================================

class MagnitudeRandomForest:
    """
    Random Forest Regressor for earthquake magnitude prediction.
    
    Uses extracted waveform features to predict the magnitude of
    seismic events. Random Forest is robust and handles non-linear
    relationships between features and magnitude.
    
    Why Random Forest for magnitude prediction:
    - Handles non-linear feature-magnitude relationships
    - Robust to outliers in the data
    - Provides feature importance for interpretation
    - Works well with limited training data
    """
    
    def __init__(self, **kwargs):
        """
        Initialize the Random Forest Regressor.
        
        Parameters:
        -----------
        **kwargs : dict
            Additional parameters for RandomForestRegressor
        """
        params = RF_REG_PARAMS.copy()
        params.update(kwargs)
        
        self.model = RandomForestRegressor(**params)
        self.feature_names = None
        self.is_trained = False
        
        print("Magnitude Random Forest initialized")
        print(f"  Parameters: {params}")
    
    def train(self,
              X_train: np.ndarray,
              y_train: np.ndarray,
              feature_names: Optional[List[str]] = None) -> Dict:
        """
        Train the magnitude prediction model.
        
        Parameters:
        -----------
        X_train : np.ndarray
            Training features of shape (n_samples, n_features)
        y_train : np.ndarray
            Training magnitudes
        feature_names : List[str], optional
            Names of the features
            
        Returns:
        --------
        Dict
            Training metrics
        """
        print(f"\nTraining Magnitude Predictor on {X_train.shape[0]} samples...")
        print(f"Magnitude range in training: {y_train.min():.1f} - {y_train.max():.1f}")
        
        self.feature_names = feature_names
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Training performance
        train_pred = self.model.predict(X_train)
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        train_r2 = r2_score(y_train, train_pred)
        
        print(f"Training complete!")
        print(f"  Training RMSE: {train_rmse:.4f}")
        print(f"  Training R²: {train_r2:.4f}")
        
        return {'train_rmse': train_rmse, 'train_r2': train_r2}
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict magnitudes for new samples.
        
        Parameters:
        -----------
        X : np.ndarray
            Feature array of shape (n_samples, n_features)
            
        Returns:
        --------
        np.ndarray
            Predicted magnitudes
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction")
        
        return self.model.predict(X)
    
    def evaluate(self,
                 X_test: np.ndarray,
                 y_test: np.ndarray) -> Dict:
        """
        Evaluate the model on test data.
        
        Metrics calculated:
        - RMSE (Root Mean Square Error): Standard error metric
        - MAE (Mean Absolute Error): Average magnitude error
        - R² (Coefficient of Determination): Explained variance
        
        Parameters:
        -----------
        X_test : np.ndarray
            Test features
        y_test : np.ndarray
            True magnitudes
            
        Returns:
        --------
        Dict
            Evaluation metrics
        """
        y_pred = self.predict(X_test)
        
        metrics = {
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred),
        }
        
        print("\n" + "=" * 50)
        print("MAGNITUDE PREDICTION EVALUATION")
        print("=" * 50)
        print(f"RMSE: {metrics['rmse']:.4f} (units: magnitude)")
        print(f"MAE:  {metrics['mae']:.4f} (units: magnitude)")
        print(f"R²:   {metrics['r2']:.4f}")
        
        # Show prediction examples
        print("\nSample Predictions (Actual → Predicted):")
        for i in range(min(10, len(y_test))):
            error = y_pred[i] - y_test[i]
            print(f"  {y_test[i]:.1f} → {y_pred[i]:.2f} (error: {error:+.2f})")
        
        return metrics
    
    def get_feature_importance(self) -> Tuple[np.ndarray, List[str]]:
        """
        Get feature importance for magnitude prediction.
        
        Helps understand which features are most predictive of magnitude.
        
        Returns:
        --------
        Tuple[np.ndarray, List[str]]
            Importance scores and feature names
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained first")
        
        importance = self.model.feature_importances_
        indices = np.argsort(importance)[::-1]
        
        print("\nTop 10 Features for Magnitude Prediction:")
        for i, idx in enumerate(indices[:10]):
            name = self.feature_names[idx] if self.feature_names else f"Feature {idx}"
            print(f"  {i+1}. {name}: {importance[idx]:.4f}")
        
        return importance, self.feature_names
    
    def cross_validate(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> Dict:
        """
        Perform cross-validation.
        
        Parameters:
        -----------
        X : np.ndarray
            Features
        y : np.ndarray
            Magnitudes
        cv : int
            Number of folds
            
        Returns:
        --------
        Dict
            Cross-validation scores
        """
        print(f"\nPerforming {cv}-fold cross-validation...")
        
        # Negative MSE because sklearn maximizes
        scores = cross_val_score(self.model, X, y, cv=cv, 
                                 scoring='neg_mean_squared_error')
        rmse_scores = np.sqrt(-scores)
        
        print(f"RMSE scores: {rmse_scores}")
        print(f"Mean RMSE: {rmse_scores.mean():.4f} (+/- {rmse_scores.std() * 2:.4f})")
        
        return {
            'cv_rmse_scores': rmse_scores,
            'cv_rmse_mean': rmse_scores.mean(),
            'cv_rmse_std': rmse_scores.std(),
        }
    
    def save(self, filepath: str) -> None:
        """Save the model to disk."""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'feature_names': self.feature_names,
                'is_trained': self.is_trained,
            }, f)
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'MagnitudeRandomForest':
        """Load a model from disk."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        instance = cls()
        instance.model = data['model']
        instance.feature_names = data['feature_names']
        instance.is_trained = data['is_trained']
        
        print(f"Model loaded from {filepath}")
        return instance


# =============================================================================
# GRADIENT BOOSTING REGRESSOR
# =============================================================================

class MagnitudeGradientBoosting:
    """
    Gradient Boosting Regressor for magnitude prediction.
    
    Gradient Boosting builds trees sequentially, with each tree
    correcting the errors of the previous ones.
    
    Often provides better accuracy than Random Forest at the
    cost of increased training time.
    """
    
    def __init__(self, **kwargs):
        """Initialize Gradient Boosting Regressor."""
        params = GB_PARAMS.copy()
        params.update(kwargs)
        
        self.model = GradientBoostingRegressor(**params)
        self.is_trained = False
        
        print("Gradient Boosting Regressor initialized")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict:
        """Train the model."""
        print(f"\nTraining Gradient Boosting on {X_train.shape[0]} samples...")
        
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        train_pred = self.model.predict(X_train)
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        
        print(f"Training RMSE: {train_rmse:.4f}")
        return {'train_rmse': train_rmse}
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict magnitudes."""
        return self.model.predict(X)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Evaluate the model."""
        y_pred = self.predict(X_test)
        
        metrics = {
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred),
        }
        
        print(f"\nGradient Boosting Metrics:")
        print(f"  RMSE: {metrics['rmse']:.4f}, MAE: {metrics['mae']:.4f}, R²: {metrics['r2']:.4f}")
        
        return metrics


# =============================================================================
# NEURAL NETWORK REGRESSOR
# =============================================================================

def create_magnitude_nn(input_dim: int) -> 'tf.keras.Model':
    """
    Create a neural network for magnitude regression.
    
    Architecture:
    - Input layer matching feature dimensions
    - Dense layers with ReLU activation
    - Dropout for regularization
    - Linear output for regression
    
    Parameters:
    -----------
    input_dim : int
        Number of input features
        
    Returns:
    --------
    tf.keras.Model
        Compiled neural network
    """
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models
    except ImportError:
        print("TensorFlow not installed. Neural network not available.")
        return None
    
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        
        # Hidden layers
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(32, activation='relu'),
        
        # Output layer (linear for regression)
        layers.Dense(1, activation='linear')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model


class MagnitudeNeuralNetwork:
    """
    Neural Network for magnitude prediction.
    
    Deep learning approach for learning complex feature-magnitude
    relationships.
    """
    
    def __init__(self, input_dim: int = None):
        """Initialize neural network."""
        self.input_dim = input_dim
        self.model = None
        self.history = None
        self.is_trained = False
    
    def train(self,
              X_train: np.ndarray,
              y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None,
              y_val: Optional[np.ndarray] = None,
              epochs: int = 100,
              batch_size: int = 16) -> Dict:
        """Train the neural network."""
        try:
            import tensorflow as tf
        except ImportError:
            raise ImportError("TensorFlow required. Install with: pip install tensorflow")
        
        if self.input_dim is None:
            self.input_dim = X_train.shape[1]
        
        self.model = create_magnitude_nn(self.input_dim)
        
        validation_data = None
        if X_val is not None:
            validation_data = (X_val, y_val)
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss' if validation_data else 'loss',
                patience=15,
                restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss' if validation_data else 'loss',
                factor=0.5,
                patience=7
            )
        ]
        
        print(f"\nTraining Neural Network on {len(X_train)} samples...")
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
        """Predict magnitudes."""
        return self.model.predict(X, verbose=0).flatten()
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Evaluate the model."""
        y_pred = self.predict(X_test)
        
        metrics = {
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred),
        }
        
        print(f"\nNeural Network Metrics:")
        print(f"  RMSE: {metrics['rmse']:.4f}, MAE: {metrics['mae']:.4f}, R²: {metrics['r2']:.4f}")
        
        return metrics


# =============================================================================
# PREDICTION PIPELINE
# =============================================================================

def train_magnitude_model(X: np.ndarray,
                          y: np.ndarray,
                          model_type: str = 'rf',
                          test_size: float = 0.2,
                          feature_names: Optional[List[str]] = None) -> Tuple:
    """
    Complete training pipeline for magnitude prediction.
    
    Parameters:
    -----------
    X : np.ndarray
        Features
    y : np.ndarray
        Magnitudes
    model_type : str
        'rf' for Random Forest, 'gb' for Gradient Boosting, 'nn' for Neural Net
    test_size : float
        Test set proportion
    feature_names : List[str], optional
        Feature names
        
    Returns:
    --------
    Tuple
        (model, metrics, X_test, y_test, y_pred)
    """
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_SEED
    )
    
    print(f"\nData split:")
    print(f"  Training: {len(X_train)} samples")
    print(f"  Testing: {len(X_test)} samples")
    print(f"  Magnitude range: {y.min():.1f} - {y.max():.1f}")
    
    # Create and train model
    if model_type == 'rf':
        model = MagnitudeRandomForest()
        model.train(X_train, y_train, feature_names)
    elif model_type == 'gb':
        model = MagnitudeGradientBoosting()
        model.train(X_train, y_train)
    elif model_type == 'nn':
        X_train_nn, X_val, y_train_nn, y_val = train_test_split(
            X_train, y_train, test_size=0.2
        )
        model = MagnitudeNeuralNetwork()
        model.train(X_train_nn, y_train_nn, X_val, y_val)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Evaluate
    metrics = model.evaluate(X_test, y_test)
    y_pred = model.predict(X_test)
    
    return model, metrics, X_test, y_test, y_pred


def predict_test_magnitudes(model,
                            X_test: np.ndarray,
                            output_file: Optional[str] = None) -> np.ndarray:
    """
    Predict magnitudes for test dataset (Attachment 9).
    
    Parameters:
    -----------
    model : trained model
        Trained magnitude prediction model
    X_test : np.ndarray
        Features from test dataset
    output_file : str, optional
        Path to save predictions
        
    Returns:
    --------
    np.ndarray
        Predicted magnitudes
    """
    predictions = model.predict(X_test)
    
    print("\n" + "=" * 50)
    print("TEST SET MAGNITUDE PREDICTIONS")
    print("=" * 50)
    print(f"Number of samples: {len(predictions)}")
    print(f"Predicted magnitude range: {predictions.min():.2f} - {predictions.max():.2f}")
    print(f"Mean predicted magnitude: {predictions.mean():.2f}")
    
    print("\nIndividual Predictions:")
    for i, mag in enumerate(predictions):
        print(f"  Sample {i+1}: {mag:.2f}")
    
    # Save to file if requested
    if output_file:
        np.savetxt(output_file, predictions, fmt='%.2f', header='Predicted_Magnitude')
        print(f"\nPredictions saved to {output_file}")
    
    return predictions


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    
    from data_loader import load_magnitude_dataset, load_test_dataset
    from feature_extraction import extract_features_batch, scale_features
    
    print("=" * 60)
    print("MAGNITUDE PREDICTION MODEL")
    print("=" * 60)
    
    # Load training data (Attachments 1-7 with known magnitudes)
    dataset_path = "dataset"
    X_raw, y_mag = load_magnitude_dataset(dataset_path)
    
    # Extract features
    print("\n--- Feature Extraction ---")
    X_features, feature_names = extract_features_batch(X_raw)
    X_scaled, scale_params = scale_features(X_features)
    
    # Train Random Forest model
    print("\n--- Training Random Forest ---")
    rf_model, rf_metrics, X_test, y_test, y_pred = train_magnitude_model(
        X_scaled, y_mag, model_type='rf', feature_names=feature_names
    )
    
    # Show feature importance
    rf_model.get_feature_importance()
    
    # Cross-validation
    rf_model.cross_validate(X_scaled, y_mag)
    
    # Train Gradient Boosting for comparison
    print("\n--- Training Gradient Boosting ---")
    gb_model, gb_metrics, _, _, _ = train_magnitude_model(
        X_scaled, y_mag, model_type='gb'
    )
    
    # Load and predict on test data (Attachment 9)
    print("\n" + "=" * 60)
    print("PREDICTING TEST SET MAGNITUDES")
    print("=" * 60)
    
    X_test_raw = load_test_dataset(dataset_path)
    X_test_features, _ = extract_features_batch(X_test_raw)
    
    # Apply same scaling as training data
    from feature_extraction import apply_scaling
    X_test_scaled = apply_scaling(X_test_features, scale_params)
    
    # Predict magnitudes
    test_predictions = predict_test_magnitudes(rf_model, X_test_scaled)
    
    # Summary
    print("\n" + "=" * 60)
    print("MAGNITUDE PREDICTION SUMMARY")
    print("=" * 60)
    print(f"\nRandom Forest: RMSE={rf_metrics['rmse']:.4f}, R²={rf_metrics['r2']:.4f}")
    print(f"Gradient Boosting: RMSE={gb_metrics['rmse']:.4f}, R²={gb_metrics['r2']:.4f}")
    print(f"\nTest predictions (Attachment 9):")
    print(f"  Mean: {test_predictions.mean():.2f}")
    print(f"  Range: {test_predictions.min():.2f} - {test_predictions.max():.2f}")
