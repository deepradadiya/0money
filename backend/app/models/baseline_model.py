"""
Baseline model implementation for BTC/USDT trading
"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, Any
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler
import joblib
import json
from pathlib import Path

from utils.config import settings
from utils.logger import setup_logger

logger = setup_logger(__name__)

class BaselineModel:
    """Random Forest baseline model for BTC/USDT trading signals"""
    
    def __init__(self, model_id: str = None, **kwargs):
        self.model_id = model_id or f"baseline_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Model parameters from config
        self.model_params = {
            'n_estimators': settings.BASELINE_N_ESTIMATORS,
            'max_depth': settings.BASELINE_MAX_DEPTH,
            'class_weight': settings.BASELINE_CLASS_WEIGHT,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': 42,
            'n_jobs': -1,
            **kwargs
        }
        
        self.model = RandomForestClassifier(**self.model_params)
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.training_metrics = {}
        self.created_at = pd.Timestamp.now()
        
        logger.info(f"Baseline Model initialized with {self.model_params['n_estimators']} estimators")
    
    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Train Random Forest baseline model"""
        logger.info(f"Training Baseline model {self.model_id}")
        
        self.feature_columns = list(X.columns)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model.fit(X_scaled, y)
        
        # Evaluate on training data
        self.training_metrics = self.evaluate(X, y)
        
        logger.info(f"Baseline training completed. Accuracy: {self.training_metrics['accuracy']:.4f}")
        return self.training_metrics
    
    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions with confidence scores"""
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        # Ensure feature columns match
        if self.feature_columns:
            X = X[self.feature_columns]
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Make predictions
        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)
        
        # Get confidence as max probability
        confidence = np.max(probabilities, axis=1)
        
        return predictions, confidence
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Evaluate model performance"""
        predictions, probabilities = self.predict(X)
        
        metrics = {
            'accuracy': accuracy_score(y, predictions),
            'f1_score': f1_score(y, predictions, average='weighted', zero_division=0),
        }
        
        # Calculate per-class metrics
        try:
            report = classification_report(y, predictions, output_dict=True, zero_division=0)
            metrics.update({
                'precision_macro': report['macro avg']['precision'],
                'recall_macro': report['macro avg']['recall'],
            })
        except:
            metrics.update({
                'precision_macro': 0.0,
                'recall_macro': 0.0,
            })
        
        return metrics
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance scores"""
        if self.model is None or self.feature_columns is None:
            return {}
        
        importance = self.model.feature_importances_
        return dict(zip(self.feature_columns, importance))
    
    def save(self, filepath: str = None) -> str:
        """Save baseline model to disk"""
        if filepath is None:
            filepath = Path(settings.MODEL_STORAGE_PATH) / f"{self.model_id}.joblib"
        
        # Save model and scaler
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'model_params': self.model_params
        }
        
        joblib.dump(model_data, filepath)
        
        # Save metadata
        metadata = {
            'model_id': self.model_id,
            'model_type': self.__class__.__name__,
            'feature_columns': self.feature_columns,
            'training_metrics': self.training_metrics,
            'created_at': self.created_at.isoformat(),
            'model_params': self.model_params
        }
        
        metadata_path = filepath.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        logger.info(f"Baseline model saved: {filepath}")
        return str(filepath)
    
    def load(self, filepath: str):
        """Load baseline model from disk"""
        # Load model data
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        self.model_params = model_data['model_params']
        
        # Load metadata
        metadata_path = Path(filepath).with_suffix('.json')
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            self.model_id = metadata['model_id']
            self.training_metrics = metadata['training_metrics']
            self.created_at = pd.Timestamp(metadata['created_at'])
        
        logger.info(f"Baseline model loaded: {filepath}")