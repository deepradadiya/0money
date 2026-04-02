"""
Base ML Model classes for trading system
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
import joblib
import json
from datetime import datetime
from pathlib import Path

from utils.config import settings
from utils.logger import setup_logger

logger = setup_logger(__name__)

class BaseMLModel(ABC):
    """Abstract base class for ML models"""
    
    def __init__(self, model_id: str = None):
        self.model_id = model_id or f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.model = None
        self.feature_columns = None
        self.training_metrics = {}
        self.created_at = datetime.now()
        
    @abstractmethod
    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Train the model"""
        pass
    
    @abstractmethod
    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions with confidence scores"""
        pass
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Evaluate model performance"""
        predictions, probabilities = self.predict(X)
        
        metrics = {
            'accuracy': accuracy_score(y, predictions),
            'precision': precision_score(y, predictions, average='weighted', zero_division=0),
            'recall': recall_score(y, predictions, average='weighted', zero_division=0),
        }
        
        # Calculate trading-specific metrics
        if len(np.unique(y)) == 3:  # Buy/Sell/Hold classification
            # Simulate simple trading performance
            returns = self._calculate_trading_returns(predictions, X, y)
            metrics.update(returns)
        
        return metrics
    
    def _calculate_trading_returns(self, predictions: np.ndarray, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Calculate trading performance metrics"""
        # Simplified trading simulation
        # In real implementation, this would use actual price data
        correct_predictions = (predictions == y).astype(int)
        win_rate = correct_predictions.mean()
        
        # Mock Sharpe ratio calculation
        daily_returns = correct_predictions - 0.5  # Center around 0
        sharpe_ratio = np.mean(daily_returns) / (np.std(daily_returns) + 1e-8) if len(daily_returns) > 1 else 0
        
        return {
            'win_rate': win_rate,
            'sharpe_ratio': sharpe_ratio,
            'total_trades': len(predictions)
        }
    
    def save(self, filepath: str = None) -> str:
        """Save model to disk"""
        if filepath is None:
            filepath = Path(settings.MODEL_STORAGE_PATH) / f"{self.model_id}.joblib"
        
        # Save model
        joblib.dump(self.model, filepath)
        
        # Save metadata
        metadata = {
            'model_id': self.model_id,
            'model_type': self.__class__.__name__,
            'feature_columns': self.feature_columns,
            'training_metrics': self.training_metrics,
            'created_at': self.created_at.isoformat()
        }
        
        metadata_path = filepath.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Model saved: {filepath}")
        return str(filepath)
    
    def load(self, filepath: str):
        """Load model from disk"""
        # Load model
        self.model = joblib.load(filepath)
        
        # Load metadata
        metadata_path = Path(filepath).with_suffix('.json')
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            self.model_id = metadata['model_id']
            self.feature_columns = metadata['feature_columns']
            self.training_metrics = metadata['training_metrics']
            self.created_at = datetime.fromisoformat(metadata['created_at'])
        
        logger.info(f"Model loaded: {filepath}")

class RandomForestModel(BaseMLModel):
    """Random Forest implementation for trading signals"""
    
    def __init__(self, model_id: str = None, **kwargs):
        super().__init__(model_id)
        self.model_params = {
            'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': 42,
            **kwargs
        }
        self.model = RandomForestClassifier(**self.model_params)
    
    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Train Random Forest model"""
        logger.info(f"Training Random Forest model {self.model_id}")
        
        self.feature_columns = list(X.columns)
        
        # Train model
        self.model.fit(X, y)
        
        # Evaluate on training data
        self.training_metrics = self.evaluate(X, y)
        
        logger.info(f"Training completed. Accuracy: {self.training_metrics['accuracy']:.4f}")
        return self.training_metrics
    
    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions with confidence scores"""
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        # Ensure feature columns match
        if self.feature_columns:
            X = X[self.feature_columns]
        
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        
        # Get confidence as max probability
        confidence = np.max(probabilities, axis=1)
        
        return predictions, confidence
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance scores"""
        if self.model is None or self.feature_columns is None:
            return {}
        
        importance = self.model.feature_importances_
        return dict(zip(self.feature_columns, importance))