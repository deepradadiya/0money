"""
Model service for managing BTC/USDT ML models
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from pathlib import Path

from models.baseline_model import BaselineModel
from models.transformer_model import TransformerModel
from utils.config import settings
from utils.logger import setup_logger
from utils.db import db

logger = setup_logger(__name__)

class ModelService:
    """Service for model operations and registry management"""
    
    def __init__(self):
        self.loaded_models = {}  # Cache for loaded models
    
    def create_model(self, model_type: str, **kwargs):
        """Create a new model instance"""
        try:
            if model_type.lower() in ['baseline', 'randomforest']:
                return BaselineModel(**kwargs)
            elif model_type.lower() == 'transformer':
                return TransformerModel(**kwargs)
            else:
                raise ValueError(f"Unknown model type: {model_type}")
                
        except Exception as e:
            logger.error(f"Error creating model: {e}")
            return None
    
    def load_model(self, model_id: str):
        """Load a model from registry"""
        try:
            # Check cache first
            if model_id in self.loaded_models:
                return self.loaded_models[model_id]
            
            # Get model info from registry
            model_info = self.get_model_info(model_id)
            if not model_info:
                logger.error(f"Model not found in registry: {model_id}")
                return None
            
            # Create model instance
            model_type = model_info['model_type']
            if model_type == 'BaselineModel':
                model = BaselineModel(model_id=model_id)
            elif model_type == 'TransformerModel':
                model = TransformerModel(model_id=model_id)
            else:
                logger.error(f"Unknown model type in registry: {model_type}")
                return None
            
            # Load model from file
            model_path = Path(settings.MODEL_STORAGE_PATH) / model_info['model_path']
            model.load(str(model_path))
            
            # Cache the loaded model
            self.loaded_models[model_id] = model
            
            logger.info(f"Model loaded: {model_id}")
            return model
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return None
    
    def get_champion_model(self):
        """Get the current champion model"""
        try:
            query = """
                SELECT * FROM model_registry 
                WHERE status = 'champion'
                ORDER BY trained_at DESC
                LIMIT 1
            """
            
            results = db.execute_query(query)
            
            if results:
                champion_info = results[0]
                model = self.load_model(champion_info['model_id'])
                return model
            
            return None
            
        except Exception as e:
            logger.error(f"Error getting champion model: {e}")
            return None
    
    def get_model_info(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Get information about a specific model"""
        try:
            query = """
                SELECT * FROM model_registry WHERE model_id = ?
            """
            
            results = db.execute_query(query, (model_id,))
            
            if results:
                return results[0]
            
            return None
            
        except Exception as e:
            logger.error(f"Error getting model info: {e}")
            return None
    
    def list_models(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        """List all models or models with specific status"""
        try:
            if status:
                query = """
                    SELECT * FROM model_registry 
                    WHERE status = ?
                    ORDER BY trained_at DESC
                """
                params = (status,)
            else:
                query = """
                    SELECT * FROM model_registry 
                    ORDER BY trained_at DESC
                """
                params = ()
            
            results = db.execute_query(query, params)
            return results
            
        except Exception as e:
            logger.error(f"Error listing models: {e}")
            return []
    
    def predict(self, X: pd.DataFrame, model_id: str = None) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions using specified model or champion"""
        try:
            if model_id:
                model = self.load_model(model_id)
            else:
                model = self.get_champion_model()
            
            if not model:
                raise ValueError("No model available for prediction")
            
            predictions, confidence = model.predict(X)
            
            # Apply confidence threshold
            low_confidence_mask = confidence < settings.CONFIDENCE_THRESHOLD
            predictions[low_confidence_mask] = 0  # Hold signal for low confidence
            
            return predictions, confidence
            
        except Exception as e:
            logger.error(f"Error making predictions: {e}")
            return np.array([]), np.array([])
    
    def promote_model(self, model_id: str) -> bool:
        """Promote a model to champion status"""
        try:
            with db.get_connection() as conn:
                # Demote current champion
                conn.execute("""
                    UPDATE model_registry 
                    SET status = 'retired' 
                    WHERE status = 'champion'
                """)
                
                # Promote new champion
                conn.execute("""
                    UPDATE model_registry 
                    SET status = 'champion' 
                    WHERE model_id = ?
                """, (model_id,))
            
            # Clear cache to force reload
            if model_id in self.loaded_models:
                del self.loaded_models[model_id]
            
            logger.info(f"Model promoted to champion: {model_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error promoting model: {e}")
            return False
    
    def delete_model(self, model_id: str) -> bool:
        """Delete a model (mark as deleted)"""
        try:
            # Don't allow deletion of champion model
            model_info = self.get_model_info(model_id)
            if model_info and model_info['status'] == 'champion':
                logger.error("Cannot delete champion model")
                return False
            
            with db.get_connection() as conn:
                conn.execute("""
                    UPDATE model_registry 
                    SET status = 'deleted' 
                    WHERE model_id = ?
                """, (model_id,))
            
            # Remove from cache
            if model_id in self.loaded_models:
                del self.loaded_models[model_id]
            
            logger.info(f"Model marked as deleted: {model_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting model: {e}")
            return False
    
    def get_model_metrics(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Get detailed metrics for a model"""
        try:
            model_info = self.get_model_info(model_id)
            if not model_info:
                return None
            
            # Get backtest results
            backtest_query = """
                SELECT * FROM backtest_results 
                WHERE model_id = ? 
                ORDER BY created_at DESC 
                LIMIT 1
            """
            
            backtest_results = db.execute_query(backtest_query, (model_id,))
            
            metrics = {
                'model_info': model_info,
                'backtest_results': backtest_results[0] if backtest_results else None
            }
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error getting model metrics: {e}")
            return None
    
    def cleanup_old_models(self, keep_count: int = 10):
        """Clean up old model files, keeping only the most recent ones"""
        try:
            # Get models to keep (champion + recent models)
            models_to_keep = set()
            
            # Always keep champion
            champion_query = """
                SELECT model_id FROM model_registry 
                WHERE status = 'champion'
            """
            champion_results = db.execute_query(champion_query)
            for result in champion_results:
                models_to_keep.add(result['model_id'])
            
            # Keep most recent models
            recent_query = """
                SELECT model_id FROM model_registry 
                ORDER BY trained_at DESC 
                LIMIT ?
            """
            recent_results = db.execute_query(recent_query, (keep_count,))
            for result in recent_results:
                models_to_keep.add(result['model_id'])
            
            # Get all models
            all_models = self.list_models()
            
            # Delete old model files
            for model in all_models:
                if model['model_id'] not in models_to_keep:
                    model_path = Path(settings.MODEL_STORAGE_PATH) / model['model_path']
                    if model_path.exists():
                        model_path.unlink()
                        # Also delete metadata file
                        metadata_path = model_path.with_suffix('.json')
                        if metadata_path.exists():
                            metadata_path.unlink()
                        logger.info(f"Deleted old model file: {model_path}")
            
        except Exception as e:
            logger.error(f"Error cleaning up old models: {e}")